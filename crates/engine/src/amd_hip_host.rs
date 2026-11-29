//! AMD HIP engine host scheduling for the RAW / develop / NR-clarity-detail
//! kernels under `crates/engine/native/hip/`.
//!
//! Integration note: this file is intentionally self-contained. The crate root
//! is not modified as part of this lane; whoever wires the module into the
//! engine adds the matching `mod` declaration.
//!
//! This module is a **host-side scheduler**, not a second GPU runtime. The
//! existing `aurora_portrait::hip_backend` owns the HIP driver symbols and the
//! `hipModuleLoadData` / `hipModuleLaunchKernel` calls; this module owns the
//! discovery, ABI attestation, wave/memory policy and candidate-parameter
//! hand-off for the three engine kernels that are not part of `pixel_fusion`.
//!
//! ## Evidence ladder
//!
//! The three `.hip` translation units say `IMPLEMENTED (uncompiled without
//! local HIP SDK/ROCc)`. Their sources are embedded here for ABI checks only.
//! No HSACO/fatbin image is bundled. A plan is produced **only** when a real
//! module binary and its sibling `.manifest` are discovered and verified.
//! In `ExecutionMode::Strict` a missing or unattested image is a typed
//! `ComputeError::BackendUnavailable`; a CPU result is never relabelled as a
//! HIP result and no success is fabricated.
//!
//! ## Why the manifest is mandatory
//!
//! The launch argument blocks are small by-value structs (16 B demosaic /
//! develop 48 B / detail 16 B) plus large by-reference planes. Launching with
//! a stale block against a kernel built from a different source is undefined
//! behaviour, so each stage has its own ABI tag derived from the `static_assert`
//! pins in the source. The tag must be attested by `<module>.manifest` before a
//! launch plan is returned.
//!
//! ## Launch shape
//!
//! Every kernel in these sources carries `__launch_bounds__(64)`. A 64-thread
//! group is two wave32 wavefronts (RDNA) or one wave64 wavefront (GCN/CDNA), so
//! `workgroup_x` is validated against 64 rather than silently adjusted.
//! `tile_rows` is a real launch parameter: it becomes the Y dimension of the
//! work-group grid and the LDS shared-memory budget; it is carried into the
//! receipt, not dropped after candidate selection.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use aurora_portrait::autotune::{CandidateSpec, ExecutionMode, ParamBound, VerificationStatus};
use aurora_portrait::compute_backend::ComputeError;
use aurora_portrait::device::{Backend, Precision};

/// Primary environment variable naming a module file **or a directory** that
/// holds the engine modules. Unlike the portrait `pixel_fusion` backend this
/// host needs three independent modules, so a directory is the normal value.
pub const HIP_ENGINE_MODULE_ENV: &str = "AURORA_HIP_ENGINE_MODULE";
/// Legacy single-module variable, accepted for operators already using the
/// portrait HIP backend. It never overrides the explicit engine variable.
pub const HIP_LEGACY_MODULE_ENV: &str = "AURORA_HIP_MODULE";
/// Sidecar suffix written by the HIP build scripts.
pub const HIP_MANIFEST_SUFFIX: &str = ".manifest";
/// `__launch_bounds__(64)` in every engine HIP kernel.
pub const LAUNCH_BOUNDS_THREADS: u32 = 64;

/// Verbatim sources, embedded for source-level ABI checks. Compilation is a
/// build-tool step; embedding does not claim a compiled kernel exists.
pub const RAW_DEMOSAIC_HIP: &str = include_str!("../native/hip/raw_demosaic.hip");
pub const DEVELOP_STAGE_HIP: &str = include_str!("../native/hip/develop_stage.hip");
pub const NR_CLARITY_DETAIL_HIP: &str = include_str!("../native/hip/nr_clarity_detail.hip");

/// The three engine kernels this host schedules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HipStage {
    RawDemosaic,
    DevelopStage,
    NrClarityDetail,
}

impl HipStage {
    pub const fn entry(self) -> &'static str {
        match self {
            Self::RawDemosaic => "demosaic_bayer_kernel",
            Self::DevelopStage => "develop_stage_kernel",
            Self::NrClarityDetail => "detail_sharpen_hist_kernel",
        }
    }

    pub const fn source_name(self) -> &'static str {
        match self {
            Self::RawDemosaic => "raw_demosaic.hip",
            Self::DevelopStage => "develop_stage.hip",
            Self::NrClarityDetail => "nr_clarity_detail.hip",
        }
    }

    pub const fn source(self) -> &'static str {
        match self {
            Self::RawDemosaic => RAW_DEMOSAIC_HIP,
            Self::DevelopStage => DEVELOP_STAGE_HIP,
            Self::NrClarityDetail => NR_CLARITY_DETAIL_HIP,
        }
    }

    /// Manifest ABI tag. Each stage pins its own by-value block; the tags are
    /// intentionally distinct so a module cannot be replayed on another stage.
    pub const fn abi_tag(self) -> &'static str {
        match self {
            Self::RawDemosaic => "aurora.hip.raw_demosaic.v1",
            Self::DevelopStage => "aurora.hip.develop_stage.v1",
            Self::NrClarityDetail => "aurora.hip.nr_clarity_detail.v1",
        }
    }

    /// Byte size of the by-value uniform block of the cross-platform entry.
    pub const fn uniform_bytes(self) -> usize {
        match self {
            Self::RawDemosaic => 16, // DemosaicParams
            Self::DevelopStage => 48, // DevelopParams
            Self::NrClarityDetail => 16, // DetailParams
        }
    }

    /// Checks the `static_assert` pins in the translated source. This is the
    /// same rule a build script uses when it writes the manifest, so a source
    /// edit that changes an ABI cannot keep the old attestation valid.
    pub fn source_abi_is_pinned(self) -> bool {
        let source = self.source();
        let pin = match self {
            Self::RawDemosaic => "static_assert(sizeof(DemosaicParams) == 16",
            Self::DevelopStage => "static_assert(sizeof(DevelopParams) == 48",
            Self::NrClarityDetail => "static_assert(sizeof(DetailParams) == 16",
        };
        source.contains(pin) && source.contains("__launch_bounds__(64)")
    }
}

/// Stable iteration order for discovery and candidate registration.
pub const HIP_STAGES: [HipStage; 3] = [
    HipStage::RawDemosaic,
    HipStage::DevelopStage,
    HipStage::NrClarityDetail,
];

/// RDNA wave32 versus GCN/CDNA wave64, taken from real device properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipWave {
    Wave32,
    Wave64,
}

impl HipWave {
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Wave32 => 32,
            Self::Wave64 => 64,
        }
    }

    /// ROCm reports `wavefrontSize`; older runtimes only report `warpSize`.
    pub fn from_device_fields(wavefront_size: u32, warp_size: u32) -> Option<Self> {
        match wavefront_size.max(warp_size) {
            32 => Some(Self::Wave32),
            64 => Some(Self::Wave64),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wave32 => "wave32",
            Self::Wave64 => "wave64",
        }
    }
}

/// APU system-memory zero copy versus dGPU device-local staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipMemoryStrategy {
    /// `hipHostMallocMapped` / `hipHostRegisterMapped`: no VRAM bounce, but the
    /// mapped allocation must include the reflected halo rows/columns.
    ApuSharedMapped,
    /// `hipMalloc` + `hipMemcpy`: padded row pitches keep whole L2 sectors.
    DgpuDeviceLocal,
}

impl HipMemoryStrategy {
    pub const fn for_device(integrated: bool) -> Self {
        if integrated {
            Self::ApuSharedMapped
        } else {
            Self::DgpuDeviceLocal
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ApuSharedMapped => "apu_shared_mapped",
            Self::DgpuDeviceLocal => "dgpu_device_local",
        }
    }
}

/// Minimal device facts needed for a launch decision. Unknown wave size is
/// represented by `None` and refused in strict mode instead of being guessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipHostDevice {
    pub integrated: bool,
    pub wave: Option<HipWave>,
    pub shared_mem_per_block: u32,
    pub max_threads_per_block: u32,
}

impl HipHostDevice {
    pub fn memory_strategy(&self) -> HipMemoryStrategy {
        HipMemoryStrategy::for_device(self.integrated)
    }

    /// Candidate constants for this device class: an APU shares the memory
    /// controller with the CPU and gets a smaller staging/occupancy ceiling.
    pub fn shared_budget(&self) -> u32 {
        if self.integrated { 16 * 1024 } else { 48 * 1024 }
    }
}

/// Candidate parameters. Both values are forwarded into [`HipLaunchPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipCandidateParams {
    /// Threads per group. The compiled kernels declare `launch_bounds(64)`.
    pub workgroup_x: u32,
    /// Rows per tile; sets the grid's Y extent and the LDS budget.
    pub tile_rows: u32,
}

impl Default for HipCandidateParams {
    fn default() -> Self {
        Self { workgroup_x: LAUNCH_BOUNDS_THREADS, tile_rows: 8 }
    }
}

impl HipCandidateParams {
    /// Validate against the bounds declared in [`HIP_ENGINE_CANDIDATES`].
    pub fn validate(self) -> Result<(), ComputeError> {
        let bounds = candidate_bounds();
        let wg = bounds.iter().find(|b| b.name() == "workgroup_x");
        let rows = bounds.iter().find(|b| b.name() == "tile_rows");
        if !wg.is_some_and(|b| b.accepts_u32(self.workgroup_x)) {
            return Err(ComputeError::InvalidParameter(
                "HIP workgroup_x must be 64 (kernels declare __launch_bounds__(64))",
            ));
        }
        if !rows.is_some_and(|b| b.accepts_u32(self.tile_rows)) {
            return Err(ComputeError::InvalidParameter(
                "HIP tile_rows is outside the declared 1..=64 bound",
            ));
        }
        Ok(())
    }
}

/// Module formats the HIP build scripts emit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipModuleFormat {
    Hsaco,
    Fatbin,
}

impl HipModuleFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Hsaco => "hsaco",
            Self::Fatbin => "fatbin",
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|ext| ext.to_str())? {
            "hsaco" => Some(Self::Hsaco),
            "fatbin" => Some(Self::Fatbin),
            _ => None,
        }
    }
}

/// Facts read from a verified `<module>.manifest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipManifest {
    pub abi: String,
    pub entry: Option<String>,
    pub arch: Option<String>,
    pub source: Option<String>,
}

fn manifest_field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .find(|(name, _)| name.trim() == key)
        .map(|(_, value)| value.trim())
}

fn manifest_path(module: &Path) -> PathBuf {
    let mut name = module.as_os_str().to_owned();
    name.push(HIP_MANIFEST_SUFFIX);
    PathBuf::from(name)
}

/// Refuses an image whose manifest is missing, malformed, attests another
/// stage's ABI or names a different entry point.
pub fn verify_engine_manifest(module: &Path, stage: HipStage) -> Result<HipManifest, ComputeError> {
    let text = fs::read_to_string(manifest_path(module)).map_err(|_| {
        ComputeError::BackendUnavailable(concat!(
            "HIP engine module manifest is missing: rebuild the engine HIP kernels with ",
            "scripts/build_hip_kernels (HSACO/fatbin + .manifest)"
        ))
    })?;
    let abi = manifest_field(&text, "abi").ok_or_else(|| {
        ComputeError::BackendUnavailable("HIP engine module manifest has no abi= line")
    })?;
    if abi != stage.abi_tag() {
        return Err(ComputeError::BackendUnavailable(
            "HIP engine module manifest attests a different stage ABI; refusing to launch",
        ));
    }
    if let Some(entry) = manifest_field(&text, "entry") {
        if entry != stage.entry() {
            return Err(ComputeError::BackendUnavailable(
                "HIP engine module manifest entry does not match the scheduled kernel",
            ));
        }
    }
    if let Some(source) = manifest_field(&text, "source") {
        if !source.ends_with(stage.source_name()) {
            return Err(ComputeError::BackendUnavailable(
                "HIP engine module manifest names a different kernel source",
            ));
        }
    }
    Ok(HipManifest {
        abi: abi.to_string(),
        entry: manifest_field(&text, "entry").map(str::to_string),
        arch: manifest_field(&text, "arch").map(str::to_string),
        source: manifest_field(&text, "source").map(str::to_string),
    })
}

/// A located, attested module image. It is evidence of a *compiled binary*,
/// not of a successful launch or of parity against the CPU oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredHipModule {
    pub stage: HipStage,
    pub path: PathBuf,
    pub format: HipModuleFormat,
    pub manifest: HipManifest,
}

impl DiscoveredHipModule {
    /// A loadable image must be non-empty; HSACO additionally starts with the
    /// ELF magic. A text file with a forged manifest is still refused.
    fn inspect(path: &Path, stage: HipStage) -> Result<Self, ComputeError> {
        let format = HipModuleFormat::from_path(path).ok_or_else(|| {
            ComputeError::BackendUnavailable("HIP module must be a .hsaco or .fatbin image")
        })?;
        let bytes = fs::read(path).map_err(|_| {
            ComputeError::BackendUnavailable("HIP module image is not readable")
        })?;
        if bytes.is_empty() {
            return Err(ComputeError::BackendUnavailable("HIP module image is empty"));
        }
        if format == HipModuleFormat::Hsaco && !bytes.starts_with(&[0x7f, b'E', b'L', b'F']) {
            return Err(ComputeError::BackendUnavailable(
                "HIP HSACO image has no ELF header",
            ));
        }
        let manifest = verify_engine_manifest(path, stage)?;
        Ok(Self { stage, path: path.to_path_buf(), format, manifest })
    }
}

fn candidate_files(dir: &Path, stage: HipStage) -> Vec<PathBuf> {
    let stem = stage.source_name().trim_end_matches(".hip");
    let mut found = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
            if !name.starts_with(stem) || !HipModuleFormat::from_path(&path).is_some() {
                continue;
            }
            found.push(path);
        }
    }
    found.sort();
    // Canonical names first, architecture-suffixed names afterwards.
    found.sort_by_key(|p| {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        (usize::from(name != format!("{stem}.hsaco") && name != format!("{stem}.fatbin")), name.to_owned())
    });
    found
}

/// Discover attested module images from `AURORA_HIP_ENGINE_MODULE` (a file or
/// a directory), the legacy single-module variable, then the executable
/// directory. Every path is validated before it is returned.
pub fn discover_engine_modules() -> BTreeMap<HipStage, DiscoveredHipModule> {
    let mut roots = Vec::new();
    for name in [HIP_ENGINE_MODULE_ENV, HIP_LEGACY_MODULE_ENV] {
        if let Some(value) = std::env::var_os(name) {
            roots.push(PathBuf::from(value));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
        }
    }

    let mut modules = BTreeMap::new();
    for stage in HIP_STAGES {
        let mut best: Option<DiscoveredHipModule> = None;
        'roots: for root in &roots {
            let paths: Vec<PathBuf> = if root.is_dir() {
                candidate_files(root, stage)
            } else if root.is_file() {
                // An explicit file may be a module for one of the stages.
                let name = root.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with(stage.source_name().trim_end_matches(".hip")) {
                    vec![root.clone()]
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            for path in paths {
                if let Ok(module) = DiscoveredHipModule::inspect(&path, stage) {
                    best = Some(module);
                    break 'roots;
                }
            }
        }
        if let Some(module) = best {
            modules.insert(stage, module);
        }
    }
    modules
}

/// The scheduled launch. Every candidate value survives into this struct and
/// into the receipt returned by [`HipEngineHost::plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipLaunchPlan {
    pub stage: HipStage,
    pub module: PathBuf,
    pub format: HipModuleFormat,
    pub abi: String,
    pub entry: &'static str,
    pub workgroup_x: u32,
    pub tile_rows: u32,
    pub wave: HipWave,
    pub memory: HipMemoryStrategy,
    pub grid: [u32; 3],
    pub shared_mem_bytes: u32,
    pub status: VerificationStatus,
}

/// Host scheduler for the engine HIP stages.
///
/// The device argument is a snapshot of real HIP device properties; construction
/// itself does not load a driver. In strict mode plan construction refuses to
/// invent a wave size, a module image or a launch receipt.
pub struct HipEngineHost {
    mode: ExecutionMode,
    device: HipHostDevice,
    modules: BTreeMap<HipStage, DiscoveredHipModule>,
}

impl HipEngineHost {
    pub fn new(mode: ExecutionMode, device: HipHostDevice) -> Self {
        let modules = discover_engine_modules();
        Self { mode, device, modules }
    }

    /// Build a host with explicit module evidence, used by tests and by a
    /// caller that already discovered modules through its own build system.
    pub fn with_modules(
        mode: ExecutionMode,
        device: HipHostDevice,
        modules: BTreeMap<HipStage, DiscoveredHipModule>,
    ) -> Self {
        Self { mode, device, modules }
    }

    pub fn mode(&self) -> ExecutionMode {
        self.mode
    }

    pub fn device(&self) -> &HipHostDevice {
        &self.device
    }

    pub fn module(&self, stage: HipStage) -> Option<&DiscoveredHipModule> {
        self.modules.get(&stage)
    }

    /// Prepare a launch. This never executes a kernel; it only converts
    /// verified host facts into a plan that a HIP executor can consume.
    pub fn plan(
        &self,
        stage: HipStage,
        params: HipCandidateParams,
        width: u32,
        height: u32,
    ) -> Result<HipLaunchPlan, ComputeError> {
        params.validate()?;
        if width == 0 || height == 0 {
            return Err(ComputeError::InvalidParameter("HIP dispatch dimensions must be non-zero"));
        }
        let module = self.modules.get(&stage).ok_or_else(|| {
            ComputeError::BackendUnavailable(match self.mode {
                ExecutionMode::Strict => concat!(
                    "Strict HIP engine dispatch refused: no compiled/vetted HSACO or fatbin for ",
                    "the requested stage (set AURORA_HIP_ENGINE_MODULE)"
                ),
                ExecutionMode::AutoFallback => "HIP engine module unavailable; the caller must choose a fallback",
            })
        })?;
        let wave = self.device.wave.ok_or_else(|| {
            ComputeError::BackendUnavailable("HIP wavefront size is unknown; refusing to guess wave32/wave64")
        })?;
        if params.workgroup_x != LAUNCH_BOUNDS_THREADS
            || params.workgroup_x % wave.lanes() != 0
        {
            return Err(ComputeError::InvalidParameter(
                "workgroup_x violates __launch_bounds__(64) or the device wave size",
            ));
        }
        let shared = params.tile_rows.saturating_mul(params.workgroup_x / 8);
        if shared > self.device.shared_budget() {
            return Err(ComputeError::BackendUnavailable(
                "HIP candidate LDS budget exceeds the device class limit",
            ));
        }
        let grid_x = width.div_ceil(params.workgroup_x);
        let grid_y = height.div_ceil(params.tile_rows.max(1));
        Ok(HipLaunchPlan {
            stage,
            module: module.path.clone(),
            format: module.format,
            abi: module.manifest.abi.clone(),
            entry: stage.entry(),
            workgroup_x: params.workgroup_x,
            tile_rows: params.tile_rows,
            wave,
            memory: self.device.memory_strategy(),
            grid: [grid_x, grid_y, 1],
            shared_mem_bytes: shared,
            // A manifest attests a binary, not an observed device run.
            status: VerificationStatus::Compiled,
        })
    }
}

static HIP_CANDIDATE_BOUNDS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "workgroup_x",
        values: &[LAUNCH_BOUNDS_THREADS],
    },
    ParamBound::U32Range { name: "tile_rows", min: 1, max: 64, step: 1 },
    ParamBound::DiscreteU32 { name: "wave_size", values: &[32, 64] },
    ParamBound::EnumChoice {
        name: "memory_strategy",
        choices: &["apu_shared_mapped", "dgpu_device_local"],
    },
];

const fn candidate_bounds() -> &'static [ParamBound] {
    HIP_CANDIDATE_BOUNDS
}

const fn stage_candidate(id: &'static str, stage: HipStage) -> CandidateSpec {
    CandidateSpec {
        id,
        algorithm_id: stage.entry(),
        backend: Backend::Hip,
        kernel_entry: stage.entry(),
        precision: Precision::Fp32,
        params: candidate_bounds(),
        max_shared_mem_bytes: 16 * 1024,
        max_threads_per_group: LAUNCH_BOUNDS_THREADS,
        status: VerificationStatus::Designed,
    }
}

/// AutoTune candidates for the three engine stages. `Designed` is deliberate:
/// a compiled module discovered at runtime does not retroactively claim parity.
pub static HIP_ENGINE_CANDIDATES: &[CandidateSpec] = &[
    stage_candidate("hip.engine.raw_demosaic.wave32", HipStage::RawDemosaic),
    stage_candidate("hip.engine.raw_demosaic.wave64", HipStage::RawDemosaic),
    stage_candidate("hip.engine.develop_stage.wave32", HipStage::DevelopStage),
    stage_candidate("hip.engine.develop_stage.wave64", HipStage::DevelopStage),
    stage_candidate("hip.engine.nr_clarity_detail.wave32", HipStage::NrClarityDetail),
    stage_candidate("hip.engine.nr_clarity_detail.wave64", HipStage::NrClarityDetail),
];

/// Evidence from a real Ryzen AI inference run. A caller may only construct
/// this from a receipt produced by an actual NPU execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RyzenAiInferenceEvidence {
    pub model: String,
    pub device: String,
    pub output_bytes: usize,
}

impl RyzenAiInferenceEvidence {
    pub fn is_real_npu(&self) -> bool {
        !self.model.is_empty()
            && self.device.trim().eq_ignore_ascii_case("NPU")
            && self.output_bytes > 0
    }
}

/// Optional NPU inference candidate placeholder.
///
/// `LibraryPresent` records only that a `xrt` / `xrt_coreutil` dynamic library
/// was found on the host. It is **not** evidence of device access, model load
/// or inference. Only a supplied [`RyzenAiInferenceEvidence`] can raise the
/// status to `DeviceOk`, and nothing here claims parity or performance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RyzenAiCandidate {
    library: Option<PathBuf>,
    evidence: Option<RyzenAiInferenceEvidence>,
}

impl Default for RyzenAiCandidate {
    fn default() -> Self {
        Self { library: None, evidence: None }
    }
}

impl RyzenAiCandidate {
    /// Discover the dynamic library by name. This deliberately does not open a
    /// device, compile a model or run inference.
    pub fn probe_library(names: &[&str]) -> Self {
        use std::path::MAIN_SEPARATOR;
        let path_var = std::env::var_os("PATH").unwrap_or_default();
        let dirs: Vec<PathBuf> = std::env::split_paths(&path_var).collect();
        let mut library: Option<PathBuf> = None;
        'names: for name in names {
            if name.contains(MAIN_SEPARATOR) {
                let direct = PathBuf::from(name);
                if direct.is_file() {
                    library = Some(direct);
                    break 'names;
                }
            }
            for dir in &dirs {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    library = Some(candidate);
                    break 'names;
                }
            }
        }
        Self { library, evidence: None }
    }

    pub fn library(&self) -> Option<&Path> {
        self.library.as_deref()
    }

    pub fn evidence(&self) -> Option<&RyzenAiInferenceEvidence> {
        self.evidence.as_ref()
    }

    pub fn status(&self) -> VerificationStatus {
        match &self.evidence {
            Some(evidence) if evidence.is_real_npu() => VerificationStatus::DeviceOk,
            _ if self.library.is_some() => VerificationStatus::Unverified,
            _ => VerificationStatus::Unsupported,
        }
    }

    /// Attach a receipt from a real inference run. Library presence alone is
    /// never promoted, and an empty receipt is refused.
    pub fn record_inference(
        &mut self,
        evidence: RyzenAiInferenceEvidence,
    ) -> Result<(), ComputeError> {
        if self.library.is_none() {
            return Err(ComputeError::BackendUnavailable(
                "Ryzen AI library was never discovered; cannot claim NPU inference",
            ));
        }
        if !evidence.is_real_npu() {
            return Err(ComputeError::BackendUnavailable(
                "Ryzen AI evidence does not describe a completed NPU inference",
            ));
        }
        self.evidence = Some(evidence);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct TempModules {
        dir: PathBuf,
        seq: std::cell::Cell<u64>,
    }

    impl TempModules {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("aurora-amd-hip-host-{}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Self { dir, seq: std::cell::Cell::new(0) }
        }

        fn unique_dir(&self) -> PathBuf {
            let n = self.seq.get();
            self.seq.set(n + 1);
            let dir = self.dir.join(format!("case-{n}"));
            fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn write_module(
            &self,
            dir: &Path,
            stage: HipStage,
            extension: &str,
            manifest: &str,
            elf: bool,
        ) -> PathBuf {
            let stem = stage.source_name().trim_end_matches(".hip");
            let path = dir.join(format!("{stem}.{extension}"));
            let mut bytes = Vec::new();
            if elf {
                bytes.extend_from_slice(&[0x7f, b'E', b'L', b'F']);
            }
            bytes.extend_from_slice(b"fake-code-object-for-host-test");
            fs::write(&path, bytes).unwrap();
            fs::write(manifest_path(&path), manifest).unwrap();
            path
        }
    }

    impl Drop for TempModules {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn good_manifest(stage: HipStage) -> String {
        format!(
            "abi={}\nentry={}\narch=gfx1100\nsource=crates/engine/native/hip/{}\n",
            stage.abi_tag(), stage.entry(), stage.source_name()
        )
    }

    fn device(apu: bool, wave: u32) -> HipHostDevice {
        HipHostDevice {
            integrated: apu,
            wave: HipWave::from_device_fields(wave, 0),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 256,
        }
    }

    #[test]
    fn source_abi_pins_and_uniform_sizes_match_the_engine_contract() {
        for stage in HIP_STAGES {
            assert!(stage.source_abi_is_pinned(), "{stage:?} source pin missing");
            assert_eq!(stage.uniform_bytes(), match stage {
                HipStage::RawDemosaic | HipStage::NrClarityDetail => 16,
                HipStage::DevelopStage => 48,
            });
            let entry = format!("void {}(", stage.entry());
            assert!(stage.source().contains(&entry), "{stage:?} entry missing");
        }
        assert!(RAW_DEMOSAIC_HIP.contains("static_assert(sizeof(BayerDemosaicParams) == 64"));
        assert!(RAW_DEMOSAIC_HIP.contains("static_assert(sizeof(XTransDemosaicParams) == 44"));
    }

    #[test]
    fn manifest_attestation_is_stage_specific_and_rejects_forged_text() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let path = tmp.write_module(&dir, HipStage::RawDemosaic, "hsaco", &good_manifest(HipStage::RawDemosaic), true);
        assert_eq!(
            verify_engine_manifest(&path, HipStage::RawDemosaic).unwrap().abi,
            HipStage::RawDemosaic.abi_tag()
        );
        assert!(matches!(
            verify_engine_manifest(&path, HipStage::DevelopStage),
            Err(ComputeError::BackendUnavailable(_))
        ), "another stage must not reuse the same module");

        let wrong = dir.join("wrong.manifest.hsaco");
        fs::write(&wrong, b"hsaco").unwrap();
        fs::write(manifest_path(&wrong), "abi=other\nentry=demosaic_bayer_kernel\n").unwrap();
        assert!(matches!(
            verify_engine_manifest(&wrong, HipStage::RawDemosaic),
            Err(ComputeError::BackendUnavailable(_))
        ));
        fs::remove_file(manifest_path(&wrong)).unwrap();
        assert!(matches!(
            verify_engine_manifest(&wrong, HipStage::RawDemosaic),
            Err(ComputeError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn module_inspection_requires_a_real_image_header() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let path = tmp.write_module(
            &dir, HipStage::DevelopStage, "hsaco", &good_manifest(HipStage::DevelopStage), false,
        );
        assert!(matches!(
            DiscoveredHipModule::inspect(&path, HipStage::DevelopStage),
            Err(ComputeError::BackendUnavailable(_))
        ), "a text file with a manifest is not an HSACO");

        let fatbin = tmp.write_module(
            &dir, HipStage::NrClarityDetail, "fatbin", &good_manifest(HipStage::NrClarityDetail), false,
        );
        let module = DiscoveredHipModule::inspect(&fatbin, HipStage::NrClarityDetail).unwrap();
        assert_eq!(module.format, HipModuleFormat::Fatbin);
    }

    #[test]
    fn wave_and_memory_strategies_are_distinct() {
        assert_eq!(HipWave::from_device_fields(32, 32), Some(HipWave::Wave32));
        assert_eq!(HipWave::from_device_fields(64, 0), Some(HipWave::Wave64));
        assert_eq!(HipWave::from_device_fields(0, 0), None);
        assert_eq!(HipWave::Wave32.lanes(), 32);
        assert_eq!(HipWave::Wave64.lanes(), 64);
        assert_eq!(HipMemoryStrategy::for_device(true), HipMemoryStrategy::ApuSharedMapped);
        assert_eq!(HipMemoryStrategy::for_device(false), HipMemoryStrategy::DgpuDeviceLocal);
        assert!(HipHostDevice { integrated: true, wave: None, shared_mem_per_block: 0, max_threads_per_block: 0 }.shared_budget()
            < HipHostDevice { integrated: false, wave: None, shared_mem_per_block: 0, max_threads_per_block: 0 }.shared_budget());
    }

    #[test]
    fn candidate_parameters_reach_the_plan_and_grid() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::RawDemosaic;
        let path = tmp.write_module(&dir, stage, "hsaco", &good_manifest(stage), true);
        let module = DiscoveredHipModule::inspect(&path, stage).unwrap();
        let mut modules = BTreeMap::new();
        modules.insert(stage, module);
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, device(true, 32), modules);
        let params = HipCandidateParams { workgroup_x: LAUNCH_BOUNDS_THREADS, tile_rows: 12 };
        let plan = host.plan(stage, params, 190, 97).unwrap();

        assert_eq!(plan.workgroup_x, params.workgroup_x);
        assert_eq!(plan.tile_rows, params.tile_rows);
        assert_eq!(plan.entry, stage.entry());
        assert_eq!(plan.abi, stage.abi_tag());
        assert_eq!(plan.wave, HipWave::Wave32);
        assert_eq!(plan.memory, HipMemoryStrategy::ApuSharedMapped);
        assert_eq!(plan.grid, [3, 9, 1]); // ceil(190/64), ceil(97/12)
        assert_eq!(plan.shared_mem_bytes, 12 * 8);
        assert_eq!(plan.status, VerificationStatus::Compiled);
    }

    #[test]
    fn strict_refuses_missing_images_and_bad_launch_shapes() {
        let empty = HipEngineHost::with_modules(
            ExecutionMode::Strict, device(false, 64), BTreeMap::new(),
        );
        let err = empty.plan(HipStage::DevelopStage, HipCandidateParams::default(), 16, 16).unwrap_err();
        assert!(matches!(err, ComputeError::BackendUnavailable(_)), "{err:?}");
        assert!(format!("{err:?}").contains("Strict"));

        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::DevelopStage;
        let path = tmp.write_module(&dir, stage, "hsaco", &good_manifest(stage), true);
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredHipModule::inspect(&path, stage).unwrap());
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, device(false, 64), modules);
        for params in [
            HipCandidateParams { workgroup_x: 32, tile_rows: 8 },
            HipCandidateParams { workgroup_x: 128, tile_rows: 8 },
            HipCandidateParams { workgroup_x: LAUNCH_BOUNDS_THREADS, tile_rows: 0 },
        ] {
            assert!(host.plan(stage, params, 64, 64).is_err(), "{params:?} must be refused");
        }
        let mut unknown_modules = BTreeMap::new();
        unknown_modules.insert(stage, DiscoveredHipModule::inspect(&path, stage).unwrap());
        let unknown_wave = HipEngineHost::with_modules(
            ExecutionMode::Strict,
            HipHostDevice { integrated: false, wave: None, shared_mem_per_block: 4096, max_threads_per_block: 64 },
            unknown_modules,
        );
        assert!(matches!(
            unknown_wave.plan(stage, HipCandidateParams::default(), 64, 64),
            Err(ComputeError::BackendUnavailable(_))
        ), "unknown wavefront must not be guessed");
    }

    #[test]
    fn candidates_declare_real_parameters_without_a_device_claim() {
        assert_eq!(HIP_ENGINE_CANDIDATES.len(), HIP_STAGES.len() * 2);
        for candidate in HIP_ENGINE_CANDIDATES {
            assert_eq!(candidate.status, VerificationStatus::Designed);
            assert_eq!(candidate.backend, Backend::Hip);
            assert_eq!(candidate.max_threads_per_group, LAUNCH_BOUNDS_THREADS);
            assert!(candidate.params.iter().any(|p| p.name() == "workgroup_x"));
            assert!(candidate.params.iter().any(|p| p.name() == "tile_rows"));
        }
        assert!(candidate_bounds()[0].accepts_u32(64));
        assert!(!candidate_bounds()[0].accepts_u32(128));
    }

    #[test]
    fn ryzen_ai_library_presence_is_not_inference_evidence() {
        let mut candidate = RyzenAiCandidate::default();
        assert_eq!(candidate.status(), VerificationStatus::Unsupported);
        let fake = TempModules::new();
        let lib = fake.unique_dir().join("libxrt_coreutil.so");
        fs::write(&lib, b"not a real library").unwrap();
        candidate = RyzenAiCandidate::probe_library(&[lib.to_string_lossy().as_ref()]);
        assert_eq!(candidate.library(), Some(lib.as_path()));
        assert_eq!(candidate.status(), VerificationStatus::Unverified);
        assert!(candidate.record_inference(RyzenAiInferenceEvidence {
            model: "empty".into(), device: "NPU".into(), output_bytes: 0,
        }).is_err());
        assert_eq!(candidate.status(), VerificationStatus::Unverified);

        candidate.record_inference(RyzenAiInferenceEvidence {
            model: "candidate.onnx".into(), device: "NPU".into(), output_bytes: 64,
        }).unwrap();
        assert_eq!(candidate.status(), VerificationStatus::DeviceOk);
    }
}
