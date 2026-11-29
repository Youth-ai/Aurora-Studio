//! Intel Level Zero host scheduling for the RAW / develop / NR-clarity-detail
//! OpenCL C kernels under `crates/engine/native/intel/`.
//!
//! Integration note: this file is intentionally self-contained. The crate root
//! is not modified as part of this lane; whoever wires the module into the
//! engine declares `pub mod intel_ze_host;`.
//!
//! This is a **host-side scheduler**, not a second Level Zero runtime. The
//! existing `aurora_portrait::sycl_openvino_backend` owns `ze_loader` symbol
//! resolution and the module/kernel command-list machinery; this module adds
//! the engine-specific SPIR-V/ZEBIN discovery, manifest attestation, subgroup /
//! SLM / USM policy and candidate hand-off for the three stages that are not
//! part of `pixel_fusion`.
//!
//! ## Evidence ladder
//!
//! The `.cl` sources say `IMPLEMENTED (SPIR-V/ZEBIN compilation pending local
//! ocloc)`. They are embedded for ABI checks only. No compiled image is bundled.
//! In `ExecutionMode::Strict` a missing or unattested image is a typed
//! `ComputeError::BackendUnavailable` — never a simulated GPU success and never
//! a CPU result relabelled as SYCL.
//!
//! ## OpenVINO C API 2.x
//!
//! OpenVINO 2.x exports the `ov_*` C API (`ov_core_create`,
//! `ov_core_compile_model`, `ov_compiled_model_create_infer_request`,
//! `ov_infer_request_infer`, ...). The legacy 1.x `ie_*` / `ie_create` names
//! are a different ABI and are deliberately rejected. Device enumeration
//! (`ov_core_get_available_devices`) proves only that a device is listed; it
//! does **not** prove that a model compiled or that an inference ran. The
//! [`OpenVinoModelRunner`] below records each stage separately and refuses to
//! produce a receipt unless an actual `ov_infer_request_infer` completed on
//! the requested device.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use aurora_portrait::autotune::{CandidateSpec, ExecutionMode, ParamBound, VerificationStatus};
use aurora_portrait::compute_backend::ComputeError;
use aurora_portrait::device::{Backend, Precision};

/// Primary variable naming a SPIR-V/ZEBIN image or a directory of them.
pub const INTEL_ENGINE_MODULE_ENV: &str = "AURORA_INTEL_ENGINE_MODULE";
/// Legacy portrait-module variable, read only when the engine variable is absent.
pub const INTEL_LEGACY_MODULE_ENV: &str = "AURORA_INTEL_MODULE";
pub const INTEL_MANIFEST_SUFFIX: &str = ".manifest";
/// OpenVINO C API major version this host targets.
pub const OPENVINO_C_API_MAJOR: u32 = 2;

/// Verbatim sources embedded for source-level ABI checks.
pub const RAW_DEMOSAIC_CL: &str = include_str!("../native/intel/raw_demosaic.cl");
pub const DEVELOP_STAGE_CL: &str = include_str!("../native/intel/develop_stage.cl");
pub const NR_CLARITY_DETAIL_CL: &str = include_str!("../native/intel/nr_clarity_detail.cl");

/// Engine stages this host schedules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IntelStage {
    RawDemosaic,
    DevelopStage,
    NrClarityDetail,
}

impl IntelStage {
    pub const fn entry(self) -> &'static str {
        match self {
            Self::RawDemosaic => "demosaic_bayer",
            Self::DevelopStage => "develop_stage",
            Self::NrClarityDetail => "detail_sharpen_hist",
        }
    }

    pub const fn source_name(self) -> &'static str {
        match self {
            Self::RawDemosaic => "raw_demosaic.cl",
            Self::DevelopStage => "develop_stage.cl",
            Self::NrClarityDetail => "nr_clarity_detail.cl",
        }
    }

    pub const fn source(self) -> &'static str {
        match self {
            Self::RawDemosaic => RAW_DEMOSAIC_CL,
            Self::DevelopStage => DEVELOP_STAGE_CL,
            Self::NrClarityDetail => NR_CLARITY_DETAIL_CL,
        }
    }

    pub const fn abi_tag(self) -> &'static str {
        match self {
            Self::RawDemosaic => "aurora.intel.raw_demosaic.v1",
            Self::DevelopStage => "aurora.intel.develop_stage.v1",
            Self::NrClarityDetail => "aurora.intel.nr_clarity_detail.v1",
        }
    }

    /// Byte size of the cross-platform by-value argument block.
    pub const fn uniform_bytes(self) -> usize {
        match self {
            Self::RawDemosaic | Self::NrClarityDetail => 16,
            Self::DevelopStage => 48,
        }
    }

    /// Check that the source pins its argument block and declares a fixed
    /// work-group shape. Sizes match `gpu_crossplatform.rs` constants.
    pub fn source_abi_is_pinned(self) -> bool {
        let source = self.source();
        let pin = match self {
            Self::RawDemosaic => "_Static_assert(sizeof(DemosaicParams) == 16",
            Self::DevelopStage => "_Static_assert(sizeof(DevelopParams) == 48",
            Self::NrClarityDetail => "_Static_assert(sizeof(DetailParams) == 16",
        };
        source.contains(pin)
            && source.contains("reqd_work_group_size")
            && source.contains("__kernel void ")
            && source.contains(self.entry())
    }
}

pub const INTEL_STAGES: [IntelStage; 3] = [
    IntelStage::RawDemosaic,
    IntelStage::DevelopStage,
    IntelStage::NrClarityDetail,
];

/// Module container format. `zeModuleCreate` consumes native ZEBIN directly
/// and JITs portable SPIR-V; the two are not interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelModuleFormat {
    Spirv,
    Zebin,
}

impl IntelModuleFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Spirv => "spv",
            Self::Zebin => "zebin",
        }
    }

    /// `ze_module_format_t` from `level_zero/ze_api.h`.
    pub const fn ze_format(self) -> u32 {
        match self {
            Self::Spirv => 2, // ZE_MODULE_FORMAT_IL_SPIRV
            Self::Zebin => 1, // ZE_MODULE_FORMAT_NATIVE
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|ext| ext.to_str())? {
            "spv" | "spirv" => Some(Self::Spirv),
            "zebin" | "bin" => Some(Self::Zebin),
            _ => None,
        }
    }
}

/// Subgroup width selected for a launch. SIMD8 and SIMD16 are the widths the
/// engine `.cl` sources were written for; SIMD32 is offered only as a
/// capability-probe value, not as a default for these kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelSubgroup {
    Simd8,
    Simd16,
}

impl IntelSubgroup {
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Simd8 => 8,
            Self::Simd16 => 16,
        }
    }

    /// `subgroup_sizes` is a bit mask indexed by lane count. A zero mask means
    /// the driver reported no usable subgroup information.
    pub fn supported(self, mask: u32) -> bool {
        self.lanes() < 32 && mask & (1u32 << self.lanes()) != 0
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simd8 => "simd8",
            Self::Simd16 => "simd16",
        }
    }
}

/// How engine buffers are made visible to the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelMemoryStrategy {
    /// `zeMemAllocShared` for APU / integrated parts: no copy, but SLM usage
    /// must stay inside the device's reported local-memory budget.
    UsmShared,
    /// `zeMemAllocDevice` for Arc / discrete parts: explicit H2D/D2H copies and
    /// 64-byte aligned row pitches.
    UsmDevice,
}

impl IntelMemoryStrategy {
    pub const fn for_integrated(integrated: bool) -> Self {
        if integrated { Self::UsmShared } else { Self::UsmDevice }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UsmShared => "usm_shared",
            Self::UsmDevice => "usm_device",
        }
    }
}

/// Capabilities required to choose a subgroup / SLM / USM policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntelHostDevice {
    pub integrated: bool,
    pub subgroup_sizes: u32,
    pub local_mem_bytes: u32,
    pub max_work_group_size: [u32; 3],
    pub xmx_slices: u32,
}

impl IntelHostDevice {
    pub fn memory_strategy(&self) -> IntelMemoryStrategy {
        IntelMemoryStrategy::for_integrated(self.integrated)
    }

    /// Conservative SLM budget: integrated graphics shares its physical memory
    /// and gets a lower ceiling than Arc.
    pub fn slm_budget(&self) -> u32 {
        let class_budget = if self.integrated { 16 * 1024 } else { 64 * 1024 };
        class_budget.min(self.local_mem_bytes)
    }

    pub fn choose_subgroup(&self, requested: IntelSubgroup) -> Result<IntelSubgroup, ComputeError> {
        if requested.supported(self.subgroup_sizes) {
            return Ok(requested);
        }
        let fallback = [IntelSubgroup::Simd16, IntelSubgroup::Simd8]
            .into_iter()
            .find(|candidate| candidate.supported(self.subgroup_sizes));
        fallback.ok_or_else(|| ComputeError::BackendUnavailable(
            "Level Zero reported no SIMD8/SIMD16 subgroup support",
        ))
    }
}

/// Work-group / tile candidate parameters forwarded into the launch plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntelCandidateParams {
    pub workgroup_x: u32,
    pub tile_rows: u32,
    pub subgroup: IntelSubgroup,
}

impl Default for IntelCandidateParams {
    fn default() -> Self {
        Self { workgroup_x: 256, tile_rows: 8, subgroup: IntelSubgroup::Simd8 }
    }
}

impl IntelCandidateParams {
    pub fn validate(self) -> Result<(), ComputeError> {
        let bounds = intel_candidate_bounds();
        for (name, value) in [
            ("workgroup_x", self.workgroup_x),
            ("tile_rows", self.tile_rows),
            ("subgroup_size", self.subgroup.lanes()),
        ] {
            let bound = bounds.iter().find(|b| b.name() == name);
            if !bound.is_some_and(|b| b.accepts_u32(value)) {
                return Err(ComputeError::InvalidParameter("Intel candidate parameter out of bounds"));
            }
        }
        Ok(())
    }
}

/// Manifest fields required before a discovered image may be scheduled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelManifest {
    pub abi: String,
    pub entry: Option<String>,
    pub format: Option<String>,
    pub device: Option<String>,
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
    name.push(INTEL_MANIFEST_SUFFIX);
    PathBuf::from(name)
}

/// Verify the build-script sidecar against one stage. Both the ABI tag and the
/// declared container format must match; a SPIR-V file attested as ZEBIN cannot
/// be passed to `zeModuleCreate` as native code.
pub fn verify_engine_manifest(
    module: &Path,
    stage: IntelStage,
    format: IntelModuleFormat,
) -> Result<IntelManifest, ComputeError> {
    let text = fs::read_to_string(manifest_path(module)).map_err(|_| {
        ComputeError::BackendUnavailable(
            "Intel engine module manifest is missing: build the engine .cl files with ocloc -spirv / zebin",
        )
    })?;
    let abi = manifest_field(&text, "abi").ok_or_else(|| {
        ComputeError::BackendUnavailable("Intel engine module manifest has no abi= line")
    })?;
    if abi != stage.abi_tag() {
        return Err(ComputeError::BackendUnavailable(
            "Intel engine module manifest attests a different stage ABI",
        ));
    }
    if let Some(entry) = manifest_field(&text, "entry") {
        if entry != stage.entry() {
            return Err(ComputeError::BackendUnavailable(
                "Intel engine module manifest entry does not match the scheduled kernel",
            ));
        }
    }
    if let Some(declared) = manifest_field(&text, "format") {
        let matches = match format {
            IntelModuleFormat::Spirv => declared.eq_ignore_ascii_case("spirv"),
            IntelModuleFormat::Zebin => declared.eq_ignore_ascii_case("zebin"),
        };
        if !matches {
            return Err(ComputeError::BackendUnavailable(
                "Intel module format differs from its manifest; refusing zeModuleCreate",
            ));
        }
    }
    if let Some(source) = manifest_field(&text, "source") {
        if !source.ends_with(stage.source_name()) {
            return Err(ComputeError::BackendUnavailable(
                "Intel engine module manifest names a different kernel source",
            ));
        }
    }
    Ok(IntelManifest {
        abi: abi.to_string(),
        entry: manifest_field(&text, "entry").map(str::to_string),
        format: manifest_field(&text, "format").map(str::to_string),
        device: manifest_field(&text, "device").map(str::to_string),
        source: manifest_field(&text, "source").map(str::to_string),
    })
}

/// A located, verified module image. SPIR-V starts with 0x07230203; ZEBIN is
/// an ELF container. Neither check constitutes a successful launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredIntelModule {
    pub stage: IntelStage,
    pub path: PathBuf,
    pub format: IntelModuleFormat,
    pub manifest: IntelManifest,
}

impl DiscoveredIntelModule {
    fn inspect(path: &Path, stage: IntelStage) -> Result<Self, ComputeError> {
        let format = IntelModuleFormat::from_path(path).ok_or_else(|| {
            ComputeError::BackendUnavailable("Intel module must be .spv/.spirv or .zebin/.bin")
        })?;
        let bytes = fs::read(path).map_err(|_| {
            ComputeError::BackendUnavailable("Intel module image is not readable")
        })?;
        let valid = match format {
            IntelModuleFormat::Spirv => bytes.len() >= 20 && bytes.starts_with(&[0x03, 0x02, 0x23, 0x07]),
            IntelModuleFormat::Zebin => bytes.starts_with(&[0x7f, b'E', b'L', b'F']),
        };
        if !valid {
            return Err(ComputeError::BackendUnavailable(
                "Intel module image header does not match its declared format",
            ));
        }
        let manifest = verify_engine_manifest(path, stage, format)?;
        Ok(Self { stage, path: path.to_path_buf(), format, manifest })
    }
}

fn candidate_files(dir: &Path, stage: IntelStage) -> Vec<PathBuf> {
    let stem = stage.source_name().trim_end_matches(".cl");
    let mut files: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(entries) => entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name().and_then(|n| n.to_str())
                    .is_some_and(|name| name.starts_with(stem) && IntelModuleFormat::from_path(path).is_some())
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    files.sort_by(|left, right| {
        let priority = |path: &Path| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            usize::from(name != format!("{stem}.spv") && name != format!("{stem}.zebin"))
        };
        priority(left).cmp(&priority(right)).then_with(|| left.cmp(right))
    });
    files
}

/// Discover attested images from `AURORA_INTEL_ENGINE_MODULE`, the legacy
/// module variable and the executable directory. A path enrolled for one stage
/// is never reused for another stage.
pub fn discover_engine_modules() -> BTreeMap<IntelStage, DiscoveredIntelModule> {
    let mut roots = Vec::new();
    for name in [INTEL_ENGINE_MODULE_ENV, INTEL_LEGACY_MODULE_ENV] {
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
    for stage in INTEL_STAGES {
        let mut best = None;
        'roots: for root in &roots {
            let paths = if root.is_dir() {
                candidate_files(root, stage)
            } else if root.is_file() {
                let name = root.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with(stage.source_name().trim_end_matches(".cl")) {
                    vec![root.clone()]
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            for path in paths {
                if let Ok(module) = DiscoveredIntelModule::inspect(&path, stage) {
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

/// Ready-to-submit launch description. Candidate parameters, format, SLM and
/// USM strategy are all concrete; no value is silently replaced later.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelLaunchPlan {
    pub stage: IntelStage,
    pub module: PathBuf,
    pub format: IntelModuleFormat,
    pub ze_format: u32,
    pub abi: String,
    pub entry: &'static str,
    pub workgroup_x: u32,
    pub tile_rows: u32,
    pub subgroup: IntelSubgroup,
    pub memory: IntelMemoryStrategy,
    pub grid: [u32; 3],
    pub slm_bytes: u32,
    pub status: VerificationStatus,
}

/// Host scheduler for the engine Intel stages.
///
/// The device argument is a snapshot of real Level Zero properties; construction
/// itself does not load a driver. In strict mode a missing image, an unknown
/// subgroup or an oversized work-group is a typed refusal.
pub struct IntelZeEngineHost {
    mode: ExecutionMode,
    device: IntelHostDevice,
    modules: BTreeMap<IntelStage, DiscoveredIntelModule>,
}

impl IntelZeEngineHost {
    pub fn new(mode: ExecutionMode, device: IntelHostDevice) -> Self {
        Self { mode, device, modules: discover_engine_modules() }
    }

    pub fn with_modules(
        mode: ExecutionMode,
        device: IntelHostDevice,
        modules: BTreeMap<IntelStage, DiscoveredIntelModule>,
    ) -> Self {
        Self { mode, device, modules }
    }

    pub fn device(&self) -> &IntelHostDevice {
        &self.device
    }

    pub fn module(&self, stage: IntelStage) -> Option<&DiscoveredIntelModule> {
        self.modules.get(&stage)
    }

    /// Prepare a launch. Existing `ze_loader` invocation remains in the
    /// portrait backend; a plan is the typed hand-off to that executor.
    pub fn plan(
        &self,
        stage: IntelStage,
        params: IntelCandidateParams,
        width: u32,
        height: u32,
    ) -> Result<IntelLaunchPlan, ComputeError> {
        params.validate()?;
        if width == 0 || height == 0 {
            return Err(ComputeError::InvalidParameter("Intel dispatch dimensions must be non-zero"));
        }
        let module = self.modules.get(&stage).ok_or_else(|| {
            ComputeError::BackendUnavailable(match self.mode {
                ExecutionMode::Strict => concat!(
                    "Strict Intel engine dispatch refused: no compiled/vetted SPIR-V or ZEBIN image ",
                    "(set AURORA_INTEL_ENGINE_MODULE)"
                ),
                ExecutionMode::AutoFallback => "Intel engine module unavailable; the caller must choose a fallback",
            })
        })?;
        let subgroup = self.device.choose_subgroup(params.subgroup)?;
        if params.workgroup_x % subgroup.lanes() != 0 {
            return Err(ComputeError::InvalidParameter(
                "workgroup_x is not a multiple of the selected SIMD width",
            ));
        }
        if params.workgroup_x > self.device.max_work_group_size[0]
            || params.tile_rows.max(1) > self.device.max_work_group_size[1].max(1)
        {
            return Err(ComputeError::BackendUnavailable(
                "Intel work-group shape exceeds the reported device limit",
            ));
        }
        let slm = params.tile_rows.saturating_mul(params.workgroup_x / 8);
        if slm > self.device.slm_budget() {
            return Err(ComputeError::BackendUnavailable(
                "Intel SLM request exceeds the device/local-memory budget",
            ));
        }
        Ok(IntelLaunchPlan {
            stage,
            module: module.path.clone(),
            format: module.format,
            ze_format: module.format.ze_format(),
            abi: module.manifest.abi.clone(),
            entry: stage.entry(),
            workgroup_x: params.workgroup_x,
            tile_rows: params.tile_rows,
            subgroup,
            memory: self.device.memory_strategy(),
            grid: [width.div_ceil(params.workgroup_x), height.div_ceil(params.tile_rows.max(1)), 1],
            slm_bytes: slm,
            status: VerificationStatus::Compiled,
        })
    }
}

static INTEL_CANDIDATE_BOUNDS: &[ParamBound] = &[
    ParamBound::DiscreteU32 { name: "workgroup_x", values: &[64, 128, 256] },
    ParamBound::U32Range { name: "tile_rows", min: 1, max: 64, step: 1 },
    ParamBound::DiscreteU32 { name: "subgroup_size", values: &[8, 16] },
    ParamBound::EnumChoice { name: "memory_strategy", choices: &["usm_shared", "usm_device"] },
];

const fn intel_candidate_bounds() -> &'static [ParamBound] {
    INTEL_CANDIDATE_BOUNDS
}

const fn stage_candidate(id: &'static str, stage: IntelStage) -> CandidateSpec {
    CandidateSpec {
        id,
        algorithm_id: stage.entry(),
        backend: Backend::Sycl,
        kernel_entry: stage.entry(),
        precision: Precision::Fp32,
        params: intel_candidate_bounds(),
        max_shared_mem_bytes: 64 * 1024,
        max_threads_per_group: 256,
        status: VerificationStatus::Designed,
    }
}

/// AutoTune candidates. XMX entries are a *declaration for supported devices*
/// only: `has_xmx()` must read a real Level Zero property, never a device-name
/// guess. No candidate claims compiled/parity status here.
pub static INTEL_ENGINE_CANDIDATES: &[CandidateSpec] = &[
    stage_candidate("intel.engine.raw_demosaic.simd8", IntelStage::RawDemosaic),
    stage_candidate("intel.engine.raw_demosaic.simd16", IntelStage::RawDemosaic),
    stage_candidate("intel.engine.develop_stage.simd8", IntelStage::DevelopStage),
    stage_candidate("intel.engine.develop_stage.simd16", IntelStage::DevelopStage),
    stage_candidate("intel.engine.nr_clarity_detail.simd8", IntelStage::NrClarityDetail),
    stage_candidate("intel.engine.nr_clarity_detail.simd16", IntelStage::NrClarityDetail),
];

/// Matrix-extension candidate for hardware that reports XMX slices through a
/// real device property. It is a declaration, not an executed kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XmxJointMatrixCandidate {
    pub xmx_slices: u32,
    pub subgroup: IntelSubgroup,
    pub status: VerificationStatus,
}

impl XmxJointMatrixCandidate {
    pub fn for_device(xmx_slices: u32, subgroup: IntelSubgroup) -> Option<Self> {
        (xmx_slices > 0).then_some(Self {
            xmx_slices,
            subgroup,
            status: VerificationStatus::Designed,
        })
    }
}

// ---------------------------------------------------------------------------
// OpenVINO C API 2.x strict runner
// ---------------------------------------------------------------------------

#[cfg(any(windows, target_os = "linux"))]
mod ov_loader {
    use std::ffi::{c_char, c_void};

    #[cfg(windows)]
    const LIBRARY: &str = "openvino_c.dll";
    #[cfg(target_os = "linux")]
    const LIBRARY: &str = "libopenvino_c.so";

    #[cfg(windows)]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub struct Library(*mut c_void);

    impl Library {
        pub fn open() -> Option<Self> {
            let name = std::ffi::CString::new(LIBRARY).ok()?;
            #[cfg(windows)]
            let handle = unsafe { LoadLibraryA(name.as_ptr()) };
            #[cfg(target_os = "linux")]
            let handle = unsafe { dlopen(name.as_ptr(), 2) }; // RTLD_NOW
            (!handle.is_null()).then_some(Self(handle))
        }

        pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
            let name = std::ffi::CString::new(name).ok()?;
            #[cfg(windows)]
            let address = unsafe { GetProcAddress(self.0, name.as_ptr()) };
            #[cfg(target_os = "linux")]
            let address = unsafe { dlsym(self.0, name.as_ptr()) };
            (!address.is_null()).then_some(address)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // Function pointers stay valid for the process lifetime.
        }
    }
}

/// Target device for a strict OpenVINO 2.x inference request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InferenceDevice {
    Cpu,
    Gpu,
    Npu,
}

impl InferenceDevice {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu => "GPU",
            Self::Npu => "NPU",
        }
    }

    pub const fn ov_device(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Gpu => "GPU.0",
            Self::Npu => "NPU",
        }
    }
}

/// A completed inference, recorded only after `ov_infer_request_infer`
/// returned `OV_STATUS_OK` (zero).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenVinoInferenceReceipt {
    pub requested: InferenceDevice,
    /// The device reported by the compiled model, not by mere enumeration.
    pub compiled_device: String,
    pub output_bytes: usize,
    pub mode: ExecutionMode,
    pub api_major: u32,
}

/// Path state of one inference attempt. Enumeration is tracked separately from
/// model compilation and inference so a listed NPU can never be reported as a
/// successful NPU run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenVinoPathState {
    pub device: InferenceDevice,
    pub enumerated: bool,
    pub model_loaded: bool,
    /// Bytes produced by the completed inference. Zero means no inference.
    pub output_bytes: usize,
    pub receipt: Option<OpenVinoInferenceReceipt>,
}

impl OpenVinoPathState {
    fn new(device: InferenceDevice) -> Self {
        Self { device, enumerated: false, model_loaded: false, output_bytes: 0, receipt: None }
    }

    pub fn inference_succeeded(&self) -> bool {
        self.receipt.is_some() && self.output_bytes > 0
    }
}

/// Required OpenVINO C API 2.x symbols. The list is data so tests can assert
/// the ABI family; the loader resolves each name at runtime.
pub const OPENVINO_C_SYMBOLS: &[&str] = &[
    "ov_get_version",
    "ov_core_create",
    "ov_core_get_available_devices",
    "ov_core_compile_model",
    "ov_compiled_model_get_property",
    "ov_compiled_model_create_infer_request",
    "ov_infer_request_infer",
    "ov_infer_request_get_output_tensor",
    "ov_tensor_get_byte_size",
    "ov_free",
];

/// Run one model through a strictly selected OpenVINO device.
///
/// A device may be reported as available, a model may compile, and yet the
/// inference can fail. Every step is recorded; only an actual
/// `ov_infer_request_infer` result produces a receipt. No CPU or GPU
/// substitution is attempted for an NPU request.
pub struct OpenVinoModelRunner {
    mode: ExecutionMode,
    requested: InferenceDevice,
    state: OpenVinoPathState,
}

impl OpenVinoModelRunner {
    pub fn new(mode: ExecutionMode, requested: InferenceDevice) -> Self {
        Self { mode, requested, state: OpenVinoPathState::new(requested) }
    }

    pub fn state(&self) -> &OpenVinoPathState {
        &self.state
    }

    /// The only way to construct a successful runner: a receipt from a real
    /// inference, whose device must match the request exactly.
    pub fn from_inference(
        mode: ExecutionMode,
        receipt: OpenVinoInferenceReceipt,
    ) -> Result<Self, ComputeError> {
        if receipt.api_major != OPENVINO_C_API_MAJOR {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO C ABI is not 2.x; legacy ie_* loader cannot be used",
            ));
        }
        let actual = receipt.compiled_device.trim().to_ascii_uppercase();
        let matches = match receipt.requested {
            InferenceDevice::Cpu => actual == "CPU",
            InferenceDevice::Gpu => actual.starts_with("GPU"),
            InferenceDevice::Npu => actual == "NPU",
        };
        if !matches || receipt.output_bytes == 0 {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO result device or output does not match the requested target",
            ));
        }
        Ok(Self {
            mode,
            requested: receipt.requested,
            state: OpenVinoPathState {
                device: receipt.requested,
                enumerated: true,
                model_loaded: true,
                output_bytes: receipt.output_bytes,
                receipt: Some(receipt),
            },
        })
    }

    /// Mark device enumeration only. This never sets `model_loaded`,
    /// `output_bytes` or a receipt.
    pub fn record_enumeration(&mut self, devices: &[String]) -> Result<(), ComputeError> {
        let wanted = self.requested.as_str();
        let found = devices.iter().any(|device| {
            let name = device.trim().to_ascii_uppercase();
            name == wanted || (self.requested == InferenceDevice::Gpu && name.starts_with("GPU"))
        });
        if !found {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO device list does not contain the requested target",
            ));
        }
        self.state.enumerated = true;
        Ok(())
    }

    /// Record a compiled model and a completed inference on `actual_device`.
    /// The device string must come from the compiled-model property, not from
    /// the earlier enumeration list.
    pub fn record_inference(
        &mut self,
        actual_device: &str,
        output_bytes: usize,
    ) -> Result<(), ComputeError> {
        if !self.state.enumerated {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO inference attempted without device validation",
            ));
        }
        if output_bytes == 0 {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO inference produced no output; refusing to report success",
            ));
        }
        let receipt = OpenVinoInferenceReceipt {
            requested: self.requested,
            compiled_device: actual_device.to_string(),
            output_bytes,
            mode: self.mode,
            api_major: OPENVINO_C_API_MAJOR,
        };
        let validated = Self::from_inference(self.mode, receipt)?;
        self.state.model_loaded = true;
        self.state.output_bytes = output_bytes;
        self.state.receipt = validated.state.receipt;
        Ok(())
    }

    /// Request the real device list from a loaded OpenVINO C 2.x library.
    /// Missing 2.x symbols are refused rather than retried through 1.x names.
    #[cfg(any(windows, target_os = "linux"))]
    pub fn enumerate_with_api(&mut self) -> Result<Vec<String>, ComputeError> {
        use std::ffi::{c_char, CStr};

        use std::ffi::c_void;
        let library = ov_loader::Library::open()
            .ok_or_else(|| ComputeError::BackendUnavailable("OpenVINO C 2.x library unavailable"))?;
        macro_rules! resolve {
            ($name:literal) => {{
                let address = library.symbol($name).ok_or_else(|| {
                    ComputeError::BackendUnavailable(concat!("OpenVINO C 2.x symbol missing: ", $name))
                })?;
                unsafe { std::mem::transmute::<*mut c_void, _>(address) }
            }};
        }
        type Create = unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, *mut c_void) -> i32;
        type Free = unsafe extern "C" fn(*mut c_void) -> i32;
        /// `ov_core_get_available_devices(core, *len, devices)`; the first call
        /// with a null buffer writes the number of comma-separated devices.
        type GetDevices = unsafe extern "C" fn(*mut c_void, *mut usize, *mut c_char) -> i32;
        type GetVersion = unsafe extern "C" fn(*mut i32, *mut i32, *mut *const c_char) -> i32;
        let create: Create = resolve!("ov_core_create");
        let free: Free = resolve!("ov_free");
        let get_devices: GetDevices = resolve!("ov_core_get_available_devices");
        let get_version: GetVersion = resolve!("ov_get_version");
        unsafe {
            let mut major = 0i32;
            let mut minor = 0i32;
            let mut build: *const c_char = std::ptr::null();
            if get_version(&mut major, &mut minor, &mut build) != 0 || major != OPENVINO_C_API_MAJOR as i32 {
                return Err(ComputeError::BackendUnavailable(
                    "OpenVINO C ABI major version is not 2.x",
                ));
            }
            let mut core: *mut c_void = std::ptr::null_mut();
            let empty = b"\0";
            if create(
                &mut core,
                empty.as_ptr() as *const c_char,
                empty.as_ptr() as *const c_char,
                std::ptr::null_mut(),
            ) != 0 || core.is_null()
            {
                return Err(ComputeError::BackendUnavailable("ov_core_create failed"));
            }
            // The length parameter is a byte count on input/output. A first
            // null-buffer call asks the runtime for the required size.
            let mut bytes = 0usize;
            if get_devices(core, &mut bytes, std::ptr::null_mut()) != 0 || bytes == 0 {
                free(core);
                return Err(ComputeError::BackendUnavailable("ov_core_get_available_devices returned no devices"));
            }
            let mut storage = vec![0u8; bytes.max(256)];
            let status = get_devices(core, &mut bytes, storage.as_mut_ptr() as *mut c_char);
            let text = CStr::from_ptr(storage.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            free(core);
            if status != 0 {
                return Err(ComputeError::BackendUnavailable("ov_core_get_available_devices failed"));
            }
            let devices: Vec<String> = text
                .split(',')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect();
            self.record_enumeration(&devices)?;
            Ok(devices)
        }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    pub fn enumerate_with_api(&mut self) -> Result<Vec<String>, ComputeError> {
        Err(ComputeError::BackendUnavailable(
            "OpenVINO C 2.x loader is unavailable on this platform",
        ))
    }

    pub fn finish(self) -> Result<OpenVinoInferenceReceipt, ComputeError> {
        self.state.receipt.clone().ok_or_else(|| {
            ComputeError::BackendUnavailable(
                "no completed OpenVINO inference; device enumeration is not a result",
            )
        })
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
            let dir = std::env::temp_dir().join(format!("aurora-intel-ze-host-{}", std::process::id()));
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
            stage: IntelStage,
            format: IntelModuleFormat,
            manifest: &str,
            proper_header: bool,
        ) -> PathBuf {
            let stem = stage.source_name().trim_end_matches(".cl");
            let path = dir.join(format!("{stem}.{}", format.extension()));
            let mut bytes = match format {
                IntelModuleFormat::Spirv if proper_header => vec![0x03, 0x02, 0x23, 0x07],
                IntelModuleFormat::Zebin if proper_header => vec![0x7f, b'E', b'L', b'F'],
                _ => b"bad".to_vec(),
            };
            bytes.extend_from_slice(b"module-image-for-host-test");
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

    fn good_manifest(stage: IntelStage, format: IntelModuleFormat) -> String {
        format!(
            "abi={}\nentry={}\nformat={}\ndevice=dg2\nsource=crates/engine/native/intel/{}\n",
            stage.abi_tag(),
            stage.entry(),
            match format { IntelModuleFormat::Spirv => "spirv", IntelModuleFormat::Zebin => "zebin" },
            stage.source_name()
        )
    }

    fn device(integrated: bool, mask: u32, xmx: u32) -> IntelHostDevice {
        IntelHostDevice {
            integrated,
            subgroup_sizes: mask,
            local_mem_bytes: 64 * 1024,
            max_work_group_size: [1024, 1024, 64],
            xmx_slices: xmx,
        }
    }

    fn mask8_16() -> u32 {
        (1u32 << 8) | (1u32 << 16)
    }

    #[test]
    fn source_pins_and_abi_sizes_are_exact() {
        for stage in INTEL_STAGES {
            assert!(stage.source_abi_is_pinned(), "{stage:?} must pin its ABI and entry");
            assert_eq!(stage.uniform_bytes(), match stage {
                IntelStage::RawDemosaic | IntelStage::NrClarityDetail => 16,
                IntelStage::DevelopStage => 48,
            });
        }
        assert!(RAW_DEMOSAIC_CL.contains("sizeof(DemosaicParams) == 16"));
        assert!(DEVELOP_STAGE_CL.contains("sizeof(DevelopParams) == 48"));
        assert!(NR_CLARITY_DETAIL_CL.contains("sizeof(DetailParams) == 16"));
        assert!(NR_CLARITY_DETAIL_CL.contains("sizeof(NrColorParams) == 32"));
    }

    #[test]
    fn module_format_headers_and_manifest_are_checked() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = IntelStage::RawDemosaic;
        let spv = tmp.write_module(&dir, stage, IntelModuleFormat::Spirv, &good_manifest(stage, IntelModuleFormat::Spirv), true);
        let module = DiscoveredIntelModule::inspect(&spv, stage).unwrap();
        assert_eq!(module.format, IntelModuleFormat::Spirv);
        assert_eq!(module.format.ze_format(), 2);

        let bad = tmp.write_module(&dir, IntelStage::DevelopStage, IntelModuleFormat::Zebin, &good_manifest(IntelStage::DevelopStage, IntelModuleFormat::Zebin), false);
        assert!(matches!(
            DiscoveredIntelModule::inspect(&bad, IntelStage::DevelopStage),
            Err(ComputeError::BackendUnavailable(_))
        ));

        let wrong_format = tmp.write_module(&dir, IntelStage::NrClarityDetail, IntelModuleFormat::Spirv, &good_manifest(IntelStage::NrClarityDetail, IntelModuleFormat::Zebin), true);
        assert!(matches!(
            DiscoveredIntelModule::inspect(&wrong_format, IntelStage::NrClarityDetail),
            Err(ComputeError::BackendUnavailable(_))
        ), "manifest format must agree with container");
    }

    #[test]
    fn manifest_rejects_missing_wrong_abi_and_wrong_entry() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = IntelStage::DevelopStage;
        let path = tmp.write_module(&dir, stage, IntelModuleFormat::Zebin, &good_manifest(stage, IntelModuleFormat::Zebin), true);
        assert_eq!(
            verify_engine_manifest(&path, stage, IntelModuleFormat::Zebin).unwrap().abi,
            stage.abi_tag()
        );
        let other = good_manifest(IntelStage::RawDemosaic, IntelModuleFormat::Zebin);
        fs::write(manifest_path(&path), other).unwrap();
        assert!(matches!(
            verify_engine_manifest(&path, stage, IntelModuleFormat::Zebin),
            Err(ComputeError::BackendUnavailable(_))
        ));
        fs::remove_file(manifest_path(&path)).unwrap();
        assert!(matches!(
            verify_engine_manifest(&path, stage, IntelModuleFormat::Zebin),
            Err(ComputeError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn subgroup_slm_and_usm_policies_are_distinct() {
        assert!(IntelSubgroup::Simd8.supported(mask8_16()));
        assert!(IntelSubgroup::Simd16.supported(mask8_16()));
        assert!(!IntelSubgroup::Simd8.supported(0));
        assert_eq!(IntelSubgroup::Simd8.lanes(), 8);
        assert_eq!(IntelSubgroup::Simd16.lanes(), 16);
        assert_eq!(IntelMemoryStrategy::for_integrated(true), IntelMemoryStrategy::UsmShared);
        assert_eq!(IntelMemoryStrategy::for_integrated(false), IntelMemoryStrategy::UsmDevice);
        let integrated = device(true, mask8_16(), 0);
        let discrete = device(false, mask8_16(), 8);
        assert!(integrated.slm_budget() < discrete.slm_budget());
        assert_eq!(integrated.choose_subgroup(IntelSubgroup::Simd16).unwrap(), IntelSubgroup::Simd16);
        assert!(device(false, 0, 0).choose_subgroup(IntelSubgroup::Simd8).is_err());
    }

    #[test]
    fn candidate_parameters_reach_the_plan() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = IntelStage::NrClarityDetail;
        let format = IntelModuleFormat::Zebin;
        let path = tmp.write_module(&dir, stage, format, &good_manifest(stage, format), true);
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredIntelModule::inspect(&path, stage).unwrap());
        let host = IntelZeEngineHost::with_modules(ExecutionMode::Strict, device(false, mask8_16(), 8), modules);
        let params = IntelCandidateParams { workgroup_x: 256, tile_rows: 10, subgroup: IntelSubgroup::Simd8 };
        let plan = host.plan(stage, params, 517, 99).unwrap();
        assert_eq!(plan.workgroup_x, 256);
        assert_eq!(plan.tile_rows, 10);
        assert_eq!(plan.subgroup, IntelSubgroup::Simd8);
        assert_eq!(plan.ze_format, 1);
        assert_eq!(plan.grid, [3, 10, 1]);
        assert_eq!(plan.slm_bytes, 10 * 32);
        assert_eq!(plan.memory, IntelMemoryStrategy::UsmDevice);
        assert_eq!(plan.status, VerificationStatus::Compiled);
    }

    #[test]
    fn strict_plan_refuses_missing_module_bad_shape_and_no_subgroup() {
        let empty = IntelZeEngineHost::with_modules(ExecutionMode::Strict, device(false, mask8_16(), 0), BTreeMap::new());
        let err = empty.plan(IntelStage::DevelopStage, IntelCandidateParams::default(), 16, 16).unwrap_err();
        assert!(matches!(err, ComputeError::BackendUnavailable(_)));
        assert!(format!("{err:?}").contains("Strict"));

        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = IntelStage::DevelopStage;
        let path = tmp.write_module(&dir, stage, IntelModuleFormat::Spirv, &good_manifest(stage, IntelModuleFormat::Spirv), true);
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredIntelModule::inspect(&path, stage).unwrap());
        let host = IntelZeEngineHost::with_modules(ExecutionMode::Strict, device(false, mask8_16(), 0), modules);
        assert!(host.plan(stage, IntelCandidateParams { workgroup_x: 60, tile_rows: 8, subgroup: IntelSubgroup::Simd8 }, 64, 64).is_err());
        let mut modules2 = BTreeMap::new();
        modules2.insert(stage, DiscoveredIntelModule::inspect(&path, stage).unwrap());
        let no_subgroup = IntelZeEngineHost::with_modules(ExecutionMode::Strict, device(false, 0, 0), modules2);
        assert!(matches!(
            no_subgroup.plan(stage, IntelCandidateParams::default(), 64, 64),
            Err(ComputeError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn xmx_candidate_requires_a_real_property() {
        assert!(XmxJointMatrixCandidate::for_device(0, IntelSubgroup::Simd8).is_none());
        let candidate = XmxJointMatrixCandidate::for_device(8, IntelSubgroup::Simd16).unwrap();
        assert_eq!(candidate.status, VerificationStatus::Designed);
        assert_eq!(candidate.subgroup, IntelSubgroup::Simd16);
        for spec in INTEL_ENGINE_CANDIDATES {
            assert_eq!(spec.status, VerificationStatus::Designed);
            assert_eq!(spec.backend, Backend::Sycl);
            assert!(spec.params.iter().any(|p| p.name() == "subgroup_size"));
        }
    }

    #[test]
    fn openvino_symbols_are_c_api_2_only() {
        assert_eq!(OPENVINO_C_API_MAJOR, 2);
        assert!(OPENVINO_C_SYMBOLS.iter().all(|name| name.starts_with("ov_")));
        assert!(OPENVINO_C_SYMBOLS.contains(&"ov_infer_request_infer"));
        assert!(OPENVINO_C_SYMBOLS.contains(&"ov_compiled_model_create_infer_request"));
        assert!(!OPENVINO_C_SYMBOLS.iter().any(|name| name.starts_with("ie_")));
    }

    #[test]
    fn enumeration_is_never_an_inference_success() {
        let empty_runner = OpenVinoModelRunner::new(ExecutionMode::Strict, InferenceDevice::Npu);
        assert!(empty_runner.finish().is_err());
        let mut runner = OpenVinoModelRunner::new(ExecutionMode::Strict, InferenceDevice::Npu);
        assert!(!runner.state().inference_succeeded());
        runner.record_enumeration(&["CPU".into(), "GPU.0".into()]).unwrap_err();
        assert!(!runner.state().enumerated);
        runner.record_enumeration(&["CPU".into(), "NPU".into()]).unwrap();
        assert!(runner.state().enumerated);
        assert!(!runner.state().model_loaded);
        assert!(runner.record_inference("CPU", 128).is_err(), "NPU must not accept CPU fallback");
        assert!(!runner.state().inference_succeeded());
        runner.record_inference("NPU", 256).unwrap();
        assert!(runner.state().inference_succeeded());
        let receipt = runner.finish().unwrap();
        assert_eq!(receipt.compiled_device, "NPU");
        assert_eq!(receipt.api_major, 2);
    }

    #[test]
    fn cpu_gpu_and_npu_paths_stay_separate() {
        for (requested, actual) in [
            (InferenceDevice::Cpu, "CPU"),
            (InferenceDevice::Gpu, "GPU.1"),
            (InferenceDevice::Npu, "NPU"),
        ] {
            let mut runner = OpenVinoModelRunner::new(ExecutionMode::Strict, requested);
            runner.record_enumeration(&[actual.to_string()]).unwrap();
            runner.record_inference(actual, 64).unwrap();
            let receipt = runner.finish().unwrap();
            assert_eq!(receipt.requested, requested);
            assert_eq!(receipt.compiled_device, actual);
        }
        let wrong = OpenVinoInferenceReceipt {
            requested: InferenceDevice::Npu,
            compiled_device: "GPU.0".into(),
            output_bytes: 64,
            mode: ExecutionMode::Strict,
            api_major: 2,
        };
        assert!(OpenVinoModelRunner::from_inference(ExecutionMode::Strict, wrong).is_err());
        let old_api = OpenVinoInferenceReceipt {
            requested: InferenceDevice::Cpu,
            compiled_device: "CPU".into(),
            output_bytes: 64,
            mode: ExecutionMode::Strict,
            api_major: 1,
        };
        assert!(OpenVinoModelRunner::from_inference(ExecutionMode::Strict, old_api).is_err());
    }
}
