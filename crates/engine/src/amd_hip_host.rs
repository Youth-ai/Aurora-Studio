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
//! ## D01: module discovery, architecture identity, manifest and cache
//!
//! * [`HipGfxArch`] classifies a real `gfxNNNN` target (from
//!   `hipDeviceProp_t::gcnArchName` or an operator-supplied target string) into
//!   GCN / CDNA1-4 / RDNA1-4 / known APU parts and states the wavefront widths
//!   that target can execute. Nothing is inferred from a marketing name.
//! * [`HipModuleFormat`] accepts the extensions real toolchains emit
//!   (`.hsaco`, `.co`, `.amdgcn`, `.fatbin`, `.hipfb`) while still requiring a
//!   real binary header before any image is enrolled.
//! * [`HipEngineHost::new`] prefers an architecture-suffixed module
//!   (`<stem>.gfx1100.hsaco`) over the canonical name, and only then a module
//!   built for another target. Every candidate still has to pass its
//!   `<module>.manifest` attestation, now including an `arch=` compatibility
//!   check against the probed device.
//! * [`HipModuleCache`] re-validates a discovered image against its file
//!   fingerprint (length + mtime) so a rebuilt module is never silently replayed
//!   from an older copy in the same process.
//!
//! ## Evidence ladder
//!
//! The three `.hip` translation units say `IMPLEMENTED (uncompiled without
//! local HIP SDK/ROCm)`. Their sources are embedded here for ABI checks only.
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
//! ## D02/D03: kernel table and scheduling chain
//!
//! [`HipKernel`] names every entry point this host can schedule out of the
//! three engine translation units. [`HipPipelineOp`] groups them into the
//! product stages the user actually asks for — RAW demosaic, develop, denoise,
//! sharpen and clarity — and [`HipEngineHost::plan_chain`] turns a chain of
//! those stages into concrete per-kernel launch plans. Every candidate value
//! (workgroup, tile rows, wavefront width, memory strategy, grid, block and LDS
//! budget) survives into the plan; none is silently replaced after selection.
//!
//! ## Launch shape
//!
//! Every kernel in these sources carries `__launch_bounds__(64)`. A 64-thread
//! group is two wave32 wavefronts (RDNA) or one wave64 wavefront (GCN/CDNA), so
//! the total work-group size is validated against 64 rather than silently
//! adjusted, and against the device's own `maxThreadsPerBlock`.
//!
//! `tile_rows` is a real launch parameter: for a 2-D dispatch it is
//! `blockDim.y` (`blockDim.x = workgroup_x / tile_rows`) and the Y extent of the
//! work-group grid, and it is carried into the receipt, not dropped after
//! candidate selection. Kernels that index a fixed `__shared__` tile
//! (`demosaic_bayer_kernel`, `detail_blur_h_kernel`, `detail_blur_v_kernel`)
//! declare the block shape their indexing assumes, so a `tile_rows` that would
//! produce a different shape is refused instead of corrupting LDS.
//!
//! A flat 1-D kernel keeps `blockDim = workgroup_x`. The LDS budget of every
//! kernel is exactly the static `__shared__` allocation its source declares
//! ([`HipKernel::lds_bytes`]); there is no host-side staging formula.
//!
//! ## Wave and memory policy
//!
//! The runtime's reported wavefront width is cross-checked against the probed
//! `gfx` architecture. A conflict (wave32 on a CDNA part, say) is refused
//! rather than resolved by trusting one side. The memory strategy is a
//! planning label: the executor only implements `hipMalloc` + `hipMemcpy`, so
//! an APU plan records `executed_memory = dgpu_device_local` and is marked
//! downgraded instead of claiming zero-copy.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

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

    /// The entry point [`HipEngineHost::plan`] schedules for this stage.
    pub const fn primary_kernel(self) -> HipKernel {
        match self {
            Self::RawDemosaic => HipKernel::DemosaicBayer,
            Self::DevelopStage => HipKernel::DevelopStage,
            Self::NrClarityDetail => HipKernel::DetailSharpenHist,
        }
    }

    /// Kernel names the source declares with `extern "C" __global__`. The
    /// kernel table is checked against this list so a renamed entry cannot be
    /// planned from a stale constant.
    ///
    /// The declaration may put `void <name>(` on the same line (the portrait
    /// `pixel_fusion` style) or on the following line after
    /// `__launch_bounds__(64)` (the engine style); both are handled.
    pub fn declared_entries(self) -> Vec<&'static str> {
        let mut entries = Vec::new();
        let mut pending = false;
        for line in self.source().lines() {
            let line = line.trim();
            if line.starts_with("extern \"C\" __global__") {
                pending = true;
            }
            if !pending {
                continue;
            }
            let Some(start) = line.find("void ") else {
                continue;
            };
            let rest = &line[start + 5..];
            let Some(end) = rest.find('(') else {
                continue;
            };
            let name = rest[..end].trim();
            if !name.is_empty() {
                entries.push(name);
            }
            pending = false;
        }
        entries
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

// ---------------------------------------------------------------------------
// Device architecture identity
// ---------------------------------------------------------------------------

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

/// AMD graphics core family, derived from a real `gfxNNNN` target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HipArchFamily {
    Gcn,
    Cdna1,
    Cdna2,
    Cdna3,
    Cdna4,
    Rdna1,
    Rdna2,
    Rdna3,
    Rdna3_5,
    Rdna4,
    Unknown,
}

impl HipArchFamily {
    pub const fn is_rdna(self) -> bool {
        matches!(
            self,
            Self::Rdna1 | Self::Rdna2 | Self::Rdna3 | Self::Rdna3_5 | Self::Rdna4
        )
    }

    pub const fn is_cdna(self) -> bool {
        matches!(self, Self::Cdna1 | Self::Cdna2 | Self::Cdna3 | Self::Cdna4)
    }

    pub const fn is_gcn(self) -> bool {
        matches!(self, Self::Gcn)
    }

    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gcn => "gcn",
            Self::Cdna1 => "cdna1",
            Self::Cdna2 => "cdna2",
            Self::Cdna3 => "cdna3",
            Self::Cdna4 => "cdna4",
            Self::Rdna1 => "rdna1",
            Self::Rdna2 => "rdna2",
            Self::Rdna3 => "rdna3",
            Self::Rdna3_5 => "rdna3.5",
            Self::Rdna4 => "rdna4",
            Self::Unknown => "unknown",
        }
    }
}

const WAVE_NONE: &[HipWave] = &[];
const WAVE64_ONLY: &[HipWave] = &[HipWave::Wave64];
const WAVE32_WAVE64: &[HipWave] = &[HipWave::Wave32, HipWave::Wave64];

/// A probed AMD target. The target string is the lowercase `gfxNNNN` token
/// without the `:xnack+` / `:sramecc-` feature suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipGfxArch {
    target: String,
    family: HipArchFamily,
    apu: bool,
}

impl HipGfxArch {
    /// Classify an operator-supplied target string. An APU is only recognised
    /// for the known integrated parts; pass [`Self::parse_with`] with the
    /// device's real `integrated` flag when the runtime reports it.
    pub fn parse(target: &str) -> Self {
        Self::parse_with(target, false)
    }

    pub fn parse_with(target: &str, integrated: bool) -> Self {
        let target = normalize_gfx_target(target);
        let (family, known_apu) = classify_gfx(&target);
        Self {
            target,
            family,
            apu: integrated || known_apu,
        }
    }

    /// Find a `gfxNNNN` token inside a device name. A marketing name without a
    /// target token returns `None`; the caller must not guess an architecture
    /// from a product string.
    pub fn from_device_name(name: &str, integrated: bool) -> Option<Self> {
        extract_gfx_target(name).map(|target| Self::parse_with(&target, integrated))
    }

    pub fn target(&self) -> &str {
        &self.target
    }

    pub fn family(&self) -> HipArchFamily {
        self.family
    }

    pub fn is_apu(&self) -> bool {
        self.apu
    }

    pub fn is_rdna(&self) -> bool {
        self.family.is_rdna()
    }

    pub fn is_cdna(&self) -> bool {
        self.family.is_cdna()
    }

    pub fn is_gcn(&self) -> bool {
        self.family.is_gcn()
    }

    /// Wavefront widths this target can execute. Unknown targets report an
    /// empty list so a strict plan refuses instead of guessing.
    pub fn supported_waves(&self) -> &'static [HipWave] {
        if self.family.is_rdna() {
            WAVE32_WAVE64
        } else if self.family.is_unknown() {
            WAVE_NONE
        } else {
            WAVE64_ONLY
        }
    }

    pub fn default_wave(&self) -> Option<HipWave> {
        self.supported_waves().first().copied()
    }

    pub fn supports(&self, wave: HipWave) -> bool {
        self.supported_waves().contains(&wave)
    }

    /// A manifest may attest one target (`gfx1100`), a feature-suffixed target
    /// (`gfx90a:xnack+`) or a comma-separated multi-target fat binary.
    ///
    /// Empty, `unknown` and `any` are **not** treated as a match: they attest
    /// nothing about this target, so accepting them would let `arch=any` bypass
    /// the gfx check on every device. [`HipManifest::arch_accepts`] rejects
    /// those unless the device itself reports no target to compare against.
    pub fn matches_manifest(&self, arch: &str) -> bool {
        let text = arch.trim();
        if text.is_empty()
            || text.eq_ignore_ascii_case("unknown")
            || text.eq_ignore_ascii_case("any")
        {
            return false;
        }
        text.split(',')
            .any(|part| normalize_gfx_target(part) == self.target)
    }

    /// How the manifest's `arch=` line relates to this target. The caller
    /// distinguishes "attested" from "unconstrained" so a plan can refuse the
    /// latter instead of reporting it as verified.
    pub fn manifest_attestation(&self, arch: &str) -> HipArchAttestation {
        let text = arch.trim();
        if text.is_empty()
            || text.eq_ignore_ascii_case("unknown")
            || text.eq_ignore_ascii_case("any")
        {
            return HipArchAttestation::Unconstrained;
        }
        if self.matches_manifest(text) {
            HipArchAttestation::Attested
        } else {
            HipArchAttestation::Mismatch
        }
    }
}

/// Result of comparing a manifest's `arch=` line with a probed target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipArchAttestation {
    /// The manifest names this target (possibly among several).
    Attested,
    /// The manifest is empty, `unknown` or `any`; it attests nothing.
    Unconstrained,
    /// The manifest names targets, but not this one.
    Mismatch,
}

fn normalize_gfx_target(target: &str) -> String {
    let trimmed = target.trim();
    let head = trimmed
        .split(|c: char| c == ':' || c == '+' || c == ',' || c == ';')
        .next()
        .unwrap_or("")
        .trim();
    head.to_ascii_lowercase()
}

fn extract_gfx_target(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    let start = lower.find("gfx")?;
    let rest = &lower[start + 3..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
    (!digits.is_empty()).then(|| format!("gfx{digits}"))
}

fn classify_gfx(target: &str) -> (HipArchFamily, bool) {
    match target {
        "gfx908" => (HipArchFamily::Cdna1, false),
        "gfx90a" => (HipArchFamily::Cdna2, false),
        "gfx940" | "gfx941" | "gfx942" => (HipArchFamily::Cdna3, false),
        "gfx950" => (HipArchFamily::Cdna4, false),
        "gfx900" | "gfx906" => (HipArchFamily::Gcn, false),
        "gfx902" | "gfx909" | "gfx90c" => (HipArchFamily::Gcn, true),
        "gfx1010" | "gfx1011" | "gfx1012" | "gfx1013" => (HipArchFamily::Rdna1, false),
        "gfx1030" | "gfx1031" | "gfx1032" | "gfx1033" | "gfx1034" => {
            (HipArchFamily::Rdna2, false)
        }
        "gfx1035" | "gfx1036" => (HipArchFamily::Rdna2, true),
        "gfx1100" | "gfx1101" | "gfx1102" => (HipArchFamily::Rdna3, false),
        "gfx1103" => (HipArchFamily::Rdna3, true),
        "gfx1150" | "gfx1151" | "gfx1152" => (HipArchFamily::Rdna3_5, true),
        "gfx1200" | "gfx1201" => (HipArchFamily::Rdna4, false),
        _ => (HipArchFamily::Unknown, false),
    }
}

/// APU system-memory zero copy versus dGPU device-local staging.
///
/// This is a **planning label**. The portrait HIP dispatcher only implements
/// `hipMalloc` + `hipMemcpy`, so an `ApuSharedMapped` plan is executed as a
/// staged copy. [`Self::executed`] states what will really happen and
/// [`Self::is_downgraded`] marks the gap, so a receipt never claims zero-copy
/// that was not performed.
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

    /// Only an integrated part can hand the kernel a host-mapped pointer.
    pub const fn requires_integrated(self) -> bool {
        matches!(self, Self::ApuSharedMapped)
    }

    /// True when the executor really passes a host-mapped pointer. The current
    /// backend never does, so no strategy is zero-copy today.
    pub const fn is_zero_copy(self) -> bool {
        false
    }

    /// The strategy the dispatcher will actually use for this plan.
    pub const fn executed(self) -> Self {
        Self::DgpuDeviceLocal
    }

    /// True when the plan asked for something the executor cannot deliver.
    pub const fn is_downgraded(self) -> bool {
        !matches!(
            (self, self.executed()),
            (Self::DgpuDeviceLocal, Self::DgpuDeviceLocal)
        )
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
/// When the caller supplies a real [`HipGfxArch`], a missing `wave` is resolved
/// from the architecture's own wavefront widths (still a hardware fact, not a
/// product-name guess).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipHostDevice {
    pub integrated: bool,
    pub wave: Option<HipWave>,
    pub shared_mem_per_block: u32,
    pub max_threads_per_block: u32,
    pub arch: Option<HipGfxArch>,
}

impl HipHostDevice {
    pub fn memory_strategy(&self) -> HipMemoryStrategy {
        HipMemoryStrategy::for_device(self.integrated)
    }

    /// Candidate constants for this device class: an APU shares the memory
    /// controller with the CPU and gets a smaller staging/occupancy ceiling.
    /// When the runtime reports a real per-block LDS size it is the hard cap.
    pub fn shared_budget(&self) -> u32 {
        let class_budget = if self.integrated { 16 * 1024 } else { 48 * 1024 };
        if self.shared_mem_per_block > 0 {
            class_budget.min(self.shared_mem_per_block)
        } else {
            class_budget
        }
    }

    /// Attach the probed architecture identity.
    pub fn with_arch(mut self, arch: HipGfxArch) -> Self {
        self.arch = Some(arch);
        self
    }

    /// Build a device snapshot from the portrait adapter's probe, keeping the
    /// architecture identity derived from the runtime's own `gfx` token.
    pub fn from_probe(
        integrated: bool,
        wave: Option<HipWave>,
        shared_mem_per_block: u32,
        max_threads_per_block: u32,
        gfx_name: &str,
    ) -> Self {
        Self {
            integrated,
            wave,
            shared_mem_per_block,
            max_threads_per_block,
            arch: HipGfxArch::from_device_name(gfx_name, integrated),
        }
    }

    /// Wavefront width used when the candidate does not request one.
    ///
    /// A runtime report is used only when it agrees with a known architecture.
    /// On a conflict the architecture's default is reported instead of the
    /// contradictory runtime value, so telemetry never advertises a width the
    /// part cannot run. [`Self::wave_conflicts_with_arch`] is what makes
    /// planning refuse the device outright.
    pub fn effective_wave(&self) -> Option<HipWave> {
        let arch_default = self.arch.as_ref().and_then(HipGfxArch::default_wave);
        match self.wave {
            Some(reported) if !self.wave_conflicts_with_arch() => Some(reported),
            _ => arch_default,
        }
    }

    /// True when `wave` is executable on this device.
    ///
    /// A runtime report is cross-checked against the architecture when one is
    /// known: a wave32 report on a wave64-only CDNA part is a conflict, not a
    /// licence to launch wave32. Only when the device names no architecture at
    /// all does the runtime report stand on its own.
    pub fn supports_wave(&self, wave: HipWave) -> bool {
        match &self.arch {
            Some(arch) => arch.supports(wave),
            None => self.wave == Some(wave),
        }
    }

    /// True when the runtime's reported wavefront width contradicts the probed
    /// architecture. `resolve_wave` refuses such a device instead of picking a
    /// side.
    pub fn wave_conflicts_with_arch(&self) -> bool {
        match (&self.arch, self.wave) {
            (Some(arch), Some(reported)) => !arch.supports(reported),
            _ => false,
        }
    }
}

/// Candidate parameters. Every value is forwarded into [`HipLaunchPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipCandidateParams {
    /// Threads per group. The compiled kernels declare `launch_bounds(64)`.
    pub workgroup_x: u32,
    /// Rows per tile; sets `blockDim.y` and the LDS budget of a 2-D launch.
    pub tile_rows: u32,
    /// Requested wavefront width. `None` uses the device default.
    pub wave: Option<HipWave>,
    /// Requested memory strategy. `None` uses the device class default.
    pub memory: Option<HipMemoryStrategy>,
}

impl Default for HipCandidateParams {
    fn default() -> Self {
        Self {
            workgroup_x: LAUNCH_BOUNDS_THREADS,
            tile_rows: 8,
            wave: None,
            memory: None,
        }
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
        if let Some(wave) = self.wave {
            let bound = bounds.iter().find(|b| b.name() == "wave_size");
            if !bound.is_some_and(|b| b.accepts_u32(wave.lanes())) {
                return Err(ComputeError::InvalidParameter(
                    "HIP wave size must be 32 or 64",
                ));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Kernel table (D02/D03)
// ---------------------------------------------------------------------------

/// How a kernel consumes its grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipDispatch {
    /// A flat 1-D dispatch over `width * height` elements.
    Flat1D,
    /// A 2-D dispatch over the frame; `tile_rows` becomes `blockDim.y`.
    Tiled2D,
}

/// One schedulable entry point in the three engine translation units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HipKernel {
    DemosaicBayer,
    DemosaicBayerScalar,
    DevelopStage,
    NrLumaPad,
    NrLumaApply,
    LumaPlane,
    LuminanceNr,
    DetailBlurH,
    DetailBlurV,
    DetailSharpenHist,
    Sharpen,
    ClarityLuma8,
    ClarityBoxH,
    ClarityBoxV,
    ClarityStructure8,
}

impl HipKernel {
    pub const fn stage(self) -> HipStage {
        match self {
            Self::DemosaicBayer | Self::DemosaicBayerScalar => HipStage::RawDemosaic,
            Self::DevelopStage => HipStage::DevelopStage,
            Self::NrLumaPad
            | Self::NrLumaApply
            | Self::LumaPlane
            | Self::LuminanceNr
            | Self::DetailBlurH
            | Self::DetailBlurV
            | Self::DetailSharpenHist
            | Self::Sharpen
            | Self::ClarityLuma8
            | Self::ClarityBoxH
            | Self::ClarityBoxV
            | Self::ClarityStructure8 => HipStage::NrClarityDetail,
        }
    }

    pub const fn entry(self) -> &'static str {
        match self {
            Self::DemosaicBayer => "demosaic_bayer_kernel",
            Self::DemosaicBayerScalar => "demosaic_bayer_scalar_kernel",
            Self::DevelopStage => "develop_stage_kernel",
            Self::NrLumaPad => "nr_luma_pad_kernel",
            Self::NrLumaApply => "nr_luma_apply_kernel",
            Self::LumaPlane => "luma_plane_kernel",
            Self::LuminanceNr => "luminance_nr_kernel",
            Self::DetailBlurH => "detail_blur_h_kernel",
            Self::DetailBlurV => "detail_blur_v_kernel",
            Self::DetailSharpenHist => "detail_sharpen_hist_kernel",
            Self::Sharpen => "sharpen_kernel",
            Self::ClarityLuma8 => "clarity_luma8_kernel",
            Self::ClarityBoxH => "clarity_box_h_kernel",
            Self::ClarityBoxV => "clarity_box_v_kernel",
            Self::ClarityStructure8 => "clarity_structure8_kernel",
        }
    }

    /// By-value argument block of the kernel, matching the stage ABI. Kernels
    /// that take scalar arguments instead of a uniform block report 0; their
    /// manifest is still the stage-level attestation.
    pub const fn uniform_bytes(self) -> usize {
        match self {
            Self::DemosaicBayer | Self::DemosaicBayerScalar => 16,
            Self::DevelopStage => 48,
            Self::DetailBlurH | Self::DetailBlurV | Self::DetailSharpenHist => 16,
            _ => 0,
        }
    }

    pub const fn dispatch(self) -> HipDispatch {
        match self {
            // `develop_stage_kernel` is a 1-D dispatch over `count` RGBA f32
            // pixels; `detail_sharpen_hist_kernel` is a 1-D dispatch over
            // `count` RGBA8 pixels with a 1024-bin histogram.
            Self::DevelopStage | Self::DetailSharpenHist => HipDispatch::Flat1D,
            _ => HipDispatch::Tiled2D,
        }
    }

    /// LDS bytes the source statically allocates. Kept explicit instead of
    /// inferred so a source edit that grows a tile changes the budget check.
    pub const fn lds_bytes(self) -> u32 {
        match self {
            // `__shared__ float tile[12][13]`.
            Self::DemosaicBayer => 12 * 13 * 4,
            // `__shared__ float tile[8][13]`.
            Self::DetailBlurH => 8 * 13 * 4,
            // `__shared__ float tile[12][9]`.
            Self::DetailBlurV => 12 * 9 * 4,
            // `__shared__ unsigned int bins[1024]`.
            Self::DetailSharpenHist => 1024 * 4,
            // `nr_luma_apply_kernel` has no tile; the other NR/clarity kernels
            // are pure per-pixel or separable passes.
            _ => 0,
        }
    }

    /// Block shape the kernel's LDS indexing assumes, when it assumes one.
    ///
    /// The tiled demosaic and detail-blur kernels size their `__shared__`
    /// arrays for an 8x8 work-group and index them with `threadIdx.y` directly;
    /// a different `blockDim` would read outside the tile. Returning the shape
    /// here lets [`HipEngineHost::plan_kernel`] refuse instead of launching a
    /// kernel that would corrupt LDS.
    pub const fn required_block(self) -> Option<[u32; 2]> {
        match self {
            Self::DemosaicBayer | Self::DetailBlurH | Self::DetailBlurV => Some([8, 8]),
            _ => None,
        }
    }

    /// The kernel must exist in the embedded source before it can be planned,
    /// which also keeps the kernel table honest if a source is edited.
    pub fn source_has_entry(self) -> bool {
        let needle = format!("void {}(", self.entry());
        self.stage().source().contains(&needle)
    }
}

/// Every kernel this host can schedule, in declaration order.
pub const HIP_KERNELS: [HipKernel; 15] = [
    HipKernel::DemosaicBayer,
    HipKernel::DemosaicBayerScalar,
    HipKernel::DevelopStage,
    HipKernel::NrLumaPad,
    HipKernel::NrLumaApply,
    HipKernel::LumaPlane,
    HipKernel::LuminanceNr,
    HipKernel::DetailBlurH,
    HipKernel::DetailBlurV,
    HipKernel::DetailSharpenHist,
    HipKernel::Sharpen,
    HipKernel::ClarityLuma8,
    HipKernel::ClarityBoxH,
    HipKernel::ClarityBoxV,
    HipKernel::ClarityStructure8,
];

/// A product stage expressed as an ordered kernel sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipPipelineOp {
    RawDemosaic,
    Develop,
    Denoise,
    Sharpen,
    Clarity,
}

static PIPELINE_RAW: [HipKernel; 1] = [HipKernel::DemosaicBayer];
static PIPELINE_DEVELOP: [HipKernel; 1] = [HipKernel::DevelopStage];
// Display-sRGB luma NR: build the luma plane, then run the bilateral pass.
static PIPELINE_DENOISE: [HipKernel; 2] = [HipKernel::LumaPlane, HipKernel::LuminanceNr];
// 8-bit detail path: separable 5-tap blur, then sharpen + histogram.
static PIPELINE_SHARPEN: [HipKernel; 3] = [
    HipKernel::DetailBlurH,
    HipKernel::DetailBlurV,
    HipKernel::DetailSharpenHist,
];
// Structure path: luma, separable box blur, then the 8-bit structure gain.
static PIPELINE_CLARITY: [HipKernel; 4] = [
    HipKernel::ClarityLuma8,
    HipKernel::ClarityBoxH,
    HipKernel::ClarityBoxV,
    HipKernel::ClarityStructure8,
];

impl HipPipelineOp {
    /// Kernels that execute this stage, in launch order.
    pub fn kernels(self) -> &'static [HipKernel] {
        match self {
            Self::RawDemosaic => &PIPELINE_RAW,
            Self::Develop => &PIPELINE_DEVELOP,
            Self::Denoise => &PIPELINE_DENOISE,
            Self::Sharpen => &PIPELINE_SHARPEN,
            Self::Clarity => &PIPELINE_CLARITY,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RawDemosaic => "raw_demosaic",
            Self::Develop => "develop",
            Self::Denoise => "denoise",
            Self::Sharpen => "sharpen",
            Self::Clarity => "clarity",
        }
    }
}

/// One stage of a dispatch chain: the product op plus the candidate params.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipChainStep {
    pub op: HipPipelineOp,
    pub params: HipCandidateParams,
}

impl HipChainStep {
    pub const fn new(op: HipPipelineOp, params: HipCandidateParams) -> Self {
        Self { op, params }
    }
}

// ---------------------------------------------------------------------------
// Module formats, manifests and discovery
// ---------------------------------------------------------------------------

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

    /// `.hsaco` and `.amdgcn` are ELF code objects; `.co` is the object name
    /// clang/hipcc uses on some toolchains. `.fatbin` / `.hipfb` are offload
    /// bundles. The declared format, not the extension, selects the header
    /// check in [`DiscoveredHipModule`].
    pub fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension().and_then(|ext| ext.to_str())?;
        match extension.to_ascii_lowercase().as_str() {
            "hsaco" | "co" | "amdgcn" => Some(Self::Hsaco),
            "fatbin" | "hipfb" => Some(Self::Fatbin),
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
    pub rocm: Option<String>,
    pub toolchain: Option<String>,
    pub generated: Option<String>,
}

impl HipManifest {
    /// A concrete `arch=` line must contain the probed target (fat binaries may
    /// list several comma-separated targets). An absent / `unknown` / `any`
    /// line attests nothing and is refused: the device knows its target, so
    /// the manifest has to name it back.
    pub fn arch_accepts(&self, arch: &HipGfxArch) -> bool {
        match self.arch.as_deref() {
            Some(value) => arch.matches_manifest(value),
            None => false,
        }
    }

    /// The attestation class of this manifest for `arch`, so a caller can tell
    /// "attested" from "the sidecar said `any`" instead of collapsing both.
    pub fn arch_attestation(&self, arch: &HipGfxArch) -> HipArchAttestation {
        match self.arch.as_deref() {
            Some(value) => arch.manifest_attestation(value),
            None => HipArchAttestation::Unconstrained,
        }
    }

    /// Whether the manifest's recorded ROCm version implies the larger
    /// `hipDeviceProp_t`. Telemetry only: the engine host never uses this to
    /// size a C struct, because the runtime writes its own struct size and
    /// does not read the manifest.
    pub fn requires_rocm7_property_buffer(&self) -> bool {
        let rocm7 = self.rocm.as_deref().is_some_and(|value| {
            value.trim().split('.').next() == Some("7")
        });
        let runtime7 = self
            .toolchain
            .as_deref()
            .is_some_and(|value| value.contains("ROCm 7") || value.contains("ROCm 7."));
        rocm7 || runtime7
    }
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
        rocm: manifest_field(&text, "rocm").map(str::to_string),
        toolchain: manifest_field(&text, "toolchain").map(str::to_string),
        generated: manifest_field(&text, "generated").map(str::to_string),
    })
}

/// Verify the stage ABI **and** that the manifest's `arch=` line names the
/// probed device. A module built for gfx1100 must not be replayed on gfx90a,
/// and an `arch=any` / `unknown` / absent line is not accepted as evidence:
/// the device reports a concrete target, so the manifest must name it back.
pub fn verify_engine_manifest_for_arch(
    module: &Path,
    stage: HipStage,
    arch: &HipGfxArch,
) -> Result<HipManifest, ComputeError> {
    let manifest = verify_engine_manifest(module, stage)?;
    match manifest.arch_attestation(arch) {
        HipArchAttestation::Attested => Ok(manifest),
        HipArchAttestation::Unconstrained => Err(ComputeError::BackendUnavailable(
            "HIP engine module manifest does not attest a gfx target; rebuild it so arch= names the device",
        )),
        HipArchAttestation::Mismatch => Err(ComputeError::BackendUnavailable(
            "HIP engine module was built for a different gfx target; refusing to schedule it",
        )),
    }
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
    #[cfg(test)]
    fn inspect(path: &Path, stage: HipStage) -> Result<Self, ComputeError> {
        Self::inspect_with(path, stage, None)
    }

    #[cfg(test)]
    fn inspect_for_arch(
        path: &Path,
        stage: HipStage,
        arch: &HipGfxArch,
    ) -> Result<Self, ComputeError> {
        Self::inspect_with(path, stage, Some(arch))
    }

    fn inspect_with(
        path: &Path,
        stage: HipStage,
        arch: Option<&HipGfxArch>,
    ) -> Result<Self, ComputeError> {
        let format = HipModuleFormat::from_path(path).ok_or_else(|| {
            ComputeError::BackendUnavailable("HIP module must be a .hsaco or .fatbin image")
        })?;
        let bytes = fs::read(path)
            .map_err(|_| ComputeError::BackendUnavailable("HIP module image is not readable"))?;
        if bytes.is_empty() {
            return Err(ComputeError::BackendUnavailable("HIP module image is empty"));
        }
        if format == HipModuleFormat::Hsaco && !bytes.starts_with(&[0x7f, b'E', b'L', b'F']) {
            return Err(ComputeError::BackendUnavailable(
                "HIP HSACO image has no ELF header",
            ));
        }
        let manifest = match arch {
            Some(arch) => verify_engine_manifest_for_arch(path, stage, arch)?,
            None => verify_engine_manifest(path, stage)?,
        };
        Ok(Self {
            stage,
            path: path.to_path_buf(),
            format,
            manifest,
        })
    }
}

/// File identity used by [`HipModuleCache`]. Length plus modification time
/// catches a rebuilt module without hashing the whole image on every plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipFileFingerprint {
    pub len: u64,
    pub modified_nanos: u128,
}

impl HipFileFingerprint {
    pub fn of(path: &Path) -> Option<Self> {
        let metadata = fs::metadata(path).ok()?;
        let modified_nanos = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        Some(Self {
            len: metadata.len(),
            modified_nanos,
        })
    }
}

/// Per-process discovery cache. A rebuilt module (new length or mtime) is
/// re-inspected instead of being replayed from the cached copy.
#[derive(Clone, Debug, Default)]
pub struct HipModuleCache {
    entries: BTreeMap<HipStage, (HipFileFingerprint, DiscoveredHipModule)>,
    hits: u64,
    misses: u64,
}

impl HipModuleCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load(
        &mut self,
        stage: HipStage,
        path: &Path,
        arch: Option<&HipGfxArch>,
    ) -> Result<DiscoveredHipModule, ComputeError> {
        let fingerprint = HipFileFingerprint::of(path)
            .ok_or(ComputeError::BackendUnavailable("HIP module image is not readable"))?;
        if let Some((cached_fingerprint, module)) = self.entries.get(&stage) {
            if *cached_fingerprint == fingerprint && module.path.as_path() == path {
                if let Some(arch) = arch {
                    match module.manifest.arch_attestation(arch) {
                        HipArchAttestation::Attested => {}
                        HipArchAttestation::Unconstrained => {
                            return Err(ComputeError::BackendUnavailable(
                                "HIP engine module manifest does not attest a gfx target; rebuild it so arch= names the device",
                            ))
                        }
                        HipArchAttestation::Mismatch => {
                            return Err(ComputeError::BackendUnavailable(
                                "HIP engine module was built for a different gfx target; refusing to schedule it",
                            ))
                        }
                    }
                }
                self.hits += 1;
                return Ok(module.clone());
            }
        }
        self.misses += 1;
        let module = DiscoveredHipModule::inspect_with(path, stage, arch)?;
        self.entries.insert(stage, (fingerprint, module.clone()));
        Ok(module)
    }

    pub fn invalidate(&mut self, stage: HipStage) -> bool {
        self.entries.remove(&stage).is_some()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Modules currently enrolled, for a caller that wants to hand them to
    /// [`HipEngineHost::with_modules`] after its own discovery pass.
    pub fn modules(&self) -> BTreeMap<HipStage, DiscoveredHipModule> {
        self.entries
            .iter()
            .map(|(stage, (_, module))| (*stage, module.clone()))
            .collect()
    }

    pub fn stats(&self) -> HipModuleCacheStats {
        HipModuleCacheStats {
            hits: self.hits,
            misses: self.misses,
            cached_modules: self.entries.len(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipModuleCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_modules: usize,
}

/// Rank a candidate module for a device: architecture-specific first, then the
/// canonical name, then a module built for another target (last resort; its
/// manifest arch check will reject it unless it is a multi-target fat binary).
fn module_search_rank(
    path: &Path,
    stem: &str,
    arch: Option<&HipGfxArch>,
) -> (u8, u8, String) {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let suffix = name.strip_prefix(stem).unwrap_or("");
    let canonical = suffix.matches('.').count() == 1;
    let target = extract_gfx_target(&name);
    let format_rank = match HipModuleFormat::from_path(path) {
        Some(HipModuleFormat::Hsaco) => 0u8,
        _ => 1u8,
    };
    let tier = match arch {
        Some(arch) => match target.as_deref() {
            Some(target) if target == arch.target() => 0u8,
            Some(_) => 3u8,
            None if canonical => 1u8,
            None => 2u8,
        },
        None if canonical => 0u8,
        None => 1u8,
    };
    (tier, format_rank, name)
}

fn candidate_files_for_arch(
    dir: &Path,
    stage: HipStage,
    arch: Option<&HipGfxArch>,
) -> Vec<PathBuf> {
    let stem = stage.source_name().trim_end_matches(".hip");
    let mut found = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.starts_with(stem) || HipModuleFormat::from_path(&path).is_none() {
                continue;
            }
            found.push(path);
        }
    }
    found.sort_by_key(|path| module_search_rank(path, stem, arch));
    found
}

fn discover_engine_modules_impl(
    arch: Option<&HipGfxArch>,
) -> BTreeMap<HipStage, DiscoveredHipModule> {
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
        let stem = stage.source_name().trim_end_matches(".hip");
        // Architecture-suffixed images are preferred; a candidate that fails
        // its manifest or header check falls through to the next one instead of
        // aborting discovery for this stage.
        let mut best: Option<DiscoveredHipModule> = None;
        'roots: for root in &roots {
            let paths: Vec<PathBuf> = if root.is_dir() {
                candidate_files_for_arch(root, stage, arch)
            } else if root.is_file() {
                // An explicit file may be a module for one of the stages.
                let name = root.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with(stem) {
                    vec![root.clone()]
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            for path in paths {
                if let Ok(module) = DiscoveredHipModule::inspect_with(&path, stage, arch) {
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

/// Discover attested module images from `AURORA_HIP_ENGINE_MODULE` (a file or
/// a directory), the legacy single-module variable, then the executable
/// directory. Every path is validated before it is returned.
pub fn discover_engine_modules() -> BTreeMap<HipStage, DiscoveredHipModule> {
    discover_engine_modules_impl(None)
}

/// Architecture-aware discovery: architecture-suffixed images are preferred
/// and every manifest must cover the probed target.
pub fn discover_engine_modules_for_arch(
    arch: &HipGfxArch,
) -> BTreeMap<HipStage, DiscoveredHipModule> {
    discover_engine_modules_impl(Some(arch))
}

// ---------------------------------------------------------------------------
// Launch planning
// ---------------------------------------------------------------------------

/// The scheduled launch. Every candidate value survives into this struct and
/// into the receipt returned by [`HipEngineHost::plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipLaunchPlan {
    pub stage: HipStage,
    pub kernel: HipKernel,
    pub module: PathBuf,
    pub format: HipModuleFormat,
    pub abi: String,
    pub entry: &'static str,
    pub workgroup_x: u32,
    pub tile_rows: u32,
    pub wave: HipWave,
    /// Strategy the plan *requests* (a planning label).
    pub memory: HipMemoryStrategy,
    /// Strategy the dispatcher will actually execute. Equal to `memory` except
    /// for APU plans, which are staged through `hipMalloc` today.
    pub executed_memory: HipMemoryStrategy,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub status: VerificationStatus,
}

/// A validated chain of per-kernel launches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipChainPlan {
    pub width: u32,
    pub height: u32,
    pub wave: HipWave,
    /// Strategy the chain's candidates request.
    pub memory: HipMemoryStrategy,
    /// Strategy the dispatcher will execute for the whole chain.
    pub executed_memory: HipMemoryStrategy,
    pub steps: Vec<HipLaunchPlan>,
    pub max_shared_mem_bytes: u32,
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
        let modules = match &device.arch {
            Some(arch) => discover_engine_modules_for_arch(arch),
            None => discover_engine_modules(),
        };
        Self {
            mode,
            device,
            modules,
        }
    }

    /// Build a host with explicit module evidence, used by tests and by a
    /// caller that already discovered modules through its own build system.
    pub fn with_modules(
        mode: ExecutionMode,
        device: HipHostDevice,
        modules: BTreeMap<HipStage, DiscoveredHipModule>,
    ) -> Self {
        Self {
            mode,
            device,
            modules,
        }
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

    fn missing_module(&self) -> ComputeError {
        ComputeError::BackendUnavailable(match self.mode {
            ExecutionMode::Strict => concat!(
                "Strict HIP engine dispatch refused: no compiled/vetted HSACO or fatbin for ",
                "the requested stage (set AURORA_HIP_ENGINE_MODULE)"
            ),
            ExecutionMode::AutoFallback => {
                "HIP engine module unavailable; the caller must choose a fallback"
            }
        })
    }

    fn resolve_wave(&self, requested: Option<HipWave>) -> Result<HipWave, ComputeError> {
        // A runtime report that the probed architecture cannot execute is a
        // conflict. Refuse before looking at the request: launching at either
        // width would be a guess about which source of truth is wrong.
        if self.device.wave_conflicts_with_arch() {
            return Err(ComputeError::BackendUnavailable(
                "HIP runtime wavefront size conflicts with the probed gfx architecture",
            ));
        }
        if let Some(wave) = requested {
            if !self.device.supports_wave(wave) {
                return Err(ComputeError::InvalidParameter(
                    "requested HIP wavefront width is not supported by the device",
                ));
            }
            return Ok(wave);
        }
        self.device.effective_wave().ok_or_else(|| {
            ComputeError::BackendUnavailable(
                "HIP wavefront size is unknown; refusing to guess wave32/wave64",
            )
        })
    }

    /// The wavefront width this host would schedule, for a caller that needs
    /// the decision before planning (candidate selection, telemetry).
    pub fn effective_wave(&self) -> Option<HipWave> {
        self.device.effective_wave()
    }

    /// The APU/dGPU memory strategy this host would schedule.
    pub fn memory_strategy(&self) -> HipMemoryStrategy {
        self.device.memory_strategy()
    }

    /// Largest LDS request any candidate for this device may make.
    pub fn shared_budget(&self) -> u32 {
        self.device.shared_budget()
    }

    fn resolve_memory(
        &self,
        requested: Option<HipMemoryStrategy>,
    ) -> Result<HipMemoryStrategy, ComputeError> {
        match requested {
            None => Ok(self.device.memory_strategy()),
            Some(strategy) => {
                if strategy.requires_integrated() && !self.device.integrated {
                    return Err(ComputeError::InvalidParameter(
                        "APU shared mapped memory requires an integrated device",
                    ));
                }
                Ok(strategy)
            }
        }
    }

    fn validate_launch_params(
        &self,
        params: HipCandidateParams,
        wave: HipWave,
    ) -> Result<(), ComputeError> {
        if params.workgroup_x != LAUNCH_BOUNDS_THREADS
            || params.workgroup_x % wave.lanes() != 0
        {
            return Err(ComputeError::InvalidParameter(
                "workgroup_x violates __launch_bounds__(64) or the device wave size",
            ));
        }
        Ok(())
    }

    /// Prepare a launch for a stage's primary kernel. This never executes a
    /// kernel; it only converts verified host facts into a plan that a HIP
    /// executor can consume. It is exactly [`Self::plan_kernel`] on
    /// [`HipStage::primary_kernel`], so the grid and block it reports are the
    /// ones that kernel will actually run with.
    pub fn plan(
        &self,
        stage: HipStage,
        params: HipCandidateParams,
        width: u32,
        height: u32,
    ) -> Result<HipLaunchPlan, ComputeError> {
        self.plan_kernel(stage.primary_kernel(), params, width, height)
    }

    /// Prepare one concrete kernel launch. Unlike [`Self::plan`] this computes
    /// the real 2-D block shape (`blockDim.x = workgroup_x / tile_rows`) and the
    /// kernel's own LDS footprint, which is what [`Self::plan_chain`] needs.
    pub fn plan_kernel(
        &self,
        kernel: HipKernel,
        params: HipCandidateParams,
        width: u32,
        height: u32,
    ) -> Result<HipLaunchPlan, ComputeError> {
        params.validate()?;
        if width == 0 || height == 0 {
            return Err(ComputeError::InvalidParameter(
                "HIP dispatch dimensions must be non-zero",
            ));
        }
        if !kernel.source_has_entry() {
            return Err(ComputeError::BackendUnavailable(
                "HIP kernel entry is missing from the embedded source",
            ));
        }
        let stage = kernel.stage();
        let module = self.modules.get(&stage).ok_or_else(|| self.missing_module())?;
        let wave = self.resolve_wave(params.wave)?;
        let memory = self.resolve_memory(params.memory)?;
        self.validate_launch_params(params, wave)?;
        // The kernels declare `__launch_bounds__(64)`; a device that cannot run
        // a 64-thread group cannot run any of them.
        if self.device.max_threads_per_block > 0
            && params.workgroup_x > self.device.max_threads_per_block
        {
            return Err(ComputeError::InvalidParameter(
                "workgroup_x exceeds the device's maxThreadsPerBlock",
            ));
        }

        let (block, grid) = match kernel.dispatch() {
            HipDispatch::Flat1D => {
                let pixels = u64::from(width).saturating_mul(u64::from(height));
                let step = u64::from(params.workgroup_x.max(1));
                let grid_x = pixels.div_ceil(step).min(u64::from(u32::MAX)) as u32;
                ([params.workgroup_x, 1, 1], [grid_x.max(1), 1, 1])
            }
            HipDispatch::Tiled2D => {
                let block_y = params.tile_rows.max(1);
                if params.workgroup_x % block_y != 0 {
                    return Err(ComputeError::InvalidParameter(
                        "tile_rows must divide workgroup_x for a 2-D HIP launch",
                    ));
                }
                let block_x = params.workgroup_x / block_y;
                // A kernel that indexes a fixed `__shared__` tile requires its
                // own block shape; anything else would index outside the tile.
                if let Some(required) = kernel.required_block() {
                    if [block_x, block_y] != required {
                        return Err(ComputeError::InvalidParameter(
                            "tile_rows does not produce the block shape the kernel's LDS tile requires",
                        ));
                    }
                }
                (
                    [block_x, block_y, 1],
                    [
                        width.div_ceil(block_x).max(1),
                        height.div_ceil(block_y).max(1),
                        1,
                    ],
                )
            }
        };

        // LDS is exactly what the kernel source statically allocates. The host
        // has no formula of its own: a made-up "tile staging" term would either
        // under-report the real footprint or refuse a kernel that fits.
        let shared = kernel.lds_bytes();
        if shared > self.device.shared_budget() {
            return Err(ComputeError::BackendUnavailable(
                "HIP kernel LDS footprint exceeds the device class limit",
            ));
        }
        Ok(HipLaunchPlan {
            stage,
            kernel,
            module: module.path.clone(),
            format: module.format,
            abi: module.manifest.abi.clone(),
            entry: kernel.entry(),
            workgroup_x: params.workgroup_x,
            tile_rows: params.tile_rows,
            wave,
            memory,
            executed_memory: memory.executed(),
            grid,
            block,
            shared_mem_bytes: shared,
            status: VerificationStatus::Compiled,
        })
    }

    /// Turn a product chain (RAW -> develop -> denoise -> sharpen -> clarity)
    /// into concrete per-kernel launches. Every step must pass the same module,
    /// wave and memory checks as a single plan; a failure aborts the whole
    /// chain so no half-planned pipeline is handed to an executor.
    pub fn plan_chain(
        &self,
        chain: &[HipChainStep],
        width: u32,
        height: u32,
    ) -> Result<HipChainPlan, ComputeError> {
        if chain.is_empty() {
            return Err(ComputeError::InvalidParameter(
                "HIP chain must contain at least one stage",
            ));
        }
        if width == 0 || height == 0 {
            return Err(ComputeError::InvalidParameter(
                "HIP dispatch dimensions must be non-zero",
            ));
        }
        let mut steps = Vec::new();
        let mut max_shared = 0u32;
        for step in chain {
            let kernels = step.op.kernels();
            if kernels.is_empty() {
                return Err(ComputeError::InvalidParameter(
                    "HIP chain stage has no kernels",
                ));
            }
            for &kernel in kernels {
                let plan = self.plan_kernel(kernel, step.params, width, height)?;
                max_shared = max_shared.max(plan.shared_mem_bytes);
                steps.push(plan);
            }
        }
        let (wave, memory, executed_memory) = {
            let first = steps.first().expect("chain is non-empty");
            (first.wave, first.memory, first.executed_memory)
        };
        // Every stage has to agree on the wavefront width and memory strategy:
        // a chain that mixes them is a caller mistake, not a silent choice.
        for step in &steps {
            if step.wave != wave
                || step.memory != memory
                || step.executed_memory != executed_memory
            {
                return Err(ComputeError::InvalidParameter(
                    "HIP chain stages disagree on wavefront width or memory strategy",
                ));
            }
        }
        Ok(HipChainPlan {
            width,
            height,
            wave,
            memory,
            executed_memory,
            steps,
            max_shared_mem_bytes: max_shared,
            status: VerificationStatus::Compiled,
        })
    }
}

// ---------------------------------------------------------------------------
// AutoTune candidates
// ---------------------------------------------------------------------------

// `const`, not `static`: these are read inside the `const fn` candidate
// builder that initialises `HIP_ENGINE_CANDIDATES`.
const WAVE32_BOUNDS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "workgroup_x",
        values: &[LAUNCH_BOUNDS_THREADS],
    },
    ParamBound::U32Range {
        name: "tile_rows",
        min: 1,
        max: 8,
        step: 1,
    },
    ParamBound::DiscreteU32 {
        name: "wave_size",
        values: &[32],
    },
    ParamBound::EnumChoice {
        name: "memory_strategy",
        choices: &["apu_shared_mapped", "dgpu_device_local"],
    },
];

const WAVE64_BOUNDS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "workgroup_x",
        values: &[LAUNCH_BOUNDS_THREADS],
    },
    ParamBound::U32Range {
        name: "tile_rows",
        min: 1,
        max: 8,
        step: 1,
    },
    ParamBound::DiscreteU32 {
        name: "wave_size",
        values: &[64],
    },
    ParamBound::EnumChoice {
        name: "memory_strategy",
        choices: &["apu_shared_mapped", "dgpu_device_local"],
    },
];

/// Bounds used when validating a caller-supplied [`HipCandidateParams`]. The
/// per-candidate specs narrow the wave size further.
const COMMON_BOUNDS: &[ParamBound] = &[
    ParamBound::DiscreteU32 {
        name: "workgroup_x",
        values: &[LAUNCH_BOUNDS_THREADS],
    },
    ParamBound::U32Range {
        name: "tile_rows",
        min: 1,
        max: 64,
        step: 1,
    },
    ParamBound::DiscreteU32 {
        name: "wave_size",
        values: &[32, 64],
    },
    ParamBound::EnumChoice {
        name: "memory_strategy",
        choices: &["apu_shared_mapped", "dgpu_device_local"],
    },
];

const fn candidate_bounds() -> &'static [ParamBound] {
    COMMON_BOUNDS
}

const fn stage_candidate(
    id: &'static str,
    stage: HipStage,
    params: &'static [ParamBound],
    max_shared_mem_bytes: u32,
) -> CandidateSpec {
    CandidateSpec {
        id,
        algorithm_id: stage.entry(),
        backend: Backend::Hip,
        kernel_entry: stage.entry(),
        precision: Precision::Fp32,
        params,
        max_shared_mem_bytes,
        max_threads_per_group: LAUNCH_BOUNDS_THREADS,
        status: VerificationStatus::Designed,
    }
}

/// AutoTune candidates for the three engine stages, split by wavefront width
/// and memory class so an APU candidate never claims a dGPU LDS budget.
/// `Designed` is deliberate: a compiled module discovered at runtime does not
/// retroactively claim parity.
pub static HIP_ENGINE_CANDIDATES: &[CandidateSpec] = &[
    stage_candidate(
        "hip.engine.raw_demosaic.wave32.apu",
        HipStage::RawDemosaic,
        WAVE32_BOUNDS,
        16 * 1024,
    ),
    stage_candidate(
        "hip.engine.raw_demosaic.wave32.dgpu",
        HipStage::RawDemosaic,
        WAVE32_BOUNDS,
        32 * 1024,
    ),
    stage_candidate(
        "hip.engine.raw_demosaic.wave64.dgpu",
        HipStage::RawDemosaic,
        WAVE64_BOUNDS,
        48 * 1024,
    ),
    stage_candidate(
        "hip.engine.develop_stage.wave32.apu",
        HipStage::DevelopStage,
        WAVE32_BOUNDS,
        16 * 1024,
    ),
    stage_candidate(
        "hip.engine.develop_stage.wave32.dgpu",
        HipStage::DevelopStage,
        WAVE32_BOUNDS,
        32 * 1024,
    ),
    stage_candidate(
        "hip.engine.develop_stage.wave64.dgpu",
        HipStage::DevelopStage,
        WAVE64_BOUNDS,
        48 * 1024,
    ),
    stage_candidate(
        "hip.engine.nr_clarity_detail.wave32.apu",
        HipStage::NrClarityDetail,
        WAVE32_BOUNDS,
        16 * 1024,
    ),
    stage_candidate(
        "hip.engine.nr_clarity_detail.wave32.dgpu",
        HipStage::NrClarityDetail,
        WAVE32_BOUNDS,
        32 * 1024,
    ),
    stage_candidate(
        "hip.engine.nr_clarity_detail.wave64.dgpu",
        HipStage::NrClarityDetail,
        WAVE64_BOUNDS,
        48 * 1024,
    ),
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
        Self {
            library: None,
            evidence: None,
        }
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
        Self {
            library,
            evidence: None,
        }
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
            let dir = std::env::temp_dir().join(format!(
                "aurora-amd-hip-host-{}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self {
                dir,
                seq: std::cell::Cell::new(0),
            }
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
            self.write_named(dir, &format!("{stem}.{extension}"), manifest, elf)
        }

        fn write_named(
            &self,
            dir: &Path,
            name: &str,
            manifest: &str,
            elf: bool,
        ) -> PathBuf {
            let path = dir.join(name);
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
            stage.abi_tag(),
            stage.entry(),
            stage.source_name()
        )
    }

    fn manifest_with_arch(stage: HipStage, arch: &str) -> String {
        format!(
            "abi={}\nentry={}\narch={}\nsource=crates/engine/native/hip/{}\n",
            stage.abi_tag(),
            stage.entry(),
            arch,
            stage.source_name()
        )
    }

    fn device(apu: bool, wave: u32) -> HipHostDevice {
        HipHostDevice {
            integrated: apu,
            wave: HipWave::from_device_fields(wave, 0),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 256,
            arch: None,
        }
    }

    fn modules_for(
        tmp: &TempModules,
        dir: &Path,
        stages: &[HipStage],
    ) -> BTreeMap<HipStage, DiscoveredHipModule> {
        let mut modules = BTreeMap::new();
        for &stage in stages {
            let path = tmp.write_module(dir, stage, "hsaco", &good_manifest(stage), true);
            modules.insert(stage, DiscoveredHipModule::inspect(&path, stage).unwrap());
        }
        modules
    }

    /// Count the fields of a plain struct in the embedded source, so an ABI
    /// size pin can be checked against the declared fields instead of a
    /// substring that a stale comment could satisfy.
    fn struct_field_bytes(source: &str, name: &str) -> Option<u32> {
        let header = format!("struct {name} {{");
        let start = source.find(&header)? + header.len();
        let body = &source[start..];
        let end = body.find("};")?;
        let mut bytes = 0u32;
        for line in body[..end].lines() {
            let line = line.split("//").next().unwrap_or("").trim();
            if !line.ends_with(';') {
                continue;
            }
            // Strip the declarator first, then classify the type token(s) that
            // precede it; this handles `unsigned int x;` and `float4 wb;`.
            let Some((decl, rest)) = line.split_once(' ') else {
                continue;
            };
            let (ty, rest) = if decl == "unsigned" || decl == "signed" {
                let Some((ty, rest)) = rest.split_once(' ') else {
                    continue;
                };
                (ty, rest)
            } else {
                (decl, rest)
            };
            let width = match ty {
                "int" | "float" => 4,
                "short" => 2,
                "char" => 1,
                "float2" | "uint2" | "int2" => 8,
                "float3" => 12,
                "float4" | "uint4" | "int4" | "ushort4" => 16,
                _ => continue,
            };
            // `name;` is one element, `name[8];` is eight.
            let count = rest
                .split_once('[')
                .and_then(|(_, tail)| tail.split_once(']'))
                .and_then(|(n, _)| n.trim().parse::<u32>().ok())
                .unwrap_or(1);
            bytes = bytes.saturating_add(u32::saturating_mul(width, count));
        }
        Some(bytes)
    }

    #[test]
    fn struct_field_sizer_reads_the_declared_types() {
        // Guards the helper the ABI test relies on, so a parser bug cannot make
        // that test pass vacuously.
        let source = "struct Demo {\n    int a;\n    float b;   // comment\n    \
                      uint2 size;\n    float4 wb;\n    unsigned int c;\n    \
                      float arr[8];\n    char pad;\n};\n";
        assert_eq!(struct_field_bytes(source, "Demo"), Some(4 + 4 + 8 + 16 + 4 + 32 + 1));
        assert_eq!(struct_field_bytes(source, "Missing"), None);
    }

    #[test]
    fn source_abi_pins_and_uniform_sizes_match_the_engine_contract() {
        for stage in HIP_STAGES {
            assert!(stage.source_abi_is_pinned(), "{stage:?} source pin missing");
            assert_eq!(
                stage.uniform_bytes(),
                match stage {
                    HipStage::RawDemosaic | HipStage::NrClarityDetail => 16,
                    HipStage::DevelopStage => 48,
                }
            );
            let entry = format!("void {}(", stage.entry());
            assert!(stage.source().contains(&entry), "{stage:?} entry missing");
        }
        assert!(RAW_DEMOSAIC_HIP.contains("static_assert(sizeof(BayerDemosaicParams) == 64"));
        assert!(RAW_DEMOSAIC_HIP.contains("static_assert(sizeof(XTransDemosaicParams) == 44"));

        // The `static_assert` sizes have to follow from the declared fields:
        // BayerDemosaicParams is 8 `int` + 8 `float` = 64 B, XTrans is 7 `int`
        // + 4 `float` = 44 B. A field added without updating the pin (or the
        // pin updated without the field) fails here, not only in hipcc.
        assert_eq!(struct_field_bytes(RAW_DEMOSAIC_HIP, "BayerDemosaicParams"), Some(64));
        assert_eq!(struct_field_bytes(RAW_DEMOSAIC_HIP, "XTransDemosaicParams"), Some(44));
        assert_eq!(struct_field_bytes(DEVELOP_STAGE_HIP, "DevelopParams"), Some(48));
        assert_eq!(struct_field_bytes(NR_CLARITY_DETAIL_HIP, "DetailParams"), Some(16));
    }

    #[test]
    fn manifest_attestation_is_stage_specific_and_rejects_forged_text() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let path = tmp.write_module(
            &dir,
            HipStage::RawDemosaic,
            "hsaco",
            &good_manifest(HipStage::RawDemosaic),
            true,
        );
        assert_eq!(
            verify_engine_manifest(&path, HipStage::RawDemosaic)
                .unwrap()
                .abi,
            HipStage::RawDemosaic.abi_tag()
        );
        assert!(
            matches!(
                verify_engine_manifest(&path, HipStage::DevelopStage),
                Err(ComputeError::BackendUnavailable(_))
            ),
            "another stage must not reuse the same module"
        );

        let wrong = dir.join("wrong.manifest.hsaco");
        fs::write(&wrong, b"hsaco").unwrap();
        fs::write(
            manifest_path(&wrong),
            "abi=other\nentry=demosaic_bayer_kernel\n",
        )
        .unwrap();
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
            &dir,
            HipStage::DevelopStage,
            "hsaco",
            &good_manifest(HipStage::DevelopStage),
            false,
        );
        assert!(
            matches!(
                DiscoveredHipModule::inspect(&path, HipStage::DevelopStage),
                Err(ComputeError::BackendUnavailable(_))
            ),
            "a text file with a manifest is not an HSACO"
        );

        let fatbin = tmp.write_module(
            &dir,
            HipStage::NrClarityDetail,
            "fatbin",
            &good_manifest(HipStage::NrClarityDetail),
            false,
        );
        let module = DiscoveredHipModule::inspect(&fatbin, HipStage::NrClarityDetail).unwrap();
        assert_eq!(module.format, HipModuleFormat::Fatbin);
    }

    #[test]
    fn module_format_accepts_the_extensions_real_toolchains_emit() {
        assert_eq!(
            HipModuleFormat::from_path(Path::new("raw.hsaco")),
            Some(HipModuleFormat::Hsaco)
        );
        assert_eq!(
            HipModuleFormat::from_path(Path::new("raw.amdgcn")),
            Some(HipModuleFormat::Hsaco)
        );
        assert_eq!(
            HipModuleFormat::from_path(Path::new("raw.co")),
            Some(HipModuleFormat::Hsaco)
        );
        assert_eq!(
            HipModuleFormat::from_path(Path::new("raw.fatbin")),
            Some(HipModuleFormat::Fatbin)
        );
        assert_eq!(
            HipModuleFormat::from_path(Path::new("raw.hipfb")),
            Some(HipModuleFormat::Fatbin)
        );
        assert_eq!(HipModuleFormat::from_path(Path::new("raw.txt")), None);
    }

    #[test]
    fn gfx_arch_classification_identifies_families_waves_and_apus() {
        let rdna3 = HipGfxArch::parse("gfx1100");
        assert_eq!(rdna3.family(), HipArchFamily::Rdna3);
        assert!(rdna3.is_rdna());
        assert!(!rdna3.is_apu());
        assert_eq!(rdna3.default_wave(), Some(HipWave::Wave32));
        assert!(rdna3.supports(HipWave::Wave64));

        let cdna2 = HipGfxArch::parse("gfx90a:xnack+");
        assert_eq!(cdna2.family(), HipArchFamily::Cdna2);
        assert_eq!(cdna2.target(), "gfx90a");
        assert!(cdna2.is_cdna());
        assert_eq!(cdna2.default_wave(), Some(HipWave::Wave64));
        assert!(!cdna2.supports(HipWave::Wave32));

        let apu = HipGfxArch::parse_with("gfx1151", true);
        assert!(apu.is_apu());
        assert_eq!(apu.family(), HipArchFamily::Rdna3_5);

        let known_apu = HipGfxArch::parse("gfx1035");
        assert!(known_apu.is_apu());
        assert_eq!(known_apu.family(), HipArchFamily::Rdna2);

        let unknown = HipGfxArch::parse("gfx9999");
        assert_eq!(unknown.family(), HipArchFamily::Unknown);
        assert_eq!(unknown.default_wave(), None);
        assert!(!unknown.supports(HipWave::Wave32));
        assert_eq!(
            HipGfxArch::from_device_name("AMD Radeon RX 7900 XTX", false),
            None
        );
        assert_eq!(
            HipGfxArch::from_device_name("gfx1100", false)
                .unwrap()
                .target(),
            "gfx1100"
        );
    }

    #[test]
    fn manifest_arch_must_cover_the_probed_device() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::RawDemosaic;
        let path = tmp.write_module(
            &dir,
            stage,
            "hsaco",
            &manifest_with_arch(stage, "gfx1100"),
            true,
        );

        let rdna3 = HipGfxArch::parse("gfx1100");
        assert!(DiscoveredHipModule::inspect_for_arch(&path, stage, &rdna3).is_ok());
        let cdna2 = HipGfxArch::parse("gfx90a");
        assert!(matches!(
            DiscoveredHipModule::inspect_for_arch(&path, stage, &cdna2),
            Err(ComputeError::BackendUnavailable(_))
        ));

        // A multi-target fat binary may list several architectures.
        let multi = tmp.write_module(
            &dir,
            stage,
            "fatbin",
            &manifest_with_arch(stage, "gfx90a,gfx1100"),
            false,
        );
        assert!(DiscoveredHipModule::inspect_for_arch(&multi, stage, &rdna3).is_ok());
        assert!(DiscoveredHipModule::inspect_for_arch(&multi, stage, &cdna2).is_ok());

        // `arch=any` / `unknown` / an absent line is *not* an attestation: it
        // cannot stand in for a concrete target, so it is refused rather than
        // letting a forged sidecar bypass the gfx check.
        for unconstrained in ["any", "unknown", "ANY"] {
            let loose = tmp.write_module(
                &dir,
                stage,
                "fatbin",
                &manifest_with_arch(stage, unconstrained),
                false,
            );
            assert!(!rdna3.matches_manifest(unconstrained), "{unconstrained}");
            assert_eq!(
                rdna3.manifest_attestation(unconstrained),
                HipArchAttestation::Unconstrained
            );
            assert!(matches!(
                DiscoveredHipModule::inspect_for_arch(&loose, stage, &rdna3),
                Err(ComputeError::BackendUnavailable(_))
            ));
        }
        assert_eq!(
            rdna3.manifest_attestation("gfx90a"),
            HipArchAttestation::Mismatch
        );
        assert_eq!(
            rdna3.manifest_attestation("gfx90a,gfx1100"),
            HipArchAttestation::Attested
        );
    }

    #[test]
    fn arch_specific_module_names_rank_before_the_canonical_image() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::RawDemosaic;
        let stem = stage.source_name().trim_end_matches(".hip");
        tmp.write_named(
            &dir,
            &format!("{stem}.hsaco"),
            &good_manifest(stage),
            true,
        );
        let specific = tmp.write_named(
            &dir,
            &format!("{stem}.gfx1100.hsaco"),
            &manifest_with_arch(stage, "gfx1100"),
            true,
        );
        let gfx1100 = HipGfxArch::parse("gfx1100");
        let files = candidate_files_for_arch(&dir, stage, Some(&gfx1100));
        assert_eq!(files.first(), Some(&specific));
        assert_eq!(files.len(), 2);

        // For a different target the gfx1100-only image ranks last.
        let gfx90a = HipGfxArch::parse("gfx90a");
        let files = candidate_files_for_arch(&dir, stage, Some(&gfx90a));
        assert!(files.last().is_some_and(|path| path == &specific));
    }

    #[test]
    fn module_cache_reuses_and_invalidates_on_rebuild() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::DevelopStage;
        let path = tmp.write_module(&dir, stage, "hsaco", &good_manifest(stage), true);

        let mut cache = HipModuleCache::new();
        let first = cache.load(stage, &path, None).unwrap();
        let second = cache.load(stage, &path, None).unwrap();
        assert_eq!(first.path, second.path);
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.cached_modules, 1);

        // A rebuilt image with a different length must be re-inspected.
        let mut bytes = vec![0x7f, b'E', b'L', b'F'];
        bytes.extend_from_slice(b"a-longer-rebuilt-code-object");
        fs::write(&path, bytes).unwrap();
        let _ = cache.load(stage, &path, None).unwrap();
        let stats = cache.stats();
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.cached_modules, 1);

        // The cached manifest arch is still enforced per call.
        let gfx90a = HipGfxArch::parse("gfx90a");
        assert!(matches!(
            cache.load(stage, &path, Some(&gfx90a)),
            Err(ComputeError::BackendUnavailable(_))
        ));
        assert!(cache.invalidate(stage));
        assert_eq!(cache.stats().cached_modules, 0);
    }

    #[test]
    fn wave_and_memory_strategies_are_distinct() {
        assert_eq!(HipWave::from_device_fields(32, 32), Some(HipWave::Wave32));
        assert_eq!(HipWave::from_device_fields(64, 0), Some(HipWave::Wave64));
        assert_eq!(HipWave::from_device_fields(0, 0), None);
        assert_eq!(HipWave::Wave32.lanes(), 32);
        assert_eq!(HipWave::Wave64.lanes(), 64);
        assert_eq!(
            HipMemoryStrategy::for_device(true),
            HipMemoryStrategy::ApuSharedMapped
        );
        assert_eq!(
            HipMemoryStrategy::for_device(false),
            HipMemoryStrategy::DgpuDeviceLocal
        );
        let apu = HipHostDevice {
            integrated: true,
            wave: None,
            shared_mem_per_block: 0,
            max_threads_per_block: 0,
            arch: None,
        };
        let dgpu = HipHostDevice {
            integrated: false,
            wave: None,
            shared_mem_per_block: 0,
            max_threads_per_block: 0,
            arch: None,
        };
        assert!(apu.shared_budget() < dgpu.shared_budget());
        assert_eq!(
            HipHostDevice {
                shared_mem_per_block: 8 * 1024,
                ..apu.clone()
            }
            .shared_budget(),
            8 * 1024
        );
        assert_eq!(
            HipHostDevice {
                wave: Some(HipWave::Wave32),
                arch: Some(HipGfxArch::parse("gfx1100")),
                ..apu
            }
            .effective_wave(),
            Some(HipWave::Wave32)
        );

        // A runtime report that contradicts the architecture does not become
        // the effective wave; the architecture default is reported and the
        // conflict is visible separately.
        let conflicting = HipHostDevice {
            integrated: false,
            wave: Some(HipWave::Wave32),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 1024,
            arch: Some(HipGfxArch::parse("gfx90a")),
        };
        assert!(conflicting.wave_conflicts_with_arch());
        assert_eq!(conflicting.effective_wave(), Some(HipWave::Wave64));
        assert!(!conflicting.supports_wave(HipWave::Wave32));
        assert!(conflicting.supports_wave(HipWave::Wave64));
    }

    #[test]
    fn kernel_table_matches_the_embedded_sources() {
        for kernel in HIP_KERNELS {
            assert!(
                kernel.source_has_entry(),
                "{:?} entry missing from {}",
                kernel,
                kernel.stage().source_name()
            );
            assert!(kernel.stage().source_abi_is_pinned(), "{kernel:?}");
        }

        // Every declared entry point is either in the kernel table or is a
        // deliberately unscheduled helper; nothing is scheduled that the
        // source does not declare.
        for stage in HIP_STAGES {
            let declared = stage.declared_entries();
            assert!(!declared.is_empty(), "{stage:?} declares no kernels");
            assert!(
                declared.contains(&stage.entry()),
                "{stage:?} primary entry {:?} not declared: {declared:?}",
                stage.entry()
            );
            for kernel in HIP_KERNELS.iter().filter(|kernel| kernel.stage() == stage) {
                assert!(
                    declared.contains(&kernel.entry()),
                    "{kernel:?} is scheduled but {} does not declare it",
                    stage.source_name()
                );
            }
        }
        assert_eq!(
            HipStage::RawDemosaic.declared_entries(),
            vec![
                "demosaic_bayer_kernel",
                "demosaic_bayer_scalar_kernel",
                "bayer_stage1_kernel",
                "bayer_stage2_scale_kernel",
                "bayer_stage3_diagonal_kernel",
                "bayer_stage3_green_pack_kernel",
                "xtrans_normalize_kernel",
                "xtrans_green_interp_kernel",
                "xtrans_fix_green_kernel",
                "xtrans_chroma_rebuild_kernel",
            ]
        );
        assert_eq!(HipStage::DevelopStage.declared_entries().len(), 14);
        assert_eq!(HipStage::NrClarityDetail.declared_entries().len(), 29);

        for op in [
            HipPipelineOp::RawDemosaic,
            HipPipelineOp::Develop,
            HipPipelineOp::Denoise,
            HipPipelineOp::Sharpen,
            HipPipelineOp::Clarity,
        ] {
            assert!(!op.kernels().is_empty(), "{op:?} has no kernels");
            for kernel in op.kernels() {
                assert!(kernel.source_has_entry(), "{op:?} / {kernel:?}");
            }
        }
        assert_eq!(HipPipelineOp::RawDemosaic.kernels()[0], HipKernel::DemosaicBayer);
        assert_eq!(HipPipelineOp::Develop.kernels()[0], HipKernel::DevelopStage);
        assert_eq!(HipPipelineOp::Denoise.kernels().len(), 2);
        assert_eq!(HipPipelineOp::Sharpen.kernels().len(), 3);
        assert_eq!(HipPipelineOp::Clarity.kernels().len(), 4);
        assert_eq!(
            HipPipelineOp::Sharpen.kernels()[2],
            HipKernel::DetailSharpenHist
        );
        assert_eq!(
            HipPipelineOp::Clarity.kernels()[3],
            HipKernel::ClarityStructure8
        );
        assert_eq!(HipKernel::DemosaicBayer.dispatch(), HipDispatch::Tiled2D);
        assert_eq!(HipKernel::DevelopStage.dispatch(), HipDispatch::Flat1D);
        assert_eq!(HipKernel::DetailSharpenHist.dispatch(), HipDispatch::Flat1D);
        assert_eq!(HipKernel::DetailSharpenHist.lds_bytes(), 4096);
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
        let params = HipCandidateParams {
            workgroup_x: LAUNCH_BOUNDS_THREADS,
            tile_rows: 8,
            wave: None,
            memory: None,
        };
        let plan = host.plan(stage, params, 190, 97).unwrap();

        assert_eq!(plan.workgroup_x, params.workgroup_x);
        assert_eq!(plan.tile_rows, params.tile_rows);
        assert_eq!(plan.entry, stage.entry());
        assert_eq!(plan.kernel, stage.primary_kernel());
        assert_eq!(plan.abi, stage.abi_tag());
        assert_eq!(plan.wave, HipWave::Wave32);
        assert_eq!(plan.memory, HipMemoryStrategy::ApuSharedMapped);
        // The APU plan asks for mapped memory, but the executor stages every
        // launch, so the receipt-side field records the downgrade.
        assert_eq!(plan.executed_memory, HipMemoryStrategy::DgpuDeviceLocal);
        assert!(plan.memory.is_downgraded());
        // A 2-D demosaic launch: blockDim = (64/8, 8), grid covers 190x97.
        assert_eq!(plan.block, [8, 8, 1]);
        assert_eq!(plan.grid, [24, 13, 1]); // ceil(190/8), ceil(97/8)
        // LDS is exactly the kernel's `__shared__ float tile[12][13]`.
        assert_eq!(plan.shared_mem_bytes, 12 * 13 * 4);
        assert_eq!(plan.status, VerificationStatus::Compiled);
    }

    #[test]
    fn candidate_wave_and_memory_requests_are_honoured_or_refused() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::DevelopStage;
        let path = tmp.write_module(&dir, stage, "hsaco", &good_manifest(stage), true);
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredHipModule::inspect(&path, stage).unwrap());

        // RDNA reports wave32 but can also run wave64.
        let rdna = HipHostDevice {
            integrated: false,
            wave: Some(HipWave::Wave32),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 256,
            arch: Some(HipGfxArch::parse("gfx1100")),
        };
        let host = HipEngineHost::with_modules(
            ExecutionMode::Strict,
            rdna.clone(),
            modules.clone(),
        );
        let params = HipCandidateParams {
            wave: Some(HipWave::Wave64),
            memory: Some(HipMemoryStrategy::DgpuDeviceLocal),
            ..HipCandidateParams::default()
        };
        let plan = host.plan(stage, params, 64, 64).unwrap();
        assert_eq!(plan.wave, HipWave::Wave64);
        assert_eq!(plan.memory, HipMemoryStrategy::DgpuDeviceLocal);

        // APU shared mapping on a discrete device is refused.
        let apu_params = HipCandidateParams {
            memory: Some(HipMemoryStrategy::ApuSharedMapped),
            ..HipCandidateParams::default()
        };
        assert!(host.plan(stage, apu_params, 64, 64).is_err());

        // CDNA cannot execute wave32.
        let cdna = HipHostDevice {
            integrated: false,
            wave: Some(HipWave::Wave64),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 256,
            arch: Some(HipGfxArch::parse("gfx90a")),
        };
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, cdna, modules);
        let wave32 = HipCandidateParams {
            wave: Some(HipWave::Wave32),
            ..HipCandidateParams::default()
        };
        assert!(host.plan(stage, wave32, 64, 64).is_err());
        // The APU-only memory request is also refused there.
        assert!(host.plan(stage, apu_params, 64, 64).is_err());
    }

    #[test]
    fn runtime_wave_conflicting_with_the_arch_is_refused() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::DevelopStage;
        let path = tmp.write_module(&dir, stage, "hsaco", &good_manifest(stage), true);
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredHipModule::inspect(&path, stage).unwrap());

        // gfx90a is CDNA (wave64-only) but the runtime reports wave32. Neither
        // side wins: the plan is refused before any launch shape is computed.
        let conflict = HipHostDevice {
            integrated: false,
            wave: Some(HipWave::Wave32),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 1024,
            arch: Some(HipGfxArch::parse("gfx90a")),
        };
        assert!(conflict.wave_conflicts_with_arch());
        assert!(!conflict.supports_wave(HipWave::Wave32));
        let host = HipEngineHost::with_modules(
            ExecutionMode::Strict,
            conflict,
            modules.clone(),
        );
        let err = host
            .plan(stage, HipCandidateParams::default(), 64, 64)
            .unwrap_err();
        assert!(
            matches!(err, ComputeError::BackendUnavailable(_)),
            "{err:?}"
        );
        assert!(format!("{err:?}").contains("conflicts"));

        // A wave32 report on RDNA is not a conflict: both widths are legal.
        let rdna = HipHostDevice {
            integrated: false,
            wave: Some(HipWave::Wave32),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 256,
            arch: Some(HipGfxArch::parse("gfx1100")),
        };
        assert!(!rdna.wave_conflicts_with_arch());
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, rdna, modules);
        assert_eq!(
            host.plan(stage, HipCandidateParams::default(), 64, 64)
                .unwrap()
                .wave,
            HipWave::Wave32
        );
    }

    #[test]
    fn apu_memory_plan_is_reported_as_downgraded() {
        assert!(HipMemoryStrategy::ApuSharedMapped.is_downgraded());
        assert!(!HipMemoryStrategy::ApuSharedMapped.is_zero_copy());
        assert_eq!(
            HipMemoryStrategy::ApuSharedMapped.executed(),
            HipMemoryStrategy::DgpuDeviceLocal
        );
        assert!(!HipMemoryStrategy::DgpuDeviceLocal.is_downgraded());

        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = HipStage::DevelopStage;
        let path = tmp.write_module(&dir, stage, "hsaco", &good_manifest(stage), true);
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredHipModule::inspect(&path, stage).unwrap());
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, device(true, 32), modules);
        let plan = host
            .plan(stage, HipCandidateParams::default(), 64, 64)
            .unwrap();
        assert_eq!(plan.memory, HipMemoryStrategy::ApuSharedMapped);
        assert_eq!(plan.executed_memory, HipMemoryStrategy::DgpuDeviceLocal);
    }

    #[test]
    fn strict_refuses_missing_images_and_bad_launch_shapes() {
        let empty = HipEngineHost::with_modules(
            ExecutionMode::Strict,
            device(false, 64),
            BTreeMap::new(),
        );
        let err = empty
            .plan(
                HipStage::DevelopStage,
                HipCandidateParams::default(),
                16,
                16,
            )
            .unwrap_err();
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
            HipCandidateParams {
                workgroup_x: 32,
                tile_rows: 8,
                wave: None,
                memory: None,
            },
            HipCandidateParams {
                workgroup_x: 128,
                tile_rows: 8,
                wave: None,
                memory: None,
            },
            HipCandidateParams {
                workgroup_x: LAUNCH_BOUNDS_THREADS,
                tile_rows: 0,
                wave: None,
                memory: None,
            },
        ] {
            assert!(
                host.plan(stage, params, 64, 64).is_err(),
                "{params:?} must be refused"
            );
        }
        let mut unknown_modules = BTreeMap::new();
        unknown_modules.insert(stage, DiscoveredHipModule::inspect(&path, stage).unwrap());
        let unknown_wave = HipEngineHost::with_modules(
            ExecutionMode::Strict,
            HipHostDevice {
                integrated: false,
                wave: None,
                shared_mem_per_block: 4096,
                max_threads_per_block: 64,
                arch: None,
            },
            unknown_modules,
        );
        assert!(
            matches!(
                unknown_wave.plan(stage, HipCandidateParams::default(), 64, 64),
                Err(ComputeError::BackendUnavailable(_))
            ),
            "unknown wavefront must not be guessed"
        );
    }

    #[test]
    fn candidates_declare_real_parameters_without_a_device_claim() {
        assert_eq!(HIP_ENGINE_CANDIDATES.len(), HIP_STAGES.len() * 3);
        for candidate in HIP_ENGINE_CANDIDATES {
            assert_eq!(candidate.status, VerificationStatus::Designed);
            assert_eq!(candidate.backend, Backend::Hip);
            assert_eq!(candidate.max_threads_per_group, LAUNCH_BOUNDS_THREADS);
            assert!(candidate.params.iter().any(|p| p.name() == "workgroup_x"));
            assert!(candidate.params.iter().any(|p| p.name() == "tile_rows"));
            let wave = candidate
                .params
                .iter()
                .find(|p| p.name() == "wave_size")
                .expect("candidate declares a wave size");
            let expected: u32 = if candidate.id.contains("wave32") { 32 } else { 64 };
            assert!(wave.accepts_u32(expected), "{}", candidate.id);
            assert!(!wave.accepts_u32(if expected == 32 { 64 } else { 32 }));
            assert!(candidate
                .params
                .iter()
                .any(|p| p.name() == "memory_strategy"));
            if candidate.id.contains("apu") {
                assert_eq!(candidate.max_shared_mem_bytes, 16 * 1024);
            } else {
                assert!(candidate.max_shared_mem_bytes >= 32 * 1024);
            }
        }
        assert!(candidate_bounds()[0].accepts_u32(64));
        assert!(!candidate_bounds()[0].accepts_u32(128));
    }

    #[test]
    fn kernel_plan_uses_the_real_block_shape_and_lds_footprint() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let modules = modules_for(
            &tmp,
            &dir,
            &[HipStage::RawDemosaic, HipStage::DevelopStage, HipStage::NrClarityDetail],
        );
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, device(true, 32), modules);
        let params = HipCandidateParams::default();

        let demosaic = host
            .plan_kernel(HipKernel::DemosaicBayer, params, 190, 97)
            .unwrap();
        assert_eq!(demosaic.block, [8, 8, 1]);
        assert_eq!(demosaic.grid, [24, 13, 1]); // ceil(190/8), ceil(97/8)
        assert_eq!(demosaic.shared_mem_bytes, 12 * 13 * 4); // tile[12][13]
        assert_eq!(demosaic.kernel, HipKernel::DemosaicBayer);

        let develop = host
            .plan_kernel(HipKernel::DevelopStage, params, 190, 97)
            .unwrap();
        assert_eq!(develop.block, [64, 1, 1]);
        assert_eq!(develop.grid, [288, 1, 1]); // ceil(18430 / 64)
        assert_eq!(develop.shared_mem_bytes, 0);

        let sharpen = host
            .plan_kernel(HipKernel::DetailSharpenHist, params, 190, 97)
            .unwrap();
        assert_eq!(sharpen.block, [64, 1, 1]);
        assert_eq!(sharpen.shared_mem_bytes, 4096);

        // The two separable detail blurs keep their own tile shapes.
        let blur_h = host
            .plan_kernel(HipKernel::DetailBlurH, params, 190, 97)
            .unwrap();
        assert_eq!(blur_h.block, [8, 8, 1]);
        assert_eq!(blur_h.shared_mem_bytes, 8 * 13 * 4); // tile[8][13]
        let blur_v = host
            .plan_kernel(HipKernel::DetailBlurV, params, 190, 97)
            .unwrap();
        assert_eq!(blur_v.block, [8, 8, 1]);
        assert_eq!(blur_v.shared_mem_bytes, 12 * 9 * 4); // tile[12][9]

        // A tile row count that does not divide the work-group is refused.
        let bad = HipCandidateParams {
            tile_rows: 12,
            ..params
        };
        assert!(host
            .plan_kernel(HipKernel::DemosaicBayer, bad, 190, 97)
            .is_err());
        // So is a tile row count that divides but produces a block the tile
        // indexing cannot handle (64/4 = 16 columns, tile is 8 wide).
        let wrong_shape = HipCandidateParams {
            tile_rows: 4,
            ..params
        };
        assert!(host
            .plan_kernel(HipKernel::DemosaicBayer, wrong_shape, 190, 97)
            .is_err());
    }

    #[test]
    fn device_snapshot_from_probe_derives_the_arch_from_the_gfx_token() {
        let device = HipHostDevice::from_probe(false, None, 64 * 1024, 1024, "gfx1100");
        assert_eq!(device.effective_wave(), Some(HipWave::Wave32));
        assert!(!device.integrated);
        assert_eq!(device.shared_budget(), 48 * 1024);

        let apu = HipHostDevice::from_probe(true, None, 16 * 1024, 256, "gfx1151");
        assert!(apu.arch.as_ref().is_some_and(|arch| arch.is_apu()));
        assert_eq!(apu.memory_strategy(), HipMemoryStrategy::ApuSharedMapped);

        // A marketing name with no gfx token yields no arch and no wave.
        let unknown = HipHostDevice::from_probe(false, None, 0, 0, "AMD Radeon RX 7900 XTX");
        assert_eq!(unknown.effective_wave(), None);
        assert_eq!(unknown.arch, None);
    }

    #[test]
    fn chain_plan_covers_raw_develop_denoise_sharpen_clarity() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let modules = modules_for(
            &tmp,
            &dir,
            &[HipStage::RawDemosaic, HipStage::DevelopStage, HipStage::NrClarityDetail],
        );
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, device(true, 32), modules);
        let params = HipCandidateParams::default();
        let chain = [
            HipChainStep::new(HipPipelineOp::RawDemosaic, params),
            HipChainStep::new(HipPipelineOp::Develop, params),
            HipChainStep::new(HipPipelineOp::Denoise, params),
            HipChainStep::new(HipPipelineOp::Sharpen, params),
            HipChainStep::new(HipPipelineOp::Clarity, params),
        ];
        let plan = host.plan_chain(&chain, 190, 97).unwrap();
        assert_eq!(plan.status, VerificationStatus::Compiled);
        assert_eq!(plan.wave, HipWave::Wave32);
        assert_eq!(plan.memory, HipMemoryStrategy::ApuSharedMapped);
        // The APU request is planned but executed as a staged copy.
        assert_eq!(plan.executed_memory, HipMemoryStrategy::DgpuDeviceLocal);
        assert!(plan.steps.iter().all(|step| step.memory.is_downgraded()));
        assert_eq!(plan.steps.len(), 1 + 1 + 2 + 3 + 4);
        assert!(plan.max_shared_mem_bytes >= 4096);

        let entries: Vec<&str> = plan.steps.iter().map(|step| step.entry).collect();
        assert_eq!(
            entries,
            vec![
                "demosaic_bayer_kernel",
                "develop_stage_kernel",
                "luma_plane_kernel",
                "luminance_nr_kernel",
                "detail_blur_h_kernel",
                "detail_blur_v_kernel",
                "detail_sharpen_hist_kernel",
                "clarity_luma8_kernel",
                "clarity_box_h_kernel",
                "clarity_box_v_kernel",
                "clarity_structure8_kernel",
            ]
        );
        // The demosaic step keeps its real 8x8 block; develop stays flat.
        assert_eq!(plan.steps[0].block, [8, 8, 1]);
        assert_eq!(plan.steps[1].block, [64, 1, 1]);

        // An empty chain is a typed refusal, never a fabricated plan.
        assert!(matches!(
            host.plan_chain(&[], 190, 97),
            Err(ComputeError::InvalidParameter(_))
        ));
        assert!(host.plan_chain(&chain, 0, 97).is_err());
    }

    #[test]
    fn chain_plan_honours_wave64_and_dgpu_memory_and_apu_lds_budget() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let modules = modules_for(
            &tmp,
            &dir,
            &[HipStage::RawDemosaic, HipStage::DevelopStage, HipStage::NrClarityDetail],
        );

        let dgpu = HipHostDevice {
            integrated: false,
            wave: Some(HipWave::Wave64),
            shared_mem_per_block: 64 * 1024,
            max_threads_per_block: 1024,
            arch: Some(HipGfxArch::parse("gfx90a")),
        };
        let host =
            HipEngineHost::with_modules(ExecutionMode::Strict, dgpu, modules.clone());
        let params = HipCandidateParams {
            wave: Some(HipWave::Wave64),
            memory: Some(HipMemoryStrategy::DgpuDeviceLocal),
            ..HipCandidateParams::default()
        };
        let chain = [
            HipChainStep::new(HipPipelineOp::RawDemosaic, params),
            HipChainStep::new(HipPipelineOp::Sharpen, params),
        ];
        let plan = host.plan_chain(&chain, 640, 480).unwrap();
        assert_eq!(plan.wave, HipWave::Wave64);
        assert_eq!(plan.memory, HipMemoryStrategy::DgpuDeviceLocal);
        assert_eq!(plan.executed_memory, HipMemoryStrategy::DgpuDeviceLocal);
        assert!(plan.steps.iter().all(|step| !step.memory.is_downgraded()));
        assert!(plan.steps.iter().all(|step| step.wave == HipWave::Wave64));

        // A tight APU LDS cap refuses the 4 KiB histogram tile.
        let small_apu = HipHostDevice {
            integrated: true,
            wave: Some(HipWave::Wave32),
            shared_mem_per_block: 2 * 1024,
            max_threads_per_block: 256,
            arch: Some(HipGfxArch::parse("gfx1103")),
        };
        let host = HipEngineHost::with_modules(ExecutionMode::Strict, small_apu, modules.clone());
        let ape = HipCandidateParams::default();
        let chain = [HipChainStep::new(HipPipelineOp::Sharpen, ape)];
        assert!(matches!(
            host.plan_chain(&chain, 64, 64),
            Err(ComputeError::BackendUnavailable(_))
        ));

        // Without any module evidence the chain is refused in strict mode.
        let empty = HipEngineHost::with_modules(
            ExecutionMode::Strict,
            HipHostDevice {
                integrated: false,
                wave: Some(HipWave::Wave64),
                shared_mem_per_block: 64 * 1024,
                max_threads_per_block: 1024,
                arch: None,
            },
            BTreeMap::new(),
        );
        assert!(matches!(
            empty.plan_chain(&chain, 64, 64),
            Err(ComputeError::BackendUnavailable(_))
        ));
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
        assert!(candidate
            .record_inference(RyzenAiInferenceEvidence {
                model: "empty".into(),
                device: "NPU".into(),
                output_bytes: 0,
            })
            .is_err());
        assert_eq!(candidate.status(), VerificationStatus::Unverified);

        candidate
            .record_inference(RyzenAiInferenceEvidence {
                model: "candidate.onnx".into(),
                device: "NPU".into(),
                output_bytes: 64,
            })
            .unwrap();
        assert_eq!(candidate.status(), VerificationStatus::DeviceOk);
    }
}
