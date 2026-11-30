//! Intel Level Zero host scheduling for the RAW / develop / NR-clarity-detail
//! OpenCL C kernels under `crates/engine/native/intel/`.
//!
//! Wired into the engine as `pub mod intel_ze_host;` in `lib.rs`.
//!
//! This is the **host-side scheduler plus its hand-off to the real executor**.
//! The `ze_loader` symbol table, module/kernel command-list machinery and USM
//! allocation live in `aurora_portrait::sycl_openvino_backend`; that module
//! exposes [`execute_stage_launch`], a by-value launch descriptor. This module
//! adds the engine-specific SPIR-V/ZEBIN discovery, manifest attestation,
//! subgroup / SLM / USM policy, the exact argument layout of each engine kernel,
//! and [`IntelZeEngineHost::execute`], which turns a plan plus caller buffers
//! into that descriptor.
//!
//! ## Evidence ladder
//!
//! The `.cl` sources say `IMPLEMENTED (SPIR-V/ZEBIN compilation pending local
//! ocloc)`. They are embedded for ABI checks only. No compiled image is bundled.
//! In `ExecutionMode::Strict` a missing or unattested image is a typed
//! `ComputeError::BackendUnavailable` — never a simulated GPU success and never
//! a CPU result relabelled as SYCL. A [`IntelStageRun`] with
//! `VerificationStatus::DeviceOk` exists only after a real Level Zero launch
//! completed and the readback event was signalled.
//!
//! ## Intel Arc / Xe2 / iGPU differences
//!
//! Family labels are advisory (see `IntelDeviceClass` in the portrait crate).
//! The policies that matter are driven by what the driver actually reports:
//! the subgroup bit mask (SIMD8/16/32), `maxSharedLocalMemory` and the
//! work-group limits from `zeDeviceGetComputeProperties`, and the
//! `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED` flag that selects USM shared memory.
//! An iGPU therefore gets shared USM and a lower SLM ceiling, Xe2 can be asked
//! for SIMD32 when its mask says so, and nothing is inferred from a name.
//!
//! ## OpenVINO C API 2.x
//!
//! OpenVINO 2.x exports the `ov_*` C API (`ov_core_create`,
//! `ov_core_compile_model`, `ov_compiled_model_create_infer_request`,
//! `ov_infer_request_infer`, ...). The legacy 1.x `ie_*` / `ie_create` names
//! are a different ABI and are deliberately rejected. Device enumeration
//! (`ov_core_get_available_devices`) proves only that a device is listed; it
//! does **not** prove that a model compiled or that an inference ran. The
//! [`OpenVinoModelRunner`] below records each stage separately and produces a
//! receipt only after an actual `ov_infer_request_infer` completed on the
//! requested device and the output tensor was read back.

use std::collections::BTreeMap;
#[cfg(any(windows, target_os = "linux"))]
use std::ffi::{c_char, c_void};
use std::fs;
use std::path::{Path, PathBuf};

use aurora_portrait::autotune::{CandidateSpec, ExecutionMode, ParamBound, VerificationStatus};
use aurora_portrait::compute_backend::ComputeError;
use aurora_portrait::device::{Backend, Precision};
use aurora_portrait::sycl_openvino_backend::{
    execute_stage_launch, IntelCapabilities, IntelDeviceClass, ZeStageArg, ZeStageLaunch,
};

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

    /// `reqd_work_group_size` declared by the kernel that `entry()` names.
    ///
    /// The attribute is part of the compiled kernel: a launch with any other
    /// work-group shape is rejected by the driver, so the scheduler derives the
    /// launch geometry from this table instead of from an AutoTune preference.
    pub const fn required_group_size(self) -> [u32; 3] {
        match self {
            // `__attribute__((reqd_work_group_size(8, 8, 1)))`.
            Self::RawDemosaic => [8, 8, 1],
            // `__attribute__((reqd_work_group_size(256, 1, 1)))`.
            Self::DevelopStage => [256, 1, 1],
            // `__attribute__((reqd_work_group_size(DETAIL_TILE, DETAIL_TILE, 1)))`.
            Self::NrClarityDetail => [16, 16, 1],
        }
    }

    /// Static `__local` bytes the scheduled kernel reserves per work-group.
    ///
    /// Only `detail_sharpen_hist` uses SLM: a 20x20 f32 luma tile, a 20x16 f32
    /// horizontally blurred store and 1024 u32 histogram bins.
    pub const fn static_slm_bytes(self) -> u32 {
        match self {
            Self::RawDemosaic | Self::DevelopStage => 0,
            Self::NrClarityDetail => 20 * 20 * 4 + 20 * 16 * 4 + HISTOGRAM_BINS as u32 * 4,
        }
    }

    /// Work-group count for a `width` x `height` frame, following each kernel's
    /// dispatch rule from its own header comment.
    pub fn group_count(self, width: u32, height: u32) -> [u32; 3] {
        let width = width.max(1);
        let height = height.max(1);
        match self {
            Self::RawDemosaic => [
                width.div_ceil(8),
                height.div_ceil(8),
                1,
            ],
            // `develop_stage` is one-dimensional over the pixel count.
            Self::DevelopStage => {
                let pixels = u64::from(width) * u64::from(height);
                let groups = pixels.div_ceil(256).min(u64::from(u32::MAX)) as u32;
                [groups.max(1), 1, 1]
            }
            Self::NrClarityDetail => [
                width.div_ceil(16),
                height.div_ceil(16),
                1,
            ],
        }
    }

    /// Every kernel entry the stage's module declares, in dispatch order.
    ///
    /// `entry()` is the one the per-module manifest attests today. The other
    /// entries of the `nr_clarity_detail` module — the luminance/chroma noise
    /// reduction, the clarity passes and the histogram producer — share that
    /// loaded module and are launched by the same executor; they are listed here
    /// so a multi-entry manifest can schedule them without a second image.
    pub fn module_entries(self) -> &'static [&'static str] {
        match self {
            Self::RawDemosaic => &["demosaic_bayer"],
            Self::DevelopStage => &["develop_stage"],
            Self::NrClarityDetail => &[
                "nr_luma_pad",
                "nr_luma_apply",
                "nr_color_encode",
                "nr_color_h",
                "nr_color_v",
                "clarity_box_h",
                "clarity_box_v",
                "clarity_structure8",
                "detail_sharpen_hist",
            ],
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

/// Histogram bins produced by `detail_sharpen_hist`: [0,256) red, [256,512)
/// green, [512,768) blue, [768,1024) luma. Must stay equal to `HIST_BINS` in
/// `native/intel/nr_clarity_detail.cl`.
pub const HISTOGRAM_BINS: usize = 1024;

/// Module container format. `zeModuleCreate` consumes native ZEBIN directly
/// and JITs portable SPIR-V; the two are not interchangeable. OpenCL C source
/// is recognised so a stray `.cl` is reported as unloadable rather than
/// mistaken for a compiled module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelModuleFormat {
    Spirv,
    Zebin,
    OpenClC,
}

impl IntelModuleFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Spirv => "spv",
            Self::Zebin => "zebin",
            Self::OpenClC => "cl",
        }
    }

    /// Level Zero loads IL (SPIR-V) or native (ZEBIN) images only. OpenCL C
    /// must be compiled by `ocloc` (or `icpx` + `llvm-spirv`) first.
    pub const fn is_loadable(self) -> bool {
        !matches!(self, Self::OpenClC)
    }

    /// `ze_module_format_t` from `level_zero/ze_api.h`. Zero marks a source
    /// file that is never handed to `zeModuleCreate`.
    pub const fn ze_format(self) -> u32 {
        match self {
            Self::Spirv => 2,  // ZE_MODULE_FORMAT_IL_SPIRV
            Self::Zebin => 1,  // ZE_MODULE_FORMAT_NATIVE
            Self::OpenClC => 0,
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|ext| ext.to_str())? {
            "spv" | "spirv" => Some(Self::Spirv),
            "zebin" | "bin" => Some(Self::Zebin),
            "cl" => Some(Self::OpenClC),
            _ => None,
        }
    }
}

/// Subgroup width selected for a launch. SIMD8 and SIMD16 are the widths the
/// engine `.cl` sources were written for; SIMD32 is reported by Xe2-class masks
/// and is selectable only when the driver mask really contains bit 32, never as
/// an automatic default for these kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelSubgroup {
    Simd8,
    Simd16,
    Simd32,
}

impl IntelSubgroup {
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Simd8 => 8,
            Self::Simd16 => 16,
            Self::Simd32 => 32,
        }
    }

    /// `subgroup_sizes` is a bit mask indexed by lane count. A zero mask means
    /// the driver reported no usable subgroup information.
    pub fn supported(self, mask: u64) -> bool {
        let lanes = self.lanes();
        lanes > 0 && lanes < 64 && mask & (1u64 << lanes) != 0
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simd8 => "simd8",
            Self::Simd16 => "simd16",
            Self::Simd32 => "simd32",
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

/// GPU generation a ZEBIN image was compiled for. ZEBIN is native machine code,
/// so an image built for one Xe generation does not load on another. SPIR-V is
/// portable and is never checked against this table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelArch {
    /// Xe-HPG discrete (DG2 / Arc A-series), `ocloc -device dg2`.
    XeHpgArc,
    /// Xe2 (Battlemage `bmg`, Lunar Lake `lnl`).
    Xe2,
    /// Xe-LPG (Meteor Lake / Arrow Lake `mtl`, `arl`).
    XeLpg,
    /// Gen12 LP (Tiger Lake / Alder Lake / Raptor Lake `tgl`, `adl`, `rkl`).
    Gen12Lp,
    /// `spir64` / generic SPIR-V, portable across all of the above.
    Generic,
    /// Not reported or not recognised; never treated as a mismatch.
    Unknown,
}

impl IntelArch {
    /// Map a `device=` manifest token or an `ocloc -device` target.
    pub fn from_manifest_tag(tag: &str) -> Self {
        match tag.trim().to_ascii_lowercase().as_str() {
            "dg2" | "acm" | "arc" => Self::XeHpgArc,
            "bmg" | "lnl" | "xe2" => Self::Xe2,
            "mtl" | "arl" | "xe-lpg" | "xelp" => Self::XeLpg,
            "tgl" | "adl" | "rkl" | "gen12" | "gen12lp" => Self::Gen12Lp,
            "spir64" | "spirv" | "generic" => Self::Generic,
            _ => Self::Unknown,
        }
    }

    fn from_device_class(class: IntelDeviceClass) -> Self {
        match class {
            IntelDeviceClass::Arc => Self::XeHpgArc,
            IntelDeviceClass::Xe2 => Self::Xe2,
            IntelDeviceClass::CoreUltra => Self::XeLpg,
            IntelDeviceClass::IrisXe => Self::Gen12Lp,
            // UHD is Gen9/Gen12 mixed and the class is advisory: do not claim a
            // generation that the id table did not establish.
            IntelDeviceClass::Uhd | IntelDeviceClass::Unknown => Self::Unknown,
        }
    }
}

/// Capabilities required to choose a subgroup / SLM / USM policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntelHostDevice {
    pub integrated: bool,
    pub subgroup_sizes: u64,
    pub local_mem_bytes: u32,
    pub max_work_group_size: [u32; 3],
    pub xmx_slices: u32,
    /// Generation used to reject a ZEBIN built for a different GPU family.
    pub arch: IntelArch,
}

impl IntelHostDevice {
    /// Snapshot from the portrait crate's real Level Zero probe, so the policy
    /// is always derived from driver-reported values.
    pub fn from_capabilities(capabilities: &IntelCapabilities) -> Self {
        Self {
            integrated: capabilities.integrated,
            subgroup_sizes: capabilities.subgroup_sizes,
            local_mem_bytes: u32::try_from(capabilities.local_mem_size)
                .unwrap_or(u32::MAX),
            max_work_group_size: capabilities.max_work_group_size,
            xmx_slices: capabilities.xmx_slices,
            arch: IntelArch::from_device_class(capabilities.device_class),
        }
    }

    pub fn memory_strategy(&self) -> IntelMemoryStrategy {
        IntelMemoryStrategy::for_integrated(self.integrated)
    }

    /// Conservative SLM budget: integrated graphics shares its physical memory
    /// and gets a lower ceiling than Arc / Xe2 discrete parts, and the reported
    /// device SLM size is never exceeded.
    pub fn slm_budget(&self) -> u32 {
        let class_budget = if self.integrated { 16 * 1024 } else { 64 * 1024 };
        if self.local_mem_bytes == 0 {
            // The driver did not report an SLM size; keep the class ceiling and
            // let the kernel's static SLM decide. A launch that really exceeds
            // the device limit fails in `zeKernelSetGroupSize`, never silently.
            class_budget
        } else {
            class_budget.min(self.local_mem_bytes)
        }
    }

    pub fn choose_subgroup(&self, requested: IntelSubgroup) -> Result<IntelSubgroup, ComputeError> {
        if requested.supported(self.subgroup_sizes) {
            return Ok(requested);
        }
        // SIMD16 first: it is the width both Gen12 LP and Xe-HPG/Xe2 report and
        // the one the 16-wide tile kernels are written against. SIMD32 is never
        // chosen implicitly.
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
            IntelModuleFormat::OpenClC => false,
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
        if !format.is_loadable() {
            return Err(ComputeError::BackendUnavailable(
                "Intel OpenCL C source is not a loadable Level Zero module; compile it with ocloc to SPIR-V or ZEBIN",
            ));
        }
        let bytes = fs::read(path).map_err(|_| {
            ComputeError::BackendUnavailable("Intel module image is not readable")
        })?;
        let valid = match format {
            IntelModuleFormat::Spirv => bytes.len() >= 20 && bytes.starts_with(&[0x03, 0x02, 0x23, 0x07]),
            IntelModuleFormat::Zebin => bytes.starts_with(&[0x7f, b'E', b'L', b'F']),
            IntelModuleFormat::OpenClC => false,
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
                path.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| {
                        name.starts_with(stem)
                            && IntelModuleFormat::from_path(path)
                                .is_some_and(IntelModuleFormat::is_loadable)
                    })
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

/// Ready-to-submit launch description. Candidate parameters, the kernel's
/// pinned work-group shape, format, SLM and USM strategy are all concrete; no
/// value is silently replaced later.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelLaunchPlan {
    pub stage: IntelStage,
    pub module: PathBuf,
    pub format: IntelModuleFormat,
    pub ze_format: u32,
    pub abi: String,
    pub entry: &'static str,
    /// AutoTune preference recorded from the request. The kernel's
    /// `reqd_work_group_size` pins the shape actually launched, in `group_size`.
    pub workgroup_x: u32,
    pub tile_rows: u32,
    pub subgroup: IntelSubgroup,
    pub memory: IntelMemoryStrategy,
    /// Work-group shape the compiled kernel requires.
    pub group_size: [u32; 3],
    /// Work-group count (`ze_group_count_t`).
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

    /// Prepare a launch for the real Level Zero executor.
    ///
    /// The work-group shape comes from the kernel's `reqd_work_group_size`
    /// attribute ([`IntelStage::required_group_size`]); the AutoTune parameters
    /// are checked for coherence and recorded, but they cannot override a shape
    /// the compiled kernel pins. [`Self::execute`] turns the plan plus caller
    /// buffers into the executor descriptor.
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
        // A ZEBIN is native machine code. When both the manifest's build target
        // and the detected generation are known, they must agree; a SPIR-V
        // image is portable and is never rejected on this basis.
        if module.format == IntelModuleFormat::Zebin {
            let declared = module
                .manifest
                .device
                .as_deref()
                .map(IntelArch::from_manifest_tag)
                .unwrap_or(IntelArch::Unknown);
            if !matches!(declared, IntelArch::Unknown | IntelArch::Generic)
                && self.device.arch != IntelArch::Unknown
                && declared != self.device.arch
            {
                return Err(ComputeError::BackendUnavailable(
                    "Intel ZEBIN image was built for a different GPU generation; rebuild it with ocloc for this device",
                ));
            }
        }
        let subgroup = self.device.choose_subgroup(params.subgroup)?;
        if params.workgroup_x % subgroup.lanes() != 0 {
            return Err(ComputeError::InvalidParameter(
                "workgroup_x is not a multiple of the selected SIMD width",
            ));
        }
        // A zero limit means the driver did not report compute properties;
        // nothing is claimed about a shape that cannot be checked.
        if (self.device.max_work_group_size[0] != 0
            && params.workgroup_x > self.device.max_work_group_size[0])
            || (self.device.max_work_group_size[1] != 0
                && params.tile_rows.max(1) > self.device.max_work_group_size[1])
        {
            return Err(ComputeError::BackendUnavailable(
                "Intel work-group shape exceeds the reported device limit",
            ));
        }
        // The launch shape is the one the compiled kernel pins.
        let group_size = stage.required_group_size();
        for (axis, declared) in group_size.iter().enumerate() {
            let limit = self.device.max_work_group_size[axis];
            if limit != 0 && *declared > limit {
                return Err(ComputeError::BackendUnavailable(
                    "Intel kernel's required work-group exceeds the device limit",
                ));
            }
        }
        let slm = stage.static_slm_bytes();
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
            group_size,
            grid: stage.group_count(width, height),
            slm_bytes: slm,
            status: VerificationStatus::Compiled,
        })
    }

    /// Exact argument layout of the stage's scheduled kernel, in declaration
    /// order. Sizes are derived from the frame and the kernel's documented
    /// plane types, and overflow is a typed error rather than a wraparound.
    pub fn argument_layout(
        &self,
        stage: IntelStage,
        width: u32,
        height: u32,
    ) -> Result<Vec<IntelStageArgSpec>, ComputeError> {
        stage_argument_layout(stage, width, height)
    }

    /// Execute one engine stage through the real Level Zero executor.
    ///
    /// `args` must match [`Self::argument_layout`] exactly: buffer kinds, byte
    /// counts and order. Scalar blocks are also decoded into the typed
    /// parameter structs of the kernel and checked against the dispatch frame
    /// by [`validate_stage_arguments`], because `params.size` and `count`
    /// become device-side indices rather than opaque payload. On success the
    /// returned [`IntelStageRun`] is `VerificationStatus::DeviceOk` and carries
    /// the copied-back output buffers. Without a driver, an unattested image or
    /// a rejected launch this returns a typed `ComputeError` and produces no
    /// receipt.
    pub fn execute(
        &self,
        stage: IntelStage,
        params: IntelCandidateParams,
        width: u32,
        height: u32,
        mut args: Vec<IntelStageArg>,
    ) -> Result<IntelStageRun, ComputeError> {
        let plan = self.plan(stage, params, width, height)?;
        let layout = stage_argument_layout(stage, width, height)?;
        validate_stage_arguments(stage, width, height, &args)?;
        // `develop_stage` guards every `src[index]`/`dst[index]` with `count`.
        // The host owns that value: overwrite whatever the caller supplied with
        // the frame-derived pixel count so a stale or hostile scalar can never
        // widen the kernel's index range.
        if stage == IntelStage::DevelopStage {
            let count = develop_pixel_count(width, height)?;
            match args.get_mut(2) {
                Some(IntelStageArg::Scalar(bytes)) => *bytes = count.to_ne_bytes().to_vec(),
                _ => {
                    return Err(ComputeError::InvalidParameter(
                        "Intel develop_stage argument 2 must be the by-value pixel count",
                    ))
                }
            }
        }
        let module = fs::read(&plan.module).map_err(|_| {
            ComputeError::BackendUnavailable("Intel engine module image is not readable")
        })?;
        let launch = ZeStageLaunch {
            entry: plan.entry,
            format: plan.ze_format,
            module,
            group_size: plan.group_size,
            group_count: plan.grid,
            slm_bytes: plan.slm_bytes,
            args: args
                .iter()
                .zip(layout.iter())
                .map(|(arg, spec)| match (arg, spec) {
                    (IntelStageArg::Input(bytes), _) => ZeStageArg::Input(bytes.clone()),
                    (IntelStageArg::Scalar(bytes), _) => ZeStageArg::Scalar(bytes.clone()),
                    (IntelStageArg::Output(bytes), IntelStageArgSpec::OutputZeroed(_)) => {
                        ZeStageArg::OutputZeroed(*bytes)
                    }
                    (IntelStageArg::Output(bytes), _) => ZeStageArg::Output(*bytes),
                })
                .collect(),
            shared_memory: plan.memory == IntelMemoryStrategy::UsmShared,
        };
        let result = execute_stage_launch(&launch)?;
        Ok(IntelStageRun {
            stage,
            entry: plan.entry,
            group_size: plan.group_size,
            group_count: plan.grid,
            slm_bytes: plan.slm_bytes,
            memory: plan.memory,
            usm_shared: result.device.shared_memory,
            outputs: result.outputs,
            status: VerificationStatus::DeviceOk,
        })
    }
}

/// One argument of an engine-stage kernel, in declaration order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntelStageArg {
    Input(Vec<u8>),
    Output(usize),
    Scalar(Vec<u8>),
}

/// Expected kind and byte size of one kernel argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelStageArgSpec {
    Input(usize),
    Output(usize),
    /// Output that must start zeroed on the device: an atomic accumulator such
    /// as `detail_sharpen_hist`'s histogram.
    OutputZeroed(usize),
    Scalar(usize),
}

/// Result of a stage launch that actually completed on the GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelStageRun {
    pub stage: IntelStage,
    pub entry: &'static str,
    pub group_size: [u32; 3],
    pub group_count: [u32; 3],
    pub slm_bytes: u32,
    pub memory: IntelMemoryStrategy,
    /// USM strategy the executor used; `false` when a shared request had to
    /// fall back to device memory.
    pub usm_shared: bool,
    /// Output buffers in argument order.
    pub outputs: Vec<Vec<u8>>,
    pub status: VerificationStatus,
}

/// Argument layout of each engine kernel, from its `.cl` signature:
///
/// * `demosaic_bayer(bayer f32[w*h], rgba_out float4[w*h], DemosaicParams 16)`
/// * `develop_stage(src float4[n], dst uint[n], uint count, DevelopParams 48)`
/// * `detail_sharpen_hist(src uchar4[w*h], dst uchar4[w*h], uint hist[1024], DetailParams 16)`
pub fn stage_argument_layout(
    stage: IntelStage,
    width: u32,
    height: u32,
) -> Result<Vec<IntelStageArgSpec>, ComputeError> {
    if width == 0 || height == 0 {
        return Err(ComputeError::InvalidParameter(
            "Intel stage dimensions must be non-zero",
        ));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(ComputeError::InvalidParameter("Intel stage dimensions overflow"))?;
    let bytes = |per_pixel: usize| {
        pixels
            .checked_mul(per_pixel)
            .ok_or(ComputeError::InvalidParameter("Intel stage buffer size overflows"))
    };
    Ok(match stage {
        IntelStage::RawDemosaic => vec![
            IntelStageArgSpec::Input(bytes(4)?),
            IntelStageArgSpec::Output(bytes(16)?),
            IntelStageArgSpec::Scalar(stage.uniform_bytes()),
        ],
        IntelStage::DevelopStage => vec![
            IntelStageArgSpec::Input(bytes(16)?),
            IntelStageArgSpec::Output(bytes(4)?),
            // `const uint count`: the pixel count as a 4-byte by-value argument.
            IntelStageArgSpec::Scalar(4),
            IntelStageArgSpec::Scalar(stage.uniform_bytes()),
        ],
        IntelStage::NrClarityDetail => vec![
            IntelStageArgSpec::Input(bytes(4)?),
            IntelStageArgSpec::Output(bytes(4)?),
            // `detail_sharpen_hist` atomically accumulates into `hist`, so the
            // device buffer must be zeroed before the launch.
            IntelStageArgSpec::OutputZeroed(HISTOGRAM_BINS * 4),
            IntelStageArgSpec::Scalar(stage.uniform_bytes()),
        ],
    })
}

// ---------------------------------------------------------------------------
// Typed by-value parameter blocks
// ---------------------------------------------------------------------------
//
// Each `.cl` kernel receives its parameters by value and the byte layout is
// pinned by a `_Static_assert` in the source. The kernels do not treat these
// bytes as opaque payload: `params.size` becomes the row pitch and the bounds
// guard, and `develop_stage` bounds every access by `count`. A caller-supplied
// `size`/`count` that disagrees with the dispatch frame is therefore an
// out-of-bounds access on the device, not a cosmetic mistake. The structs below
// mirror the kernels field for field; [`validate_stage_arguments`] decodes the
// `Scalar` slots into them and rejects anything that disagrees with the frame.

/// `DemosaicParams` from `raw_demosaic.cl` (16 bytes):
/// `uint2 size; uint pattern; uint _pad;`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntelDemosaicParams {
    /// `.x` of `uint2 size`: the frame width the kernel indexes with.
    pub width: u32,
    /// `.y` of `uint2 size`: the frame height the kernel indexes with.
    pub height: u32,
    /// `CfaPattern::as_u32()`: 0 RGGB, 1 BGGR, 2 GRBG, 3 GBRG.
    pub pattern: u32,
    /// Explicit padding; must stay zero.
    pub reserved: u32,
}

impl IntelDemosaicParams {
    pub const BYTES: usize = 16;
    pub const MAX_PATTERN: u32 = 3;

    /// The only constructor that reaches the GPU: the frame comes from the
    /// launch, never from a hand-written byte block.
    pub fn new(width: u32, height: u32, pattern: u32) -> Result<Self, ComputeError> {
        let params = Self {
            width,
            height,
            pattern,
            reserved: 0,
        };
        params.validate()?;
        Ok(params)
    }

    fn validate(&self) -> Result<(), ComputeError> {
        if self.reserved != 0 {
            return Err(ComputeError::InvalidParameter(
                "Intel DemosaicParams reserved field must be zero",
            ));
        }
        if self.pattern > Self::MAX_PATTERN {
            return Err(ComputeError::InvalidParameter(
                "Intel DemosaicParams pattern must be 0..=3",
            ));
        }
        frame_fits_i32_index(self.width, self.height)
    }

    fn validate_for_frame(&self, width: u32, height: u32) -> Result<(), ComputeError> {
        self.validate()?;
        if self.width != width || self.height != height {
            return Err(ComputeError::InvalidParameter(
                "Intel DemosaicParams size does not match the dispatch frame",
            ));
        }
        Ok(())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ComputeError> {
        if bytes.len() != Self::BYTES {
            return Err(ComputeError::InvalidParameter(
                "Intel DemosaicParams block is not 16 bytes",
            ));
        }
        Ok(Self {
            width: scalar_u32(bytes, 0)?,
            height: scalar_u32(bytes, 4)?,
            pattern: scalar_u32(bytes, 8)?,
            reserved: scalar_u32(bytes, 12)?,
        })
    }

    pub fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        for value in [self.width, self.height, self.pattern, self.reserved] {
            out.extend_from_slice(&value.to_ne_bytes());
        }
        out
    }
}

/// `DevelopParams` from `develop_stage.cl` (48 bytes):
/// `float4 wb; float exposure; float highlights; float shadows; float contrast;
/// float saturation; float _pad0.._pad2;`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntelDevelopParams {
    /// RGB white-balance gains; `.w` is unused.
    pub wb: [f32; 4],
    /// Linear multiplier, i.e. `2^EV`.
    pub exposure: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub contrast: f32,
    pub saturation: f32,
    /// Reserved, must stay zero.
    pub reserved: [f32; 3],
}

impl IntelDevelopParams {
    pub const BYTES: usize = 48;

    pub fn new(
        wb: [f32; 4],
        exposure: f32,
        highlights: f32,
        shadows: f32,
        contrast: f32,
        saturation: f32,
    ) -> Result<Self, ComputeError> {
        let params = Self {
            wb,
            exposure,
            highlights,
            shadows,
            contrast,
            saturation,
            reserved: [0.0; 3],
        };
        params.validate()?;
        Ok(params)
    }

    fn validate(&self) -> Result<(), ComputeError> {
        let finite = self
            .wb
            .iter()
            .copied()
            .chain([
                self.exposure,
                self.highlights,
                self.shadows,
                self.contrast,
                self.saturation,
            ])
            .all(f32::is_finite);
        if !finite {
            return Err(ComputeError::InvalidParameter(
                "Intel DevelopParams fields must be finite",
            ));
        }
        if self.reserved.iter().any(|value| value.to_bits() != 0) {
            return Err(ComputeError::InvalidParameter(
                "Intel DevelopParams reserved fields must be zero",
            ));
        }
        Ok(())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ComputeError> {
        if bytes.len() != Self::BYTES {
            return Err(ComputeError::InvalidParameter(
                "Intel DevelopParams block is not 48 bytes",
            ));
        }
        let mut wb = [0.0f32; 4];
        for (index, value) in wb.iter_mut().enumerate() {
            *value = scalar_f32(bytes, index * 4)?;
        }
        let params = Self {
            wb,
            exposure: scalar_f32(bytes, 16)?,
            highlights: scalar_f32(bytes, 20)?,
            shadows: scalar_f32(bytes, 24)?,
            contrast: scalar_f32(bytes, 28)?,
            saturation: scalar_f32(bytes, 32)?,
            reserved: [
                scalar_f32(bytes, 36)?,
                scalar_f32(bytes, 40)?,
                scalar_f32(bytes, 44)?,
            ],
        };
        params.validate()?;
        Ok(params)
    }

    pub fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        for value in self
            .wb
            .iter()
            .copied()
            .chain([
                self.exposure,
                self.highlights,
                self.shadows,
                self.contrast,
                self.saturation,
            ])
            .chain(self.reserved)
        {
            out.extend_from_slice(&value.to_ne_bytes());
        }
        out
    }
}

/// `DetailParams` from `nr_clarity_detail.cl` (16 bytes):
/// `uint2 size; float amount; float _pad;`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntelDetailParams {
    /// `.x` of `uint2 size`: the frame width the kernel indexes with.
    pub width: u32,
    /// `.y` of `uint2 size`: the frame height the kernel indexes with.
    pub height: u32,
    /// Sharpen gain; 0 disables the boost (identity).
    pub amount: f32,
    /// Reserved, must stay zero.
    pub reserved: u32,
}

impl IntelDetailParams {
    pub const BYTES: usize = 16;

    pub fn new(width: u32, height: u32, amount: f32) -> Result<Self, ComputeError> {
        let params = Self {
            width,
            height,
            amount,
            reserved: 0,
        };
        params.validate()?;
        Ok(params)
    }

    fn validate(&self) -> Result<(), ComputeError> {
        if self.reserved != 0 {
            return Err(ComputeError::InvalidParameter(
                "Intel DetailParams reserved field must be zero",
            ));
        }
        if !self.amount.is_finite() {
            return Err(ComputeError::InvalidParameter(
                "Intel DetailParams amount must be finite",
            ));
        }
        frame_fits_i32_index(self.width, self.height)
    }

    fn validate_for_frame(&self, width: u32, height: u32) -> Result<(), ComputeError> {
        self.validate()?;
        if self.width != width || self.height != height {
            return Err(ComputeError::InvalidParameter(
                "Intel DetailParams size does not match the dispatch frame",
            ));
        }
        Ok(())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ComputeError> {
        if bytes.len() != Self::BYTES {
            return Err(ComputeError::InvalidParameter(
                "Intel DetailParams block is not 16 bytes",
            ));
        }
        Ok(Self {
            width: scalar_u32(bytes, 0)?,
            height: scalar_u32(bytes, 4)?,
            amount: scalar_f32(bytes, 8)?,
            reserved: scalar_u32(bytes, 12)?,
        })
    }

    pub fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        out.extend_from_slice(&self.width.to_ne_bytes());
        out.extend_from_slice(&self.height.to_ne_bytes());
        out.extend_from_slice(&self.amount.to_ne_bytes());
        out.extend_from_slice(&self.reserved.to_ne_bytes());
        out
    }
}

const _: () = {
    assert!(std::mem::size_of::<IntelDemosaicParams>() == IntelDemosaicParams::BYTES);
    assert!(std::mem::size_of::<IntelDevelopParams>() == IntelDevelopParams::BYTES);
    assert!(std::mem::size_of::<IntelDetailParams>() == IntelDetailParams::BYTES);
    // The typed blocks and the per-stage layout table must agree; a mismatch
    // would let `stage_argument_layout` accept a different size than the one
    // decoded here.
    assert!(IntelStage::RawDemosaic.uniform_bytes() == IntelDemosaicParams::BYTES);
    assert!(IntelStage::DevelopStage.uniform_bytes() == IntelDevelopParams::BYTES);
    assert!(IntelStage::NrClarityDetail.uniform_bytes() == IntelDetailParams::BYTES);
};

fn scalar_u32(bytes: &[u8], offset: usize) -> Result<u32, ComputeError> {
    let slice = bytes.get(offset..offset + 4).ok_or(ComputeError::InvalidParameter(
        "Intel scalar parameter block is shorter than its kernel struct",
    ))?;
    let array: [u8; 4] = slice.try_into().map_err(|_| {
        ComputeError::InvalidParameter("Intel scalar parameter block is malformed")
    })?;
    Ok(u32::from_ne_bytes(array))
}

fn scalar_f32(bytes: &[u8], offset: usize) -> Result<f32, ComputeError> {
    scalar_u32(bytes, offset).map(f32::from_bits)
}

/// The `demosaic_bayer` and `detail_sharpen_hist` kernels form their pixel
/// index as a 32-bit `int` (`y * w + x`), so the frame itself must fit one.
fn frame_fits_i32_index(width: u32, height: u32) -> Result<(), ComputeError> {
    if width == 0 || height == 0 {
        return Err(ComputeError::InvalidParameter(
            "Intel stage frame dimensions must be non-zero",
        ));
    }
    if i64::from(width) * i64::from(height) > i64::from(i32::MAX) {
        return Err(ComputeError::InvalidParameter(
            "Intel stage frame does not fit the kernel's 32-bit pixel index",
        ));
    }
    Ok(())
}

/// The `develop_stage` pixel count; it is a `uint` in the kernel and guards
/// every access.
fn develop_pixel_count(width: u32, height: u32) -> Result<u32, ComputeError> {
    u32::try_from(u64::from(width) * u64::from(height)).map_err(|_| {
        ComputeError::InvalidParameter(
            "Intel develop_stage pixel count exceeds the kernel's 32-bit index",
        )
    })
}

/// Full argument check for [`IntelZeEngineHost::execute`]: layout (kinds and
/// byte sizes) plus the numeric contract of every by-value scalar block.
///
/// A scalar block is not accepted merely because its length matches. `size`
/// must equal the dispatch frame, `pattern` must be a real CFA phase,
/// reserved fields must be zero and `develop_stage`'s `count` must equal
/// `width * height`. Anything else is a device-side out-of-bounds risk and is
/// refused before any driver work.
pub fn validate_stage_arguments(
    stage: IntelStage,
    width: u32,
    height: u32,
    args: &[IntelStageArg],
) -> Result<(), ComputeError> {
    let layout = stage_argument_layout(stage, width, height)?;
    validate_stage_args(&layout, args)?;
    match stage {
        IntelStage::RawDemosaic => {
            IntelDemosaicParams::from_bytes(scalar_argument(args, 2)?)?
                .validate_for_frame(width, height)?;
        }
        IntelStage::DevelopStage => {
            let count = scalar_u32(scalar_argument(args, 2)?, 0)?;
            if count != develop_pixel_count(width, height)? {
                return Err(ComputeError::InvalidParameter(
                    "Intel develop_stage count does not match the dispatch frame",
                ));
            }
            IntelDevelopParams::from_bytes(scalar_argument(args, 3)?)?;
        }
        IntelStage::NrClarityDetail => {
            IntelDetailParams::from_bytes(scalar_argument(args, 3)?)?
                .validate_for_frame(width, height)?;
        }
    }
    Ok(())
}

/// The `Scalar` bytes at `index`, after [`validate_stage_args`] has confirmed
/// the kind and length.
fn scalar_argument(args: &[IntelStageArg], index: usize) -> Result<&[u8], ComputeError> {
    match args.get(index) {
        Some(IntelStageArg::Scalar(bytes)) => Ok(bytes),
        _ => Err(ComputeError::InvalidParameter(
            "Intel stage scalar argument is missing",
        )),
    }
}

/// Reject an argument list that does not match the kernel's layout. Runs before
/// any driver work. This checks kinds and byte sizes only; the numeric contract
/// of the scalar blocks lives in [`validate_stage_arguments`], which
/// [`IntelZeEngineHost::execute`] calls.
pub fn validate_stage_args(
    layout: &[IntelStageArgSpec],
    args: &[IntelStageArg],
) -> Result<(), ComputeError> {
    if layout.len() != args.len() {
        return Err(ComputeError::InvalidParameter(
            "Intel stage argument count does not match its kernel layout",
        ));
    }
    for (spec, arg) in layout.iter().zip(args) {
        let matches = match (spec, arg) {
            (IntelStageArgSpec::Input(expected), IntelStageArg::Input(bytes)) => {
                bytes.len() == *expected
            }
            (IntelStageArgSpec::Output(expected), IntelStageArg::Output(bytes)) => {
                bytes == expected
            }
            (IntelStageArgSpec::OutputZeroed(expected), IntelStageArg::Output(bytes)) => {
                bytes == expected
            }
            (IntelStageArgSpec::Scalar(expected), IntelStageArg::Scalar(bytes)) => {
                bytes.len() == *expected
            }
            _ => false,
        };
        if !matches {
            return Err(ComputeError::InvalidParameter(
                "Intel stage argument does not match its kernel layout",
            ));
        }
    }
    Ok(())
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

/// `ov_available_devices_t`: `{ char** devices; size_t size; }`. This is the
/// 2.x shape; the 1.x `ie_core_get_available_devices(core, char**, size_t*)`
/// convention is a different ABI and is not used.
#[cfg(any(windows, target_os = "linux"))]
#[repr(C)]
struct OvAvailableDevices {
    devices: *mut *mut c_char,
    size: usize,
}

#[cfg(all(target_pointer_width = "64", any(windows, target_os = "linux")))]
const _: () = {
    assert!(std::mem::size_of::<OvAvailableDevices>() == 16);
};

/// `ov_version_t`: `{ int32_t major; int32_t minor; const char* build_number; }`.
///
/// OpenVINO 2.x declares `ov_status_e ov_get_version(ov_version_t *version)`,
/// i.e. the caller owns the struct and the runtime fills it in. It is not the
/// 1.x `(int*, int*, const char**)` shape, and it is not an out-parameter
/// handle either; calling it through either of those signatures would scribble
/// over the caller's stack.
#[cfg(any(windows, target_os = "linux"))]
#[repr(C)]
#[allow(dead_code)] // `minor`/`build_number` are written by the runtime.
struct OvVersion {
    major: i32,
    minor: i32,
    build_number: *const c_char,
}

#[cfg(all(target_pointer_width = "64", any(windows, target_os = "linux")))]
const _: () = {
    assert!(std::mem::size_of::<OvVersion>() == 16);
};

/// Resolved OpenVINO C API 2.x entry points used by the strict runner.
#[cfg(any(windows, target_os = "linux"))]
#[derive(Clone, Copy)]
struct OvApi {
    get_version: Option<unsafe extern "C" fn(*mut OvVersion) -> i32>,
    core_create: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    core_free: unsafe extern "C" fn(*mut c_void),
    get_available_devices: unsafe extern "C" fn(*const c_void, *mut OvAvailableDevices) -> i32,
    available_devices_free: unsafe extern "C" fn(*mut OvAvailableDevices),
    read_model:
        unsafe extern "C" fn(*const c_void, *const c_char, *const c_char, *mut *mut c_void) -> i32,
    /// `ov_core_compile_model(core, model, device, 0, &compiled, ...)`: the
    /// variadic 2.x entry point used by Intel's own C samples. Called with
    /// `property_args_size = 0` and no varargs; preferred when present.
    compile_model_variadic:
        Option<unsafe extern "C" fn(*const c_void, *const c_void, *const c_char, usize, *mut *mut c_void) -> i32>,
    /// `ov_core_compile_model_with_property(core, model, device, args, count, &compiled)`:
    /// the non-variadic form some runtimes export instead.
    compile_model_with_property: Option<
        unsafe extern "C" fn(
            *const c_void,
            *const c_void,
            *const c_char,
            *const c_void,
            usize,
            *mut *mut c_void,
        ) -> i32,
    >,
    model_free: unsafe extern "C" fn(*mut c_void),
    compiled_model_free: unsafe extern "C" fn(*mut c_void),
    create_infer_request: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32,
    infer_request_free: unsafe extern "C" fn(*mut c_void),
    get_input_tensor: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32,
    get_output_tensor: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32,
    infer: unsafe extern "C" fn(*mut c_void) -> i32,
    tensor_byte_size: unsafe extern "C" fn(*const c_void, *mut usize) -> i32,
    tensor_data: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32,
}

#[cfg(any(windows, target_os = "linux"))]
fn ov_api() -> Result<OvApi, ComputeError> {
    let library = ov_loader::Library::open()
        .ok_or_else(|| ComputeError::BackendUnavailable("OpenVINO C 2.x library unavailable"))?;
    macro_rules! required {
        ($name:literal) => {{
            let address = library.symbol($name).ok_or(ComputeError::BackendUnavailable(
                concat!("OpenVINO C 2.x symbol missing: ", $name),
            ))?;
            unsafe { std::mem::transmute::<*mut c_void, _>(address) }
        }};
    }
    macro_rules! optional {
        ($name:literal) => {{
            match library.symbol($name) {
                Some(address) => Some(unsafe { std::mem::transmute::<*mut c_void, _>(address) }),
                None => None,
            }
        }};
    }
    let api = OvApi {
        get_version: optional!("ov_get_version"),
        core_create: required!("ov_core_create"),
        core_free: required!("ov_core_free"),
        get_available_devices: required!("ov_core_get_available_devices"),
        available_devices_free: required!("ov_available_devices_free"),
        read_model: required!("ov_core_read_model"),
        compile_model_variadic: optional!("ov_core_compile_model"),
        compile_model_with_property: optional!("ov_core_compile_model_with_property"),
        model_free: required!("ov_model_free"),
        compiled_model_free: required!("ov_compiled_model_free"),
        create_infer_request: required!("ov_compiled_model_create_infer_request"),
        infer_request_free: required!("ov_infer_request_free"),
        get_input_tensor: required!("ov_infer_request_get_input_tensor"),
        get_output_tensor: required!("ov_infer_request_get_output_tensor"),
        infer: required!("ov_infer_request_infer"),
        tensor_byte_size: required!("ov_tensor_get_byte_size"),
        tensor_data: required!("ov_tensor_data"),
    };
    if api.compile_model_variadic.is_none() && api.compile_model_with_property.is_none() {
        return Err(ComputeError::BackendUnavailable(
            "OpenVINO C 2.x exports no ov_core_compile_model entry point",
        ));
    }
    Ok(api)
}

/// RAII owner of the OpenVINO objects created for one inference. Freed in
/// reverse creation order on every error path.
#[cfg(any(windows, target_os = "linux"))]
struct OvHandles {
    api: OvApi,
    core: *mut c_void,
    model: *mut c_void,
    compiled: *mut c_void,
    request: *mut c_void,
}

#[cfg(any(windows, target_os = "linux"))]
impl OvHandles {
    fn new(api: OvApi) -> Self {
        Self {
            api,
            core: std::ptr::null_mut(),
            model: std::ptr::null_mut(),
            compiled: std::ptr::null_mut(),
            request: std::ptr::null_mut(),
        }
    }
}

#[cfg(any(windows, target_os = "linux"))]
impl Drop for OvHandles {
    fn drop(&mut self) {
        unsafe {
            if !self.request.is_null() {
                (self.api.infer_request_free)(self.request);
            }
            if !self.compiled.is_null() {
                (self.api.compiled_model_free)(self.compiled);
            }
            if !self.model.is_null() {
                (self.api.model_free)(self.model);
            }
            if !self.core.is_null() {
                (self.api.core_free)(self.core);
            }
        }
        self.request = std::ptr::null_mut();
        self.compiled = std::ptr::null_mut();
        self.model = std::ptr::null_mut();
        self.core = std::ptr::null_mut();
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
/// returned `OV_STATUS_OK` (zero) and the output tensor was read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenVinoInferenceReceipt {
    pub requested: InferenceDevice,
    /// Device the model was compiled for with `ov_core_compile_model`. OpenVINO
    /// has no silent cross-device fallback for an explicit device name: an
    /// unavailable `NPU` fails the compile, so this string is only recorded
    /// after that compile and a completed inference both succeeded.
    pub compiled_device: String,
    pub output_bytes: usize,
    pub mode: ExecutionMode,
    pub api_major: u32,
}

/// Path state of one inference attempt. Every stage is tracked separately so a
/// listed device can never be reported as a completed inference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenVinoPathState {
    pub device: InferenceDevice,
    pub enumerated: bool,
    pub model_loaded: bool,
    pub compiled: bool,
    pub inferred: bool,
    /// Bytes produced by the completed inference. Zero means no inference.
    pub output_bytes: usize,
    pub receipt: Option<OpenVinoInferenceReceipt>,
}

/// Furthest stage an inference attempt actually reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OpenVinoStage {
    NotStarted,
    Enumerated,
    ModelLoaded,
    Compiled,
    Inferred,
}

impl OpenVinoPathState {
    fn new(device: InferenceDevice) -> Self {
        Self {
            device,
            enumerated: false,
            model_loaded: false,
            compiled: false,
            inferred: false,
            output_bytes: 0,
            receipt: None,
        }
    }

    pub fn inference_succeeded(&self) -> bool {
        self.receipt.is_some() && self.inferred && self.output_bytes > 0
    }

    /// The furthest stage reached. `Inferred` requires a recorded compile, a
    /// receipt produced by a completed inference and a non-zero output, not
    /// merely a successful-looking byte count.
    pub fn stage(&self) -> OpenVinoStage {
        if self.compiled && self.inferred && self.receipt.is_some() && self.output_bytes > 0 {
            OpenVinoStage::Inferred
        } else if self.compiled {
            OpenVinoStage::Compiled
        } else if self.model_loaded {
            OpenVinoStage::ModelLoaded
        } else if self.enumerated {
            OpenVinoStage::Enumerated
        } else {
            OpenVinoStage::NotStarted
        }
    }
}

/// Required OpenVINO C API 2.x symbols. The list is data so tests can assert
/// the ABI family; the loader resolves each name at runtime. The two
/// `ov_core_compile_model*` names are alternatives: a runtime exports at least
/// one of them.
pub const OPENVINO_C_SYMBOLS: &[&str] = &[
    "ov_get_version",
    "ov_core_create",
    "ov_core_free",
    "ov_core_get_available_devices",
    "ov_available_devices_free",
    "ov_core_read_model",
    "ov_core_compile_model",
    "ov_core_compile_model_with_property",
    "ov_model_free",
    "ov_compiled_model_free",
    "ov_compiled_model_create_infer_request",
    "ov_infer_request_free",
    "ov_infer_request_get_input_tensor",
    "ov_infer_request_get_output_tensor",
    "ov_infer_request_infer",
    "ov_tensor_get_byte_size",
    "ov_tensor_data",
];

/// Environment variable naming the model file when the caller does not supply
/// one explicitly.
pub const OPENVINO_MODEL_ENV: &str = "AURORA_OPENVINO_MODEL";

/// Model containers `ov_core_read_model` can auto-detect by extension.
pub const OPENVINO_MODEL_EXTENSIONS: &[&str] = &["xml", "onnx", "pdmodel"];

/// Validate a model file before the runtime is touched: it must exist, be a
/// regular non-empty file and use a container the frontend can detect.
pub fn verify_model_file(path: &Path) -> Result<(), ComputeError> {
    let metadata = fs::metadata(path).map_err(|_| {
        ComputeError::BackendUnavailable("OpenVINO model file is not readable")
    })?;
    if !metadata.is_file() {
        return Err(ComputeError::BackendUnavailable(
            "OpenVINO model path is not a regular file",
        ));
    }
    if metadata.len() == 0 {
        return Err(ComputeError::BackendUnavailable(
            "OpenVINO model file is empty",
        ));
    }
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    if !OPENVINO_MODEL_EXTENSIONS.contains(&extension.as_str()) {
        return Err(ComputeError::BackendUnavailable(
            "OpenVINO model must be .xml, .onnx or .pdmodel",
        ));
    }
    Ok(())
}

/// The `.bin` weights sidecar of an OpenVINO IR `.xml`, when present.
pub fn sidecar_bin_path(model: &Path) -> Option<PathBuf> {
    let is_xml = model
        .extension()
        .and_then(|value| value.to_str())
        .is_some_and(|value| value.eq_ignore_ascii_case("xml"));
    if !is_xml {
        return None;
    }
    let bin = model.with_extension("bin");
    bin.is_file().then_some(bin)
}

/// A completed inference: the receipt, the output bytes and the stage reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenVinoInferenceRun {
    pub receipt: OpenVinoInferenceReceipt,
    pub output: Vec<u8>,
    pub input_bytes: usize,
    pub stage: OpenVinoStage,
}

/// Run one model through a strictly selected OpenVINO device.
///
/// A device may be reported as available, a model may compile, and yet the
/// inference can fail. Every stage is recorded; only an actual
/// `ov_infer_request_infer` with a readback output produces a receipt. No CPU
/// or GPU substitution is attempted for an NPU request.
pub struct OpenVinoModelRunner {
    mode: ExecutionMode,
    requested: InferenceDevice,
    state: OpenVinoPathState,
    model_path: Option<PathBuf>,
    input_bytes: Vec<u8>,
}

impl OpenVinoModelRunner {
    pub fn new(mode: ExecutionMode, requested: InferenceDevice) -> Self {
        Self {
            mode,
            requested,
            state: OpenVinoPathState::new(requested),
            model_path: None,
            input_bytes: Vec::new(),
        }
    }

    pub fn state(&self) -> &OpenVinoPathState {
        &self.state
    }

    /// Furthest stage reached so far.
    pub fn stage(&self) -> OpenVinoStage {
        self.state.stage()
    }

    /// Model file to load on [`Self::run`].
    pub fn with_model(mut self, path: PathBuf) -> Self {
        self.model_path = Some(path);
        self
    }

    /// Host bytes copied into the model's input tensor before inference. An
    /// empty buffer zero-fills the tensor at its exact byte size.
    pub fn with_input(mut self, bytes: Vec<u8>) -> Self {
        self.input_bytes = bytes;
        self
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
        if !device_matches(receipt.requested, &receipt.compiled_device) {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO result device does not match the requested target",
            ));
        }
        if receipt.output_bytes == 0 {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO result has no output bytes",
            ));
        }
        Ok(Self {
            mode,
            requested: receipt.requested,
            state: OpenVinoPathState {
                device: receipt.requested,
                enumerated: true,
                model_loaded: true,
                compiled: true,
                inferred: true,
                output_bytes: receipt.output_bytes,
                receipt: Some(receipt),
            },
            model_path: None,
            input_bytes: Vec::new(),
        })
    }

    /// Mark device enumeration only. This never sets `model_loaded`,
    /// `compiled`, `inferred`, `output_bytes` or a receipt.
    pub fn record_enumeration(&mut self, devices: &[String]) -> Result<(), ComputeError> {
        let found = devices
            .iter()
            .any(|device| device_matches(self.requested, device));
        if !found {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO device list does not contain the requested target",
            ));
        }
        self.state.enumerated = true;
        Ok(())
    }

    /// Record that `ov_core_compile_model` accepted the model for
    /// `compiled_device`. Compilation is still not an inference.
    pub fn record_compile(&mut self, compiled_device: &str) -> Result<(), ComputeError> {
        if !self.state.enumerated {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO compile attempted without device validation",
            ));
        }
        if !device_matches(self.requested, compiled_device) {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO compiled target does not match the requested device",
            ));
        }
        self.state.model_loaded = true;
        self.state.compiled = true;
        Ok(())
    }

    /// Record a completed inference on the device the model was compiled for.
    /// The device string must describe that compile target, not the earlier
    /// enumeration list, and a compile must already be on record: inference is
    /// only meaningful after `ov_core_compile_model` accepted the model.
    ///
    /// This transition sets `inferred`, `output_bytes` and the receipt only. It
    /// never sets `model_loaded` or `compiled`, so a runner cannot skip the
    /// compile step by claiming an inference.
    pub fn record_inference(
        &mut self,
        actual_device: &str,
        output_bytes: usize,
    ) -> Result<(), ComputeError> {
        if !self.state.compiled {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO inference attempted without a recorded compile",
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
        self.state.inferred = true;
        self.state.output_bytes = output_bytes;
        self.state.receipt = validated.state.receipt;
        Ok(())
    }

    /// Load, compile, infer and read back one model on the requested device.
    ///
    /// The device string passed to `ov_core_compile_model` is the exact request
    /// (`CPU`, `GPU.0`, `NPU`) — never `AUTO`, `MULTI` or `HETERO`. OpenVINO
    /// does not silently fall back for an explicitly named device: an
    /// unavailable NPU fails the compile, so a completed inference on `NPU` is
    /// real NPU execution. Enumeration alone never produces a receipt.
    pub fn run(&mut self) -> Result<OpenVinoInferenceRun, ComputeError> {
        let path = self.resolve_model_path()?;
        verify_model_file(&path)?;
        let input = self.input_bytes.clone();
        let (output, compiled_device, input_bytes) = self.run_model_ffi(&path, &input)?;
        self.record_compile(&compiled_device)?;
        self.record_inference(&compiled_device, output.len())?;
        let receipt = self.finish()?;
        Ok(OpenVinoInferenceRun {
            receipt,
            output,
            input_bytes,
            stage: self.stage(),
        })
    }

    fn resolve_model_path(&self) -> Result<PathBuf, ComputeError> {
        if let Some(path) = &self.model_path {
            return Ok(path.clone());
        }
        if let Some(value) = std::env::var_os(OPENVINO_MODEL_ENV) {
            return Ok(PathBuf::from(value));
        }
        Err(ComputeError::BackendUnavailable(
            "no OpenVINO model configured (use with_model or set AURORA_OPENVINO_MODEL)",
        ))
    }

    #[cfg(any(windows, target_os = "linux"))]
    fn run_model_ffi(
        &mut self,
        model_path: &Path,
        input: &[u8],
    ) -> Result<(Vec<u8>, String, usize), ComputeError> {
        use std::ffi::CString;

        let api = ov_api()?;

        // A 2.x runtime reports major == 2. A probe that cannot answer is not
        // fatal (the resolved `ov_*` symbol set is the ABI evidence), but a
        // runtime that answers with another major version is refused.
        if let Some(get_version) = api.get_version {
            let mut version = OvVersion {
                major: 0,
                minor: 0,
                build_number: std::ptr::null(),
            };
            let status = unsafe { get_version(&mut version) };
            if status == 0 && version.major != OPENVINO_C_API_MAJOR as i32 {
                return Err(ComputeError::BackendUnavailable(
                    "OpenVINO C ABI major version is not 2.x",
                ));
            }
        }

        let model_path_c = CString::new(model_path.to_string_lossy().into_owned())
            .map_err(|_| ComputeError::InvalidParameter("OpenVINO model path contains a NUL byte"))?;
        let weights = sidecar_bin_path(model_path)
            .and_then(|path| CString::new(path.to_string_lossy().into_owned()).ok());
        let weights_ptr = weights
            .as_ref()
            .map_or(std::ptr::null(), |value| value.as_ptr());

        let mut handles = OvHandles::new(api);
        let mut core: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.core_create)(&mut core) } != 0 || core.is_null() {
            return Err(ComputeError::BackendUnavailable("ov_core_create failed"));
        }
        handles.core = core;

        // Enumeration is a prerequisite, not a result.
        let devices = unsafe { read_available_devices(&api, core) }?;
        self.record_enumeration(&devices)?;

        let mut model: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.read_model)(core, model_path_c.as_ptr(), weights_ptr, &mut model) } != 0
            || model.is_null()
        {
            return Err(ComputeError::BackendUnavailable(
                "ov_core_read_model rejected the model file",
            ));
        }
        handles.model = model;
        self.state.model_loaded = true;

        let device_name = CString::new(self.requested.ov_device())
            .map_err(|_| ComputeError::InvalidParameter("OpenVINO device name contains a NUL byte"))?;
        let mut compiled: *mut c_void = std::ptr::null_mut();
        let status =
            unsafe { compile_for_device(&api, core, model, device_name.as_ptr(), &mut compiled) };
        if status != 0 || compiled.is_null() {
            return Err(ComputeError::BackendUnavailable(
                "ov_core_compile_model failed on the requested device",
            ));
        }
        handles.compiled = compiled;
        let compiled_target = self.requested.ov_device();
        self.record_compile(compiled_target)?;
        // The source model is no longer needed once it is compiled.
        unsafe { (api.model_free)(model) };
        handles.model = std::ptr::null_mut();

        let mut request: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.create_infer_request)(compiled, &mut request) } != 0 || request.is_null() {
            return Err(ComputeError::BackendUnavailable(
                "ov_compiled_model_create_infer_request failed",
            ));
        }
        handles.request = request;

        // Tensor binding: write into the request's own input tensor, so the
        // element type and shape come from the model rather than a guess.
        let mut input_tensor: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.get_input_tensor)(request, &mut input_tensor) } != 0 || input_tensor.is_null()
        {
            return Err(ComputeError::BackendUnavailable(
                "ov_infer_request_get_input_tensor failed",
            ));
        }
        let mut input_bytes = 0usize;
        if unsafe { (api.tensor_byte_size)(input_tensor, &mut input_bytes) } != 0 || input_bytes == 0
        {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO input tensor reports no byte size",
            ));
        }
        let mut input_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.tensor_data)(input_tensor, &mut input_ptr) } != 0 || input_ptr.is_null() {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO input tensor has no host data pointer",
            ));
        }
        let bound: Vec<u8> = if input.is_empty() {
            // A zero-filled input of exactly the model's size is a legitimate
            // device smoke test; it is never reported as image inference.
            vec![0u8; input_bytes]
        } else if input.len() == input_bytes {
            input.to_vec()
        } else {
            return Err(ComputeError::InvalidParameter(
                "OpenVINO input buffer length does not match the model input tensor",
            ));
        };
        unsafe {
            std::ptr::copy_nonoverlapping(bound.as_ptr(), input_ptr as *mut u8, bound.len());
        }

        if unsafe { (api.infer)(request) } != 0 {
            return Err(ComputeError::BackendUnavailable(
                "ov_infer_request_infer failed",
            ));
        }

        let mut output_tensor: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.get_output_tensor)(request, &mut output_tensor) } != 0
            || output_tensor.is_null()
        {
            return Err(ComputeError::BackendUnavailable(
                "ov_infer_request_get_output_tensor failed",
            ));
        }
        let mut output_bytes = 0usize;
        if unsafe { (api.tensor_byte_size)(output_tensor, &mut output_bytes) } != 0
            || output_bytes == 0
        {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO output tensor reports no byte size; refusing to report success",
            ));
        }
        let mut output_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.tensor_data)(output_tensor, &mut output_ptr) } != 0 || output_ptr.is_null() {
            return Err(ComputeError::BackendUnavailable(
                "OpenVINO output tensor has no host data pointer",
            ));
        }
        let mut output = vec![0u8; output_bytes];
        unsafe {
            std::ptr::copy_nonoverlapping(
                output_ptr as *const u8,
                output.as_mut_ptr(),
                output_bytes,
            );
        }
        Ok((
            output,
            self.requested.ov_device().to_string(),
            input_bytes,
        ))
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    fn run_model_ffi(
        &mut self,
        _model_path: &Path,
        _input: &[u8],
    ) -> Result<(Vec<u8>, String, usize), ComputeError> {
        Err(ComputeError::BackendUnavailable(
            "OpenVINO C 2.x loader is unavailable on this platform",
        ))
    }

    /// Request the real device list from a loaded OpenVINO C 2.x library.
    /// Missing 2.x symbols are refused rather than retried through 1.x names.
    /// Enumeration never advances the state beyond [`OpenVinoStage::Enumerated`].
    #[cfg(any(windows, target_os = "linux"))]
    pub fn enumerate_with_api(&mut self) -> Result<Vec<String>, ComputeError> {
        let api = ov_api()?;
        let mut handles = OvHandles::new(api);
        let mut core: *mut c_void = std::ptr::null_mut();
        if unsafe { (api.core_create)(&mut core) } != 0 || core.is_null() {
            return Err(ComputeError::BackendUnavailable("ov_core_create failed"));
        }
        handles.core = core;
        let devices = unsafe { read_available_devices(&api, core) }?;
        self.record_enumeration(&devices)?;
        Ok(devices)
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    pub fn enumerate_with_api(&mut self) -> Result<Vec<String>, ComputeError> {
        Err(ComputeError::BackendUnavailable(
            "OpenVINO C 2.x loader is unavailable on this platform",
        ))
    }

    /// The recorded receipt. Device enumeration alone is not a result.
    pub fn finish(&self) -> Result<OpenVinoInferenceReceipt, ComputeError> {
        self.state.receipt.clone().ok_or_else(|| {
            ComputeError::BackendUnavailable(
                "no completed OpenVINO inference; device enumeration is not a result",
            )
        })
    }
}

/// Does `actual` name the device `requested`? `GPU` matches `GPU`, `GPU.0`,
/// `GPU.1`, ... ; `CPU` and `NPU` match exactly.
pub fn device_matches(requested: InferenceDevice, actual: &str) -> bool {
    let actual = actual.trim().to_ascii_uppercase();
    match requested {
        InferenceDevice::Cpu => actual == "CPU",
        InferenceDevice::Gpu => actual.starts_with("GPU"),
        InferenceDevice::Npu => actual == "NPU",
    }
}

#[cfg(any(windows, target_os = "linux"))]
unsafe fn read_available_devices(
    api: &OvApi,
    core: *mut c_void,
) -> Result<Vec<String>, ComputeError> {
    let mut devices = OvAvailableDevices {
        devices: std::ptr::null_mut(),
        size: 0,
    };
    let status = unsafe { (api.get_available_devices)(core, &mut devices) };
    let mut names = Vec::new();
    if status == 0 && !devices.devices.is_null() {
        for index in 0..devices.size {
            let pointer = unsafe { *devices.devices.add(index) };
            if pointer.is_null() {
                continue;
            }
            let name = unsafe { std::ffi::CStr::from_ptr(pointer) }
                .to_string_lossy()
                .trim()
                .to_string();
            if !name.is_empty() {
                names.push(name);
            }
        }
    }
    unsafe { (api.available_devices_free)(&mut devices) };
    if status != 0 || names.is_empty() {
        return Err(ComputeError::BackendUnavailable(
            "OpenVINO reported no available devices",
        ));
    }
    Ok(names)
}

/// Compile with zero properties.
///
/// Prefers the long-standing variadic entry point,
/// `ov_core_compile_model(core, model, device, property_args_size, &compiled, ...)`,
/// called with no varargs (the documented usage when no properties are set).
/// A runtime that instead exports only the non-variadic
/// `ov_core_compile_model_with_property(core, model, device, args, count,
/// &compiled)` gets that form.
#[cfg(any(windows, target_os = "linux"))]
unsafe fn compile_for_device(
    api: &OvApi,
    core: *mut c_void,
    model: *mut c_void,
    device: *const c_char,
    compiled: *mut *mut c_void,
) -> i32 {
    if let Some(variadic) = api.compile_model_variadic {
        return unsafe { variadic(core, model, device, 0, compiled) };
    }
    match api.compile_model_with_property {
        Some(with_property) => unsafe {
            with_property(core, model, device, std::ptr::null(), 0, compiled)
        },
        // `ov_api` refuses a runtime that exports neither entry point.
        None => 1,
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
            match format {
                IntelModuleFormat::Spirv => "spirv",
                IntelModuleFormat::Zebin => "zebin",
                IntelModuleFormat::OpenClC => "cl",
            },
            stage.source_name()
        )
    }

    fn device(integrated: bool, mask: u64, xmx: u32) -> IntelHostDevice {
        IntelHostDevice {
            integrated,
            subgroup_sizes: mask,
            local_mem_bytes: 64 * 1024,
            max_work_group_size: [1024, 1024, 64],
            xmx_slices: xmx,
            arch: IntelArch::Unknown,
        }
    }

    fn device_with_arch(arch: IntelArch) -> IntelHostDevice {
        IntelHostDevice {
            arch,
            ..device(false, mask8_16(), 0)
        }
    }

    fn mask8_16() -> u64 {
        (1u64 << 8) | (1u64 << 16)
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
    fn opencl_c_source_is_recognised_but_never_loadable() {
        assert_eq!(
            IntelModuleFormat::from_path(Path::new("raw_demosaic.cl")),
            Some(IntelModuleFormat::OpenClC)
        );
        assert!(!IntelModuleFormat::OpenClC.is_loadable());
        assert_eq!(IntelModuleFormat::OpenClC.ze_format(), 0);
        assert!(IntelModuleFormat::Spirv.is_loadable());
        assert!(IntelModuleFormat::Zebin.is_loadable());
        assert_eq!(IntelModuleFormat::Spirv.ze_format(), 2);
        assert_eq!(IntelModuleFormat::Zebin.ze_format(), 1);

        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = IntelStage::RawDemosaic;
        let source = dir.join("raw_demosaic.cl");
        fs::write(&source, stage.source()).unwrap();
        fs::write(manifest_path(&source), good_manifest(stage, IntelModuleFormat::Spirv)).unwrap();
        let err = DiscoveredIntelModule::inspect(&source, stage).unwrap_err();
        assert!(matches!(err, ComputeError::BackendUnavailable(_)));
        assert!(format!("{err:?}").contains("OpenCL C"));
        // Discovery never offers a source file as a candidate module.
        assert!(candidate_files(&dir, stage).is_empty());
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
        assert_eq!(plan.workgroup_x, 256, "AutoTune preference is recorded");
        assert_eq!(plan.tile_rows, 10);
        assert_eq!(plan.subgroup, IntelSubgroup::Simd8);
        assert_eq!(plan.ze_format, 1);
        // The launch shape is the kernel's `reqd_work_group_size(16, 16, 1)`.
        assert_eq!(plan.group_size, [16, 16, 1]);
        assert_eq!(plan.grid, [33, 7, 1]);
        // 20*20 f32 tile + 20*16 f32 store + 1024 u32 bins.
        assert_eq!(plan.slm_bytes, 6976);
        assert_eq!(plan.memory, IntelMemoryStrategy::UsmDevice);
        assert_eq!(plan.status, VerificationStatus::Compiled);
    }

    #[test]
    fn launch_geometry_comes_from_the_kernel_declaration() {
        assert_eq!(IntelStage::RawDemosaic.required_group_size(), [8, 8, 1]);
        assert_eq!(IntelStage::DevelopStage.required_group_size(), [256, 1, 1]);
        assert_eq!(IntelStage::NrClarityDetail.required_group_size(), [16, 16, 1]);
        assert_eq!(IntelStage::RawDemosaic.static_slm_bytes(), 0);
        assert_eq!(IntelStage::DevelopStage.static_slm_bytes(), 0);
        assert_eq!(IntelStage::NrClarityDetail.static_slm_bytes(), 6976);
        assert_eq!(IntelStage::RawDemosaic.group_count(517, 99), [65, 13, 1]);
        // One-dimensional over the 51_183 pixels, 256 per group.
        assert_eq!(IntelStage::DevelopStage.group_count(517, 99), [200, 1, 1]);
        assert_eq!(IntelStage::NrClarityDetail.group_count(517, 99), [33, 7, 1]);
        // The work-group shape is a property of the source, not of a slider.
        assert!(RAW_DEMOSAIC_CL.contains("reqd_work_group_size(8, 8, 1)"));
        assert!(DEVELOP_STAGE_CL.contains("reqd_work_group_size(256, 1, 1)"));
        assert!(NR_CLARITY_DETAIL_CL.contains("reqd_work_group_size(DETAIL_TILE, DETAIL_TILE, 1)"));
        assert!(NR_CLARITY_DETAIL_CL.contains("#define HIST_BINS 1024"));
        assert_eq!(HISTOGRAM_BINS, 1024);
        // The module's NR / clarity / detail / histogram entries all exist in
        // the source the host embeds for ABI checks.
        for name in IntelStage::NrClarityDetail.module_entries() {
            let signature = format!("__kernel void {name}(");
            assert!(
                NR_CLARITY_DETAIL_CL.contains(signature.as_str()),
                "missing kernel entry in nr_clarity_detail.cl: {name}"
            );
        }
        assert_eq!(IntelStage::NrClarityDetail.entry(), "detail_sharpen_hist");
        assert_eq!(
            IntelStage::RawDemosaic.module_entries().first().copied(),
            Some("demosaic_bayer")
        );
    }

    #[test]
    fn zebin_images_are_rejected_for_a_different_gpu_generation() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = IntelStage::DevelopStage;
        let format = IntelModuleFormat::Zebin;
        let path = tmp.write_module(&dir, stage, format, &good_manifest(stage, format), true);
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredIntelModule::inspect(&path, stage).unwrap());
        // The manifest says dg2 (Xe-HPG); this device is Xe-LPG.
        let host = IntelZeEngineHost::with_modules(
            ExecutionMode::Strict,
            device_with_arch(IntelArch::XeLpg),
            modules,
        );
        let err = host
            .plan(stage, IntelCandidateParams::default(), 64, 64)
            .unwrap_err();
        assert!(matches!(err, ComputeError::BackendUnavailable(_)));
        assert!(format!("{err:?}").contains("different GPU generation"));

        // An undetected generation is not a reason to refuse: nothing is
        // guessed from an unknown device.
        let mut modules2 = BTreeMap::new();
        modules2.insert(stage, DiscoveredIntelModule::inspect(&path, stage).unwrap());
        let unknown = IntelZeEngineHost::with_modules(
            ExecutionMode::Strict,
            device_with_arch(IntelArch::Unknown),
            modules2,
        );
        assert!(unknown
            .plan(stage, IntelCandidateParams::default(), 64, 64)
            .is_ok());

        // `ocloc -device` tags map to generations; unknown tags stay Unknown.
        assert_eq!(IntelArch::from_manifest_tag("dg2"), IntelArch::XeHpgArc);
        assert_eq!(IntelArch::from_manifest_tag("bmg"), IntelArch::Xe2);
        assert_eq!(IntelArch::from_manifest_tag("lnl"), IntelArch::Xe2);
        assert_eq!(IntelArch::from_manifest_tag("mtl"), IntelArch::XeLpg);
        assert_eq!(IntelArch::from_manifest_tag("adl"), IntelArch::Gen12Lp);
        assert_eq!(IntelArch::from_manifest_tag("spir64"), IntelArch::Generic);
        assert_eq!(IntelArch::from_manifest_tag("mystery"), IntelArch::Unknown);
    }

    #[test]
    fn stage_argument_layout_matches_each_kernel_signature() {
        // 10 x 4 = 40 pixels.
        assert_eq!(
            stage_argument_layout(IntelStage::RawDemosaic, 10, 4).unwrap(),
            vec![
                IntelStageArgSpec::Input(160),  // bayer f32
                IntelStageArgSpec::Output(640), // rgba float4
                IntelStageArgSpec::Scalar(16),  // DemosaicParams
            ]
        );
        assert_eq!(
            stage_argument_layout(IntelStage::DevelopStage, 10, 4).unwrap(),
            vec![
                IntelStageArgSpec::Input(640),  // src float4
                IntelStageArgSpec::Output(160), // dst u32
                IntelStageArgSpec::Scalar(4),   // const uint count
                IntelStageArgSpec::Scalar(48),  // DevelopParams
            ]
        );
        assert_eq!(
            stage_argument_layout(IntelStage::NrClarityDetail, 10, 4).unwrap(),
            vec![
                IntelStageArgSpec::Input(160),           // src uchar4
                IntelStageArgSpec::Output(160),          // dst uchar4
                // The histogram accumulates with atomics and must start zeroed.
                IntelStageArgSpec::OutputZeroed(4096),
                IntelStageArgSpec::Scalar(16),           // DetailParams
            ]
        );
        assert!(stage_argument_layout(IntelStage::RawDemosaic, 0, 4).is_err());
        // Huge frames overflow rather than wrapping.
        assert!(stage_argument_layout(IntelStage::DevelopStage, u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn stage_argument_validation_rejects_mismatched_buffers() {
        let layout = stage_argument_layout(IntelStage::RawDemosaic, 4, 4).unwrap();
        let good = vec![
            IntelStageArg::Input(vec![0u8; 64]),
            IntelStageArg::Output(256),
            IntelStageArg::Scalar(vec![0u8; 16]),
        ];
        assert_eq!(validate_stage_args(&layout, &good), Ok(()));
        let short_input = vec![
            IntelStageArg::Input(vec![0u8; 60]),
            IntelStageArg::Output(256),
            IntelStageArg::Scalar(vec![0u8; 16]),
        ];
        assert!(validate_stage_args(&layout, &short_input).is_err());
        let wrong_kind = vec![
            IntelStageArg::Output(64),
            IntelStageArg::Output(256),
            IntelStageArg::Scalar(vec![0u8; 16]),
        ];
        assert!(validate_stage_args(&layout, &wrong_kind).is_err());
        let extra = vec![
            IntelStageArg::Input(vec![0u8; 64]),
            IntelStageArg::Output(256),
            IntelStageArg::Scalar(vec![0u8; 16]),
            IntelStageArg::Scalar(vec![0u8; 4]),
        ];
        assert!(validate_stage_args(&layout, &extra).is_err());

        // The histogram slot is a zero-initialised output, but the caller still
        // supplies it as a plain output buffer.
        let hist_layout = stage_argument_layout(IntelStage::NrClarityDetail, 4, 4).unwrap();
        let with_hist = vec![
            IntelStageArg::Input(vec![0u8; 64]),
            IntelStageArg::Output(64),
            IntelStageArg::Output(HISTOGRAM_BINS * 4),
            IntelStageArg::Scalar(vec![0u8; 16]),
        ];
        assert_eq!(validate_stage_args(&hist_layout, &with_hist), Ok(()));
        let wrong_hist = vec![
            IntelStageArg::Input(vec![0u8; 64]),
            IntelStageArg::Output(64),
            IntelStageArg::Output(256),
            IntelStageArg::Scalar(vec![0u8; 16]),
        ];
        assert!(validate_stage_args(&hist_layout, &wrong_hist).is_err());
    }

    #[test]
    fn stage_argument_validation_rejects_scalars_that_disagree_with_the_frame() {
        // RawDemosaic: `params.size` is both the row pitch and the bounds guard.
        let layout = stage_argument_layout(IntelStage::RawDemosaic, 4, 4).unwrap();
        let raw_args = |params: Vec<u8>| {
            vec![
                IntelStageArg::Input(vec![0u8; 64]),
                IntelStageArg::Output(256),
                IntelStageArg::Scalar(params),
            ]
        };
        let good = raw_args(IntelDemosaicParams::new(4, 4, 2).unwrap().to_bytes());
        assert_eq!(validate_stage_args(&layout, &good), Ok(()));
        assert_eq!(
            validate_stage_arguments(IntelStage::RawDemosaic, 4, 4, &good),
            Ok(())
        );
        // A `size` that is not the frame being dispatched.
        let wrong_size = raw_args(IntelDemosaicParams::new(8, 4, 0).unwrap().to_bytes());
        assert!(
            validate_stage_arguments(IntelStage::RawDemosaic, 4, 4, &wrong_size).is_err()
        );
        // A pattern outside the kernel's 0..=3 selector.
        let mut bad_pattern = IntelDemosaicParams::new(4, 4, 0).unwrap().to_bytes();
        bad_pattern[8..12].copy_from_slice(&4u32.to_ne_bytes());
        assert!(validate_stage_arguments(
            IntelStage::RawDemosaic,
            4,
            4,
            &raw_args(bad_pattern)
        )
        .is_err());
        // Non-zero reserved bytes.
        let mut bad_pad = IntelDemosaicParams::new(4, 4, 0).unwrap().to_bytes();
        bad_pad[12..16].copy_from_slice(&1u32.to_ne_bytes());
        assert!(
            validate_stage_arguments(IntelStage::RawDemosaic, 4, 4, &raw_args(bad_pad)).is_err()
        );
        // A zeroed block is not a wildcard: a zero `size` is not the frame.
        assert!(
            validate_stage_arguments(IntelStage::RawDemosaic, 4, 4, &raw_args(vec![0u8; 16]))
                .is_err()
        );
        // A frame whose pixel count does not fit the kernel's 32-bit `int`.
        assert!(IntelDemosaicParams::new(65_536, 65_536, 0).is_err());

        // DevelopStage: `count` guards every access and must be width * height.
        let develop = |count: u32| {
            vec![
                IntelStageArg::Input(vec![0u8; 4 * 4 * 16]),
                IntelStageArg::Output(4 * 4 * 4),
                IntelStageArg::Scalar(count.to_ne_bytes().to_vec()),
                IntelStageArg::Scalar(
                    IntelDevelopParams::new([1.0, 1.0, 1.0, 0.0], 1.0, 0.0, 0.0, 0.0, 1.0)
                        .unwrap()
                        .to_bytes(),
                ),
            ]
        };
        assert_eq!(
            validate_stage_arguments(IntelStage::DevelopStage, 4, 4, &develop(16)),
            Ok(())
        );
        assert!(validate_stage_arguments(IntelStage::DevelopStage, 4, 4, &develop(15)).is_err());
        assert!(
            validate_stage_arguments(IntelStage::DevelopStage, 4, 4, &develop(1_000_000)).is_err()
        );
        // NaN tone parameters are refused rather than handed to the kernel.
        let mut nan_params = develop(16);
        if let IntelStageArg::Scalar(bytes) = &mut nan_params[3] {
            bytes[16..20].copy_from_slice(&f32::NAN.to_ne_bytes());
        }
        assert!(
            validate_stage_arguments(IntelStage::DevelopStage, 4, 4, &nan_params).is_err()
        );

        // NrClarityDetail: `params.size` drives the SLM tile and every index.
        let detail = |params: Vec<u8>| {
            vec![
                IntelStageArg::Input(vec![0u8; 64]),
                IntelStageArg::Output(64),
                IntelStageArg::Output(HISTOGRAM_BINS * 4),
                IntelStageArg::Scalar(params),
            ]
        };
        let good_detail = detail(IntelDetailParams::new(4, 4, 0.5).unwrap().to_bytes());
        assert_eq!(
            validate_stage_arguments(IntelStage::NrClarityDetail, 4, 4, &good_detail),
            Ok(())
        );
        let wrong_detail = detail(IntelDetailParams::new(4, 8, 0.5).unwrap().to_bytes());
        assert!(
            validate_stage_arguments(IntelStage::NrClarityDetail, 4, 4, &wrong_detail).is_err()
        );

        // The typed blocks stay byte-identical to the sizes the `.cl` sources
        // pin with `_Static_assert`.
        assert_eq!(
            IntelDemosaicParams::new(4, 4, 0).unwrap().to_bytes().len(),
            16
        );
        assert_eq!(
            IntelDevelopParams::new([0.0; 4], 0.0, 0.0, 0.0, 0.0, 0.0)
                .unwrap()
                .to_bytes()
                .len(),
            48
        );
        assert_eq!(
            IntelDetailParams::new(4, 4, 0.0).unwrap().to_bytes().len(),
            16
        );
    }

    #[test]
    fn execute_without_a_driver_is_a_typed_refusal_without_a_receipt() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let stage = IntelStage::RawDemosaic;
        let path = tmp.write_module(
            &dir,
            stage,
            IntelModuleFormat::Spirv,
            &good_manifest(stage, IntelModuleFormat::Spirv),
            true,
        );
        let mut modules = BTreeMap::new();
        modules.insert(stage, DiscoveredIntelModule::inspect(&path, stage).unwrap());
        let host =
            IntelZeEngineHost::with_modules(ExecutionMode::Strict, device(false, mask8_16(), 0), modules);
        let args = vec![
            IntelStageArg::Input(vec![0u8; 4 * 4 * 4]),
            IntelStageArg::Output(4 * 4 * 16),
            IntelStageArg::Scalar(IntelDemosaicParams::new(4, 4, 0).unwrap().to_bytes()),
        ];
        // Either the loader is absent or `zeModuleCreate` rejects the stub: a
        // typed refusal, never a fabricated DeviceOk.
        match host.execute(stage, IntelCandidateParams::default(), 4, 4, args) {
            Err(ComputeError::BackendUnavailable(_)) => {}
            other => panic!("stage execute must refuse without a real module, got {other:?}"),
        }
        // A malformed argument list is rejected before any driver work.
        assert!(host
            .execute(
                stage,
                IntelCandidateParams::default(),
                4,
                4,
                vec![IntelStageArg::Input(vec![0u8; 4])],
            )
            .is_err());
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
        let unique: std::collections::HashSet<_> = OPENVINO_C_SYMBOLS.iter().collect();
        assert_eq!(unique.len(), OPENVINO_C_SYMBOLS.len());
        for required in [
            "ov_core_create",
            "ov_core_get_available_devices",
            "ov_core_read_model",
            "ov_compiled_model_create_infer_request",
            "ov_infer_request_get_input_tensor",
            "ov_infer_request_get_output_tensor",
            "ov_infer_request_infer",
            "ov_tensor_get_byte_size",
            "ov_tensor_data",
        ] {
            assert!(
                OPENVINO_C_SYMBOLS.contains(&required),
                "missing OpenVINO 2.x entry point: {required}"
            );
        }
        assert!(!OPENVINO_C_SYMBOLS.iter().any(|name| name.starts_with("ie_")));
    }

    #[test]
    fn openvino_stage_ladder_never_claims_inference_from_enumeration() {
        let mut runner = OpenVinoModelRunner::new(ExecutionMode::Strict, InferenceDevice::Npu);
        assert_eq!(runner.stage(), OpenVinoStage::NotStarted);
        assert!(runner.finish().is_err(), "no receipt before an inference");

        runner
            .record_enumeration(&["CPU".into(), "GPU.0".into()])
            .unwrap_err();
        assert_eq!(runner.stage(), OpenVinoStage::NotStarted);
        runner
            .record_enumeration(&["CPU".into(), "NPU".into()])
            .unwrap();
        assert_eq!(runner.stage(), OpenVinoStage::Enumerated);
        assert!(!runner.state().compiled, "enumeration is not compilation");
        assert!(runner.finish().is_err());
        // Inference is not reachable straight from enumeration: the compile
        // stage is a prerequisite, not an optional note.
        assert!(runner.record_inference("NPU", 256).is_err());
        assert_eq!(runner.stage(), OpenVinoStage::Enumerated);
        assert!(!runner.state().inference_succeeded());

        // Compiling an NPU request for another device is refused in every mode.
        assert!(runner.record_compile("CPU").is_err());
        assert!(runner.record_compile("GPU.0").is_err());
        runner.record_compile("NPU").unwrap();
        assert_eq!(runner.stage(), OpenVinoStage::Compiled);
        assert!(!runner.state().inference_succeeded());
        assert!(runner.finish().is_err(), "compilation is not a result");

        // A zero-byte output is not a completed inference.
        assert!(runner.record_inference("NPU", 0).is_err());
        assert!(!runner.state().inference_succeeded());

        runner.record_inference("NPU", 256).unwrap();
        assert_eq!(runner.stage(), OpenVinoStage::Inferred);
        assert!(runner.state().inference_succeeded());
        let receipt = runner.finish().unwrap();
        assert_eq!(receipt.compiled_device, "NPU");
        assert_eq!(receipt.requested, InferenceDevice::Npu);
        assert_eq!(receipt.api_major, 2);
    }

    #[test]
    fn openvino_model_files_are_validated_before_loading() {
        let tmp = TempModules::new();
        let dir = tmp.unique_dir();
        let xml = dir.join("model.xml");
        fs::write(&xml, b"<net/>").unwrap();
        assert_eq!(verify_model_file(&xml), Ok(()));
        assert_eq!(sidecar_bin_path(&xml), None);
        let bin = dir.join("model.bin");
        fs::write(&bin, b"weights").unwrap();
        assert_eq!(sidecar_bin_path(&xml), Some(bin));

        let onnx = dir.join("model.onnx");
        fs::write(&onnx, b"onnx-bytes").unwrap();
        assert_eq!(verify_model_file(&onnx), Ok(()));
        assert_eq!(sidecar_bin_path(&onnx), None, "ONNX has no IR weights sidecar");

        let empty = dir.join("empty.onnx");
        fs::write(&empty, b"").unwrap();
        assert!(verify_model_file(&empty).is_err());

        let unsupported = dir.join("model.txt");
        fs::write(&unsupported, b"text").unwrap();
        assert!(verify_model_file(&unsupported).is_err());

        assert!(verify_model_file(&dir.join("missing.xml")).is_err());
        assert!(verify_model_file(&dir).is_err(), "a directory is not a model file");
    }

    #[test]
    fn openvino_run_without_a_readable_model_is_a_typed_refusal() {
        let path = std::env::temp_dir().join("aurora-openvino-does-not-exist.onnx");
        let mut runner = OpenVinoModelRunner::new(ExecutionMode::Strict, InferenceDevice::Npu)
            .with_model(path);
        match runner.run() {
            Err(ComputeError::BackendUnavailable(_)) => {}
            other => panic!("run must refuse a missing model, got {other:?}"),
        }
        assert_eq!(runner.stage(), OpenVinoStage::NotStarted);
        assert!(runner.finish().is_err());
    }

    #[test]
    fn host_device_snapshot_comes_from_real_capabilities() {
        let capabilities = IntelCapabilities {
            device_class: aurora_portrait::sycl_openvino_backend::IntelDeviceClass::Xe2,
            subgroup_sizes: (1u64 << 8) | (1u64 << 16) | (1u64 << 32),
            max_subgroup_size: 32,
            local_mem_size: 64 * 1024,
            max_work_group_size: [1024, 1024, 64],
            max_work_group_count: [u32::MAX, u32::MAX, u32::MAX],
            xmx_slices: 0,
            p_cores: 1,
            e_cores: 0,
            integrated: true,
            vendor_id: 0x8086,
            device_id: 0x64a0,
        };
        let device = IntelHostDevice::from_capabilities(&capabilities);
        assert!(device.integrated);
        assert_eq!(device.memory_strategy(), IntelMemoryStrategy::UsmShared);
        assert_eq!(device.local_mem_bytes, 64 * 1024);
        assert_eq!(device.arch, IntelArch::Xe2);
        assert_eq!(
            device.choose_subgroup(IntelSubgroup::Simd32).unwrap(),
            IntelSubgroup::Simd32,
            "Xe2's reported SIMD32 bit is honoured when explicitly requested"
        );
        assert_eq!(
            device.choose_subgroup(IntelSubgroup::Simd8).unwrap(),
            IntelSubgroup::Simd8
        );
        // An iGPU keeps the lower SLM ceiling even though the device reports
        // 64 KiB per work-group.
        assert_eq!(device.slm_budget(), 16 * 1024);
        // The future stage is not claimed by the snapshot.
        assert_eq!(capabilities.xmx_slices, 0);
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
            // An inference receipt is only legal on top of a recorded compile.
            assert!(runner.record_inference(actual, 64).is_err());
            runner.record_compile(actual).unwrap();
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
