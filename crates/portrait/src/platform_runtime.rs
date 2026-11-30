//! Unified cross-platform runtime probe, AutoTune candidate aggregator, and
//! production `PixelStageFusion` router across CUDA, WGPU (Vulkan/DX12/Metal),
//! Apple Metal, AMD HIP, Intel SYCL/Level Zero, CPU SIMD, and scalar CPU.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::autotune::{
    first_batch_strict_candidates, AdapterProbeRecord, BackendTiming, CandidateSpec, ExecutionMode,
    StrictCandidateRegistry, StrictCandidateSpec, VerificationStatus,
};
use crate::compute_backend::{
    BufferId, ChainDispatchReceipt, ChainDispatchStep, ComputeBackend, ComputeError,
    ComputeMemoryBudget, CpuComputeBackend, DeviceBufferHandle, DeviceGeneration,
    DeviceResourceOwner, ExecutionReceipt, MemoryPressureLevel, PixelStageFusion,
    UnifiedDispatchReceipt,
};
use crate::cuda_backend::{self, CudaComputeBackend, FusionLaunchConfig};
use crate::device::{Backend, DeviceProbe, AUTO_GPU_PRIORITY};
use crate::hip_backend::{HipComputeBackend, HIP_CANDIDATES};
use crate::kernels::facial_smooth::{self as facial_smooth_kernel, Uniforms as FacialSmoothUniforms};
use crate::kernels::spotless::{self as spotless_kernel, SpotlessBlurParams, SpotlessParams};
use crate::metal_backend::{MetalComputeBackend, APPLE_CANDIDATES};
use crate::native_infer::backend::{
    BackendKind, BackendRequest, NamedInputs, NamedOutputs, ShapeOverrides,
};
use crate::native_infer_graph::TensorShape;
use crate::simd_ops::{self, execute_fused_simd, SimdCapabilities};
use crate::sycl_openvino_backend::{probe_level_zero, SyclComputeBackend, INTEL_CANDIDATES};
#[cfg(feature = "wgpu-backend")]
use crate::wgpu_compute::{self as wgpu_backend, WgpuBackendSelector, WgpuComputeBackend};
use crate::Image;

const fn host_platform_label() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "ios") {
        "ios"
    } else if cfg!(target_os = "android") {
        "android"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else {
        "unknown"
    }
}

/// Separate, independently sourced evidence behind one adapter probe record.
///
/// A ready driver, a visible device, a compiled kernel and an actually executed
/// verification are four different claims. Keeping them apart prevents a
/// successful `cuda_ok` / `metal_ok` open from being promoted into a false
/// "verified on this host" result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterProbeEvidence {
    pub backend: Backend,
    pub driver_ready: bool,
    pub device_available: bool,
    pub kernel_compiled: bool,
    pub execution_verified: bool,
    pub status: VerificationStatus,
}

impl AdapterProbeEvidence {
    pub const fn new(
        backend: Backend,
        driver_ready: bool,
        device_available: bool,
        kernel_compiled: bool,
        execution_verified: bool,
        status: VerificationStatus,
    ) -> Self {
        Self {
            backend,
            driver_ready,
            device_available,
            kernel_compiled,
            execution_verified,
            status,
        }
    }

    /// Structured summary appended to [`AdapterProbeRecord::notes`].
    pub fn note(&self) -> String {
        format!(
            "evidence: driver_ready={} device_available={} kernel_compiled={} execution_verified={}",
            self.driver_ready,
            self.device_available,
            self.kernel_compiled,
            self.execution_verified
        )
    }

    /// Whether every capability claim is backed by an appropriate evidence level.
    ///
    /// A device may be visible while the driver is still refusing work (e.g.
    /// HIP runtime present but no usable ICD), so `device_available` does not
    /// require `driver_ready`. Compilation and execution, however, always do.
    pub fn is_consistent(&self) -> bool {
        (!self.kernel_compiled || self.device_available)
            && (!self.execution_verified || (self.kernel_compiled && self.device_available))
    }
}

fn attach_evidence(mut notes: String, evidence: &AdapterProbeEvidence) -> String {
    debug_assert!(evidence.is_consistent(), "inconsistent probe evidence: {evidence:?}");
    notes.push_str("; ");
    notes.push_str(&evidence.note());
    notes
}

/// Probe all backends and keep the evidence for each capability separate.
///
/// This is the authoritative source used by [`probe_all_backends`]; callers
/// that need to audit *why* an adapter was marked ready can read the returned
/// evidence instead of inferring it from `driver_ready` alone.
pub fn probe_all_backends_with_evidence() -> Vec<(AdapterProbeRecord, AdapterProbeEvidence)> {
    let platform = host_platform_label();
    let mut records = Vec::new();

    // 1. NVIDIA CUDA (PTX + Driver API). `device_available()` loads the compiled
    //    PTX module; it does not execute a parity test, so `execution_verified`
    //    stays false and the verification ladder stops at `Compiled`.
    let cuda_ready = cuda_backend::device_available();
    let cuda_ev = AdapterProbeEvidence::new(
        Backend::Cuda,
        cuda_ready,
        cuda_ready,
        cuda_ready,
        false,
        if cuda_ready {
            VerificationStatus::Compiled
        } else {
            VerificationStatus::Unsupported
        },
    );
    let mut cuda_notes = if cuda_ready {
        "nvcc-compiled pixel_fusion.ptx & native_infer_ops.ptx loaded".to_string()
    } else {
        "CUDA driver or PTX module unavailable on host".to_string()
    };
    cuda_notes = attach_evidence(cuda_notes, &cuda_ev);
    records.push((
        AdapterProbeRecord {
            backend: Backend::Cuda,
            platform,
            device_name: if cuda_ready {
                "NVIDIA CUDA Device 0".to_string()
            } else {
                "none".to_string()
            },
            driver_version: if cuda_ready {
                "cuda-driver-api".to_string()
            } else {
                "unavailable".to_string()
            },
            api_version: "PTX".to_string(),
            driver_ready: cuda_ev.driver_ready,
            supports_fp32: true,
            supports_fp16: cuda_ready,
            supports_int8: cuda_ready,
            supports_subgroup: cuda_ready,
            max_workgroup_size: [1024, 1024, 64],
            max_shared_mem_bytes: 48 * 1024,
            vram_bytes: 0,
            status: cuda_ev.status,
            notes: cuda_notes,
        },
        cuda_ev,
    ));

    // 2. WGPU (Vulkan and DX12 / Metal physical selectors).
    #[cfg(feature = "wgpu-backend")]
    {
        for selector in [
            WgpuBackendSelector::Vulkan,
            WgpuBackendSelector::Dx12,
            WgpuBackendSelector::Metal,
        ] {
            match WgpuComputeBackend::new(selector) {
                Ok(backend) => {
                    let mut record = backend.probe_record();
                    let ev = AdapterProbeEvidence::new(
                        record.backend,
                        record.driver_ready,
                        record.driver_ready,
                        record.driver_ready,
                        false,
                        record.status,
                    );
                    record.status = ev.status;
                    record.notes = attach_evidence(record.notes, &ev);
                    records.push((record, ev));
                }
                Err(err) => {
                    let ev = AdapterProbeEvidence::new(
                        selector.device_backend(),
                        false,
                        false,
                        false,
                        false,
                        VerificationStatus::Unsupported,
                    );
                    records.push((
                        AdapterProbeRecord {
                            backend: selector.device_backend(),
                            platform,
                            device_name: "none".to_string(),
                            driver_version: "unavailable".to_string(),
                            api_version: format!("wgpu-{}", selector.as_str()),
                            driver_ready: false,
                            supports_fp32: false,
                            supports_fp16: false,
                            supports_int8: false,
                            supports_subgroup: false,
                            max_workgroup_size: [0, 0, 0],
                            max_shared_mem_bytes: 0,
                            vram_bytes: 0,
                            status: VerificationStatus::Unsupported,
                            notes: attach_evidence(err.to_string(), &ev),
                        },
                        ev,
                    ));
                }
            }
        }
    }

    // 3. Native Apple Metal / CoreML. Opening the device proves driver and
    //    adapter availability; it is not a parity/execution proof.
    let metal_ok = MetalComputeBackend::open().is_ok();
    let metal_ev = AdapterProbeEvidence::new(
        Backend::Metal,
        metal_ok,
        metal_ok,
        metal_ok,
        false,
        if metal_ok {
            VerificationStatus::Compiled
        } else {
            VerificationStatus::Unsupported
        },
    );
    let mut metal_notes = if metal_ok {
        "Metal runtime opened via Objective-C bridge".to_string()
    } else {
        "Requires macOS/iOS Metal.framework".to_string()
    };
    metal_notes = attach_evidence(metal_notes, &metal_ev);
    records.push((
        AdapterProbeRecord {
            backend: Backend::Metal,
            platform,
            device_name: if metal_ok {
                "Apple Metal Device".to_string()
            } else {
                "none".to_string()
            },
            driver_version: if metal_ok {
                "Metal.framework".to_string()
            } else {
                "unavailable".to_string()
            },
            api_version: "MSL".to_string(),
            driver_ready: metal_ev.driver_ready,
            supports_fp32: metal_ok,
            supports_fp16: metal_ok,
            supports_int8: false,
            supports_subgroup: metal_ok,
            max_workgroup_size: if metal_ok { [1024, 1024, 64] } else { [0, 0, 0] },
            max_shared_mem_bytes: if metal_ok { 32 * 1024 } else { 0 },
            vram_bytes: 0,
            status: metal_ev.status,
            notes: metal_notes,
        },
        metal_ev,
    ));

    // 4. AMD HIP / ROCm runtime probe: designed only, no compiled HSACO/fatbin.
    let hip_err = HipComputeBackend::new().open().err();
    let hip_device = hip_err.is_none();
    let hip_ev = AdapterProbeEvidence::new(
        Backend::Hip,
        false,
        hip_device,
        false,
        false,
        VerificationStatus::Designed,
    );
    let mut hip_notes = hip_err
        .map(|e| format!("{e}"))
        .unwrap_or_else(|| "HIP runtime available without compiled HSACO/fatbin".to_string());
    hip_notes = attach_evidence(hip_notes, &hip_ev);
    records.push((
        AdapterProbeRecord {
            backend: Backend::Hip,
            platform,
            device_name: "none".to_string(),
            driver_version: "unavailable".to_string(),
            api_version: "HIP".to_string(),
            driver_ready: false,
            supports_fp32: false,
            supports_fp16: false,
            supports_int8: false,
            supports_subgroup: false,
            max_workgroup_size: [0, 0, 0],
            max_shared_mem_bytes: 0,
            vram_bytes: 0,
            status: VerificationStatus::Designed,
            notes: hip_notes,
        },
        hip_ev,
    ));

    // 5. Intel SYCL / Level Zero: device detection does not imply a SPIR-V/ZEBIN
    //    kernel image or any executed verification.
    let lz_res = probe_level_zero();
    let lz_device = lz_res.is_ok();
    let sycl_ev = AdapterProbeEvidence::new(
        Backend::Sycl,
        lz_device,
        lz_device,
        false,
        false,
        VerificationStatus::Designed,
    );
    let mut sycl_notes = match lz_res {
        Ok(_) => "Level Zero device detected; SPIR-V/ZEBIN kernel image required".to_string(),
        Err(e) => format!("{e}"),
    };
    sycl_notes = attach_evidence(sycl_notes, &sycl_ev);
    records.push((
        AdapterProbeRecord {
            backend: Backend::Sycl,
            platform,
            device_name: if lz_device {
                "Intel Level Zero".to_string()
            } else {
                "none".to_string()
            },
            driver_version: if lz_device {
                "ze_loader".to_string()
            } else {
                "unavailable".to_string()
            },
            api_version: "LevelZero/SYCL".to_string(),
            driver_ready: sycl_ev.driver_ready,
            supports_fp32: lz_device,
            supports_fp16: false,
            supports_int8: false,
            supports_subgroup: false,
            max_workgroup_size: [0, 0, 0],
            max_shared_mem_bytes: 0,
            vram_bytes: 0,
            status: VerificationStatus::Designed,
            notes: sycl_notes,
        },
        sycl_ev,
    ));

    // 6. CPU (SIMD + scalar reference, always available and parity-verified).
    let simd = SimdCapabilities::detect();
    let simd_summary = format!(
        "sse4.1={} avx2={} fma={} neon={}",
        simd.sse4_1, simd.avx2, simd.fma, simd.neon
    );
    let cpu_ev = AdapterProbeEvidence::new(
        Backend::Cpu,
        true,
        true,
        true,
        true,
        VerificationStatus::ParityOk,
    );
    let mut cpu_notes = format!("CPU SIMD capabilities: {simd_summary}");
    cpu_notes = attach_evidence(cpu_notes, &cpu_ev);
    records.push((
        AdapterProbeRecord {
            backend: Backend::Cpu,
            platform,
            device_name: std::env::consts::ARCH.to_string(),
            driver_version: "native".to_string(),
            api_version: simd_summary,
            driver_ready: true,
            supports_fp32: true,
            supports_fp16: false,
            supports_int8: false,
            supports_subgroup: false,
            max_workgroup_size: [1, 1, 1],
            max_shared_mem_bytes: 0,
            vram_bytes: 0,
            status: VerificationStatus::ParityOk,
            notes: cpu_notes,
        },
        cpu_ev,
    ));

    records
}

/// Probes all compute backends known to this crate without fabricating any
/// hardware capability or runtime availability.
pub fn probe_all_backends() -> Vec<AdapterProbeRecord> {
    probe_all_backends_with_evidence()
        .into_iter()
        .map(|(record, _evidence)| record)
        .collect()
}

/// Classify an adapter probe as hardware, software or CPU.
///
/// A software rasterizer (WARP, SwiftShader, llvmpipe, Microsoft Basic Render
/// Driver, or a `cpu/software` device type) is never reported as hardware
/// acceleration, even though it may answer a Vulkan/DX12/Metal backend family.
/// A record whose driver is not ready is `Unknown`, never hardware.
pub fn classify_adapter(record: &AdapterProbeRecord) -> StrictAcceleration {
    if record.backend == Backend::Cpu {
        return StrictAcceleration::Cpu;
    }
    if !record.driver_ready {
        return StrictAcceleration::Unknown;
    }
    let haystack = format!(
        "{} {} {}",
        record.device_name, record.api_version, record.notes
    )
    .to_ascii_lowercase();
    const SOFTWARE_MARKERS: &[&str] = &[
        "llvmpipe",
        "swiftshader",
        "warp",
        "software",
        "basic render driver",
        "cpu/software",
    ];
    if SOFTWARE_MARKERS
        .iter()
        .any(|marker| haystack.contains(marker))
    {
        StrictAcceleration::Software
    } else {
        StrictAcceleration::Hardware
    }
}

#[cfg(test)]
mod evidence_tests {
    use super::*;

    #[test]
    fn capability_claims_are_separate_from_execution_evidence() {
        for (record, ev) in probe_all_backends_with_evidence() {
            assert_eq!(record.backend, ev.backend);
            assert_eq!(record.driver_ready, ev.driver_ready);
            assert!(ev.is_consistent());
            assert!(
                record.notes.contains("execution_verified="),
                "{} must expose evidence in its notes",
                record.backend
            );
            if ev.execution_verified {
                assert!(ev.kernel_compiled && ev.device_available);
                assert!(record.status >= VerificationStatus::ParityOk);
            }
        }
        // A compiled PTX/device open is never promoted to ParityOk evidence.
        let cuda = probe_all_backends_with_evidence()
            .into_iter()
            .find(|(_, ev)| ev.backend == Backend::Cuda)
            .unwrap()
            .1;
        assert!(!cuda.execution_verified);
        assert!(cuda.status < VerificationStatus::ParityOk || !cuda.driver_ready);
    }
}

/// Converts live host probes into `crate::device::DeviceProbe` slices for
/// explicit backend selection (`crate::device::select`).
pub fn device_probes_from_host() -> Vec<DeviceProbe> {
    let mut probes = Vec::new();
    let cuda_ok = cuda_backend::device_available();
    probes.push(DeviceProbe {
        backend: Backend::Cuda,
        driver_ready: cuda_ok,
        kernel_compiled: cuda_ok,
        fp32: true,
        fp16: cuda_ok,
        max_width: 32768,
        max_height: 32768,
    });

    #[cfg(feature = "wgpu-backend")]
    {
        for selector in [WgpuBackendSelector::Vulkan, WgpuBackendSelector::Dx12] {
            let ok = WgpuComputeBackend::new(selector).is_ok();
            probes.push(DeviceProbe {
                backend: selector.device_backend(),
                driver_ready: ok,
                kernel_compiled: ok,
                fp32: ok,
                fp16: false,
                max_width: if ok { 16384 } else { 0 },
                max_height: if ok { 16384 } else { 0 },
            });
        }
    }

    let metal_ok = MetalComputeBackend::open().is_ok();
    probes.push(DeviceProbe {
        backend: Backend::Metal,
        driver_ready: metal_ok,
        kernel_compiled: metal_ok,
        fp32: metal_ok,
        fp16: metal_ok,
        max_width: if metal_ok { 16384 } else { 0 },
        max_height: if metal_ok { 16384 } else { 0 },
    });

    probes
}

/// Aggregates every AutoTune `CandidateSpec` registered across all platform
/// backends in `aurora-portrait`.
pub fn all_autotune_candidates() -> Vec<CandidateSpec> {
    let mut specs = Vec::new();
    specs.push(cuda_backend::candidate_spec());
    #[cfg(feature = "wgpu-backend")]
    specs.extend_from_slice(wgpu_backend::candidates());
    specs.extend_from_slice(SimdCapabilities::candidates());
    specs.extend_from_slice(APPLE_CANDIDATES);
    specs.extend_from_slice(HIP_CANDIDATES);
    specs.extend_from_slice(INTEL_CANDIDATES);

    // Android QNN/Vulkan and HarmonyOS candidates are deferred (not ported).
    specs
}

// ---------------------------------------------------------------------------
// Strict candidate execution lifecycle (E03)
// ---------------------------------------------------------------------------
//
// Every strict entry point is explicit and fail-closed. Nothing here silently
// substitutes a CPU path when an accelerator is unavailable, and a software
// GPU adapter can never be presented as hardware acceleration. The host owns
// all real device handles and resources; these types only describe, validate
// and record the lifecycle.

/// Stable acceleration claim used by the strict lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StrictAcceleration {
    /// Physical GPU/NPU observed by an adapter probe.
    Hardware,
    /// CPU-backed Vulkan/DX12/Metal adapter (WARP, SwiftShader, llvmpipe, ...).
    Software,
    /// Native CPU reference path.
    Cpu,
    /// No adapter observation was supplied.
    Unknown,
}

impl StrictAcceleration {
    /// Whether this claim may be reported as hardware acceleration.
    pub const fn is_hardware(self) -> bool {
        matches!(self, Self::Hardware)
    }

    /// Whether this is a CPU execution path, including a software adapter.
    pub const fn is_software_path(self) -> bool {
        matches!(self, Self::Software | Self::Cpu)
    }

    /// Stable contract identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hardware => "hardware",
            Self::Software => "software",
            Self::Cpu => "cpu",
            Self::Unknown => "unknown",
        }
    }
}

/// Why a strict lifecycle call was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrictLifecycleError {
    /// The candidate id is not in the strict registry.
    UnknownCandidate(String),
    /// The descriptor itself is invalid.
    InvalidCandidate(String),
    /// A tuning value is outside the declared legal range.
    InvalidParameters(String),
    /// The declared demand exceeds the budget or device limits.
    ResourceEstimate(String),
    /// Resource acquisition failed; nothing was submitted.
    ResourceAcquisition(String),
    /// Strict execution cannot continue with this adapter observation.
    InadmissibleAdapter(String),
    /// A software adapter was presented as hardware acceleration.
    SoftwareAdapterAsHardware(String),
    /// The lifecycle phase does not permit this call.
    InvalidPhase { from: &'static str, to: &'static str },
    /// Execution failed on the actual device.
    Execution(String),
    /// Output correctness evidence did not clear the gate.
    OutputRejected(String),
    /// Receipt disagrees with the request or observed execution.
    ReceiptMismatch(String),
    /// Cancellation was requested or the job is no longer current.
    Cancelled,
}

impl std::fmt::Display for StrictLifecycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownCandidate(id) => write!(f, "unknown strict candidate: {id}"),
            Self::InvalidCandidate(reason) => write!(f, "invalid strict candidate: {reason}"),
            Self::InvalidParameters(reason) => write!(f, "invalid parameters: {reason}"),
            Self::ResourceEstimate(reason) => write!(f, "resource estimate refused: {reason}"),
            Self::ResourceAcquisition(reason) => write!(f, "resource acquisition failed: {reason}"),
            Self::InadmissibleAdapter(reason) => write!(f, "inadmissible adapter: {reason}"),
            Self::SoftwareAdapterAsHardware(reason) => {
                write!(f, "software adapter presented as hardware: {reason}")
            }
            Self::InvalidPhase { from, to } => {
                write!(f, "illegal lifecycle transition {from} -> {to}")
            }
            Self::Execution(reason) => write!(f, "execution failed: {reason}"),
            Self::OutputRejected(reason) => write!(f, "output rejected: {reason}"),
            Self::ReceiptMismatch(reason) => write!(f, "receipt mismatch: {reason}"),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for StrictLifecycleError {}

/// Lifecycle phase of one strict job. Transitions only move forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrictPhase {
    Enumerated,
    ParametersValidated,
    ResourcesEstimated,
    ResourcesAcquired,
    Executing,
    AwaitingOutput,
    OutputValidated,
    ReceiptCollected,
    ResourcesReleased,
    Cancelled,
    Refused,
}

impl StrictPhase {
    /// Stable identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enumerated => "enumerated",
            Self::ParametersValidated => "parameters_validated",
            Self::ResourcesEstimated => "resources_estimated",
            Self::ResourcesAcquired => "resources_acquired",
            Self::Executing => "executing",
            Self::AwaitingOutput => "awaiting_output",
            Self::OutputValidated => "output_validated",
            Self::ReceiptCollected => "receipt_collected",
            Self::ResourcesReleased => "resources_released",
            Self::Cancelled => "cancelled",
            Self::Refused => "refused",
        }
    }

    /// Whether this phase is terminal.
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::ResourcesReleased | Self::Cancelled | Self::Refused)
    }

    fn permits(self, next: Self) -> bool {
        use StrictPhase as P;
        match self {
            P::Enumerated => matches!(next, P::ParametersValidated | P::Cancelled | P::Refused),
            P::ParametersValidated => matches!(next, P::ResourcesEstimated | P::Cancelled | P::Refused),
            P::ResourcesEstimated => matches!(next, P::ResourcesAcquired | P::Cancelled | P::Refused),
            P::ResourcesAcquired => matches!(next, P::Executing | P::Cancelled | P::Refused),
            P::Executing => matches!(next, P::AwaitingOutput | P::Cancelled | P::Refused),
            P::AwaitingOutput => matches!(next, P::OutputValidated | P::Cancelled | P::Refused),
            P::OutputValidated => matches!(next, P::ReceiptCollected | P::Cancelled | P::Refused),
            P::ReceiptCollected => matches!(next, P::ResourcesReleased | P::Cancelled),
            P::ResourcesReleased | P::Cancelled | P::Refused => false,
        }
    }
}

/// Checked resource estimate for one strict launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrictResourceEstimate {
    /// Host RAM bytes to charge.
    pub host_bytes: u64,
    /// Device-local bytes to charge.
    pub device_bytes: u64,
    /// CPU workers to occupy.
    pub cpu_workers: u32,
    /// GPU dispatches to occupy.
    pub gpu_in_flight: u32,
}

impl StrictResourceEstimate {
    /// Validate that the demand is bounded and non-empty.
    pub fn validate(&self) -> Result<(), StrictLifecycleError> {
        if self.host_bytes == 0 && self.device_bytes == 0 {
            return Err(StrictLifecycleError::ResourceEstimate(
                "a launch must charge at least one memory pool".to_owned(),
            ));
        }
        if self.cpu_workers == 0 && self.gpu_in_flight == 0 {
            return Err(StrictLifecycleError::ResourceEstimate(
                "a launch must use at least one worker slot".to_owned(),
            ));
        }
        Ok(())
    }

    /// Whether the demand fits inside the candidate's limits and the live
    /// router memory budget.
    pub fn fits(&self, candidate: &StrictCandidateSpec, budget: &ComputeMemoryBudget) -> bool {
        self.device_bytes <= candidate.resources.max_vram_bytes
            && self.host_bytes <= candidate.resources.max_staging_bytes
            && self.cpu_workers <= candidate.resources.max_threads_per_group
            && self.gpu_in_flight <= candidate.resources.max_concurrent_dispatches
            && self.device_bytes <= budget.max_vram_bytes
            && self.host_bytes <= budget.max_host_staging_bytes
    }
}

/// A non-transferable local resource charge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrictResourceGrant {
    /// Opaque host-minted token.
    pub token: String,
    /// Candidate the grant is bound to.
    pub candidate_id: String,
    /// Exact estimate this grant funds.
    pub estimate: StrictResourceEstimate,
}

/// Evidence observed by the host at the presentable output boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct StrictOutputObservation {
    /// Acceleration claim from an independent adapter probe.
    pub acceleration: StrictAcceleration,
    /// Whether execution actually completed.
    pub completed: bool,
    /// Maximum absolute error against the candidate's reference.
    pub max_abs_error: Option<f32>,
    /// PSNR against the reference, when measured.
    pub psnr_db: Option<f32>,
    /// Reference identity, required by parity-gated candidates.
    pub reference: Option<String>,
    /// Samples compared.
    pub compared_samples: Option<u64>,
    /// Whole-output elapsed microseconds from submit to presentable output.
    pub output_ready_us: u64,
}

/// Receipt collected after a strict run. Never claims a fallback as success.
#[derive(Clone, Debug, PartialEq)]
pub struct StrictLifecycleReceipt {
    /// Candidate that actually ran.
    pub candidate_id: String,
    /// Backend family on the wire.
    pub backend: Backend,
    /// Independently observed acceleration.
    pub acceleration: StrictAcceleration,
    /// Execution status.
    pub completed: bool,
    /// Whole-output elapsed microseconds.
    pub output_ready_us: u64,
    /// Host/device bytes transferred.
    pub host_to_device_bytes: u64,
    pub device_to_host_bytes: u64,
    /// Correctness evidence from the output gate.
    pub max_abs_error: Option<f32>,
    pub psnr_db: Option<f32>,
    pub reference: Option<String>,
    /// No fallback is ever recorded here: a strict run cannot fall back.
    pub fallback_reason: Option<String>,
}

impl StrictLifecycleReceipt {
    /// A receipt for a refused strict run: zero cost, no output, explicit reason.
    pub fn refused(candidate_id: impl Into<String>, backend: Backend, reason: String) -> Self {
        Self {
            candidate_id: candidate_id.into(),
            backend,
            acceleration: StrictAcceleration::Unknown,
            completed: false,
            output_ready_us: 0,
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            max_abs_error: None,
            psnr_db: None,
            reference: None,
            fallback_reason: Some(reason),
        }
    }
}

/// One strict job's full lifecycle state.
#[derive(Clone, Debug, PartialEq)]
pub struct StrictJob {
    /// Unique local job id.
    pub id: u64,
    /// Candidate selected before execution. No substitution is allowed.
    pub candidate_id: String,
    /// Current phase.
    pub phase: StrictPhase,
    /// Phases already completed, in order.
    pub history: Vec<StrictPhase>,
    /// Validated tuning values.
    pub parameters: Vec<(String, u32)>,
    /// Checked resource estimate, when computed.
    pub estimate: Option<StrictResourceEstimate>,
    /// Live resource grant, when acquired.
    pub grant: Option<StrictResourceGrant>,
    /// Collected receipt, when available.
    pub receipt: Option<StrictLifecycleReceipt>,
    /// Acceleration derived from the adapter probe that actually executed the
    /// job, then cross-checked against the output observation. This is the
    /// authoritative value `collect_receipt` compares the receipt against; a
    /// caller cannot substitute a different claim at the receipt stage.
    pub observed_acceleration: Option<StrictAcceleration>,
    /// Output produced by strict execution, until `await_output` collects it.
    pub output: Option<StrictExecutionOutput>,
    /// Why this job was refused, when it was.
    pub refusal: Option<String>,
}

impl StrictJob {
    fn advance(&mut self, next: StrictPhase) -> Result<(), StrictLifecycleError> {
        if !self.phase.permits(next) {
            return Err(StrictLifecycleError::InvalidPhase {
                from: self.phase.as_str(),
                to: next.as_str(),
            });
        }
        self.phase = next;
        self.history.push(next);
        Ok(())
    }

    /// Move a live job to the terminal `Refused` phase.
    ///
    /// A refusal is not an execution failure, so this returns a structural
    /// error only when the current phase cannot be refused at all; an applied
    /// refusal is `Ok` and records the reason in [`Self::refusal`].
    fn refuse(&mut self, reason: impl Into<String>) -> Result<(), StrictLifecycleError> {
        if self.phase.is_terminal() || !self.phase.permits(StrictPhase::Refused) {
            return Err(StrictLifecycleError::InvalidPhase {
                from: self.phase.as_str(),
                to: StrictPhase::Refused.as_str(),
            });
        }
        self.advance(StrictPhase::Refused)?;
        self.refusal = Some(reason.into());
        Ok(())
    }
}

/// Concrete input for one strict candidate execution. Each variant names the
/// real entry point that the candidate class executes; a mismatch between the
/// selected candidate and the supplied input kind is refused, never coerced.
pub enum StrictExecutionInput<'a> {
    /// Fused RGBA8 point operations (RAW base color grading).
    FusedPixel {
        image: &'a Image,
        fusion: &'a PixelStageFusion,
    },
    /// NCHW f32 bilinear resize; `out` receives the resized tensor.
    BilinearResize {
        input: &'a [f32],
        input_shape: TensorShape,
        output_shape: TensorShape,
        scale_h: f32,
        scale_w: f32,
        align_corners: bool,
        out: &'a mut [f32],
    },
    /// Bilateral detail/denoise over RGBA8.
    BilateralDetail {
        source: &'a Image,
        blur_source: &'a Image,
        face_mask: &'a Image,
        skin_mask: Option<&'a Image>,
        blur: SpotlessBlurParams,
        params: SpotlessParams,
    },
    /// Native inference graph on the candidate's backend.
    Inference {
        backend: BackendKind,
        model: &'a [u8],
        shapes: &'a ShapeOverrides,
        inputs: &'a NamedInputs<'a>,
    },
    /// Local facial-smooth pixel composite.
    FacialSmooth {
        source: &'a Image,
        base: &'a Image,
        residual: &'a Image,
        mask_r: &'a [u8],
        mask_b: &'a [u8],
        skin_mask: &'a [u8],
        uniforms: FacialSmoothUniforms,
    },
}

/// Output of one strict execution. The payload is the real result of the
/// candidate's registered entry, not a placeholder.
#[derive(Clone, Debug, PartialEq)]
pub enum StrictExecutionOutput {
    /// RGBA8 image result.
    Rgba8(Image),
    /// NCHW f32 tensor result.
    Tensor { shape: TensorShape, values: Vec<f32> },
    /// Named inference outputs.
    Inference(NamedOutputs),
}

fn backend_kind_for(backend: Backend) -> Option<BackendKind> {
    match backend {
        Backend::Cpu => Some(BackendKind::Cpu),
        Backend::Cuda => Some(BackendKind::Cuda),
        Backend::Metal => Some(BackendKind::Metal),
        Backend::Dx12 => Some(BackendKind::Dx12),
        Backend::OpenCl => Some(BackendKind::OpenCl),
        Backend::Vulkan | Backend::Hip | Backend::Sycl | Backend::Npu => None,
    }
}

/// Strict lifecycle engine. The registry is fixed at construction; host code
/// supplies real adapter evidence and real execution through [`FusionRouter`].
///
/// This mirrors `aurora_performance_contracts::StrictCandidateLifecycle` stage
/// for stage, but it is intentionally not a Rust `impl` of that trait:
/// `aurora-portrait` does not depend on the contracts crate, so the two sides
/// stay in step through the same stable string vocabulary rather than through
/// the type system. Each side keeps its own compile-time vocabulary test.
pub struct StrictCandidateRuntime {
    registry: StrictCandidateRegistry,
    jobs: std::collections::BTreeMap<u64, StrictJob>,
    next_job: u64,
    next_grant: u64,
}

impl Default for StrictCandidateRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl StrictCandidateRuntime {
    /// Runtime with the first batch of five real executable candidates.
    pub fn new() -> Self {
        Self {
            registry: first_batch_strict_candidates(),
            jobs: std::collections::BTreeMap::new(),
            next_job: 1,
            next_grant: 1,
        }
    }

    /// Runtime with a caller-supplied strict registry.
    pub fn with_registry(registry: StrictCandidateRegistry) -> Self {
        Self {
            registry,
            jobs: std::collections::BTreeMap::new(),
            next_job: 1,
            next_grant: 1,
        }
    }

    /// 1. `enumerate_candidates`: list all strict candidates, or one family.
    /// No ranking, no scoring and no selection happens here.
    pub fn enumerate_candidates(
        &self,
        algorithm_id: Option<&str>,
    ) -> Vec<&StrictCandidateSpec> {
        self.registry
            .all()
            .iter()
            .filter(|candidate| {
                algorithm_id.is_none_or(|algorithm| candidate.spec.algorithm_id == algorithm)
            })
            .collect()
    }

    fn descriptor(&self, candidate_id: &str) -> Result<&StrictCandidateSpec, StrictLifecycleError> {
        let candidate = self
            .registry
            .get(candidate_id)
            .ok_or_else(|| StrictLifecycleError::UnknownCandidate(candidate_id.to_owned()))?;
        candidate
            .validate()
            .map_err(|reason| StrictLifecycleError::InvalidCandidate(reason.to_owned()))?;
        Ok(candidate)
    }

    fn job_mut(&mut self, job_id: u64) -> Result<&mut StrictJob, StrictLifecycleError> {
        self.jobs
            .get_mut(&job_id)
            .ok_or_else(|| StrictLifecycleError::Execution(format!("unknown job {job_id}")))
    }

    fn begin_job(&mut self, candidate_id: &str) -> Result<u64, StrictLifecycleError> {
        self.descriptor(candidate_id)?;
        let id = self.next_job;
        self.next_job = self.next_job.checked_add(1).ok_or_else(|| {
            StrictLifecycleError::Execution("strict job id space exhausted".to_owned())
        })?;
        self.jobs.insert(
            id,
            StrictJob {
                id,
                candidate_id: candidate_id.to_owned(),
                phase: StrictPhase::Enumerated,
                history: vec![StrictPhase::Enumerated],
                parameters: Vec::new(),
                estimate: None,
                grant: None,
                receipt: None,
                observed_acceleration: None,
                output: None,
                refusal: None,
            },
        );
        Ok(id)
    }

    /// 2. `validate_parameters`: check every supplied value against the
    /// candidate's declared legal range. Unknown names are refused.
    pub fn validate_parameters(
        &mut self,
        job_id: u64,
        values: &[(&str, u32)],
    ) -> Result<(), StrictLifecycleError> {
        let candidate_id = self.job_mut(job_id)?.candidate_id.clone();
        let candidate = self.descriptor(&candidate_id)?.clone();
        let job = self.job_mut(job_id)?;
        for (name, value) in values {
            let bound = candidate.spec.params.iter().find(|bound| bound.name() == *name).ok_or_else(
                || StrictLifecycleError::InvalidParameters(format!("undeclared parameter {name}")),
            )?;
            bound.check_u32(*value).map_err(|reason| {
                StrictLifecycleError::InvalidParameters(reason.to_string())
            })?;
        }
        job.parameters = values
            .iter()
            .map(|(name, value)| ((*name).to_owned(), *value))
            .collect();
        job.advance(StrictPhase::ParametersValidated)
    }

    /// 3. `estimate_resources`: compute and check this launch's resource
    /// demand. No allocation happens here.
    pub fn estimate_resources(
        &mut self,
        job_id: u64,
        estimate: StrictResourceEstimate,
        budget: &ComputeMemoryBudget,
    ) -> Result<(), StrictLifecycleError> {
        estimate.validate()?;
        let candidate_id = self.job_mut(job_id)?.candidate_id.clone();
        let candidate = self.descriptor(&candidate_id)?.clone();
        if !estimate.fits(&candidate, budget) {
            return Err(StrictLifecycleError::ResourceEstimate(
                "declared demand exceeds candidate or router budget".to_owned(),
            ));
        }
        let job = self.job_mut(job_id)?;
        job.estimate = Some(estimate);
        job.advance(StrictPhase::ResourcesEstimated)
    }

    /// 4. `acquire_resources`: reserve the checked demand. The host must keep
    /// the reservation live until [`Self::release_resources`].
    pub fn acquire_resources(&mut self, job_id: u64) -> Result<StrictResourceGrant, StrictLifecycleError> {
        let (estimate, candidate_id) = {
            let job = self.jobs.get(&job_id).ok_or_else(|| {
                StrictLifecycleError::Execution(format!("unknown job {job_id}"))
            })?;
            let estimate = job.estimate.ok_or_else(|| {
                StrictLifecycleError::ResourceAcquisition(
                    "estimate_resources was not called".to_owned(),
                )
            })?;
            (estimate, job.candidate_id.clone())
        };
        let token = self.next_grant;
        self.next_grant = self.next_grant.checked_add(1).ok_or_else(|| {
            StrictLifecycleError::ResourceAcquisition("grant id space exhausted".to_owned())
        })?;
        let grant = StrictResourceGrant {
            token: format!("strict-grant-{token}"),
            candidate_id,
            estimate,
        };
        let job = self.job_mut(job_id)?;
        job.grant = Some(grant.clone());
        job.advance(StrictPhase::ResourcesAcquired)?;
        Ok(grant)
    }

    /// 5. `execute_strict`: submit exactly the selected candidate. The adapter
    /// observation is derived from the host's real probe record via
    /// [`classify_adapter`], never from a caller-supplied acceleration claim: a
    /// caller that asserts `Hardware` for a software adapter is rejected, and
    /// no CPU substitution is attempted.
    pub fn execute_strict(
        &mut self,
        job_id: u64,
        adapter: Option<&AdapterProbeRecord>,
        router: &mut FusionRouter,
        input: StrictExecutionInput<'_>,
    ) -> Result<(), StrictLifecycleError> {
        let candidate_id = self.job_mut(job_id)?.candidate_id.clone();
        let candidate = self.descriptor(&candidate_id)?.clone();
        let backend = candidate.spec.backend;
        let requires_hardware = candidate.requires_hardware;
        if !candidate.is_executable() {
            return Err(StrictLifecycleError::OutputRejected(format!(
                "candidate {} has no executable implementation",
                candidate.spec.id
            )));
        }
        // Acceleration is authoritative only when derived from a probe record.
        // The probe must also name the exact backend the candidate is bound to,
        // so a GPU adapter can never service a CPU candidate (or vice versa).
        let record = adapter.ok_or_else(|| {
            StrictLifecycleError::InadmissibleAdapter(
                "no adapter probe record was supplied".to_owned(),
            )
        })?;
        if record.backend != backend {
            return Err(StrictLifecycleError::InadmissibleAdapter(format!(
                "adapter probe names {:?} but the candidate runs on {:?}",
                record.backend, backend
            )));
        }
        // A probe whose driver is not ready did not observe a usable backend.
        // `classify_adapter` treats CPU as always present, so check readiness
        // explicitly before trusting its answer for any family.
        if !record.driver_ready {
            return Err(StrictLifecycleError::InadmissibleAdapter(
                "adapter probe is not ready; the backend was not observed".to_owned(),
            ));
        }
        let acceleration = classify_adapter(record);
        if acceleration == StrictAcceleration::Unknown {
            return Err(StrictLifecycleError::InadmissibleAdapter(
                "adapter probe is not ready; no acceleration can be observed".to_owned(),
            ));
        }
        if requires_hardware {
            match acceleration {
                StrictAcceleration::Software => {
                    return Err(StrictLifecycleError::SoftwareAdapterAsHardware(candidate_id));
                }
                StrictAcceleration::Cpu => {
                    return Err(StrictLifecycleError::InadmissibleAdapter(
                        "hardware-only candidate cannot run on the CPU reference path".to_owned(),
                    ));
                }
                StrictAcceleration::Unknown => unreachable!("checked above"),
                StrictAcceleration::Hardware => {}
            }
        }
        // A CPU candidate must run the CPU reference path exactly; a software
        // GPU adapter is not the CPU reference and must not be recorded as one.
        match (backend, acceleration) {
            (Backend::Cpu, StrictAcceleration::Hardware) => {
                return Err(StrictLifecycleError::InadmissibleAdapter(
                    "CPU candidate cannot claim hardware acceleration".to_owned(),
                ));
            }
            (Backend::Cpu, StrictAcceleration::Software) => {
                return Err(StrictLifecycleError::InadmissibleAdapter(
                    "CPU candidate must run on the CPU reference path, not a software GPU adapter"
                        .to_owned(),
                ));
            }
            (strict_backend, accel)
                if strict_backend != Backend::Cpu && !accel.is_hardware() =>
            {
                return Err(StrictLifecycleError::InadmissibleAdapter(format!(
                    "{strict_backend:?} candidate requires a physical accelerator"
                )));
            }
            _ => {}
        }

        // Dispatch to the candidate's real entry point. The input kind must
        // match the registered algorithm; a mismatch is refused.
        let executed = match (candidate.spec.algorithm_id, input) {
            ("raw_base_color", StrictExecutionInput::FusedPixel { image, fusion }) => {
                let outcome = router
                    .dispatch_pixel_fusion(image, fusion, ExecutionMode::Strict, Some(backend))
                    .map_err(|error| StrictLifecycleError::Execution(error.to_string()))?;
                if outcome.fallback_reason.is_some() {
                    return Err(StrictLifecycleError::Execution(
                        "strict dispatch reported a fallback".to_owned(),
                    ));
                }
                StrictExecutionOutput::Rgba8(outcome.image)
            }
            (
                "image_resize_bilinear",
                StrictExecutionInput::BilinearResize {
                    input,
                    input_shape,
                    output_shape,
                    scale_h,
                    scale_w,
                    align_corners,
                    out,
                },
            ) => {
                simd_ops::resize_bilinear_nchw_simd(
                    input,
                    input_shape,
                    out,
                    output_shape,
                    scale_h,
                    scale_w,
                    align_corners,
                )
                .map_err(|error| StrictLifecycleError::Execution(error.to_string()))?;
                StrictExecutionOutput::Tensor {
                    shape: output_shape,
                    values: out.to_vec(),
                }
            }
            (
                "denoise_detail_bilateral",
                StrictExecutionInput::BilateralDetail {
                    source,
                    blur_source,
                    face_mask,
                    skin_mask,
                    blur,
                    params,
                },
            ) => {
                let output = spotless_kernel::apply_bilateral_difference(
                    source,
                    blur_source,
                    face_mask,
                    skin_mask,
                    blur,
                    params,
                )
                .map_err(|error| StrictLifecycleError::Execution(format!("{error:?}")))?;
                StrictExecutionOutput::Rgba8(output)
            }
            (
                "portrait_base_inference",
                StrictExecutionInput::Inference {
                    backend: requested,
                    model,
                    shapes,
                    inputs,
                },
            ) => {
                let expected = backend_kind_for(backend).ok_or_else(|| {
                    StrictLifecycleError::InadmissibleAdapter(
                        "candidate backend has no native inference kind".to_owned(),
                    )
                })?;
                if requested != expected {
                    return Err(StrictLifecycleError::Execution(
                        "inference input requests another backend".to_owned(),
                    ));
                }
                let (_session, outputs) = crate::native_infer::dispatch::open_and_run(
                    BackendRequest::Only(requested),
                    model,
                    shapes,
                    inputs,
                    |outputs| Ok::<_, String>(outputs),
                )
                .map_err(|error| StrictLifecycleError::Execution(error.to_string()))?;
                StrictExecutionOutput::Inference(outputs)
            }
            (
                "portrait_local_pixel_facial_smooth",
                StrictExecutionInput::FacialSmooth {
                    source,
                    base,
                    residual,
                    mask_r,
                    mask_b,
                    skin_mask,
                    uniforms,
                },
            ) => {
                let output = facial_smooth_kernel::apply(
                    source, base, residual, mask_r, mask_b, skin_mask, uniforms,
                )
                .map_err(|error| StrictLifecycleError::Execution(format!("{error:?}")))?;
                StrictExecutionOutput::Rgba8(output)
            }
            (_, _) => {
                return Err(StrictLifecycleError::Execution(
                    "execution input kind does not match the registered candidate".to_owned(),
                ));
            }
        };
        let job = self.job_mut(job_id)?;
        job.observed_acceleration = Some(acceleration);
        job.output = Some(executed);
        job.advance(StrictPhase::Executing)?;
        Ok(())
    }

    /// 6. `await_output`: the host observes the presentable output boundary and
    /// collects the result. No ready timestamp is fabricated from a launch or
    /// kernel time; a missing presentable boundary is an error.
    pub fn await_output(
        &mut self,
        job_id: u64,
        observation: StrictOutputObservation,
    ) -> Result<StrictExecutionOutput, StrictLifecycleError> {
        if !observation.completed || observation.output_ready_us == 0 {
            return Err(StrictLifecycleError::Execution(
                "no presentable output was observed".to_owned(),
            ));
        }
        let job = self.job_mut(job_id)?;
        job.advance(StrictPhase::AwaitingOutput)?;
        job.output.take().ok_or_else(|| {
            StrictLifecycleError::Execution("strict run produced no output".to_owned())
        })
    }

    /// 7. `validate_output`: apply the candidate's correctness gate to the
    /// observed output. A missing reference or out-of-bound error is refused.
    pub fn validate_output(
        &mut self,
        job_id: u64,
        observation: &StrictOutputObservation,
    ) -> Result<(), StrictLifecycleError> {
        let (candidate_id, executed_acceleration) = {
            let job = self.jobs.get(&job_id).ok_or_else(|| {
                StrictLifecycleError::Execution(format!("unknown job {job_id}"))
            })?;
            (job.candidate_id.clone(), job.observed_acceleration)
        };
        let candidate = self.descriptor(&candidate_id)?.clone();
        if !candidate.is_executable() {
            return Err(StrictLifecycleError::OutputRejected(
                "candidate has no executable implementation".to_owned(),
            ));
        }
        // The observation must describe the adapter that actually executed the
        // job. Validating with a different acceleration than the one derived at
        // execution time would let a software run be re-labelled after the fact.
        let Some(executed_acceleration) = executed_acceleration else {
            return Err(StrictLifecycleError::InadmissibleAdapter(
                "no adapter observation was recorded during execution".to_owned(),
            ));
        };
        if observation.acceleration != executed_acceleration {
            return Err(StrictLifecycleError::InadmissibleAdapter(
                "output observation disagrees with the adapter that executed the candidate"
                    .to_owned(),
            ));
        }
        if observation.acceleration == StrictAcceleration::Unknown {
            return Err(StrictLifecycleError::InadmissibleAdapter(
                "no adapter observation at output boundary".to_owned(),
            ));
        }
        if candidate.requires_hardware && !observation.acceleration.is_hardware() {
            return Err(StrictLifecycleError::SoftwareAdapterAsHardware(
                candidate_id.clone(),
            ));
        }
        if candidate.spec.backend == Backend::Cpu
            && observation.acceleration != StrictAcceleration::Cpu
        {
            return Err(StrictLifecycleError::InadmissibleAdapter(
                "CPU candidate output was observed on a non-CPU adapter".to_owned(),
            ));
        }
        if candidate.require_reference && observation.reference.is_none() {
            return Err(StrictLifecycleError::OutputRejected(
                "parity gate requires a named reference".to_owned(),
            ));
        }
        if let (Some(limit), Some(actual)) = (candidate.max_abs_error, observation.max_abs_error) {
            if !actual.is_finite() || actual > limit {
                return Err(StrictLifecycleError::OutputRejected(
                    "maximum absolute error exceeds the gate".to_owned(),
                ));
            }
        }
        if let (Some(limit), Some(actual)) = (candidate.min_psnr_db, observation.psnr_db) {
            if !actual.is_finite() || actual < limit {
                return Err(StrictLifecycleError::OutputRejected(
                    "PSNR is below the gate".to_owned(),
                ));
            }
        }
        let job = self.job_mut(job_id)?;
        job.observed_acceleration = Some(observation.acceleration);
        job.advance(StrictPhase::OutputValidated)
    }

    /// 8. `collect_receipt`: publish the one strict receipt for this job.
    /// A receipt can be collected only after output validation.
    pub fn collect_receipt(
        &mut self,
        job_id: u64,
        receipt: StrictLifecycleReceipt,
    ) -> Result<StrictLifecycleReceipt, StrictLifecycleError> {
        let (candidate_id, validated_acceleration) = {
            let job = self.jobs.get(&job_id).ok_or_else(|| {
                StrictLifecycleError::Execution(format!("unknown job {job_id}"))
            })?;
            (job.candidate_id.clone(), job.observed_acceleration)
        };
        let candidate = self.descriptor(&candidate_id)?.clone();
        if receipt.candidate_id != candidate_id {
            return Err(StrictLifecycleError::ReceiptMismatch(
                "receipt names another candidate".to_owned(),
            ));
        }
        // The wire backend must be the one the candidate is bound to; a CPU run
        // cannot be filed under a CUDA receipt, and vice versa.
        if receipt.backend != candidate.spec.backend {
            return Err(StrictLifecycleError::ReceiptMismatch(format!(
                "receipt backend {:?} does not match the executed candidate backend {:?}",
                receipt.backend, candidate.spec.backend
            )));
        }
        if receipt.fallback_reason.is_some() || !receipt.completed {
            return Err(StrictLifecycleError::ReceiptMismatch(
                "a strict receipt cannot describe a fallback or incomplete run".to_owned(),
            ));
        }
        // The receipt's acceleration must be the one the output validation
        // observed, not a value supplied fresh at receipt time.
        let Some(validated_acceleration) = validated_acceleration else {
            return Err(StrictLifecycleError::ReceiptMismatch(
                "receipt collected before the output observation was validated".to_owned(),
            ));
        };
        if receipt.acceleration == StrictAcceleration::Unknown {
            return Err(StrictLifecycleError::ReceiptMismatch(
                "receipt has no adapter observation".to_owned(),
            ));
        }
        if receipt.acceleration != validated_acceleration {
            return Err(StrictLifecycleError::ReceiptMismatch(
                "receipt acceleration disagrees with the validated output observation".to_owned(),
            ));
        }
        if candidate.spec.backend == Backend::Cpu
            && receipt.acceleration != StrictAcceleration::Cpu
        {
            return Err(StrictLifecycleError::InadmissibleAdapter(
                "a CPU candidate receipt must record the CPU reference path".to_owned(),
            ));
        }
        if candidate.requires_hardware && !receipt.acceleration.is_hardware() {
            return Err(StrictLifecycleError::SoftwareAdapterAsHardware(candidate_id));
        }
        let job = self.job_mut(job_id)?;
        job.advance(StrictPhase::ReceiptCollected)?;
        job.receipt = Some(receipt.clone());
        Ok(receipt)
    }

    /// 9. `cancel`: request cancellation. Terminal jobs cannot be revived.
    pub fn cancel(&mut self, job_id: u64) -> Result<(), StrictLifecycleError> {
        let job = self.job_mut(job_id)?;
        if job.phase == StrictPhase::ReceiptCollected {
            return Err(StrictLifecycleError::InvalidPhase {
                from: job.phase.as_str(),
                to: StrictPhase::Cancelled.as_str(),
            });
        }
        if job.phase.is_terminal() {
            return Err(StrictLifecycleError::InvalidPhase {
                from: job.phase.as_str(),
                to: StrictPhase::Cancelled.as_str(),
            });
        }
        job.advance(StrictPhase::Cancelled)
    }

    /// 10. `release_resources`: release the grant. Only callable after a
    /// receipt was collected, or on a cancelled/refused job.
    pub fn release_resources(&mut self, job_id: u64) -> Result<(), StrictLifecycleError> {
        let job = self.job_mut(job_id)?;
        if job.grant.is_none() {
            return Err(StrictLifecycleError::ResourceAcquisition(
                "no live grant to release".to_owned(),
            ));
        }
        if job.phase == StrictPhase::ReceiptCollected {
            job.advance(StrictPhase::ResourcesReleased)?;
        } else if matches!(job.phase, StrictPhase::Cancelled | StrictPhase::Refused) {
            // Terminal cleanup does not re-enter the forward phase chain.
            job.phase = StrictPhase::ResourcesReleased;
            job.history.push(StrictPhase::ResourcesReleased);
        } else {
            return Err(StrictLifecycleError::InvalidPhase {
                from: job.phase.as_str(),
                to: StrictPhase::ResourcesReleased.as_str(),
            });
        }
        self.job_mut(job_id)?.grant = None;
        Ok(())
    }

    /// Read-only view of one strict job.
    pub fn job(&self, job_id: u64) -> Option<&StrictJob> {
        self.jobs.get(&job_id)
    }

    /// Begin a strict job. This is the entry that fixes the candidate; it is
    /// separate from `enumerate_candidates` so enumeration cannot mutate state.
    pub fn begin_strict_job(&mut self, candidate_id: &str) -> Result<u64, StrictLifecycleError> {
        self.begin_job(candidate_id)
    }

    /// Explicitly refuse a job with a reason. Terminal jobs cannot be refused
    /// again. Host code calls this when external gates (lifecycle owner,
    /// pressure, policy version) veto the job before submission.
    ///
    /// A refusal is a lifecycle decision, not an execution failure, so an
    /// applied refusal returns `Ok(())` (the reason is recorded in
    /// [`StrictJob::refusal`]); only an unknown job or a phase that cannot be
    /// refused yields an error. Any live grant is released before returning,
    /// so refusing with `?` can never leak reserved resources.
    pub fn reject_job(
        &mut self,
        job_id: u64,
        reason: impl Into<String>,
    ) -> Result<(), StrictLifecycleError> {
        let job = self.jobs.get_mut(&job_id).ok_or_else(|| {
            StrictLifecycleError::Execution(format!("unknown job {job_id}"))
        })?;
        job.refuse(reason)?;
        // The caller has no path back to `release_resources` once it returns,
        // and a refused job has no work in flight; release synchronously.
        if job.grant.is_some() {
            job.phase = StrictPhase::ResourcesReleased;
            job.history.push(StrictPhase::ResourcesReleased);
            job.grant = None;
        }
        Ok(())
    }
}

/// Outcome returned by [`FusionRouter::dispatch_pixel_fusion`].
#[derive(Clone, Debug)]
pub struct RoutedFusionOutcome {
    pub image: Image,
    pub receipt: ExecutionReceipt,
    pub timing: BackendTiming,
    pub fallback_reason: Option<String>,
}

/// Linear work-group shape reported by the router's fused pixel receipts.
///
/// The fused pixel kernel is launched as one thread per RGBA8 pixel across a
/// 1-D grid, so the reported geometry is backend-independent.
pub const PIXEL_FUSION_ROUTER_BLOCK: [u32; 3] = [256, 1, 1];

fn pixel_fusion_grid(pixel_count: usize) -> [u32; 3] {
    let threads = PIXEL_FUSION_ROUTER_BLOCK[0] as usize;
    let groups = pixel_count.div_ceil(threads).max(1);
    [u32::try_from(groups).unwrap_or(u32::MAX), 1, 1]
}

fn elapsed_ns(started: &Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

/// Converts a backend-local [`ExecutionReceipt`] plus its [`BackendTiming`]
/// telemetry into the router's cross-backend [`UnifiedDispatchReceipt`].
///
/// The launch grid is derived from the receipt's pixel count using the router's
/// linear work-group shape, so one record shape is logged for CUDA, WGPU and CPU.
/// When a backend reports its real launch geometry, use
/// [`to_unified_receipt_with_launch`] instead; this entry point keeps the
/// logical, backend-independent shape.
pub fn to_unified_receipt(
    receipt: &ExecutionReceipt,
    timing: &BackendTiming,
    owner: DeviceResourceOwner,
    fallback_reason: Option<String>,
) -> UnifiedDispatchReceipt {
    to_unified_receipt_with_launch(receipt, timing, owner, fallback_reason, None)
}

/// Builds a [`UnifiedDispatchReceipt`] that preserves a backend's measured
/// transfer bytes and, when available, its real launch geometry.
///
/// `launch` is `(grid, block)`. A backend that does not expose a launch record
/// (CPU, Metal, HIP, SYCL) passes `None` and the receipt falls back to the
/// router's logical linear shape, which is explicitly *not* execution evidence.
pub fn to_unified_receipt_with_launch(
    receipt: &ExecutionReceipt,
    timing: &BackendTiming,
    owner: DeviceResourceOwner,
    fallback_reason: Option<String>,
    launch: Option<([u32; 3], [u32; 3])>,
) -> UnifiedDispatchReceipt {
    let (grid, block) = launch.unwrap_or_else(|| {
        (
            pixel_fusion_grid(receipt.pixel_count),
            PIXEL_FUSION_ROUTER_BLOCK,
        )
    });
    UnifiedDispatchReceipt::new(
        owner,
        grid,
        block,
        timing.h2d_bytes,
        timing.d2h_bytes,
        timing.wall_ns,
        fallback_reason,
    )
}

/// Stateful cross-platform router that caches live backend contexts and
/// dispatches [`PixelStageFusion`] under strict or auto-fallback policies.
///
/// Every accelerator slot is *long-lived*: the device context, stream/queue,
/// compiled module and device buffer pool are opened once, on first use, and
/// then reused by every later dispatch, chain and buffer-to-buffer route. That
/// is what makes a warm preview cheap and what makes a [`BufferId`] issued by
/// one route meaningful to the next. A slot is dropped only by
/// [`FusionRouter::rebuild_after_device_loss`].
pub struct FusionRouter {
    cuda: Option<CudaComputeBackend>,
    cuda_probed: bool,
    #[cfg(feature = "wgpu-backend")]
    wgpu_vulkan: Option<WgpuComputeBackend>,
    #[cfg(feature = "wgpu-backend")]
    wgpu_vulkan_probed: bool,
    #[cfg(feature = "wgpu-backend")]
    wgpu_dx12: Option<WgpuComputeBackend>,
    #[cfg(feature = "wgpu-backend")]
    wgpu_dx12_probed: bool,
    /// Native Apple Metal device, command queue, compiled pipeline and buffer
    /// pool, opened once on first use.
    metal: Option<MetalSlot>,
    metal_probed: bool,
    /// AMD HIP runtime, module, stream and device pool, opened once.
    hip: Option<HipComputeBackend>,
    hip_probed: bool,
    /// Intel Level Zero context, module, queue and USM pool, opened once.
    sycl: Option<SyclComputeBackend>,
    sycl_probed: bool,
    cpu: CpuComputeBackend,
    /// Shared VRAM / host-staging budget used by [`Self::reclaim_under_pressure`].
    memory_budget: ComputeMemoryBudget,
}

impl Default for FusionRouter {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: the router lives behind a process-wide `Mutex`, so every use is
// serialised and no two threads touch a backend at once. It holds raw driver
// handles that are `!Send` by themselves — Metal `MTLBuffer` Objective-C
// objects, the HIP stream, the Level Zero queue and the CUDA device/pinned/
// stream handles. Each belongs to a process-wide context that is already
// `Send + Sync` (`MetalContext`, the HIP runtime, `LevelZeroContext`, the CUDA
// domain), and every access binds that context on the calling thread. Moving
// the router therefore moves no live device work across threads; it is the same
// argument the individual backend types make for their own handles.
unsafe impl Send for FusionRouter {}

/// Router-owned Metal slot.
///
/// On Apple targets `MetalComputeBackend` holds resident `MTLBuffer` handles
/// (`apple::Owned`) whose raw Objective-C pointers make the backend `!Send`;
/// on other hosts the backend happens to be `Send`. To keep the router's
/// thread-safety story identical on every platform, the slot is pinned to
/// `!Send` with a `PhantomData<*mut ()>`. [`FusionRouter`] then carries the one
/// explicit `Send` impl, whose argument covers every backend it owns.
struct MetalSlot {
    backend: MetalComputeBackend,
    /// Never read: it exists only to pin the auto-trait answer.
    #[allow(dead_code, reason = "pins the slot to !Send; see the type doc")]
    _not_send: std::marker::PhantomData<*mut ()>,
}

impl MetalSlot {
    fn new(backend: MetalComputeBackend) -> Self {
        Self {
            backend,
            _not_send: std::marker::PhantomData,
        }
    }
}

impl FusionRouter {
    pub fn new() -> Self {
        Self {
            cuda: None,
            cuda_probed: false,
            #[cfg(feature = "wgpu-backend")]
            wgpu_vulkan: None,
            #[cfg(feature = "wgpu-backend")]
            wgpu_vulkan_probed: false,
            #[cfg(feature = "wgpu-backend")]
            wgpu_dx12: None,
            #[cfg(feature = "wgpu-backend")]
            wgpu_dx12_probed: false,
            metal: None,
            metal_probed: false,
            hip: None,
            hip_probed: false,
            sycl: None,
            sycl_probed: false,
            cpu: CpuComputeBackend::new(),
            memory_budget: ComputeMemoryBudget::default(),
        }
    }

    fn ensure_cuda(&mut self) -> Option<&mut CudaComputeBackend> {
        if !self.cuda_probed {
            self.cuda_probed = true;
            if cuda_backend::device_available() {
                self.cuda = Some(CudaComputeBackend::with_mode(
                    FusionLaunchConfig::default(),
                    ExecutionMode::Strict,
                ));
            }
        }
        self.cuda.as_mut()
    }

    #[cfg(feature = "wgpu-backend")]
    fn ensure_wgpu_vulkan(&mut self) -> Result<&mut WgpuComputeBackend, ComputeError> {
        if !self.wgpu_vulkan_probed {
            self.wgpu_vulkan_probed = true;
            if let Ok(backend) = WgpuComputeBackend::new(WgpuBackendSelector::Vulkan) {
                self.wgpu_vulkan = Some(backend);
            }
        }
        self.wgpu_vulkan
            .as_mut()
            .ok_or(ComputeError::BackendUnavailable("WGPU Vulkan adapter unavailable"))
    }

    #[cfg(feature = "wgpu-backend")]
    fn ensure_wgpu_dx12(&mut self) -> Result<&mut WgpuComputeBackend, ComputeError> {
        if !self.wgpu_dx12_probed {
            self.wgpu_dx12_probed = true;
            if let Ok(backend) = WgpuComputeBackend::new(WgpuBackendSelector::Dx12) {
                self.wgpu_dx12 = Some(backend);
            }
        }
        self.wgpu_dx12
            .as_mut()
            .ok_or(ComputeError::BackendUnavailable("WGPU DX12 adapter unavailable"))
    }

    /// Opens the native Metal context once and keeps it.
    ///
    /// The returned instance owns the `MTLDevice`, command queue, compiled
    /// `pixel_fusion` pipeline and the resident buffer pool, so a second call
    /// reuses the same device instead of recompiling the kernel. The failure is
    /// cached too: a host without Metal is probed once, not on every frame.
    fn ensure_metal(&mut self) -> Result<&mut MetalComputeBackend, ComputeError> {
        if !self.metal_probed {
            self.metal_probed = true;
            self.metal = MetalComputeBackend::open().ok().map(MetalSlot::new);
        }
        self.metal
            .as_mut()
            .map(|slot| &mut slot.backend)
            .ok_or(ComputeError::BackendUnavailable(
                "Metal device or pixel_fusion pipeline unavailable",
            ))
    }

    /// Opens the AMD HIP runtime, loads the module and keeps the stream and
    /// device pool alive between dispatches.
    fn ensure_hip(&mut self) -> Result<&mut HipComputeBackend, ComputeError> {
        if !self.hip_probed {
            self.hip_probed = true;
            self.hip = HipComputeBackend::new().open().ok();
        }
        self.hip.as_mut().ok_or(ComputeError::BackendUnavailable(
            "HIP runtime, device or compiled module unavailable",
        ))
    }

    /// Opens the Intel Level Zero context once and keeps the queue and USM pool.
    fn ensure_sycl(&mut self) -> Result<&mut SyclComputeBackend, ComputeError> {
        if !self.sycl_probed {
            self.sycl_probed = true;
            self.sycl = SyclComputeBackend::open().ok();
        }
        self.sycl.as_mut().ok_or(ComputeError::BackendUnavailable(
            "SYCL/Level Zero device or compiled kernel unavailable",
        ))
    }

    fn dispatch_cpu_simd(
        &mut self,
        image: &Image,
        fusion: &PixelStageFusion,
        fallback_reason: Option<String>,
    ) -> Result<RoutedFusionOutcome, ComputeError> {
        image.validate().map_err(ComputeError::InvalidImage)?;
        let started = Instant::now();
        let pipeline = self.cpu.get_or_compile_pipeline(fusion)?;
        let mut pixels = vec![0u8; image.pixels.len()];
        execute_fused_simd(fusion, &image.pixels, &mut pixels)?;
        let wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let out = Image {
            width: image.width,
            height: image.height,
            pixels,
        };
        let bytes = out.pixels.len() as u64;
        Ok(RoutedFusionOutcome {
            image: out,
            receipt: ExecutionReceipt {
                backend: Backend::Cpu,
                pipeline,
                fused_stages: fusion.len(),
                pixel_count: image.pixel_count(),
                memory_passes: 1,
                bytes_read: bytes,
                bytes_written: bytes,
            },
            timing: BackendTiming {
                queue_submit_ns: 0,
                device_exec_ns: wall_ns,
                wall_ns,
                h2d_bytes: 0,
                d2h_bytes: 0,
            },
            fallback_reason,
        })
    }

    fn dispatch_specific(
        &mut self,
        backend: Backend,
        image: &Image,
        fusion: &PixelStageFusion,
    ) -> Result<RoutedFusionOutcome, ComputeError> {
        let started = Instant::now();
        match backend {
            Backend::Cuda => {
                let cuda = self.ensure_cuda().ok_or(ComputeError::BackendUnavailable(
                    "CUDA device or PTX unavailable",
                ))?;
                let (out, receipt) = cuda.dispatch_pixel_fusion(image, fusion)?;
                // Report the backend's own measurement (phases, LUT-inclusive
                // H2D/D2H) instead of re-deriving transfer bytes here.
                let mut timing = cuda.last_timing();
                if timing.wall_ns == 0 {
                    timing.wall_ns = elapsed_ns(&started);
                }
                Ok(RoutedFusionOutcome {
                    image: out,
                    receipt,
                    timing,
                    fallback_reason: None,
                })
            }
            #[cfg(feature = "wgpu-backend")]
            Backend::Vulkan => {
                let wgpu = self.ensure_wgpu_vulkan()?;
                let (out, receipt) = wgpu.dispatch_pixel_fusion(image, fusion)?;
                let timing = wgpu.last_timing().unwrap_or(BackendTiming {
                    wall_ns: started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    ..BackendTiming::default()
                });
                Ok(RoutedFusionOutcome {
                    image: out,
                    receipt,
                    timing,
                    fallback_reason: None,
                })
            }
            #[cfg(feature = "wgpu-backend")]
            Backend::Dx12 => {
                let wgpu = self.ensure_wgpu_dx12()?;
                let (out, receipt) = wgpu.dispatch_pixel_fusion(image, fusion)?;
                let timing = wgpu.last_timing().unwrap_or(BackendTiming {
                    wall_ns: started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    ..BackendTiming::default()
                });
                Ok(RoutedFusionOutcome {
                    image: out,
                    receipt,
                    timing,
                    fallback_reason: None,
                })
            }
            Backend::Metal => {
                let metal = self.ensure_metal()?;
                let (out, receipt) = metal.dispatch_pixel_fusion(image, fusion)?;
                let wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                Ok(RoutedFusionOutcome {
                    image: out,
                    receipt,
                    timing: BackendTiming {
                        wall_ns,
                        ..BackendTiming::default()
                    },
                    fallback_reason: None,
                })
            }
            Backend::Hip => {
                let hip = self.ensure_hip()?;
                let (out, receipt) = hip.dispatch_pixel_fusion(image, fusion)?;
                let wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                Ok(RoutedFusionOutcome {
                    image: out,
                    receipt,
                    timing: BackendTiming {
                        wall_ns,
                        ..BackendTiming::default()
                    },
                    fallback_reason: None,
                })
            }
            Backend::Sycl => {
                let sycl = self.ensure_sycl()?;
                let (out, receipt) = sycl.dispatch_pixel_fusion(image, fusion)?;
                let wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                Ok(RoutedFusionOutcome {
                    image: out,
                    receipt,
                    timing: BackendTiming {
                        wall_ns,
                        ..BackendTiming::default()
                    },
                    fallback_reason: None,
                })
            }
            Backend::Cpu => self.dispatch_cpu_simd(image, fusion, None),
            #[cfg(not(feature = "wgpu-backend"))]
            Backend::Vulkan | Backend::Dx12 => Err(ComputeError::BackendUnavailable(
                "wgpu-backend feature is disabled",
            )),
            Backend::OpenCl | Backend::Npu => Err(ComputeError::BackendUnavailable(
                "pixel_fusion has no OpenCL/NPU dispatcher",
            )),
        }
    }

    /// Mutable access to the router-owned backend instance for `backend`.
    ///
    /// Every backend the router can dispatch on resolves here with a stable
    /// instance: CPU, CUDA, WGPU Vulkan/DX12, Metal, HIP and SYCL. The instance
    /// is the same one [`Self::dispatch_pixel_fusion`] uses, so a [`BufferId`]
    /// allocated through this handle is still valid on the next dispatch, chain
    /// or buffer-to-buffer route, and its device context, stream/queue, module,
    /// pipeline and buffer pool are not rebuilt per call.
    pub fn persistent_backend(
        &mut self,
        backend: Backend,
    ) -> Result<&mut dyn ComputeBackend, ComputeError> {
        match backend {
            Backend::Cpu => {
                let cpu: &mut dyn ComputeBackend = &mut self.cpu;
                Ok(cpu)
            }
            Backend::Cuda => match self.ensure_cuda() {
                Some(cuda) => {
                    let cuda: &mut dyn ComputeBackend = cuda;
                    Ok(cuda)
                }
                None => Err(ComputeError::BackendUnavailable(
                    "CUDA device or PTX unavailable",
                )),
            },
            #[cfg(feature = "wgpu-backend")]
            Backend::Vulkan => {
                let wgpu: &mut dyn ComputeBackend = self.ensure_wgpu_vulkan()?;
                Ok(wgpu)
            }
            #[cfg(feature = "wgpu-backend")]
            Backend::Dx12 => {
                let wgpu: &mut dyn ComputeBackend = self.ensure_wgpu_dx12()?;
                Ok(wgpu)
            }
            #[cfg(not(feature = "wgpu-backend"))]
            Backend::Vulkan | Backend::Dx12 => Err(ComputeError::BackendUnavailable(
                "wgpu-backend feature is disabled",
            )),
            Backend::Metal => {
                let metal: &mut dyn ComputeBackend = self.ensure_metal()?;
                Ok(metal)
            }
            Backend::Hip => {
                let hip: &mut dyn ComputeBackend = self.ensure_hip()?;
                Ok(hip)
            }
            Backend::Sycl => {
                let sycl: &mut dyn ComputeBackend = self.ensure_sycl()?;
                Ok(sycl)
            }
            Backend::OpenCl | Backend::Npu => Err(ComputeError::BackendUnavailable(
                "pixel_fusion has no OpenCL/NPU dispatcher",
            )),
        }
    }

    /// Device generation of the router-owned instance for `backend`, when that
    /// backend exposes one.
    ///
    /// CUDA, CPU, HIP and SYCL publish their current generation; Metal does not
    /// have an accessor, so Metal handles are only checked for owner/usage here
    /// and the Metal chain path re-validates the generation before launching.
    fn backend_generation(&self, backend: Backend) -> Option<DeviceGeneration> {
        match backend {
            Backend::Cpu => Some(self.cpu.generation()),
            Backend::Cuda => self.cuda.as_ref().map(CudaComputeBackend::generation),
            Backend::Hip => self.hip.as_ref().map(HipComputeBackend::generation),
            Backend::Sycl => self.sycl.as_ref().map(SyclComputeBackend::generation),
            _ => None,
        }
    }

    /// Transfer telemetry the backend recorded for its most recent dispatch.
    ///
    /// Only backends that publish a [`BackendTiming`] are reported; `None` means
    /// the router must not claim measured H2D/D2H bytes.
    fn last_backend_timing(&self, backend: Backend) -> Option<BackendTiming> {
        match backend {
            Backend::Cuda => self.cuda.as_ref().map(CudaComputeBackend::last_timing),
            #[cfg(feature = "wgpu-backend")]
            Backend::Vulkan => self
                .wgpu_vulkan
                .as_ref()
                .and_then(WgpuComputeBackend::last_timing),
            #[cfg(feature = "wgpu-backend")]
            Backend::Dx12 => self
                .wgpu_dx12
                .as_ref()
                .and_then(WgpuComputeBackend::last_timing),
            _ => None,
        }
    }

    /// Real launch `(grid, block)` the backend recorded for its most recent
    /// dispatch, when it exposes one.
    fn last_backend_launch(&self, backend: Backend) -> Option<([u32; 3], [u32; 3])> {
        match backend {
            Backend::Cuda => {
                let dispatch = self.cuda.as_ref()?.last_dispatch()?;
                Some((
                    [dispatch.grid.0.max(1), dispatch.grid.1.max(1), 1],
                    [dispatch.block.0.max(1), dispatch.block.1.max(1), 1],
                ))
            }
            _ => None,
        }
    }

    /// Route a fused pixel-stage dispatch between two buffers that already
    /// reside on `backend`, returning a cross-backend
    /// [`UnifiedDispatchReceipt`].
    ///
    /// # Why the route never changes backend
    ///
    /// A [`BufferId`] is only meaningful to the backend instance that allocated
    /// it, so unlike [`Self::dispatch_pixel_fusion`] this entry point never hops
    /// to another device. In [`ExecutionMode::Strict`] an unsupported backend or
    /// buffer is an error. In [`ExecutionMode::AutoFallback`] a backend that has
    /// no native buffer dispatch (the default trait implementation) runs the
    /// verified CPU reference over its *own* pooled buffers through
    /// `download_buffer` / `upload_buffer`; the receipt's `owner` still names the
    /// pool that holds the data and `fallback_reason` records that the fusion
    /// executed on the host CPU.
    pub fn dispatch_buffer_to_buffer(
        &mut self,
        backend: Backend,
        src: BufferId,
        dst: BufferId,
        width: u32,
        height: u32,
        fusion: &PixelStageFusion,
        mode: ExecutionMode,
    ) -> Result<UnifiedDispatchReceipt, ComputeError> {
        if fusion.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        if width == 0 || height == 0 {
            return Err(ComputeError::InvalidParameter(
                "buffer fusion dimensions must be non-zero",
            ));
        }
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(ComputeError::InvalidParameter(
                "buffer fusion dimensions overflow",
            ))?;
        let byte_len = pixel_count
            .checked_mul(4)
            .ok_or(ComputeError::InvalidParameter(
                "buffer fusion byte length overflow",
            ))?;

        let started = Instant::now();
        let owner = {
            let handle = self.persistent_backend(backend)?;
            DeviceResourceOwner::new(handle.backend(), handle.device_index())
        };
        // Keep the borrow of the backend handle inside the call so the measured
        // telemetry below can be read from the router afterwards.
        let dispatched = self
            .persistent_backend(backend)?
            .dispatch_pixel_fusion_buffer(src, dst, width, height, fusion);

        match dispatched {
            Ok(receipt) => {
                // Preserve what the backend actually measured. A first-resident
                // upload or an eviction flush makes the transfer bytes non-zero
                // even though the buffers are "resident", and CUDA launches a
                // 2-D block rather than the router's logical linear shape.
                let mut timing = self.last_backend_timing(backend).unwrap_or_default();
                if timing.wall_ns == 0 {
                    timing.wall_ns = elapsed_ns(&started);
                }
                let launch = self.last_backend_launch(backend);
                Ok(to_unified_receipt_with_launch(
                    &receipt, &timing, owner, None, launch,
                ))
            }
            Err(err) if mode == ExecutionMode::Strict => Err(err),
            Err(err) => {
                let handle = self.persistent_backend(backend)?;
                let source = handle.download_buffer(src)?;
                if source.len() != byte_len {
                    return Err(ComputeError::BufferSizeMismatch {
                        expected: byte_len,
                        actual: source.len(),
                    });
                }
                let pipeline = handle.get_or_compile_pipeline(fusion)?;
                let mut fused = vec![0u8; byte_len];
                fusion.execute_fused_into(&source, &mut fused)?;
                handle.upload_buffer(dst, &fused)?;
                let timing = BackendTiming {
                    wall_ns: elapsed_ns(&started),
                    h2d_bytes: byte_len as u64,
                    d2h_bytes: byte_len as u64,
                    ..BackendTiming::default()
                };
                let receipt = ExecutionReceipt {
                    backend: Backend::Cpu,
                    pipeline,
                    fused_stages: fusion.len(),
                    pixel_count,
                    memory_passes: 1,
                    bytes_read: byte_len as u64,
                    bytes_written: byte_len as u64,
                };
                Ok(to_unified_receipt(
                    &receipt,
                    &timing,
                    owner,
                    Some(format!(
                        "{} has no native buffer dispatch ({err}); fused on the host CPU over the backend's pooled buffers",
                        owner.backend
                    )),
                ))
            }
        }
    }

    /// Submit a chain of already-resident [`DeviceBufferHandle`] pairs with no
    /// per-operator host readback.
    ///
    /// Every step's source/destination must belong to `backend`'s persistent
    /// pool, carry the current device generation (for backends that publish one)
    /// and describe exactly `width * height * 4` bytes. The router rejects a
    /// stale generation or a mis-sized handle before the backend is called. In
    /// [`ExecutionMode::Strict`] a backend without a native chain implementation
    /// fails explicitly; in [`ExecutionMode::AutoFallback`] the chain may run via
    /// the verified CPU path with a `fallback_reason` recorded on the receipt.
    pub fn dispatch_chain_resident(
        &mut self,
        backend: Backend,
        steps: &[ChainDispatchStep],
        mode: ExecutionMode,
    ) -> Result<ChainDispatchReceipt, ComputeError> {
        if steps.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let owner = {
            let handle = self.persistent_backend(backend)?;
            DeviceResourceOwner::new(handle.backend(), handle.device_index())
        };
        let generation = self.backend_generation(backend);
        for step in steps {
            if step.fusion.is_empty() {
                return Err(ComputeError::EmptyPipeline);
            }
            let expected = (step.width as usize)
                .checked_mul(step.height as usize)
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or(ComputeError::InvalidParameter(
                    "chain dispatch byte length overflow",
                ))?;
            Self::validate_resident_handle(&step.src, &owner, generation, expected, false)?;
            Self::validate_resident_handle(&step.dst, &owner, generation, expected, true)?;
        }

        let handle = self.persistent_backend(backend)?;
        match handle.dispatch_chain_buffer(steps) {
            Ok(mut receipt) => {
                receipt.owner = owner;
                receipt.backend = handle.backend();
                receipt.chain_len = steps.len();
                receipt.stages = steps.len();
                Ok(receipt)
            }
            Err(err) if mode == ExecutionMode::Strict => Err(err),
            Err(err) => {
                // Fallback drains the chain input to the host once and then
                // uploads each stage result, so the only device-to-host transfer
                // is that initial download; the per-stage uploads are H2D and
                // must not be reported as readbacks.
                let mut current: Vec<u8> = handle.download_buffer(steps[0].src.id)?;
                let host_readback = current.len() as u64;
                let mut fused_stages = 0usize;
                let mut pixel_count = 0usize;
                let mut bytes_read = 0u64;
                let mut bytes_written = 0u64;
                for step in steps {
                    let expected = (step.width as usize)
                        .checked_mul(step.height as usize)
                        .and_then(|p| p.checked_mul(4))
                        .ok_or(ComputeError::InvalidParameter(
                            "chain dispatch byte length overflow",
                        ))?;
                    if current.len() != expected {
                        return Err(ComputeError::BufferSizeMismatch {
                            expected,
                            actual: current.len(),
                        });
                    }
                    let mut next = vec![0u8; expected];
                    step.fusion.execute_fused_into(&current, &mut next)?;
                    current = next;
                    handle.upload_buffer(step.dst.id, &current)?;
                    fused_stages += step.fusion.len();
                    pixel_count += (step.width as usize) * (step.height as usize);
                    bytes_read += expected as u64;
                    bytes_written += expected as u64;
                }
                Ok(ChainDispatchReceipt {
                    backend: Backend::Cpu,
                    owner,
                    chain_len: steps.len(),
                    stages: steps.len(),
                    fused_stages,
                    pixel_count,
                    memory_passes: steps.len(),
                    bytes_read,
                    bytes_written,
                    d2h_bytes: host_readback,
                    readbacks: host_readback,
                    token: None,
                    fallback_reason: Some(format!(
                        "{} has no native resident chain dispatch ({err}); fused on the host CPU",
                        owner.backend
                    )),
                })
            }
        }
    }

    fn validate_resident_handle(
        handle: &DeviceBufferHandle,
        expected_owner: &DeviceResourceOwner,
        expected_generation: Option<DeviceGeneration>,
        expected_bytes: usize,
        writable: bool,
    ) -> Result<(), ComputeError> {
        if handle.owner != *expected_owner {
            return Err(ComputeError::InvalidParameter(
                "chain buffer handle belongs to another device",
            ));
        }
        if let Some(generation) = expected_generation {
            if handle.generation != generation {
                return Err(ComputeError::StaleSubmission(format!(
                    "chain buffer {} belongs to an older device generation",
                    handle.id.0
                )));
            }
        }
        if handle.byte_len != expected_bytes {
            return Err(ComputeError::BufferSizeMismatch {
                expected: expected_bytes,
                actual: handle.byte_len,
            });
        }
        if writable && !handle.usage.is_writable() {
            return Err(ComputeError::InvalidParameter(
                "chain destination buffer is not writable",
            ));
        }
        if !writable && !handle.usage.is_readable() {
            return Err(ComputeError::InvalidParameter(
                "chain source buffer is not readable",
            ));
        }
        Ok(())
    }

    /// Current memory-budget policy used by this router.
    pub fn memory_budget(&self) -> ComputeMemoryBudget {
        self.memory_budget
    }

    /// Replace the router's memory-budget policy.
    pub fn set_memory_budget(&mut self, budget: ComputeMemoryBudget) {
        self.memory_budget = budget;
        self.cpu.set_memory_budget(budget);
    }

    /// Reclaim idle resident resources when VRAM or host-staging usage crosses
    /// the configured pressure watermark.
    ///
    /// Only idle pool buffers and zero-holder resident leases are released;
    /// work in flight is never disturbed. After device loss all stale handles
    /// and tokens are discarded and the device generation is bumped before the
    /// backend is rebuilt, so no dead resource can be replayed.
    ///
    /// Every long-lived accelerator slot that is already open contributes the
    /// device bytes its backend exposes (CUDA resident groups and mirrors,
    /// HIP/SYCL device pools and resident leases) plus idle host staging, and
    /// every open slot is trimmed when the watermark is crossed.
    ///
    /// Metal is the exception: `MetalComputeBackend` exposes neither its
    /// resident `MTLBuffer` bytes nor a way to trim them, so only its host
    /// staging is counted and trimmed here. Those surfaces are freed through
    /// `release_buffer`, not by this pressure path. Closed slots cost nothing
    /// and are not opened just to trim them.
    pub fn reclaim_under_pressure(&mut self) -> MemoryPressureLevel {
        // CPU resident leases are host memory, not VRAM: count them once, in
        // the staging figure, instead of also inflating the device figure.
        let mut cpu_used = self.cpu.pool_stats().pooled_bytes as u64
            + self.cpu.resident_registry().resident_bytes();
        let mut vram_used = 0u64;

        // CUDA's `pool_stats` mixes its host free list with the resident device
        // groups and mirrors; `resident_stats` isolates the device part, so the
        // remainder is host staging and the device bytes are not double-counted.
        if let Some(cuda) = self.cuda.as_ref() {
            let pooled = cuda.pool_stats().pooled_bytes as u64;
            let device = cuda.resident_stats().device_buffer_bytes as u64;
            cpu_used += pooled.saturating_sub(device);
            vram_used += device;
            vram_used += cuda.resident_registry().resident_bytes();
        }
        if let Some(hip) = self.hip.as_ref() {
            // `pool_stats` is the host staging pool; the device pool and the
            // resident leases live in VRAM.
            cpu_used += hip.pool_stats().pooled_bytes as u64;
            vram_used += hip.device_pool_stats().pooled_bytes as u64;
            vram_used += hip.resident_registry().resident_bytes();
        }
        if let Some(sycl) = self.sycl.as_ref() {
            cpu_used += sycl.pool_stats().pooled_bytes as u64;
            vram_used += sycl.device_pool_stats().pooled_bytes as u64;
            vram_used += sycl.resident_registry().resident_bytes();
        }
        if let Some(metal) = self.metal.as_ref() {
            // `pool_stats` reports the host free list. `MetalComputeBackend`
            // does not expose its resident `MTLBuffer` table, so those device
            // bytes cannot be counted from the router; the pressure path still
            // trims the host pool.
            cpu_used += metal.backend.pool_stats().pooled_bytes as u64;
        }
        #[cfg(feature = "wgpu-backend")]
        {
            for backend in [self.wgpu_vulkan.as_ref(), self.wgpu_dx12.as_ref()]
                .into_iter()
                .flatten()
            {
                cpu_used += backend.pool_stats().pooled_bytes as u64;
            }
        }

        let level = self.memory_budget.classify(vram_used, cpu_used);
        self.memory_budget.pressure_level = level;

        if level.triggers_reclaim() {
            let _ = self.cpu.reclaim_memory();
            if let Some(cuda) = self.cuda.as_mut() {
                let _ = cuda.reclaim_memory();
            }
            if let Some(metal) = self.metal.as_mut() {
                metal.backend.trim_pool();
            }
            if let Some(hip) = self.hip.as_mut() {
                let _ = hip.reclaim_memory();
            }
            if let Some(sycl) = self.sycl.as_mut() {
                let _ = sycl.reclaim_memory();
            }
            #[cfg(feature = "wgpu-backend")]
            {
                for backend in [self.wgpu_vulkan.as_mut(), self.wgpu_dx12.as_mut()]
                    .into_iter()
                    .flatten()
                {
                    backend.trim_pool();
                }
            }
        }
        level
    }

    /// Rebuild every persistent backend after a device-loss event.
    ///
    /// Generation-scoped handles, submissions and stale resident leases are
    /// dropped, and GPU contexts are closed so the next dispatch reopens them
    /// from scratch. The budget and pressure policy are preserved. Every
    /// long-lived slot is cleared, including the Metal/HIP/SYCL contexts that
    /// are now owned by the router.
    pub fn rebuild_after_device_loss(&mut self) -> Result<(), ComputeError> {
        let budget = self.memory_budget;
        self.cpu.rebuild_after_device_loss()?;
        self.cpu.set_memory_budget(budget);

        self.cuda = None;
        self.cuda_probed = false;
        #[cfg(feature = "wgpu-backend")]
        {
            self.wgpu_vulkan = None;
            self.wgpu_vulkan_probed = false;
            self.wgpu_dx12 = None;
            self.wgpu_dx12_probed = false;
        }
        self.metal = None;
        self.metal_probed = false;
        self.hip = None;
        self.hip_probed = false;
        self.sycl = None;
        self.sycl_probed = false;
        Ok(())
    }

    /// Execute `fusion` over `image` under `mode` and optional `preferred`
    /// backend. `ExecutionMode::Strict` never substitutes CPU for an unavailable
    /// accelerator.
    pub fn dispatch_pixel_fusion(
        &mut self,
        image: &Image,
        fusion: &PixelStageFusion,
        mode: ExecutionMode,
        preferred: Option<Backend>,
    ) -> Result<RoutedFusionOutcome, ComputeError> {
        if mode == ExecutionMode::Strict {
            let target = preferred.unwrap_or(AUTO_GPU_PRIORITY[0]);
            return self.dispatch_specific(target, image, fusion);
        }

        let mut order: Vec<Backend> = Vec::with_capacity(6);
        if let Some(p) = preferred {
            order.push(p);
        }
        for b in [Backend::Cuda, Backend::Metal, Backend::Vulkan, Backend::Dx12] {
            if !order.contains(&b) {
                order.push(b);
            }
        }

        let mut reasons = Vec::new();
        for backend in order {
            if backend == Backend::Cpu {
                return self.dispatch_cpu_simd(
                    image,
                    fusion,
                    (!reasons.is_empty()).then(|| reasons.join("; ")),
                );
            }
            match self.dispatch_specific(backend, image, fusion) {
                Ok(mut outcome) => {
                    if !reasons.is_empty() {
                        outcome.fallback_reason = Some(reasons.join("; "));
                    }
                    return Ok(outcome);
                }
                Err(err) => reasons.push(format!("{backend}: {err}")),
            }
        }

        self.dispatch_cpu_simd(
            image,
            fusion,
            (!reasons.is_empty()).then(|| reasons.join("; ")),
        )
    }
}

/// Process-wide shared [`FusionRouter`].
///
/// The router owns the lazily initialized CUDA / WGPU contexts, their compiled
/// pipeline caches and their buffer pools. Routing through this single instance
/// instead of constructing a router per call avoids re-opening drivers and
/// re-allocating pools, so a warm preview reuses the same device resources.
pub fn global_fusion_router() -> &'static Mutex<FusionRouter> {
    static ROUTER: OnceLock<Mutex<FusionRouter>> = OnceLock::new();
    ROUTER.get_or_init(|| Mutex::new(FusionRouter::new()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_backend::{
        BufferUsage, ChainDispatchStep, ComputeError, MemoryPressureLevel, PixelOp,
        ResidentKind, SubmissionState, SubmissionToken, TextureFormat,
        PIXEL_FUSION_KERNEL_NAME,
    };
    use crate::kernels::facial_smooth::Uniforms as FacialSmoothUniforms;
    use crate::native_infer::backend::{BackendKind, NamedInputs, ShapeOverrides};
    use crate::native_infer_graph::TensorShape;

    #[test]
    fn host_probe_and_candidates_are_consistent_and_non_empty() {
        let probes = probe_all_backends();
        assert!(probes.iter().any(|p| p.backend == Backend::Cpu && p.driver_ready));
        assert!(probes.iter().any(|p| p.backend == Backend::Cuda));

        let candidates = all_autotune_candidates();
        assert!(candidates.len() >= 18, "got {} candidates", candidates.len());
        assert!(candidates.iter().any(|c| c.backend == Backend::Cuda));
        assert!(candidates.iter().any(|c| c.backend == Backend::Metal));
        assert!(candidates.iter().any(|c| c.backend == Backend::Hip));
        assert!(candidates.iter().any(|c| c.backend == Backend::Sycl));
        assert!(candidates.iter().any(|c| c.backend == Backend::Cpu));
    }

    #[test]
    fn strict_mode_refuses_unavailable_accelerators_without_cpu_fallback() {
        let mut router = FusionRouter::new();
        let img = Image::solid(4, 4, [120, 140, 160, 255]);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();

        for unavailable in [Backend::Hip, Backend::Sycl, Backend::Npu] {
            let err = router
                .dispatch_pixel_fusion(&img, &fusion, ExecutionMode::Strict, Some(unavailable))
                .unwrap_err();
            assert!(matches!(err, ComputeError::BackendUnavailable(_)), "{unavailable}: {err}");
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let err = router
                .dispatch_pixel_fusion(&img, &fusion, ExecutionMode::Strict, Some(Backend::Metal))
                .unwrap_err();
            assert!(matches!(err, ComputeError::BackendUnavailable(_)));
        }
    }

    #[test]
    fn router_auto_fallback_matches_cpu_oracle() {
        let mut router = FusionRouter::new();
        let mut pixels = Vec::with_capacity(17 * 19 * 4);
        for i in 0..(17 * 19) {
            pixels.push((i * 13 % 256) as u8);
            pixels.push((i * 29 % 256) as u8);
            pixels.push((i * 47 % 256) as u8);
            pixels.push((i * 7 % 256) as u8);
        }
        let img = Image::new(17, 19, pixels).unwrap();
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.08 })
            .unwrap()
            .with_stage(PixelOp::Whiten { strength: 0.4 })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.2 })
            .unwrap();
        let expected = fusion.execute_fused(&img).unwrap();
        let outcome = router
            .dispatch_pixel_fusion(&img, &fusion, ExecutionMode::AutoFallback, None)
            .unwrap();
        assert_eq!(outcome.image.pixels.len(), expected.pixels.len());
        for (got, want) in outcome
            .image
            .pixels
            .chunks_exact(4)
            .zip(expected.pixels.chunks_exact(4))
        {
            assert_eq!(got[3], want[3], "alpha must be preserved");
            for ch in 0..3 {
                assert!(got[ch].abs_diff(want[ch]) <= 1, "RGB delta > 1 ULP");
            }
        }
    }

    fn router_test_fusion() -> PixelStageFusion {
        PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.08 })
            .unwrap()
            .with_stage(PixelOp::Whiten { strength: 0.4 })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.2 })
            .unwrap()
    }

    fn router_test_image(width: u32, height: u32) -> Image {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for i in 0..(width * height) {
            pixels.push((i * 13 % 256) as u8);
            pixels.push((i * 29 % 256) as u8);
            pixels.push((i * 47 % 256) as u8);
            pixels.push((i * 7 % 256) as u8);
        }
        Image::new(width, height, pixels).unwrap()
    }

    #[test]
    fn global_router_is_one_shared_process_wide_instance() {
        let first = global_fusion_router() as *const Mutex<FusionRouter>;
        let second = global_fusion_router() as *const Mutex<FusionRouter>;
        assert_eq!(first, second, "global router must be a single instance");

        // The shared instance must be usable without re-initializing anything.
        let mut guard = global_fusion_router()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let image = router_test_image(5, 3);
        let fusion = router_test_fusion();
        let outcome = guard
            .dispatch_pixel_fusion(&image, &fusion, ExecutionMode::AutoFallback, None)
            .unwrap();
        assert_eq!(outcome.image.pixels.len(), image.pixels.len());
    }

    #[test]
    fn router_buffer_to_buffer_executes_on_cpu_and_returns_unified_receipt() {
        let mut router = FusionRouter::new();
        let fusion = router_test_fusion();
        let (width, height) = (17u32, 19u32);
        let image = router_test_image(width, height);
        let byte_len = image.pixels.len();

        let (src, dst) = {
            let backend = router.persistent_backend(Backend::Cpu).unwrap();
            let src = backend
                .allocate_buffer(byte_len, BufferUsage::StorageRead)
                .unwrap();
            let dst = backend
                .allocate_buffer(byte_len, BufferUsage::StorageWrite)
                .unwrap();
            backend.upload_buffer(src, &image.pixels).unwrap();
            (src, dst)
        };

        let receipt = router
            .dispatch_buffer_to_buffer(
                Backend::Cpu,
                src,
                dst,
                width,
                height,
                &fusion,
                ExecutionMode::Strict,
            )
            .expect("CPU buffer-to-buffer route");
        assert_eq!(receipt.owner, DeviceResourceOwner::new(Backend::Cpu, 0));
        assert_eq!(receipt.kernel, PIXEL_FUSION_KERNEL_NAME);
        assert_eq!(receipt.block, PIXEL_FUSION_ROUTER_BLOCK);
        let pixel_count = (width * height) as usize;
        assert_eq!(receipt.grid, [pixel_count.div_ceil(256) as u32, 1, 1]);
        assert_eq!(receipt.h2d_bytes, 0, "resident buffers need no host upload");
        assert_eq!(receipt.d2h_bytes, 0, "resident buffers need no host readback");
        assert!(!receipt.fell_back());

        let expected = fusion.execute_fused(&image).unwrap();
        let actual = router
            .persistent_backend(Backend::Cpu)
            .unwrap()
            .download_buffer(dst)
            .unwrap();
        assert_eq!(
            actual, expected.pixels,
            "routed buffer dispatch must be byte-exact against the CPU oracle"
        );

        // Release through the same router-owned pool.
        let backend = router.persistent_backend(Backend::Cpu).unwrap();
        backend.release_buffer(src).unwrap();
        backend.release_buffer(dst).unwrap();
    }

    #[test]
    fn router_buffer_route_never_hops_devices_and_validates_inputs() {
        let mut router = FusionRouter::new();
        let fusion = router_test_fusion();

        // Metal/HIP/SYCL now own a long-lived router instance, so a route either
        // resolves that instance (and then refuses the unknown `BufferId`) or
        // reports the device unavailable. Either way it must never execute on
        // the CPU or invent a result.
        for backend in [Backend::Metal, Backend::Hip, Backend::Sycl] {
            for mode in [ExecutionMode::Strict, ExecutionMode::AutoFallback] {
                let err = router
                    .dispatch_buffer_to_buffer(backend, BufferId(1), BufferId(2), 4, 4, &fusion, mode)
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        ComputeError::BackendUnavailable(_) | ComputeError::BufferNotFound(_)
                    ),
                    "{backend} in {mode:?}: {err}"
                );
            }
        }

        assert_eq!(
            router.dispatch_buffer_to_buffer(
                Backend::Cpu,
                BufferId(1),
                BufferId(2),
                4,
                4,
                &PixelStageFusion::new(),
                ExecutionMode::Strict,
            ),
            Err(ComputeError::EmptyPipeline)
        );
        assert_eq!(
            router.dispatch_buffer_to_buffer(
                Backend::Cpu,
                BufferId(1),
                BufferId(2),
                0,
                4,
                &fusion,
                ExecutionMode::Strict,
            ),
            Err(ComputeError::InvalidParameter(
                "buffer fusion dimensions must be non-zero"
            ))
        );

        // Unknown buffers on a live backend must fail instead of fabricating a
        // result in either mode.
        for mode in [ExecutionMode::Strict, ExecutionMode::AutoFallback] {
            let err = router
                .dispatch_buffer_to_buffer(Backend::Cpu, BufferId(1), BufferId(2), 4, 4, &fusion, mode)
                .unwrap_err();
            assert!(
                matches!(err, ComputeError::BufferNotFound(_)),
                "{mode:?}: {err}"
            );
        }
    }

    #[test]
    fn chain_route_rejects_stale_generation_and_wrong_byte_len() {
        let mut router = FusionRouter::new();
        let fusion = router_test_fusion();
        let (width, height) = (4u32, 4u32);
        let bytes = (width as usize) * (height as usize) * 4;
        let image = router_test_image(width, height);

        let (src_handle, dst_handle, generation) = {
            // `buffer_handle` and `generation` are inherent CPU methods, so use
            // the concrete slot rather than the trait object.
            let backend = &mut router.cpu;
            let src = backend
                .allocate_buffer(bytes, BufferUsage::StorageRead)
                .unwrap();
            let dst = backend
                .allocate_buffer(bytes, BufferUsage::StorageWrite)
                .unwrap();
            backend.upload_buffer(src, &image.pixels).unwrap();
            (
                backend.buffer_handle(src).unwrap(),
                backend.buffer_handle(dst).unwrap(),
                backend.generation(),
            )
        };

        // A handle stamped by an older context generation is refused at the
        // router boundary, before the backend is called.
        let mut stale = src_handle;
        stale.generation = DeviceGeneration(generation.0.wrapping_add(1));
        let steps = [ChainDispatchStep::new(
            stale,
            dst_handle,
            width,
            height,
            fusion.clone(),
        )];
        let err = router
            .dispatch_chain_resident(Backend::Cpu, &steps, ExecutionMode::Strict)
            .unwrap_err();
        assert!(
            matches!(err, ComputeError::StaleSubmission(_)),
            "stale generation must be rejected: {err}"
        );

        // A handle whose byte_len disagrees with `width * height * 4` is refused
        // with the exact expected/actual sizes.
        let mut wrong = src_handle;
        wrong.byte_len = bytes - 4;
        let steps = [ChainDispatchStep::new(
            wrong,
            dst_handle,
            width,
            height,
            fusion,
        )];
        let err = router
            .dispatch_chain_resident(Backend::Cpu, &steps, ExecutionMode::Strict)
            .unwrap_err();
        assert_eq!(
            err,
            ComputeError::BufferSizeMismatch {
                expected: bytes,
                actual: bytes - 4,
            }
        );
    }

    #[test]
    fn unified_contract_covers_textures_and_async_tokens_on_cpu() {
        let mut backend = CpuComputeBackend::new();
        let fusion = router_test_fusion();
        let (width, height) = (9u32, 5u32);
        let image = router_test_image(width, height);

        let src = backend
            .allocate_texture(width, height, TextureFormat::Rgba8Unorm)
            .unwrap();
        let dst = backend
            .allocate_texture(width, height, TextureFormat::Rgba8Unorm)
            .unwrap();
        backend.upload_texture(&src, &image.pixels).unwrap();

        let receipt = backend
            .dispatch_pixel_fusion_texture(&src, &dst, &fusion)
            .expect("texture-to-texture route");
        assert_eq!(receipt.backend, Backend::Cpu);
        assert_eq!(receipt.fused_stages, 3);
        assert_eq!(receipt.pixel_count, (width * height) as usize);

        let expected = fusion.execute_serial(&image).unwrap();
        assert_eq!(backend.download_texture(&dst).unwrap(), expected.pixels);

        let (async_image, token) = backend
            .submit_pixel_fusion_async(&image, &fusion)
            .expect("eager CPU submission");
        assert_eq!(async_image.pixels, expected.pixels);
        assert_eq!(token.owner, DeviceResourceOwner::new(Backend::Cpu, 0));
        assert_eq!(
            backend.poll_submission(token),
            SubmissionState::Completed,
            "the eager CPU reference is complete when submit returns"
        );

        let unknown = SubmissionToken {
            id: token.id + 999,
            ..token
        };
        assert!(matches!(
            backend.poll_submission(unknown),
            SubmissionState::Failed(_)
        ));

        backend.release_texture(src).unwrap();
        backend.release_texture(dst).unwrap();
    }

    #[test]
    fn router_chain_resident_has_no_intermediate_readback() {
        let mut router = FusionRouter::new();
        let image = router_test_image(7, 5);
        let (w, h) = (image.width, image.height);
        let stage1 = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();
        let stage2 = PixelStageFusion::new()
            .with_stage(PixelOp::Whiten { strength: 0.35 })
            .unwrap();
        let step_fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap()
            .with_stage(PixelOp::Whiten { strength: 0.35 })
            .unwrap();

        let (b0, b1, b2, h0, h1, h2) = {
            let b0 = router
                .cpu
                .allocate_buffer(image.pixels.len(), BufferUsage::StorageReadWrite)
                .unwrap();
            let b1 = router
                .cpu
                .allocate_buffer(image.pixels.len(), BufferUsage::StorageReadWrite)
                .unwrap();
            let b2 = router
                .cpu
                .allocate_buffer(image.pixels.len(), BufferUsage::StorageWrite)
                .unwrap();
            router.cpu.upload_buffer(b0, &image.pixels).unwrap();
            let h0 = router.cpu.buffer_handle(b0).unwrap();
            let h1 = router.cpu.buffer_handle(b1).unwrap();
            let h2 = router.cpu.buffer_handle(b2).unwrap();
            (b0, b1, b2, h0, h1, h2)
        };

        let steps = [
            ChainDispatchStep::new(h0, h1, w, h, stage1),
            ChainDispatchStep::new(h1, h2, w, h, stage2),
        ];
        let receipt = router
            .dispatch_chain_resident(Backend::Cpu, &steps, ExecutionMode::Strict)
            .expect("resident chain route");
        assert!(receipt.stayed_resident());
        assert_eq!(receipt.d2h_bytes, 0);
        assert_eq!(receipt.chain_len, 2);
        let expected = step_fusion.execute_fused(&image).unwrap();
        let actual = router
            .persistent_backend(Backend::Cpu)
            .unwrap()
            .download_buffer(b2)
            .unwrap();
        assert_eq!(actual, expected.pixels);
    }

    #[test]
    fn router_reclaim_under_pressure_preserves_live_leases() {
        let mut router = FusionRouter::new();
        let owner = DeviceResourceOwner::new(Backend::Cpu, 0);

        // Warm the reuse pool so there is idle memory to reclaim.
        let b = router
            .persistent_backend(Backend::Cpu)
            .unwrap()
            .allocate_buffer(64, BufferUsage::StorageRead)
            .unwrap();
        router
            .persistent_backend(Backend::Cpu)
            .unwrap()
            .release_buffer(b)
            .unwrap();

        // An in-flight resident intermediate must survive the reclaim.
        let lease = router
            .cpu
            .resident_registry_mut()
            .register(ResidentKind::Intermediate, owner, 64);
        router.cpu.resident_registry_mut().retain(&[lease]).unwrap();

        router.set_memory_budget(ComputeMemoryBudget::new(16, 16));
        assert_eq!(router.reclaim_under_pressure(), MemoryPressureLevel::Critical);
        let pool = router.cpu.pool_stats();
        assert_eq!(pool.pooled_buffers, 0, "idle buffers are reclaimed");
        assert_eq!(pool.pooled_bytes, 0);
        assert_eq!(
            router.cpu.resident_registry().lease_count(),
            1,
            "a lease with in-flight holders must not be released"
        );
        assert!(!router.cpu.resident_registry().can_reclaim(lease));
    }

    #[test]
    fn device_loss_rebuild_drops_stale_tokens_and_keeps_budget() {
        let mut router = FusionRouter::new();
        let budget = ComputeMemoryBudget::mobile_default();
        router.set_memory_budget(budget);
        let image = router_test_image(4, 3);
        let fusion = router_test_fusion();

        let (_out, token) = router
            .cpu
            .submit_pixel_fusion_async(&image, &fusion)
            .unwrap();
        let before = router.cpu.generation();
        router.rebuild_after_device_loss().unwrap();

        assert_eq!(
            router.cpu.generation().0,
            before.0 + 1,
            "device loss must bump the context generation"
        );
        assert_eq!(router.memory_budget(), budget, "budget survives rebuild");
        assert!(matches!(
            router.cpu.poll_submission(token),
            SubmissionState::Failed(_)
        ));
        // The rebuilt context still executes work.
        let outcome = router
            .dispatch_pixel_fusion(&image, &fusion, ExecutionMode::Strict, Some(Backend::Cpu))
            .unwrap();
        assert_eq!(outcome.image.pixels.len(), image.pixels.len());
    }

    #[test]
    fn persistent_backend_is_one_long_lived_instance_per_device() {
        let mut router = FusionRouter::new();

        // The CPU slot is a field, so resolving it must hand back that exact
        // instance, never a fresh one.
        let cpu_before = &router.cpu as *const CpuComputeBackend;
        router.persistent_backend(Backend::Cpu).unwrap();
        let cpu_after = &router.cpu as *const CpuComputeBackend;
        assert!(std::ptr::eq(cpu_before, cpu_after));

        // Each accelerator slot resolves identically on every call and keeps a
        // single live instance: `Some` after the first successful call, and the
        // same (cached) refusal when the device is absent.
        for backend in [Backend::Cuda, Backend::Metal, Backend::Hip, Backend::Sycl] {
            let first = router.persistent_backend(backend).map(|_| ());
            let second = router.persistent_backend(backend).map(|_| ());
            assert_eq!(first, second, "{backend} must resolve identically on every call");

            let opened = match backend {
                Backend::Cuda => router.cuda.is_some(),
                Backend::Metal => router.metal.is_some(),
                Backend::Hip => router.hip.is_some(),
                Backend::Sycl => router.sycl.is_some(),
                _ => unreachable!(),
            };
            assert_eq!(
                opened,
                first.is_ok(),
                "{backend} must hold a live slot exactly when it resolves"
            );
        }
    }

    #[test]
    fn reclaim_never_opens_a_closed_accelerator_slot() {
        let mut router = FusionRouter::new();
        // Give the CPU pool something to reclaim so pressure is genuinely
        // triggered; with a zero ceiling any non-zero usage is critical.
        let buffer = router
            .persistent_backend(Backend::Cpu)
            .unwrap()
            .allocate_buffer(4096, BufferUsage::StorageRead)
            .unwrap();
        router
            .persistent_backend(Backend::Cpu)
            .unwrap()
            .release_buffer(buffer)
            .unwrap();
        router.set_memory_budget(ComputeMemoryBudget::new(0, 0));
        assert_eq!(
            router.reclaim_under_pressure(),
            MemoryPressureLevel::Critical
        );
        // Reclaiming must not be the reason a driver is opened: an untouched
        // slot costs nothing and stays closed.
        assert!(router.cuda.is_none());
        assert!(router.metal.is_none());
        assert!(router.hip.is_none());
        assert!(router.sycl.is_none());
        assert!(!router.cuda_probed);
        assert!(!router.metal_probed);
        assert!(!router.hip_probed);
        assert!(!router.sycl_probed);
    }

    #[test]
    fn rebuild_after_device_loss_clears_every_long_lived_slot() {
        let mut router = FusionRouter::new();
        // Resolve every slot once so each probe runs and caches its outcome.
        for backend in [
            Backend::Cuda,
            Backend::Metal,
            Backend::Hip,
            Backend::Sycl,
        ] {
            let _ = router.persistent_backend(backend);
        }
        assert!(router.cuda_probed && router.metal_probed);
        assert!(router.hip_probed && router.sycl_probed);

        router.rebuild_after_device_loss().unwrap();
        // The contexts are gone and the probes are reset, so the next use
        // reopens from scratch rather than replaying a dead context.
        assert!(router.cuda.is_none() && !router.cuda_probed);
        assert!(router.metal.is_none() && !router.metal_probed);
        assert!(router.hip.is_none() && !router.hip_probed);
        assert!(router.sycl.is_none() && !router.sycl_probed);

        // The rebuilt CPU slot is still the same instance field.
        let before = &router.cpu as *const CpuComputeBackend;
        router.persistent_backend(Backend::Cpu).unwrap();
        let after = &router.cpu as *const CpuComputeBackend;
        assert!(std::ptr::eq(before, after));
    }

    #[test]
    fn strict_mode_never_hops_to_cpu_on_resident_route() {
        let mut router = FusionRouter::new();
        let fusion = router_test_fusion();
        let err = router
            .dispatch_chain_resident(Backend::Metal, &[], ExecutionMode::Strict)
            .unwrap_err();
        assert_eq!(err, ComputeError::EmptyPipeline);

        // An empty chain is refused before any backend is resolved, in either
        // mode. Metal now has a long-lived router slot, so the refusal here is
        // about the empty chain, not about the backend.
        let err = router
            .dispatch_chain_resident(Backend::Metal, &[], ExecutionMode::AutoFallback)
            .unwrap_err();
        assert_eq!(err, ComputeError::EmptyPipeline);

        let err = router
            .dispatch_pixel_fusion(
                &Image::solid(2, 2, [0, 0, 0, 255]),
                &fusion,
                ExecutionMode::Strict,
                Some(Backend::Npu),
            )
            .unwrap_err();
        assert!(matches!(err, ComputeError::BackendUnavailable(_)));
    }
    // -----------------------------------------------------------------------
    // E03 tests: strict candidate lifecycle
    // -----------------------------------------------------------------------

    fn strict_observation(acceleration: StrictAcceleration) -> StrictOutputObservation {
        StrictOutputObservation {
            acceleration,
            completed: true,
            max_abs_error: Some(0.5),
            psnr_db: None,
            reference: Some("cpu.reference".to_owned()),
            compared_samples: Some(4096),
            output_ready_us: 1000,
        }
    }

    fn smooth_uniforms() -> FacialSmoothUniforms {
        FacialSmoothUniforms {
            legal_alpha: 0.0,
            dark_circle_alpha: 0.0,
            diff_factor: 0.0,
            diff_factor2: 0.0,
            color_threshold_factor: 0.0,
            mix_alpha: 0.0,
            diff_min_threshold: 0.0,
            diff_max_threshold: 1.0,
            high_freq_min_threshold: 0.0,
            high_freq_max_threshold: 1.0,
        }
    }

    fn prepare_cpu_job(runtime: &mut StrictCandidateRuntime, id: &str) -> u64 {
        let job = runtime.begin_strict_job(id).unwrap();
        runtime.validate_parameters(job, &[]).unwrap();
        runtime
            .estimate_resources(
                job,
                StrictResourceEstimate {
                    host_bytes: 4096,
                    device_bytes: 0,
                    cpu_workers: 1,
                    gpu_in_flight: 0,
                },
                &ComputeMemoryBudget::default(),
            )
            .unwrap();
        runtime.acquire_resources(job).unwrap();
        job
    }

    #[test]
    fn strict_runtime_enumerates_five_real_candidate_classes() {
        let runtime = StrictCandidateRuntime::new();
        assert_eq!(runtime.enumerate_candidates(None).len(), 5);
        for family in [
            "raw_base_color",
            "image_resize_bilinear",
            "denoise_detail_bilateral",
            "portrait_base_inference",
            "portrait_local_pixel_facial_smooth",
        ] {
            assert_eq!(runtime.enumerate_candidates(Some(family)).len(), 1);
        }
        // Enumeration is a pure read: calling it again changes nothing.
        assert_eq!(runtime.enumerate_candidates(None).len(), 5);
    }

    #[test]
    fn strict_lifecycle_full_path_executes_local_pixel_candidate() {
        let mut runtime = StrictCandidateRuntime::new();
        let id = "portrait.local.facial_smooth.cpu.fp32";
        let job = prepare_cpu_job(&mut runtime, id);

        let mut router = FusionRouter::new();
        let adapter = adapter_record(Backend::Cpu, "x86_64", "", true);
        let source = Image::solid(4, 4, [120, 130, 140, 255]);
        let base = source.clone();
        let residual = source.clone();
        let mask = vec![255u8; 16];
        runtime
            .execute_strict(
                job,
                Some(&adapter),
                &mut router,
                StrictExecutionInput::FacialSmooth {
                    source: &source,
                    base: &base,
                    residual: &residual,
                    mask_r: &mask,
                    mask_b: &mask,
                    skin_mask: &mask,
                    uniforms: smooth_uniforms(),
                },
            )
            .unwrap();
        assert_eq!(runtime.job(job).unwrap().phase, StrictPhase::Executing);

        let observation = strict_observation(StrictAcceleration::Cpu);
        let output = runtime.await_output(job, observation.clone()).unwrap();
        assert!(matches!(output, StrictExecutionOutput::Rgba8(_)));
        runtime.validate_output(job, &observation).unwrap();
        let receipt = StrictLifecycleReceipt {
            candidate_id: id.to_owned(),
            backend: Backend::Cpu,
            acceleration: StrictAcceleration::Cpu,
            completed: true,
            output_ready_us: observation.output_ready_us,
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            max_abs_error: observation.max_abs_error,
            psnr_db: None,
            reference: observation.reference.clone(),
            fallback_reason: None,
        };
        runtime.collect_receipt(job, receipt).unwrap();
        runtime.release_resources(job).unwrap();
        assert_eq!(runtime.job(job).unwrap().phase, StrictPhase::ResourcesReleased);
    }

    #[test]
    fn strict_lifecycle_executes_resize_and_stops_on_wrong_input_kind() {
        let mut runtime = StrictCandidateRuntime::new();
        let job = prepare_cpu_job(&mut runtime, "image.resize.cpu.fp32");
        let mut router = FusionRouter::new();
        let adapter = adapter_record(Backend::Cpu, "x86_64", "", true);
        let source = [0.0f32, 0.25, 0.5, 1.0];
        let mut out = [0.0f32; 4];
        let shape = TensorShape::new(1, 1, 2, 2);
        runtime
            .execute_strict(
                job,
                Some(&adapter),
                &mut router,
                StrictExecutionInput::BilinearResize {
                    input: &source,
                    input_shape: shape,
                    output_shape: shape,
                    scale_h: 1.0,
                    scale_w: 1.0,
                    align_corners: true,
                    out: &mut out,
                },
            )
            .unwrap();
        let output = runtime
            .await_output(job, strict_observation(StrictAcceleration::Cpu))
            .unwrap();
        match output {
            StrictExecutionOutput::Tensor { shape: out_shape, values } => {
                assert_eq!(out_shape, shape);
                assert_eq!(values.len(), 4);
            }
            other => panic!("unexpected output {other:?}"),
        }

        // A different job with the wrong input kind is refused, not coerced.
        let wrong = prepare_cpu_job(&mut runtime, "image.resize.cpu.fp32");
        let image = Image::solid(2, 2, [0, 0, 0, 255]);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();
        let err = runtime
            .execute_strict(
                wrong,
                Some(&adapter),
                &mut router,
                StrictExecutionInput::FusedPixel { image: &image, fusion: &fusion },
            )
            .unwrap_err();
        assert!(matches!(err, StrictLifecycleError::Execution(_)));
        assert_eq!(runtime.job(wrong).unwrap().phase, StrictPhase::ResourcesAcquired);
    }

    #[test]
    fn strict_lifecycle_order_is_enforced() {
        let mut runtime = StrictCandidateRuntime::new();
        let job = runtime
            .begin_strict_job("portrait.local.facial_smooth.cpu.fp32")
            .unwrap();
        assert!(runtime.acquire_resources(job).is_err());
        assert!(runtime.validate_parameters(job, &[("lane_count", 3)]).is_err());
        runtime.validate_parameters(job, &[("lane_count", 4)]).unwrap();
        assert!(runtime
            .collect_receipt(
                job,
                StrictLifecycleReceipt::refused(
                    "portrait.local.facial_smooth.cpu.fp32",
                    Backend::Cpu,
                    "early".to_owned(),
                ),
            )
            .is_err());
        runtime.cancel(job).unwrap();
        assert!(runtime.release_resources(job).is_err());
        assert_eq!(runtime.job(job).unwrap().phase, StrictPhase::Cancelled);
    }

    #[test]
    fn software_adapter_never_satisfies_a_hardware_candidate() {
        let mut runtime = StrictCandidateRuntime::new();
        let job = runtime
            .begin_strict_job("portrait.infer.native.cuda.fp32")
            .unwrap();
        runtime.validate_parameters(job, &[]).unwrap();
        runtime
            .estimate_resources(
                job,
                StrictResourceEstimate {
                    host_bytes: 4096,
                    device_bytes: 4096,
                    cpu_workers: 1,
                    gpu_in_flight: 1,
                },
                &ComputeMemoryBudget::default(),
            )
            .unwrap();
        runtime.acquire_resources(job).unwrap();

        let mut router = FusionRouter::new();
        let software_adapter = adapter_record(
            Backend::Cuda,
            "llvmpipe (LLVM 15.0.7, 256 bits)",
            "device_type=cpu/software",
            true,
        );
        let unready_adapter = adapter_record(Backend::Cuda, "none", "unavailable", false);
        let image = Image::solid(4, 4, [0, 0, 0, 255]);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap();
        assert!(matches!(
            runtime.execute_strict(
                job,
                Some(&software_adapter),
                &mut router,
                StrictExecutionInput::FusedPixel { image: &image, fusion: &fusion },
            ),
            Err(StrictLifecycleError::SoftwareAdapterAsHardware(_))
        ));
        assert!(matches!(
            runtime.execute_strict(
                job,
                Some(&unready_adapter),
                &mut router,
                StrictExecutionInput::FusedPixel { image: &image, fusion: &fusion },
            ),
            Err(StrictLifecycleError::InadmissibleAdapter(_))
        ));
        assert_eq!(runtime.job(job).unwrap().phase, StrictPhase::ResourcesAcquired);
        runtime.cancel(job).unwrap();
        runtime.release_resources(job).unwrap();
        assert_eq!(runtime.job(job).unwrap().phase, StrictPhase::ResourcesReleased);
    }

    #[test]
    fn cpu_candidate_cannot_claim_hardware_acceleration() {
        let mut runtime = StrictCandidateRuntime::new();
        let job = prepare_cpu_job(&mut runtime, "portrait.local.facial_smooth.cpu.fp32");
        let mut router = FusionRouter::new();
        let hardware_adapter = adapter_record(
            Backend::Cuda,
            "NVIDIA GeForce RTX 4070 Ti",
            "nvcc-compiled kernel loaded",
            true,
        );
        let image = Image::solid(2, 2, [0, 0, 0, 255]);
        let mask = vec![0u8; 4];
        let err = runtime
            .execute_strict(
                job,
                Some(&hardware_adapter),
                &mut router,
                StrictExecutionInput::FacialSmooth {
                    source: &image,
                    base: &image,
                    residual: &image,
                    mask_r: &mask,
                    mask_b: &mask,
                    skin_mask: &mask,
                    uniforms: smooth_uniforms(),
                },
            )
            .unwrap_err();
        assert!(matches!(err, StrictLifecycleError::InadmissibleAdapter(_)));
    }

    #[test]
    fn inference_candidate_refuses_the_cpu_reference_path() {
        let mut runtime = StrictCandidateRuntime::new();
        let job = runtime.begin_strict_job("portrait.infer.native.cuda.fp32").unwrap();
        runtime.validate_parameters(job, &[]).unwrap();
        runtime
            .estimate_resources(
                job,
                StrictResourceEstimate {
                    host_bytes: 4096,
                    device_bytes: 4096,
                    cpu_workers: 1,
                    gpu_in_flight: 1,
                },
                &ComputeMemoryBudget::default(),
            )
            .unwrap();
        runtime.acquire_resources(job).unwrap();
        let mut router = FusionRouter::new();
        let cpu_adapter = adapter_record(Backend::Cpu, "x86_64", "", true);
        let model: Vec<u8> = Vec::new();
        let shapes = ShapeOverrides::new();
        let inputs = NamedInputs::new();
        let err = runtime
            .execute_strict(
                job,
                Some(&cpu_adapter),
                &mut router,
                StrictExecutionInput::Inference {
                    backend: BackendKind::Cuda,
                    model: &model,
                    shapes: &shapes,
                    inputs: &inputs,
                },
            )
            .unwrap_err();
        assert!(matches!(err, StrictLifecycleError::InadmissibleAdapter(_)));
    }
    fn adapter_record(
        backend: Backend,
        name: &str,
        notes: &str,
        driver_ready: bool,
    ) -> AdapterProbeRecord {
        AdapterProbeRecord {
            backend,
            platform: "test",
            device_name: name.to_owned(),
            driver_version: "1.0".to_owned(),
            api_version: "test".to_owned(),
            driver_ready,
            supports_fp32: driver_ready,
            supports_fp16: false,
            supports_int8: false,
            supports_subgroup: false,
            max_workgroup_size: [64, 64, 1],
            max_shared_mem_bytes: 0,
            vram_bytes: 0,
            status: if driver_ready {
                VerificationStatus::DeviceOk
            } else {
                VerificationStatus::Unsupported
            },
            notes: notes.to_owned(),
        }
    }

    #[test]
    fn adapter_classifier_never_calls_a_software_rasterizer_hardware() {
        assert_eq!(
            classify_adapter(&adapter_record(Backend::Cpu, "x86_64", "", true)),
            StrictAcceleration::Cpu
        );
        assert_eq!(
            classify_adapter(&adapter_record(
                Backend::Vulkan,
                "llvmpipe (LLVM 15.0.7, 256 bits)",
                "backend=vulkan; device_type=cpu/software",
                true,
            )),
            StrictAcceleration::Software
        );
        assert_eq!(
            classify_adapter(&adapter_record(
                Backend::Dx12,
                "Microsoft Basic Render Driver",
                "device_type=cpu/software",
                true,
            )),
            StrictAcceleration::Software
        );
        assert_eq!(
            classify_adapter(&adapter_record(
                Backend::Cuda,
                "NVIDIA GeForce RTX 4070 Ti",
                "nvcc-compiled pixel_fusion.ptx loaded",
                true,
            )),
            StrictAcceleration::Hardware
        );
        assert_eq!(
            classify_adapter(&adapter_record(Backend::Vulkan, "none", "unavailable", false)),
            StrictAcceleration::Unknown
        );
    }


    #[test]
    fn strict_lifecycle_executes_raw_grade_through_the_fused_router() {
        let mut runtime = StrictCandidateRuntime::new();
        let job = prepare_cpu_job(&mut runtime, "raw.base_color.cpu.fp32");
        let mut router = FusionRouter::new();
        let adapter = adapter_record(Backend::Cpu, "x86_64", "", true);
        let image = Image::solid(6, 4, [80, 120, 160, 255]);
        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.1 })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.2 })
            .unwrap();
        runtime
            .execute_strict(
                job,
                Some(&adapter),
                &mut router,
                StrictExecutionInput::FusedPixel { image: &image, fusion: &fusion },
            )
            .unwrap();
        let output = runtime
            .await_output(job, strict_observation(StrictAcceleration::Cpu))
            .unwrap();
        match output {
            StrictExecutionOutput::Rgba8(out) => {
                assert_eq!((out.width, out.height), (image.width, image.height));
                assert_eq!(out.pixels.len(), image.pixels.len());
            }
            other => panic!("unexpected output {other:?}"),
        }
    }


}
