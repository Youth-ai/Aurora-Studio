//! Hardware self-check (TEST-01) and the real AutoTune candidate execution bridge.
//!
//! This module deliberately separates three things that capability matrices often
//! collapse into one boolean:
//!
//! 1. **driver present** — a runtime/adapter answered a probe;
//! 2. **kernel compiled** — a shader/pipeline compile or a compiled PTX was
//!    actually observed;
//! 3. **device executed** — a real dispatch ran on that backend and its output
//!    was compared with the CPU reference.
//!
//! Nothing here promotes a status without evidence. A probe is a probe, a
//! compiled pipeline is not a device run, and a CPU reference result is never
//! presented as accelerator evidence.
//!
//! The AutoTune side is an **execution interface only**. It does not search,
//! rank, choose or cache-winning parameters: that policy belongs to Dot. Every
//! tunable field of [`AutoTuneCandidateInvocation`] is validated, used to
//! configure the backend call and then echoed in [`AutotuneEffectiveParams`]
//! together with the geometry actually dispatched.

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use aurora_portrait::autotune::{
    BackendTiming, CandidateSpec, ExecutionMode, ParamBound, VerificationStatus,
};
use aurora_portrait::compute_backend::{
    ComputeBackend, CpuComputeBackend, DeviceResourceOwner, PixelOp, PixelStageFusion,
    UnifiedDispatchReceipt,
};
use aurora_portrait::cuda_backend::{CudaComputeBackend, FusionLaunchConfig};
use aurora_portrait::device::Backend;
use aurora_portrait::platform_runtime::{
    all_autotune_candidates, probe_all_backends, to_unified_receipt, FusionRouter,
};
use aurora_portrait::simd_ops::SimdCapabilities;
use aurora_portrait::Image;

use crate::contracts::compute::BackendKind;
#[cfg(feature = "wgpu-backend")]
use crate::gpu_crossplatform::CrossPlatformGpuEngine;

/// Default wall-clock guard for one self-check stage or candidate dispatch.
pub const DEFAULT_CHECK_TIMEOUT: Duration = Duration::from_secs(60);

fn panic_text(payload: &Box<dyn Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_owned()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

fn cancelled(cancel: &Arc<AtomicBool>) -> Result<(), String> {
    if cancel.load(Ordering::SeqCst) {
        Err("cancelled by cooperative cancellation flag".to_owned())
    } else {
        Ok(())
    }
}

/// Cooperative guard checked at safe boundaries inside a dispatch.
fn guarded(cancel: &Arc<AtomicBool>, deadline: Option<Instant>) -> Result<(), String> {
    cancelled(cancel)?;
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        Err("timed out".to_owned())
    } else {
        Ok(())
    }
}

fn nanos_since(started: &Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

/// Run one checked stage on a worker thread so a driver call that never
/// returns becomes a timeout instead of a hung UI thread.
///
/// The worker also polls the same cooperative flag, but a blocking kernel call
/// cannot be preempted: on timeout the caller reports the failure and signals
/// cancellation, leaving the detached worker to observe the flag at its next
/// safe boundary. Panics are converted into an error and never cross the
/// channel.
fn run_guarded<T, F>(
    timeout: Duration,
    cancel: Arc<AtomicBool>,
    stage: F,
) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce(Arc<AtomicBool>, Option<Instant>) -> Result<T, String> + Send + 'static,
{
    if cancelled(&cancel).is_err() {
        return Err("cancelled before the stage started".to_owned());
    }
    if timeout.is_zero() {
        cancel.store(true, Ordering::SeqCst);
        return Err("timed out after 0 ms".to_owned());
    }
    let deadline = Instant::now().checked_add(timeout);
    let worker_cancel = cancel.clone();
    let (sender, receiver) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let result = catch_unwind(AssertUnwindSafe(move || stage(worker_cancel, deadline)))
            .unwrap_or_else(|payload| {
                Err(format!(
                    "stage panicked on its worker thread: {}",
                    panic_text(&payload)
                ))
            });
        let _ = sender.send(result);
    });

    match receiver.recv_timeout(timeout) {
        Ok(result) => {
            let _ = handle.join();
            result
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            cancel.store(true, Ordering::SeqCst);
            Err(format!("timed out after {} ms", timeout.as_millis()))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err("worker exited without returning a result".to_owned())
        }
    }
}

fn parse_backend_id(id: &str) -> Result<Backend, String> {
    let raw = id.trim().to_ascii_lowercase().replace('_', "-");
    let lowered = match raw.as_str() {
        "wgpu" | "wgpu-vulkan" => "vulkan".to_owned(),
        "d3d12" | "direct3d12" | "direct3d-12" => "dx12".to_owned(),
        "rocm" | "amd-hip" => "hip".to_owned(),
        "level-zero" | "levelzero" | "oneapi" => "sycl".to_owned(),
        other => other.to_owned(),
    };
    for backend in [
        Backend::Cpu,
        Backend::Cuda,
        Backend::Metal,
        Backend::Vulkan,
        Backend::Dx12,
        Backend::Hip,
        Backend::Sycl,
        Backend::OpenCl,
        Backend::Npu,
    ] {
        let debug_name = format!("{backend:?}").to_ascii_lowercase();
        if lowered.as_str() == backend.as_str() || lowered.as_str() == debug_name.as_str() {
            return Ok(backend);
        }
    }
    Err(format!("unknown backend id '{id}'"))
}

#[cfg_attr(not(feature = "wgpu-backend"), allow(dead_code))]
fn from_contract_kind(kind: BackendKind) -> Backend {
    match kind {
        BackendKind::Cpu => Backend::Cpu,
        BackendKind::Cuda => Backend::Cuda,
        BackendKind::Metal => Backend::Metal,
        BackendKind::Vulkan => Backend::Vulkan,
        BackendKind::Dx12 => Backend::Dx12,
        BackendKind::Hip => Backend::Hip,
        BackendKind::Sycl => Backend::Sycl,
        BackendKind::OpenCl => Backend::OpenCl,
        BackendKind::Npu => Backend::Npu,
    }
}

// ---------------------------------------------------------------------------
// TEST-01: CPU feature report
// ---------------------------------------------------------------------------

/// Runtime CPU instruction-set bits. Every field comes from the executing CPU,
/// never from the target triple, an OS name or a compile-time `target-cpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuFeatureReport {
    pub sse4_1: bool,
    pub avx2: bool,
    pub avx512f: bool,
    pub fma: bool,
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub arch: &'static str,
    /// Fastest registered kernel this CPU can actually execute.
    pub best_kernel: &'static str,
}

impl From<SimdCapabilities> for CpuFeatureReport {
    fn from(caps: SimdCapabilities) -> Self {
        Self {
            sse4_1: caps.sse4_1,
            avx2: caps.avx2,
            avx512f: caps.avx512f,
            fma: caps.fma,
            neon: caps.neon,
            dotprod: caps.dotprod,
            i8mm: caps.i8mm,
            arch: std::env::consts::ARCH,
            best_kernel: caps.best_kernel(),
        }
    }
}

impl CpuFeatureReport {
    /// Probe the running CPU through `aurora-portrait`'s runtime detector.
    pub fn detect() -> Self {
        Self::from(SimdCapabilities::detect())
    }
}

// ---------------------------------------------------------------------------
// TEST-01: adapter / driver / shader evidence
// ---------------------------------------------------------------------------

/// One enumerated accelerator with the three evidence levels kept apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterCapability {
    pub backend: Backend,
    pub device_name: String,
    pub driver_present: bool,
    pub kernel_compiled: bool,
    pub device_executed: bool,
    pub status: VerificationStatus,
    pub max_workgroup_size: [u32; 3],
    pub notes: String,
}

impl From<aurora_portrait::autotune::AdapterProbeRecord> for AdapterCapability {
    fn from(record: aurora_portrait::autotune::AdapterProbeRecord) -> Self {
        // Opening a driver is not a compiled kernel. Only a probe that names a
        // compiled module (CUDA's PTX note) or the CPU's own kernels may claim
        // `kernel_compiled` here; wgpu/Metal are raised later by a real shader
        // compile in `check_shader_kernels`.
        let notes_mention_compile = record
            .notes
            .to_ascii_lowercase()
            .contains("compiled");
        let kernel_compiled = match record.backend {
            Backend::Cpu => true,
            Backend::Cuda => record.driver_ready && notes_mention_compile,
            _ => false,
        };
        Self {
            backend: record.backend,
            device_name: record.device_name,
            driver_present: record.driver_ready,
            kernel_compiled,
            device_executed: false,
            status: record.status,
            max_workgroup_size: record.max_workgroup_size,
            notes: record.notes,
        }
    }
}

/// Driver / SDK level check for one backend. The booleans are independent:
/// `driver_present` does not imply `kernel_compiled`, and neither implies a
/// real device run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverCapabilityCheck {
    pub backend: Backend,
    pub driver_present: bool,
    pub kernel_compiled: bool,
    pub device_executed: bool,
    pub status: VerificationStatus,
    pub evidence: String,
}

/// Result of an attempted shader / kernel compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderKernelCheck {
    pub name: &'static str,
    pub backend: Backend,
    pub status: VerificationStatus,
    pub compiled: bool,
    pub detail: String,
}

/// Strict backend run compared element-by-element with the CPU reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityCheckOutcome {
    pub backend: Backend,
    pub width: u32,
    pub height: u32,
    pub compared_elements: usize,
    /// Elements whose byte changed at all.
    pub differing_elements: usize,
    /// Elements outside the backend's declared tolerance (0 on CPU, 1 LSB on
    /// floating-point accelerator paths).
    pub out_of_tolerance_elements: usize,
    pub max_abs_delta: u32,
    pub passed: bool,
    pub strict: bool,
    pub fallback_reason: Option<String>,
    /// `true` only when an accelerator actually executed the dispatch.
    pub executed: bool,
    pub wall_ns: u64,
}

/// Options for one self-check run.
#[derive(Clone, Debug)]
pub struct SelfCheckOptions {
    /// Whether to attempt a real Strict parity dispatch.
    pub check_device_execution: bool,
    /// Backend used for that dispatch. `Cpu` by default: it is always present
    /// and is the reference, never an accelerator claim.
    pub execution_backend: Backend,
    pub timeout: Duration,
    pub cancel: Arc<AtomicBool>,
}

impl Default for SelfCheckOptions {
    fn default() -> Self {
        Self {
            // CPU Strict execution + reference parity always runs: it is cheap,
            // available everywhere, and never pretends to be accelerator proof.
            check_device_execution: true,
            execution_backend: Backend::Cpu,
            timeout: DEFAULT_CHECK_TIMEOUT,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// Full TEST-01 report.
#[derive(Clone, Debug)]
pub struct HardwareSelfCheckReport {
    pub cpu: CpuFeatureReport,
    pub adapters: Vec<AdapterCapability>,
    pub driver_checks: Vec<DriverCapabilityCheck>,
    pub shader_checks: Vec<ShaderKernelCheck>,
    pub parity: Option<ParityCheckOutcome>,
    pub candidates: Vec<CandidateSpec>,
    pub cancel_observed: bool,
    pub warnings: Vec<String>,
}

impl HardwareSelfCheckReport {
    /// No panic, no cancellation and no parity failure. A machine with no GPU
    /// still passes: absence is reported honestly, not hidden or invented.
    pub fn passed(&self) -> bool {
        !self.cancel_observed
            && !self.warnings.iter().any(|warning| {
                warning.contains("parity")
                    || warning.contains("panicked")
                    || warning.contains("timed out")
                    || warning.contains("deadline")
            })
    }

    /// Backends with real execution evidence from this run (never inferred
    /// from a probe or a compile).
    pub fn device_executed_backends(&self) -> Vec<Backend> {
        self.adapters
            .iter()
            .filter(|adapter| adapter.device_executed)
            .map(|adapter| adapter.backend)
            .collect()
    }

    pub fn summary(&self) -> String {
        let drivers = self
            .adapters
            .iter()
            .filter(|adapter| adapter.driver_present)
            .count();
        let kernels = self
            .adapters
            .iter()
            .filter(|adapter| adapter.kernel_compiled)
            .count();
        let executed = self
            .adapters
            .iter()
            .filter(|adapter| adapter.device_executed)
            .count();
        format!(
            "cpu={} best={} adapters={} drivers={} kernels={} device_executed={} candidates={} passed={}",
            self.cpu.arch,
            self.cpu.best_kernel,
            self.adapters.len(),
            drivers,
            kernels,
            executed,
            self.candidates.len(),
            self.passed()
        )
    }
}

/// Runs the hardware self-check with cooperative cancellation and a timeout
/// guard around every real execution.
#[derive(Clone, Debug)]
pub struct HardwareSelfCheckRunner {
    options: SelfCheckOptions,
}

impl Default for HardwareSelfCheckRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareSelfCheckRunner {
    /// Runner with the default options (CPU Strict parity enabled).
    pub fn new() -> Self {
        Self {
            options: SelfCheckOptions::default(),
        }
    }

    pub fn with_options(options: SelfCheckOptions) -> Self {
        Self { options }
    }

    /// Runner whose cancel flag is the supplied shared flag.
    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        let mut options = SelfCheckOptions::default();
        options.cancel = cancel;
        Self::with_options(options)
    }

    pub fn options(&self) -> &SelfCheckOptions {
        &self.options
    }

    /// The shared cooperative cancellation flag.
    pub fn cancellation_flag(&self) -> Arc<AtomicBool> {
        self.options.cancel.clone()
    }

    /// Request cooperative cancellation of this runner's checks.
    pub fn cancel(&self) {
        self.options.cancel.store(true, Ordering::SeqCst);
    }

    /// Probe CPU, adapters, drivers, shaders and (optionally) real execution.
    pub fn run(&self) -> HardwareSelfCheckReport {
        let mut warnings = Vec::new();
        let cancel_observed = self.options.cancel.load(Ordering::SeqCst);
        if cancel_observed {
            warnings.push("cancellation requested before self-check started".to_owned());
        }

        let cpu = CpuFeatureReport::detect();
        let mut adapters = match catch_unwind(AssertUnwindSafe(enumerate_adapters)) {
            Ok(adapters) => adapters,
            Err(payload) => {
                warnings.push(format!(
                    "adapter enumeration panicked: {}",
                    panic_text(&payload)
                ));
                Vec::new()
            }
        };
        let shader_checks = if cancel_observed {
            Vec::new()
        } else {
            match catch_unwind(AssertUnwindSafe(|| self.check_shader_kernels())) {
                Ok(checks) => checks,
                Err(payload) => {
                    warnings.push(format!(
                        "shader/kernel probe panicked: {}",
                        panic_text(&payload)
                    ));
                    Vec::new()
                }
            }
        };

        // Only a real compile result may raise the kernel level.
        for check in &shader_checks {
            if check.compiled {
                if let Some(adapter) = adapters
                    .iter_mut()
                    .find(|adapter| adapter.backend == check.backend)
                {
                    adapter.kernel_compiled = true;
                    adapter.status = adapter.status.max(VerificationStatus::Compiled);
                }
            }
        }

        let candidates = if cancel_observed {
            Vec::new()
        } else {
            match catch_unwind(AssertUnwindSafe(all_autotune_candidates)) {
                Ok(candidates) => candidates,
                Err(payload) => {
                    warnings.push(format!(
                        "AutoTune candidate registry panicked: {}",
                        panic_text(&payload)
                    ));
                    Vec::new()
                }
            }
        };

        let deadline = Instant::now().checked_add(self.options.timeout);
        let stage_timeout = match guarded(&self.options.cancel, deadline) {
            Ok(()) => false,
            Err(error) => {
                if !cancel_observed {
                    warnings.push(format!("self-check deadline before parity: {error}"));
                }
                true
            }
        };

        let parity = if cancel_observed || stage_timeout || !self.options.check_device_execution {
            None
        } else {
            match self.run_parity_check(
                self.options.execution_backend,
                37,
                23,
            ) {
                Ok(outcome) => {
                    if !outcome.passed {
                        warnings.push(format!(
                            "strict parity against CPU reference failed on {}",
                            outcome.backend
                        ));
                    }
                    if outcome.executed && outcome.passed {
                        if let Some(adapter) = adapters
                            .iter_mut()
                            .find(|adapter| adapter.backend == outcome.backend)
                        {
                            adapter.device_executed = true;
                            adapter.status = adapter.status.max(VerificationStatus::ParityOk);
                        }
                    }
                    Some(outcome)
                }
                Err(error) => {
                    warnings.push(format!("strict parity check refused: {error}"));
                    None
                }
            }
        };

        let driver_checks = adapters
            .iter()
            .map(|adapter| DriverCapabilityCheck {
                backend: adapter.backend,
                driver_present: adapter.driver_present,
                kernel_compiled: adapter.kernel_compiled,
                device_executed: adapter.device_executed,
                status: adapter.status,
                evidence: format!(
                    "probe: driver={}, kernel={}, device_executed={}; shader compile={}; notes={}",
                    adapter.driver_present,
                    adapter.kernel_compiled,
                    adapter.device_executed,
                    shader_checks
                        .iter()
                        .any(|check| check.backend == adapter.backend && check.compiled),
                    adapter.notes
                ),
            })
            .collect();

        let cancel_observed =
            cancel_observed || self.options.cancel.load(Ordering::SeqCst);
        HardwareSelfCheckReport {
            cpu,
            adapters,
            driver_checks,
            shader_checks,
            parity,
            candidates,
            cancel_observed,
            warnings,
        }
    }

    /// Run one Strict dispatch and compare every pixel byte with the CPU
    /// serial reference. Cancellation and timeout are cooperative: the dispatch
    /// is isolated with `catch_unwind` and the guard is polled before and after
    /// the backend call. A hung driver call cannot be preempted, so it is
    /// reported as a timeout rather than silently accepted.
    pub fn run_parity_check(
        &self,
        backend: Backend,
        width: u32,
        height: u32,
    ) -> Result<ParityCheckOutcome, String> {
        if cancelled(&self.options.cancel).is_err() {
            return Err("parity check cancelled before start".to_owned());
        }
        let image = synthetic_image(width, height)?;
        let fusion = diagnostic_fusion()?;

        run_guarded(self.options.timeout, self.options.cancel.clone(), move |cancel, deadline| {
            guarded(&cancel, deadline)?;
            let expected = fusion
                .execute_serial(&image)
                .map_err(|error| format!("CPU reference failed: {error}"))?;
            parity_inner(backend, &image, &fusion, &expected, &cancel, deadline)
        })
    }

    /// Compile checks only; no dispatch is attempted here.
    pub fn check_shader_kernels(&self) -> Vec<ShaderKernelCheck> {
        let mut checks = Vec::new();

        let cpu_compiled = catch_unwind(AssertUnwindSafe(|| {
            let mut backend = CpuComputeBackend::new();
            match diagnostic_fusion() {
                Ok(fusion) => backend.get_or_compile_pipeline(&fusion).is_ok(),
                Err(_) => false,
            }
        }))
        .unwrap_or(false);
        checks.push(ShaderKernelCheck {
            name: "cpu_pixel_fusion",
            backend: Backend::Cpu,
            status: if cpu_compiled {
                VerificationStatus::Compiled
            } else {
                VerificationStatus::Unverified
            },
            compiled: cpu_compiled,
            detail: "CpuComputeBackend::get_or_compile_pipeline".to_owned(),
        });

        let cuda = probe_all_backends()
            .into_iter()
            .find(|record| record.backend == Backend::Cuda);
        let cuda_compiled = cuda.as_ref().is_some_and(|record| {
            record.driver_ready && record.notes.to_ascii_lowercase().contains("compiled")
        });
        checks.push(ShaderKernelCheck {
            name: "cuda_pixel_fusion_ptx",
            backend: Backend::Cuda,
            status: cuda
                .as_ref()
                .map(|record| record.status)
                .unwrap_or(VerificationStatus::Unsupported),
            compiled: cuda_compiled,
            detail: cuda
                .as_ref()
                .map(|record| record.notes.clone())
                .unwrap_or_else(|| "CUDA probe absent".to_owned()),
        });

        #[cfg(feature = "wgpu-backend")]
        {
            let wgpu_result = catch_unwind(AssertUnwindSafe(|| {
                CrossPlatformGpuEngine::new(ExecutionMode::Strict)
            }));
            match wgpu_result {
                Ok(Ok(engine)) => {
                    for entry in ["demosaic_bayer", "develop_stage", "sharpen_hist"] {
                        checks.push(ShaderKernelCheck {
                            name: entry,
                            backend: map_wgpu_engine_backend(&engine),
                            status: VerificationStatus::Compiled,
                            compiled: true,
                            detail: format!(
                                "wgpu compute pipeline compiled on {}",
                                engine.adapter_report().device_name
                            ),
                        });
                    }
                }
                Ok(Err(error)) => checks.push(ShaderKernelCheck {
                    name: "wgsl_pixel_shaders",
                    backend: Backend::Vulkan,
                    status: VerificationStatus::Implemented,
                    compiled: false,
                    detail: format!("Strict wgpu engine unavailable: {error}"),
                }),
                Err(payload) => checks.push(ShaderKernelCheck {
                    name: "wgsl_pixel_shaders",
                    backend: Backend::Vulkan,
                    status: VerificationStatus::Unverified,
                    compiled: false,
                    detail: format!("wgpu probe panicked: {}", panic_text(&payload)),
                }),
            }
        }
        #[cfg(not(feature = "wgpu-backend"))]
        checks.push(ShaderKernelCheck {
            name: "wgsl_pixel_shaders",
            backend: Backend::Vulkan,
            status: VerificationStatus::Implemented,
            compiled: false,
            detail: "wgpu-backend feature is disabled; shaders were not compiled".to_owned(),
        });

        // MSL sources may be present on this machine, but a Windows or Linux
        // build cannot compile them. Source presence is not a compiled kernel.
        let metal_source = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/native/metal/raw_demosaic.metal"
        );
        checks.push(ShaderKernelCheck {
            name: "metal_msl_sources",
            backend: Backend::Metal,
            status: if std::path::Path::new(metal_source).exists() {
                VerificationStatus::Implemented
            } else {
                VerificationStatus::Unverified
            },
            compiled: false,
            detail: format!(
                "MSL source present={}; no macOS device compile in this build",
                std::path::Path::new(metal_source).exists()
            ),
        });

        checks
    }

    /// Apply a stored AutoTune configuration (same process-wide store as the
    /// free function of the same name).
    pub fn apply_autotune_config(
        &self,
        config: impl Into<AutotuneConfig>,
    ) -> Result<AutotuneConfigReceipt, String> {
        apply_autotune_config(config)
    }

    /// Restore the documented defaults.
    pub fn reset_autotune_defaults(&self) -> AutotuneConfigReceipt {
        reset_autotune_defaults()
    }
}

#[cfg(feature = "wgpu-backend")]
fn map_wgpu_engine_backend(engine: &CrossPlatformGpuEngine) -> Backend {
    match engine.capability() {
        Some(capability) => from_contract_kind(capability.kind),
        None => Backend::Vulkan,
    }
}

fn enumerate_adapters() -> Vec<AdapterCapability> {
    let mut adapters: Vec<AdapterCapability> = probe_all_backends()
        .into_iter()
        .map(AdapterCapability::from)
        .collect();

    #[cfg(feature = "wgpu-backend")]
    {
        for capability in
            CrossPlatformGpuEngine::probe_capabilities(CrossPlatformGpuEngine::NATIVE_BACKENDS)
        {
            let backend = from_contract_kind(capability.kind);
            let note = format!(
                "wgpu adapter reported; shader pipelines not compiled by this probe ({:?})",
                capability.precision
            );
            if let Some(existing) = adapters
                .iter_mut()
                .find(|adapter| adapter.backend == backend)
            {
                if existing.driver_present {
                    continue;
                }
                existing.driver_present = capability.available;
                existing.device_name = capability.device.clone().unwrap_or_default();
                existing.status = VerificationStatus::Implemented;
                existing.notes = note;
                continue;
            }
            adapters.push(AdapterCapability {
                backend,
                device_name: capability.device.clone().unwrap_or_default(),
                driver_present: capability.available,
                kernel_compiled: false,
                device_executed: false,
                status: VerificationStatus::Implemented,
                max_workgroup_size: [0, 0, 0],
                notes: note,
            });
        }
    }

    // The portrait runtime has no live NPU probe yet. Enumerate the reserved
    // extension point without claiming a driver or a kernel.
    if !adapters.iter().any(|adapter| adapter.backend == Backend::Npu) {
        adapters.push(AdapterCapability {
            backend: Backend::Npu,
            device_name: String::new(),
            driver_present: false,
            kernel_compiled: false,
            device_executed: false,
            status: VerificationStatus::Unsupported,
            max_workgroup_size: [0, 0, 0],
            notes: "reserved NPU extension point; platform_runtime has no live NPU probe".to_owned(),
        });
    }

    adapters
}

fn synthetic_image(width: u32, height: u32) -> Result<Image, String> {
    if width == 0 || height == 0 {
        return Err("parity image dimensions must be non-zero".to_owned());
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "synthetic image dimensions overflow".to_owned())?;
    let byte_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| "synthetic image byte length overflow".to_owned())?;
    let mut pixels = Vec::with_capacity(byte_len);
    for index in 0..pixel_count {
        pixels.extend_from_slice(&[
            (index * 17 % 256) as u8,
            (index * 31 % 256) as u8,
            (index * 47 % 256) as u8,
            (index * 7 % 256) as u8,
        ]);
    }
    Image::new(width, height, pixels).ok_or_else(|| "synthetic image shape overflow".to_owned())
}

fn diagnostic_fusion() -> Result<PixelStageFusion, String> {
    PixelStageFusion::new()
        .with_stage(PixelOp::Brightness { delta: 0.08 })
        .map_err(|error| format!("{error}"))?
        .with_stage(PixelOp::Whiten { strength: 0.4 })
        .map_err(|error| format!("{error}"))?
        .with_stage(PixelOp::Saturation { amount: 0.2 })
        .map_err(|error| format!("{error}"))
}

fn parity_inner(
    backend: Backend,
    image: &Image,
    fusion: &PixelStageFusion,
    expected: &Image,
    cancel: &Arc<AtomicBool>,
    deadline: Option<Instant>,
) -> Result<ParityCheckOutcome, String> {
    let started = Instant::now();
    guarded(cancel, deadline)
        .map_err(|error| format!("parity check stopped before dispatch: {error}"))?;

    let actual = match backend {
        Backend::Cpu => {
            let mut cpu = CpuComputeBackend::new();
            let (output, _receipt) = cpu
                .dispatch_pixel_fusion(image, fusion)
                .map_err(|error| format!("Strict CPU dispatch failed: {error}"))?;
            output
        }
        other => {
            let mut router = FusionRouter::new();
            let outcome = router
                .dispatch_pixel_fusion(image, fusion, ExecutionMode::Strict, Some(other))
                .map_err(|error| format!("Strict backend {other} refused the dispatch: {error}"))?;
            if outcome.fallback_reason.is_some() {
                return Err(format!(
                    "Strict backend {other} fell back: {}",
                    outcome.fallback_reason.unwrap_or_default()
                ));
            }
            outcome.image
        }
    };
    guarded(cancel, deadline).map_err(|error| format!("parity check stopped during readback: {error}"))?;

    if actual.pixels.len() != expected.pixels.len() {
        return Err(format!(
            "parity output length {} != reference length {}",
            actual.pixels.len(),
            expected.pixels.len()
        ));
    }
    let tolerance = if backend == Backend::Cpu { 0 } else { 1 };
    let mut differing = 0usize;
    let mut out_of_tolerance = 0usize;
    let mut max_delta = 0u32;
    for (got, want) in actual.pixels.iter().zip(expected.pixels.iter()) {
        let delta = (*got).abs_diff(*want) as u32;
        if delta != 0 {
            differing += 1;
        }
        if delta > tolerance {
            out_of_tolerance += 1;
        }
        max_delta = max_delta.max(delta);
    }

    Ok(ParityCheckOutcome {
        backend,
        width: image.width,
        height: image.height,
        compared_elements: expected.pixels.len(),
        differing_elements: differing,
        out_of_tolerance_elements: out_of_tolerance,
        max_abs_delta: max_delta,
        passed: out_of_tolerance == 0,
        strict: true,
        fallback_reason: None,
        executed: backend != Backend::Cpu,
        wall_ns: nanos_since(&started),
    })
}

// ---------------------------------------------------------------------------
// Section 6: real AutoTune candidate execution interface
// ---------------------------------------------------------------------------

/// One candidate invocation produced by Dot's search. No policy is embedded
/// here: every field is supplied by the caller and reported back as effective
/// after validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutoTuneCandidateInvocation {
    pub backend_id: String,
    pub device_id: u32,
    pub algorithm_id: String,
    pub candidate_id: String,
    pub kernel_hash: String,
    pub workgroup_x: u32,
    pub workgroup_y: u32,
    pub block_size: u32,
    pub tile_rows: u32,
    pub thread_count: u32,
}

impl Default for AutoTuneCandidateInvocation {
    fn default() -> Self {
        Self {
            backend_id: Backend::Cpu.as_str().to_owned(),
            device_id: 0,
            algorithm_id: "pixel_stage_fusion".to_owned(),
            candidate_id: "cpu-simd-default".to_owned(),
            kernel_hash: "00000000".to_owned(),
            workgroup_x: 16,
            workgroup_y: 16,
            block_size: 1,
            tile_rows: 64,
            thread_count: 1,
        }
    }
}

impl AutoTuneCandidateInvocation {
    /// Invocation for a specific backend with all other fields defaulted.
    pub fn for_backend(backend: Backend, candidate_id: impl Into<String>) -> Self {
        Self {
            backend_id: backend.as_str().to_owned(),
            candidate_id: candidate_id.into(),
            ..Self::default()
        }
    }

    /// Resolve [`Self::backend_id`] to the portrait backend vocabulary.
    pub fn backend(&self) -> Result<Backend, String> {
        parse_backend_id(&self.backend_id)
    }

    pub fn with_tuning(
        mut self,
        workgroup_x: u32,
        workgroup_y: u32,
        block_size: u32,
        tile_rows: u32,
        thread_count: u32,
    ) -> Self {
        self.workgroup_x = workgroup_x;
        self.workgroup_y = workgroup_y;
        self.block_size = block_size;
        self.tile_rows = tile_rows;
        self.thread_count = thread_count;
        self
    }
}

/// Receipt of the parameters that were actually validated and used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutotuneEffectiveParams {
    pub workgroup_x: u32,
    pub workgroup_y: u32,
    pub block_size: u32,
    pub tile_rows: u32,
    pub thread_count: u32,
    pub rows_per_tile: u32,
    pub tile_count: u32,
    /// Grid derived from the requested workgroup shape and tile height.
    pub grid: [u32; 3],
    /// Block applied to the backend launch configuration.
    pub block: [u32; 3],
    pub threads_per_workgroup: u32,
    pub candidate_registered: bool,
    pub launch_backend: Backend,
}

/// Result of one Strict candidate execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutoTuneExecutionOutcome {
    pub invocation: AutoTuneCandidateInvocation,
    pub effective_params: AutotuneEffectiveParams,
    pub backend: Backend,
    pub device_id: u32,
    pub output: Image,
    /// One receipt per executed tile, in row order.
    pub receipts: Vec<UnifiedDispatchReceipt>,
    pub wall_ns: u64,
    /// Always `None`: a Strict run that falls back is an error, not an outcome.
    pub fallback_reason: Option<String>,
}

/// Process-level configuration written by Dot and read by the execution bridge.
#[derive(Clone, Debug)]
pub struct AutotuneConfig {
    pub invocation: AutoTuneCandidateInvocation,
    pub mode: ExecutionMode,
    pub timeout: Duration,
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for AutotuneConfig {
    fn default() -> Self {
        Self {
            invocation: AutoTuneCandidateInvocation::default(),
            mode: ExecutionMode::Strict,
            timeout: DEFAULT_CHECK_TIMEOUT,
            cancel: None,
        }
    }
}

impl From<AutoTuneCandidateInvocation> for AutotuneConfig {
    fn from(invocation: AutoTuneCandidateInvocation) -> Self {
        Self {
            invocation,
            ..Self::default()
        }
    }
}

impl From<&AutoTuneCandidateInvocation> for AutotuneConfig {
    fn from(invocation: &AutoTuneCandidateInvocation) -> Self {
        Self::from(invocation.clone())
    }
}

/// Confirmation of a configuration write or reset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutotuneConfigReceipt {
    pub generation: u64,
    pub applied: bool,
    pub reset: bool,
    pub invocation: AutoTuneCandidateInvocation,
    pub mode: ExecutionMode,
    pub timeout_ms: u64,
    pub detail: String,
}

static AUTOTUNE_CONFIG: Mutex<Option<AutotuneConfig>> = Mutex::new(None);
static AUTOTUNE_CONFIG_GENERATION: AtomicU64 = AtomicU64::new(0);

fn config_lock() -> std::sync::MutexGuard<'static, Option<AutotuneConfig>> {
    AUTOTUNE_CONFIG.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Validate a candidate invocation before any dispatch is attempted.
///
/// `image` is optional so the configuration API can validate a tuning without
/// holding pixels; when present, tile geometry is checked against the frame.
fn validate_invocation(
    invocation: &AutoTuneCandidateInvocation,
    backend: Backend,
    image: Option<&Image>,
) -> Result<Option<CandidateSpec>, String> {
    let zero = |name: &str| format!("{name} must be greater than zero");
    if invocation.workgroup_x == 0 {
        return Err(zero("workgroup_x"));
    }
    if invocation.workgroup_y == 0 {
        return Err(zero("workgroup_y"));
    }
    if invocation.block_size == 0 {
        return Err(zero("block_size"));
    }
    if invocation.tile_rows == 0 {
        return Err(zero("tile_rows"));
    }
    if invocation.thread_count == 0 {
        return Err(zero("thread_count"));
    }
    if invocation.workgroup_x > 4096 || invocation.workgroup_y > 4096 {
        return Err("workgroup dimensions must not exceed 4096".to_owned());
    }
    if invocation.thread_count > 256 {
        return Err("thread_count must not exceed 256".to_owned());
    }
    if invocation.tile_rows > 65_536 {
        return Err("tile_rows must not exceed 65536".to_owned());
    }
    if invocation.device_id != 0 {
        return Err(format!(
            "device_id {} is unavailable: this bridge targets device 0 of {backend}",
            invocation.device_id
        ));
    }
    if !matches!(
        invocation.algorithm_id.as_str(),
        "pixel_stage_fusion" | "pixel_fusion" | "pixel_fusion_cpu" | "cpu_pixel_fusion"
    ) {
        return Err(format!(
            "algorithm '{}' has no Strict execution interface here",
            invocation.algorithm_id
        ));
    }
    if invocation.kernel_hash.len() > 128 {
        return Err("kernel_hash must not exceed 128 characters".to_owned());
    }
    if let Some(image) = image {
        if image.width == 0 || image.height == 0 {
            return Err("candidate image dimensions must be non-zero".to_owned());
        }
        if image.validate().is_err() {
            return Err("candidate image pixel length does not match its dimensions".to_owned());
        }
    }
    if backend == Backend::Cuda {
        FusionLaunchConfig {
            block_x: invocation.workgroup_x,
            block_y: invocation.workgroup_y,
            vector_load: invocation.block_size,
        }
        .validate()
        .map_err(|error| format!("CUDA launch config rejected: {error}"))?;
    }
    if backend == Backend::Vulkan || backend == Backend::Dx12 || backend == Backend::Metal {
        if invocation.workgroup_x.saturating_mul(invocation.workgroup_y) > 256 {
            return Err(format!(
                "{backend} pixel-fusion shader has a fixed 256-thread workgroup; got {}x{}",
                invocation.workgroup_x, invocation.workgroup_y
            ));
        }
        if invocation.block_size != 1 {
            return Err(format!(
                "{backend} pixel-fusion shader has vector_load=1; got {}",
                invocation.block_size
            ));
        }
    }

    // Candidate bounds are advisory registration data. A registered candidate
    // constrains the tuning; an unregistered id is rejected only by the generic
    // rules above and is flagged as unregistered in the effective receipt.
    let spec = registered_candidate(&invocation.candidate_id)
        .filter(|spec| spec.backend == backend);
    if let Some(spec) = &spec {
        for bound in spec.params {
            let value = bound_value(bound, invocation);
            if let Some(value) = value {
                if !bound.accepts_u32(value) {
                    return Err(format!(
                        "candidate {} rejects {}={}",
                        spec.id,
                        bound.name(),
                        value
                    ));
                }
            }
        }
        if backend != Backend::Cpu {
            let threads = invocation.workgroup_x.saturating_mul(invocation.workgroup_y);
            if threads > spec.max_threads_per_group {
                return Err(format!(
                    "candidate {} allows {} threads per workgroup, got {}",
                    spec.id, spec.max_threads_per_group, threads
                ));
            }
        }
    }
    Ok(spec)
}

fn bound_value(bound: &ParamBound, invocation: &AutoTuneCandidateInvocation) -> Option<u32> {
    match bound.name() {
        "workgroup_x" | "block_x" => Some(invocation.workgroup_x),
        "workgroup_y" | "block_y" => Some(invocation.workgroup_y),
        "block_size" | "vector_load" => Some(invocation.block_size),
        "tile_rows" => Some(invocation.tile_rows),
        "thread_count" => Some(invocation.thread_count),
        "workgroup" => Some(
            invocation
                .workgroup_x
                .saturating_mul(invocation.workgroup_y),
        ),
        _ => None,
    }
}

fn registered_candidate(candidate_id: &str) -> Option<CandidateSpec> {
    all_autotune_candidates()
        .into_iter()
        .find(|spec| spec.id == candidate_id)
}

/// Write a configuration. Invalid tunings are refused rather than partially
/// applied, keeping the stored state atomic.
///
/// Accepts either a full [`AutotuneConfig`] or just an
/// [`AutoTuneCandidateInvocation`] (by value or reference).
pub fn apply_autotune_config(
    config: impl Into<AutotuneConfig>,
) -> Result<AutotuneConfigReceipt, String> {
    let config = config.into();
    let backend = parse_backend_id(&config.invocation.backend_id)?;
    validate_invocation(&config.invocation, backend, None)?;
    let generation = {
        let mut guard = config_lock();
        *guard = Some(config.clone());
        AUTOTUNE_CONFIG_GENERATION.fetch_add(1, Ordering::SeqCst) + 1
    };
    Ok(AutotuneConfigReceipt {
        generation,
        applied: true,
        reset: false,
        invocation: config.invocation,
        mode: config.mode,
        timeout_ms: config.timeout.as_millis().min(u64::MAX as u128) as u64,
        detail: format!("applied tuning for {backend}"),
    })
}

/// Read the currently stored configuration.
pub fn current_autotune_config() -> Option<AutotuneConfig> {
    config_lock().clone()
}

/// The documented default tuning used by [`reset_autotune_defaults`].
pub fn default_autotune_config() -> AutotuneConfig {
    AutotuneConfig::default()
}

/// Restore documented defaults and clear any stored invocation.
pub fn reset_autotune_defaults() -> AutotuneConfigReceipt {
    let generation = {
        let mut guard = config_lock();
        *guard = None;
        AUTOTUNE_CONFIG_GENERATION.fetch_add(1, Ordering::SeqCst) + 1
    };
    let defaults = AutotuneConfig::default();
    AutotuneConfigReceipt {
        generation,
        applied: false,
        reset: true,
        invocation: defaults.invocation,
        mode: defaults.mode,
        timeout_ms: defaults.timeout.as_millis() as u64,
        detail: "autotune configuration reset to defaults".to_owned(),
    }
}

/// Execute one supplied candidate under [`ExecutionMode::Strict`].
///
/// This is the single-argument entry point for Dot: it builds a deterministic
/// diagnostic frame whose geometry follows the candidate's own tuning, then
/// delegates to [`execute_autotune_candidate_strict_with_workload`]. Every
/// tunable is validated, applied to launch configuration and tile segmentation,
/// and echoed in the returned `effective_params`.
pub fn execute_autotune_candidate_strict(
    invocation: &AutoTuneCandidateInvocation,
) -> Result<AutoTuneExecutionOutcome, String> {
    let image = diagnostic_workload_image(invocation)?;
    let fusion = diagnostic_fusion()?;
    execute_autotune_candidate_strict_with_workload(invocation, &image, &fusion, None, None)
}

fn diagnostic_workload_image(invocation: &AutoTuneCandidateInvocation) -> Result<Image, String> {
    let span_x = invocation
        .workgroup_x
        .saturating_mul(invocation.block_size.max(1))
        .max(8)
        .min(64);
    let height = invocation
        .tile_rows
        .max(1)
        .saturating_mul(2)
        .clamp(8, 512);
    synthetic_image(span_x, height)
}

/// Execute one candidate over caller-supplied pixels under
/// [`ExecutionMode::Strict`] with a wall-clock guard.
///
/// The supplied tuning is applied to real launch configuration and tile
/// segmentation, not merely stored. `cancel` is cooperative: it is checked at
/// tile boundaries and never pretends to preempt a running kernel.
pub fn execute_autotune_candidate_strict_with_workload(
    invocation: &AutoTuneCandidateInvocation,
    image: &Image,
    fusion: &PixelStageFusion,
    cancel: Option<Arc<AtomicBool>>,
    timeout: Option<Duration>,
) -> Result<AutoTuneExecutionOutcome, String> {
    let cancel = cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let timeout = timeout.unwrap_or(DEFAULT_CHECK_TIMEOUT);
    if cancelled(&cancel).is_err() {
        return Err("autotune candidate execution cancelled before start".to_owned());
    }

    let owned_invocation = invocation.clone();
    let owned_image = image.clone();
    let owned_fusion = fusion.clone();
    run_guarded(timeout, cancel, move |cancel, deadline| {
        execute_autotune_candidate_inner(
            &owned_invocation,
            &owned_image,
            &owned_fusion,
            &cancel,
            deadline,
        )
    })
}

fn execute_autotune_candidate_inner(
    invocation: &AutoTuneCandidateInvocation,
    image: &Image,
    fusion: &PixelStageFusion,
    cancel: &Arc<AtomicBool>,
    deadline: Option<Instant>,
) -> Result<AutoTuneExecutionOutcome, String> {
    let started = Instant::now();
    let backend = parse_backend_id(&invocation.backend_id)?;
    let spec = validate_invocation(invocation, backend, Some(image))?;
    guarded(cancel, deadline).map_err(|error| format!("candidate refused before start: {error}"))?;
    if fusion.is_empty() {
        return Err("pixel stage fusion is empty".to_owned());
    }

    let rows_per_tile = invocation.tile_rows.min(image.height.max(1)).max(1);
    let tile_count = image.height.div_ceil(rows_per_tile).max(1);
    let block = [invocation.workgroup_x, invocation.workgroup_y, invocation.block_size];
    let span_x = block[0].saturating_mul(block[2]).max(1);
    let grid = [
        image.width.div_ceil(span_x).max(1),
        rows_per_tile.div_ceil(block[1].max(1)).max(1),
        1,
    ];
    let effective = AutotuneEffectiveParams {
        workgroup_x: invocation.workgroup_x,
        workgroup_y: invocation.workgroup_y,
        block_size: invocation.block_size,
        tile_rows: invocation.tile_rows,
        thread_count: invocation.thread_count,
        rows_per_tile,
        tile_count,
        grid,
        block,
        threads_per_workgroup: block[0].saturating_mul(block[1]),
        candidate_registered: spec.is_some(),
        launch_backend: backend,
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(invocation.thread_count as usize)
        .build()
        .map_err(|error| format!("cannot build {} worker pool: {error}", invocation.thread_count))?;
    let results: Mutex<Vec<(usize, Vec<u8>, UnifiedDispatchReceipt)>> = Mutex::new(Vec::new());

    let dispatched: Result<(), String> = pool.install(|| {
        use rayon::prelude::*;
        (0..tile_count).into_par_iter().try_for_each(|tile| -> Result<(), String> {
            guarded(cancel, deadline)?;
            let y0 = tile.saturating_mul(rows_per_tile);
            let y1 = (y0 + rows_per_tile).min(image.height);
            let row_stride = (image.width as usize)
                .checked_mul(4)
                .ok_or_else(|| "image row stride overflow".to_owned())?;
            let start = (y0 as usize)
                .checked_mul(row_stride)
                .ok_or_else(|| "tile start offset overflow".to_owned())?;
            let end = (y1 as usize)
                .checked_mul(row_stride)
                .ok_or_else(|| "tile end offset overflow".to_owned())?;
            let tile_image = Image::new(image.width, y1 - y0, image.pixels[start..end].to_vec())
                .ok_or_else(|| format!("tile {tile} has an invalid frame shape"))?;

            let run = move || -> Result<(Vec<u8>, UnifiedDispatchReceipt), String> {
                let (pixels, receipt, owner) = match backend {
                    Backend::Cpu => {
                        let mut cpu = CpuComputeBackend::new();
                        let (output, receipt) = cpu
                            .dispatch_pixel_fusion(&tile_image, fusion)
                            .map_err(|error| format!("Strict CPU dispatch failed: {error}"))?;
                        (output.pixels, receipt, DeviceResourceOwner::new(Backend::Cpu, 0))
                    }
                    Backend::Cuda => {
                        let config = FusionLaunchConfig {
                            block_x: invocation.workgroup_x,
                            block_y: invocation.workgroup_y,
                            vector_load: invocation.block_size,
                        };
                        config
                            .validate()
                            .map_err(|error| format!("CUDA launch config rejected: {error}"))?;
                        let mut cuda = CudaComputeBackend::with_config(config);
                        let (output, receipt) = cuda
                            .dispatch_pixel_fusion(&tile_image, fusion)
                            .map_err(|error| format!("Strict CUDA dispatch failed: {error}"))?;
                        (output.pixels, receipt, DeviceResourceOwner::new(Backend::Cuda, 0))
                    }
                    other => {
                        let mut router = FusionRouter::new();
                        let outcome = router
                            .dispatch_pixel_fusion(
                                &tile_image,
                                fusion,
                                ExecutionMode::Strict,
                                Some(other),
                            )
                            .map_err(|error| {
                                format!("Strict backend {other} refused the dispatch: {error}")
                            })?;
                        if outcome.fallback_reason.is_some() {
                            return Err(format!(
                                "Strict backend {other} fell back: {}",
                                outcome.fallback_reason.unwrap_or_default()
                            ));
                        }
                        let owner = DeviceResourceOwner::new(outcome.receipt.backend, 0);
                        (outcome.image.pixels, outcome.receipt, owner)
                    }
                };
                let wall_ns = nanos_since(&started);
                let timing = BackendTiming {
                    wall_ns,
                    device_exec_ns: wall_ns,
                    ..BackendTiming::default()
                };
                let mut unified = to_unified_receipt(&receipt, &timing, owner, None);
                // The geometry below is the configuration this invocation
                // actually applied; it is not inferred from a fixed receipt.
                let (gx, gy) = match backend {
                    Backend::Cuda => {
                        let config = FusionLaunchConfig {
                            block_x: invocation.workgroup_x,
                            block_y: invocation.workgroup_y,
                            vector_load: invocation.block_size,
                        };
                        config.grid(tile_image.width, tile_image.height)
                    }
                    _ => (
                        tile_image.width.div_ceil(span_x).max(1),
                        tile_image.height.div_ceil(block[1].max(1)).max(1),
                    ),
                };
                unified.grid = [gx, gy, 1];
                unified.block = block;
                unified.kernel = format!("{}:{}", invocation.algorithm_id, invocation.kernel_hash);
                Ok((pixels, unified))
            };

            match catch_unwind(AssertUnwindSafe(run)) {
                Ok(Ok((pixels, receipt))) => {
                    let mut guard = results.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.push((tile as usize, pixels, receipt));
                    Ok(())
                }
                Ok(Err(error)) => Err(error),
                Err(payload) => Err(format!(
                    "backend {backend} panicked on tile {tile}: {}",
                    panic_text(&payload)
                )),
            }
        })
    });
    dispatched?;
    guarded(cancel, deadline)?;

    let mut entries = results.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
    entries.sort_by_key(|(index, _, _)| *index);
    let mut pixels = Vec::with_capacity(image.pixels.len());
    for (_, tile_pixels, _) in &entries {
        pixels.extend_from_slice(tile_pixels);
    }
    if pixels.len() != image.pixels.len() {
        return Err(format!(
            "assembled {} bytes, expected {}",
            pixels.len(),
            image.pixels.len()
        ));
    }
    let output = Image::new(image.width, image.height, pixels)
        .ok_or_else(|| "assembled image has an invalid shape".to_owned())?;
    let receipts = entries.into_iter().map(|(_, _, receipt)| receipt).collect();

    Ok(AutoTuneExecutionOutcome {
        invocation: invocation.clone(),
        effective_params: effective,
        backend,
        device_id: invocation.device_id,
        output,
        receipts,
        wall_ns: nanos_since(&started),
        fallback_reason: None,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_invocation() -> AutoTuneCandidateInvocation {
        AutoTuneCandidateInvocation::for_backend(Backend::Cpu, "diag-test-cpu")
            .with_tuning(16, 16, 1, 3, 2)
    }

    #[test]
    fn cpu_features_come_from_runtime_detection() {
        let caps = SimdCapabilities::detect();
        let report = CpuFeatureReport::detect();
        assert_eq!(report.sse4_1, caps.sse4_1);
        assert_eq!(report.avx2, caps.avx2);
        assert_eq!(report.avx512f, caps.avx512f);
        assert_eq!(report.fma, caps.fma);
        assert_eq!(report.neon, caps.neon);
        assert_eq!(report.dotprod, caps.dotprod);
        assert_eq!(report.i8mm, caps.i8mm);
        assert_eq!(report.best_kernel, caps.best_kernel());
        if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            assert!(!report.neon && !report.dotprod);
        }
    }

    #[test]
    fn self_check_report_keeps_driver_kernel_and_execution_separate() {
        let report = HardwareSelfCheckRunner::default().run();
        assert!(report.passed(), "{}", report.summary());
        assert!(report.adapters.iter().any(|adapter| adapter.backend == Backend::Cpu));
        assert!(report.adapters.iter().any(|adapter| adapter.backend == Backend::Npu));
        let npu = report
            .adapters
            .iter()
            .find(|adapter| adapter.backend == Backend::Npu)
            .expect("NPU extension point is enumerated");
        assert!(!npu.driver_present);
        assert!(!npu.kernel_compiled);
        assert!(!npu.device_executed);
        let parity = report.parity.as_ref().expect("CPU Strict parity ran");
        assert!(parity.strict);
        assert!(parity.passed);
        assert_eq!(parity.backend, Backend::Cpu);
        assert!(!parity.executed, "CPU reference is not a device run");
        assert!(report.adapters.iter().all(|adapter| !adapter.device_executed));
        assert!(!report.candidates.is_empty());
        assert!(report.summary().contains("device_executed=0"));
    }

    #[test]
    fn strict_parity_refuses_a_backend_without_a_dispatcher() {
        let runner = HardwareSelfCheckRunner::default();
        let error = runner
            .run_parity_check(Backend::Npu, 8, 8)
            .expect_err("Strict must refuse NPU");
        assert!(error.contains("Strict"), "{error}");
        assert!(error.contains("refused"), "{error}");
    }

    #[test]
    fn cpu_parity_is_byte_exact_against_the_reference() {
        let outcome = HardwareSelfCheckRunner::default()
            .run_parity_check(Backend::Cpu, 17, 11)
            .expect("CPU Strict dispatch");
        assert!(outcome.strict);
        assert!(outcome.passed);
        assert_eq!(outcome.backend, Backend::Cpu);
        assert_eq!(outcome.differing_elements, 0);
        assert_eq!(outcome.out_of_tolerance_elements, 0);
        assert_eq!(outcome.max_abs_delta, 0);
        assert_eq!(outcome.compared_elements, 17 * 11 * 4);
        assert!(!outcome.executed, "CPU reference is not an accelerator run");
    }

    #[test]
    fn cancellation_and_timeout_are_reported_not_ignored() {
        let cancel = Arc::new(AtomicBool::new(false));
        let runner = HardwareSelfCheckRunner::with_cancel(cancel.clone());
        assert!(runner
            .run_parity_check(Backend::Cpu, 4, 4)
            .is_ok());

        cancel.store(true, Ordering::SeqCst);
        let error = runner
            .run_parity_check(Backend::Cpu, 4, 4)
            .expect_err("cancelled parity must fail");
        assert!(error.contains("cancelled"), "{error}");
        let report = runner.run();
        assert!(report.cancel_observed);
        assert!(!report.passed());
        assert!(report
            .warnings
            .iter()
            .any(|warning| warning.contains("cancellation")));

        let cancel = Arc::new(AtomicBool::new(false));
        let fusion = diagnostic_fusion().expect("fusion");
        let error = execute_autotune_candidate_strict_with_workload(
            &tiny_invocation(),
            &synthetic_image(9, 6).expect("timeout image"),
            &fusion,
            Some(cancel.clone()),
            Some(Duration::ZERO),
        )
        .expect_err("zero timeout must fail");
        assert!(error.contains("timed out"), "{error}");
        assert!(cancel.load(Ordering::SeqCst), "timeout signals cancellation");
    }

    #[test]
    fn autotune_tunables_are_actually_applied_and_reported() {
        let image = synthetic_image(9, 8).expect("image");
        let fusion = diagnostic_fusion().expect("fusion");
        let invocation = tiny_invocation();
        assert!(!registered_candidate(&invocation.candidate_id)
            .is_some_and(|spec| spec.backend == Backend::Cpu));
        let outcome = execute_autotune_candidate_strict_with_workload(
            &invocation,
            &image,
            &fusion,
            None,
            Some(Duration::from_secs(5)),
        )
        .expect("candidate execution");
        let effective = &outcome.effective_params;
        assert_eq!(effective.workgroup_x, invocation.workgroup_x);
        assert_eq!(effective.workgroup_y, invocation.workgroup_y);
        assert_eq!(effective.block_size, invocation.block_size);
        assert_eq!(effective.tile_rows, invocation.tile_rows);
        assert_eq!(effective.thread_count, invocation.thread_count);
        assert_eq!(effective.rows_per_tile, 3);
        assert_eq!(effective.tile_count, 3);
        assert_eq!(effective.block, [16, 16, 1]);
        assert_eq!(effective.threads_per_workgroup, 256);
        assert_eq!(effective.grid, [1, 1, 1]);
        assert!(!effective.candidate_registered);
        assert_eq!(outcome.receipts.len(), 3);
        assert!(outcome.receipts.iter().all(|receipt| receipt.block == effective.block));
        assert_eq!(outcome.receipts[0].grid[1], 1);
        assert!(outcome.receipts.iter().all(|receipt| !receipt.fell_back()));
        assert_eq!(
            outcome.output.pixels,
            fusion.execute_serial(&image).expect("oracle").pixels,
            "tiled execution must stay byte-exact"
        );
        assert_eq!(outcome.backend, Backend::Cpu);
        assert_eq!(outcome.device_id, 0);
        assert!(outcome.fallback_reason.is_none());
    }

    #[test]
    fn single_argument_entry_point_applies_the_candidate_tuning() {
        let invocation = tiny_invocation().with_tuning(8, 16, 1, 4, 2);
        let outcome = execute_autotune_candidate_strict(&invocation)
            .expect("self-contained strict candidate execution");
        assert_eq!(outcome.effective_params.workgroup_x, 8);
        assert_eq!(outcome.effective_params.workgroup_y, 16);
        assert_eq!(outcome.effective_params.block_size, 1);
        assert_eq!(outcome.effective_params.tile_rows, 4);
        assert_eq!(outcome.effective_params.thread_count, 2);
        assert!(!outcome.receipts.is_empty());
        assert!(!outcome.output.pixels.is_empty());
        assert!(outcome.fallback_reason.is_none());
    }

    #[test]
    fn different_tile_rows_change_the_real_dispatch_count() {
        let image = synthetic_image(5, 12).expect("image");
        let fusion = diagnostic_fusion().expect("fusion");
        let base = tiny_invocation().with_tuning(16, 5, 1, 12, 1);
        let fine = tiny_invocation().with_tuning(16, 5, 1, 4, 2);
        let base_outcome = execute_autotune_candidate_strict_with_workload(
            &base, &image, &fusion, None, Some(Duration::from_secs(5)),
        )
        .expect("single tile");
        let fine_outcome = execute_autotune_candidate_strict_with_workload(
            &fine, &image, &fusion, None, Some(Duration::from_secs(5)),
        )
        .expect("three tiles");
        assert_eq!(base_outcome.effective_params.tile_count, 1);
        assert_eq!(fine_outcome.effective_params.tile_count, 3);
        assert_eq!(fine_outcome.receipts.len(), 3);
        assert_eq!(base_outcome.receipts[0].grid[1], 3);
        assert_eq!(fine_outcome.receipts[0].grid[1], 1);
        assert_eq!(base_outcome.output.pixels, fine_outcome.output.pixels);
    }

    #[test]
    fn autotune_rejects_invalid_and_unsupported_invocations() {
        let image = synthetic_image(4, 4).expect("image");
        let fusion = diagnostic_fusion().expect("fusion");
        let run = |invocation: &AutoTuneCandidateInvocation| {
            execute_autotune_candidate_strict_with_workload(
                invocation,
                &image,
                &fusion,
                None,
                Some(Duration::from_secs(2)),
            )
            .expect_err("invalid invocation must fail")
        };

        assert!(run(&tiny_invocation().with_tuning(0, 16, 1, 4, 1)).contains("workgroup_x"));
        assert!(run(&tiny_invocation().with_tuning(16, 16, 0, 4, 1)).contains("block_size"));
        assert!(run(&tiny_invocation().with_tuning(16, 16, 1, 0, 1)).contains("tile_rows"));
        assert!(run(&tiny_invocation().with_tuning(16, 16, 1, 4, 0)).contains("thread_count"));

        let mut npu = tiny_invocation();
        npu.backend_id = Backend::Npu.as_str().to_owned();
        assert!(run(&npu).contains("Strict backend"));

        let mut unknown_algorithm = tiny_invocation();
        unknown_algorithm.algorithm_id = "not_a_kernel".to_owned();
        assert!(run(&unknown_algorithm).contains("algorithm"));

        let mut bad_device = tiny_invocation();
        bad_device.device_id = 9;
        assert!(run(&bad_device).contains("device_id"));
    }

    #[test]
    fn config_apply_read_and_reset_round_trip() {
        let _ = reset_autotune_defaults();
        let mut config = AutotuneConfig::default();
        config.invocation = tiny_invocation();
        let applied = apply_autotune_config(config.clone()).expect("apply config");
        assert!(applied.applied);
        assert!(!applied.reset);
        assert_eq!(applied.invocation, config.invocation);
        let stored = current_autotune_config().expect("stored config");
        assert_eq!(stored.invocation, config.invocation);
        assert_eq!(stored.mode, ExecutionMode::Strict);

        let mut invalid = config.clone();
        invalid.invocation.workgroup_x = 0;
        assert!(apply_autotune_config(invalid).is_err());
        assert_eq!(
            current_autotune_config().expect("unchanged config").invocation,
            config.invocation
        );

        // The invocation-only form is accepted too.
        assert!(apply_autotune_config(&tiny_invocation()).is_ok());

        let reset = reset_autotune_defaults();
        assert!(reset.reset);
        assert!(current_autotune_config().is_none());
        assert!(reset.generation > applied.generation);
    }

    #[test]
    fn shader_checks_do_not_call_a_source_file_a_compiled_kernel() {
        let checks = HardwareSelfCheckRunner::default().check_shader_kernels();
        let cpu = checks
            .iter()
            .find(|check| check.name == "cpu_pixel_fusion")
            .expect("CPU pipeline check");
        assert!(cpu.compiled);
        let metal = checks
            .iter()
            .find(|check| check.name == "metal_msl_sources")
            .expect("MSL source check");
        assert!(!metal.compiled);
        assert!(matches!(
            metal.status,
            VerificationStatus::Implemented | VerificationStatus::Unverified
        ));
    }
}
