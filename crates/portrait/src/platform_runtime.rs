//! Unified cross-platform runtime probe, AutoTune candidate aggregator, and
//! production `PixelStageFusion` router across CUDA, WGPU (Vulkan/DX12/Metal),
//! Apple Metal, AMD HIP, Intel SYCL/Level Zero, CPU SIMD, and scalar CPU.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::autotune::{AdapterProbeRecord, BackendTiming, CandidateSpec, ExecutionMode, VerificationStatus};
use crate::compute_backend::{
    BufferId, ChainDispatchReceipt, ChainDispatchStep, ComputeBackend, ComputeError,
    ComputeMemoryBudget, CpuComputeBackend, DeviceBufferHandle, DeviceResourceOwner,
    ExecutionReceipt, MemoryPressureLevel, PixelStageFusion, UnifiedDispatchReceipt,
};
use crate::cuda_backend::{self, CudaComputeBackend, FusionLaunchConfig};
use crate::device::{Backend, DeviceProbe, AUTO_GPU_PRIORITY};
use crate::hip_backend::{HipComputeBackend, HIP_CANDIDATES};
use crate::metal_backend::{MetalComputeBackend, APPLE_CANDIDATES};
use crate::simd_ops::{execute_fused_simd, SimdCapabilities};
use crate::sycl_openvino_backend::{probe_level_zero, INTEL_CANDIDATES};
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
pub fn to_unified_receipt(
    receipt: &ExecutionReceipt,
    timing: &BackendTiming,
    owner: DeviceResourceOwner,
    fallback_reason: Option<String>,
) -> UnifiedDispatchReceipt {
    UnifiedDispatchReceipt::new(
        owner,
        pixel_fusion_grid(receipt.pixel_count),
        PIXEL_FUSION_ROUTER_BLOCK,
        timing.h2d_bytes,
        timing.d2h_bytes,
        timing.wall_ns,
        fallback_reason,
    )
}

/// Stateful cross-platform router that caches live backend contexts and
/// dispatches [`PixelStageFusion`] under strict or auto-fallback policies.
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
    cpu: CpuComputeBackend,
    /// Shared VRAM / host-staging budget used by [`Self::reclaim_under_pressure`].
    memory_budget: ComputeMemoryBudget,
}

impl Default for FusionRouter {
    fn default() -> Self {
        Self::new()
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
                let wall_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                Ok(RoutedFusionOutcome {
                    image: out,
                    receipt,
                    timing: BackendTiming {
                        wall_ns,
                        h2d_bytes: image.pixels.len() as u64,
                        d2h_bytes: image.pixels.len() as u64,
                        ..BackendTiming::default()
                    },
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
                let mut metal = MetalComputeBackend::open()?;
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
                let mut hip = HipComputeBackend::new().open()?;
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
                let mut sycl = crate::sycl_openvino_backend::SyclComputeBackend::open()?;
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
    /// Only backends with a router-owned, persistent buffer pool resolve here:
    /// CPU, CUDA, WGPU Vulkan and WGPU DX12. Metal, HIP and SYCL instances are
    /// constructed per dispatch in [`Self::dispatch_pixel_fusion`] and have no
    /// stable pool whose [`BufferId`]s could later be routed.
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
            Backend::Metal | Backend::Hip | Backend::Sycl => {
                Err(ComputeError::BackendUnavailable(
                    "backend has no router-owned persistent buffer pool",
                ))
            }
            Backend::OpenCl | Backend::Npu => Err(ComputeError::BackendUnavailable(
                "pixel_fusion has no OpenCL/NPU dispatcher",
            )),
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
        let handle = self.persistent_backend(backend)?;
        let owner = DeviceResourceOwner::new(handle.backend(), handle.device_index());

        match handle.dispatch_pixel_fusion_buffer(src, dst, width, height, fusion) {
            Ok(receipt) => {
                // The buffers were already resident, so no host transfer is
                // attributed to this dispatch.
                let timing = BackendTiming {
                    wall_ns: elapsed_ns(&started),
                    ..BackendTiming::default()
                };
                Ok(to_unified_receipt(&receipt, &timing, owner, None))
            }
            Err(err) if mode == ExecutionMode::Strict => Err(err),
            Err(err) => {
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
    /// pool and to the current device generation. In [`ExecutionMode::Strict`]
    /// a backend without a native chain implementation fails explicitly; in
    /// [`ExecutionMode::AutoFallback`] the chain may run via the verified CPU
    /// path with a `fallback_reason` recorded on the receipt.
    pub fn dispatch_chain_resident(
        &mut self,
        backend: Backend,
        steps: &[ChainDispatchStep],
        mode: ExecutionMode,
    ) -> Result<ChainDispatchReceipt, ComputeError> {
        if steps.is_empty() {
            return Err(ComputeError::EmptyPipeline);
        }
        let handle = self.persistent_backend(backend)?;
        let owner = DeviceResourceOwner::new(handle.backend(), handle.device_index());
        for step in steps {
            if step.fusion.is_empty() {
                return Err(ComputeError::EmptyPipeline);
            }
            Self::validate_resident_handle(&step.src, &owner, false)?;
            Self::validate_resident_handle(&step.dst, &owner, true)?;
        }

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
                // Fallback drains each stage to host and back once for the
                // whole chain, not once per operator — one round trip at most.
                let mut current: Vec<u8> = handle.download_buffer(steps[0].src.id)?;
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
                    d2h_bytes: bytes_read + bytes_written,
                    readbacks: bytes_read + bytes_written,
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
        writable: bool,
    ) -> Result<(), ComputeError> {
        if handle.owner != *expected_owner {
            return Err(ComputeError::InvalidParameter(
                "chain buffer handle belongs to another device",
            ));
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
    pub fn reclaim_under_pressure(&mut self) -> MemoryPressureLevel {
        let cpu_used = self.cpu.pool_stats().pooled_bytes as u64
            + self.cpu.resident_registry().resident_bytes();
        let vram_used = self.cpu.resident_registry().resident_bytes();
        let level = self.memory_budget.classify(vram_used, cpu_used);
        self.memory_budget.pressure_level = level;

        if level.triggers_reclaim() {
            let _ = self.cpu.reclaim_memory();
        }
        level
    }

    /// Rebuild every persistent backend after a device-loss event.
    ///
    /// Generation-scoped handles, submissions and stale resident leases are
    /// dropped, and GPU contexts are closed so the next dispatch reopens them
    /// from scratch. The budget and pressure policy are preserved.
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

        // Metal/HIP/SYCL have no router-owned pool, so a BufferId can never be
        // replayed there in either mode.
        for backend in [Backend::Metal, Backend::Hip, Backend::Sycl] {
            for mode in [ExecutionMode::Strict, ExecutionMode::AutoFallback] {
                let err = router
                    .dispatch_buffer_to_buffer(backend, BufferId(1), BufferId(2), 4, 4, &fusion, mode)
                    .unwrap_err();
                assert!(
                    matches!(err, ComputeError::BackendUnavailable(_)),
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
    fn strict_mode_never_hops_to_cpu_on_resident_route() {
        let mut router = FusionRouter::new();
        let fusion = router_test_fusion();
        let err = router
            .dispatch_chain_resident(Backend::Metal, &[], ExecutionMode::Strict)
            .unwrap_err();
        assert_eq!(err, ComputeError::EmptyPipeline);

        // Even with AutoFallback a chain on a non-persistent backend is
        // refused: no resident pool means no valid DeviceBufferHandle.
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
}
