//! Engine-level cross-platform capability probe, policy installation, and
//! unified AutoTune candidate registry.

use aurora_portrait::autotune::{AdapterProbeRecord, CandidateSpec, TimingSummary};
use aurora_portrait::device::Backend as PortraitBackend;
use aurora_portrait::platform_runtime::{all_autotune_candidates, probe_all_backends};

use crate::compute::device::{
    Backend as ComputeDeviceBackend, Capabilities, GpuInfo, Precision as ComputePrecision,
};
use crate::compute::mode::ComputeMode as ProductComputeMode;
use crate::compute::policy::install_capabilities;
use crate::contracts::compute::{
    diagnose_backend_selection, BackendCapability, BackendDiagnostic, BackendKind, BackendPolicy,
    Precision as ContractPrecision,
};
#[cfg(feature = "wgpu-backend")]
use crate::gpu_crossplatform::CrossPlatformGpuEngine;

/// Complete cross-platform probe snapshot combining portrait compute adapters,
/// wgpu cross-platform engine adapters, ONNX Runtime providers, and policy
/// diagnostics.
#[derive(Clone, Debug)]
pub struct PlatformCapabilityReport {
    pub portrait_probes: Vec<AdapterProbeRecord>,
    pub contract_capabilities: Vec<BackendCapability>,
    pub ort_providers: Vec<&'static str>,
    pub auto_diagnostic: BackendDiagnostic,
    pub strict_gpu_diagnostic: BackendDiagnostic,
    /// Structured warnings about conflicting render vs inference environment
    /// switches. Empty when the configuration is consistent.
    pub env_conflicts: Vec<String>,
}

impl PlatformCapabilityReport {
    /// Compatibility alias for [`Self::env_conflicts`].
    pub fn env_conflict_warnings(&self) -> &[String] {
        &self.env_conflicts
    }
}

/// One logical environment switch affecting compute, with its raw value.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EnvVarSnapshot {
    name: &'static str,
    value: Option<String>,
}

impl EnvVarSnapshot {
    fn capture(name: &'static str) -> Self {
        Self { name, value: std::env::var(name).ok() }
    }

    fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }

    fn is_off(&self) -> bool {
        self.value().is_some_and(|raw| {
            let trimmed = raw.trim();
            matches!(trimmed, "" | "0" | "false" | "FALSE" | "False" | "off" | "OFF")
        })
    }

    fn is_cpu(&self) -> bool {
        self.value()
            .is_some_and(|raw| raw.trim().eq_ignore_ascii_case("cpu"))
    }

    /// `true` when the value explicitly names a GPU backend.
    fn implies_gpu(&self) -> bool {
        self.value().is_some_and(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "cuda" | "metal" | "vulkan" | "dx12" | "hip" | "sycl" | "opencl" | "npu" | "gpu"
            )
        })
    }
}

fn ort_providers_use_gpu(providers: Option<&str>) -> bool {
    providers.is_some_and(|raw| {
        raw.split(',').any(|part| {
            matches!(
                part.trim().to_ascii_lowercase().as_str(),
                "cuda" | "tensorrt" | "directml" | "dml" | "coreml"
            )
        })
    })
}

fn ort_providers_use_cpu_only(providers: Option<&str>) -> bool {
    providers.is_some_and(|raw| {
        let mut saw_any = false;
        let mut cpu_only = true;
        for part in raw.split(',') {
            let token = part.trim().to_ascii_lowercase();
            if token.is_empty() {
                continue;
            }
            saw_any = true;
            if token != "cpu" {
                cpu_only = false;
            }
        }
        saw_any && cpu_only
    })
}

fn compute_mode_is_cpu_only(value: Option<&str>) -> bool {
    value.is_some_and(|raw| {
        raw.trim().eq_ignore_ascii_case("cpu")
            || matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "cpu_only" | "cpu-only" | "cpuonly"
            )
            || ProductComputeMode::parse(raw) == Some(ProductComputeMode::CpuOnly)
    })
}

fn compute_mode_requires_gpu(value: Option<&str>) -> bool {
    value.is_some_and(|raw| {
        raw.trim().eq_ignore_ascii_case("gpu")
            || matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "strict_gpu" | "strict-gpu" | "strictgpu" | "gpu_only" | "gpu-only"
            )
            || ProductComputeMode::parse(raw) == Some(ProductComputeMode::StrictGpu)
    })
}

/// Detects contradictory compute environment switches.
///
/// The render side is `AURORA_GPU`, `AURORA_PORTRAIT_FORCE_CPU` and
/// `AURORA_COMPUTE_MODE`; the inference side is `AURORA_ORT_PROVIDERS` and
/// `AURORA_NATIVE_CUDA_GRAPH`. A conflict means the two halves of the process
/// would make opposite CPU/GPU choices for the same workload, so it is reported
/// as a structured warning rather than silently resolved here. This function
/// never changes the environment and never dispatches work.
///
/// Spelling notes: render switches accept `cpu`, `cpu_only`, `gpu` and
/// `strict_gpu` (the `ComputeMode::parse` spellings), and a set
/// `AURORA_PORTRAIT_FORCE_CPU` other than `0`/`false` means CPU. Inference
/// providers are read as a comma-separated list; any CUDA/TensorRT/DirectML/
/// CoreML provider means GPU, a list of only `cpu` means CPU. An unset switch
/// carries no direction, so the default host is never reported as a conflict.
pub fn detect_compute_env_conflicts() -> Vec<String> {
    detect_compute_env_conflicts_from(&[
        EnvVarSnapshot::capture("AURORA_GPU"),
        EnvVarSnapshot::capture("AURORA_PORTRAIT_FORCE_CPU"),
        EnvVarSnapshot::capture("AURORA_COMPUTE_MODE"),
        EnvVarSnapshot::capture("AURORA_ORT_PROVIDERS"),
        EnvVarSnapshot::capture("AURORA_NATIVE_CUDA_GRAPH"),
    ])
}

fn detect_compute_env_conflicts_from(vars: &[EnvVarSnapshot]) -> Vec<String> {
    let mut warnings = Vec::new();
    let gpu = vars.iter().find(|v| v.name == "AURORA_GPU");
    let force_cpu = vars.iter().find(|v| v.name == "AURORA_PORTRAIT_FORCE_CPU");
    let mode = vars.iter().find(|v| v.name == "AURORA_COMPUTE_MODE");
    let ort = vars.iter().find(|v| v.name == "AURORA_ORT_PROVIDERS");
    let cuda_graph = vars.iter().find(|v| v.name == "AURORA_NATIVE_CUDA_GRAPH");

    let mode_requires_gpu = mode.is_some_and(|v| compute_mode_requires_gpu(v.value()));
    let mode_cpu_only = mode.is_some_and(|v| compute_mode_is_cpu_only(v.value()));
    let force_cpu_on = force_cpu.is_some_and(|v| v.value().is_some() && !v.is_off());
    let render_cpu_only = mode_cpu_only || force_cpu_on || gpu.is_some_and(EnvVarSnapshot::is_cpu);
    let render_gpu = gpu.is_some_and(EnvVarSnapshot::implies_gpu) || mode_requires_gpu;
    let ort_gpu = ort.is_some_and(|v| ort_providers_use_gpu(v.value()));
    let ort_cpu_only = ort.is_some_and(|v| ort_providers_use_cpu_only(v.value()));
    let graph_off = cuda_graph.is_some_and(EnvVarSnapshot::is_off);

    if render_cpu_only && ort_gpu {
        warnings.push(format!(
            "AURORA_GPU/AURORA_PORTRAIT_FORCE_CPU/AURORA_COMPUTE_MODE request CPU-only rendering, but AURORA_ORT_PROVIDERS={} selects GPU inference providers",
            ort.and_then(EnvVarSnapshot::value).unwrap_or("")
        ));
    }
    if render_gpu && ort_cpu_only {
        warnings.push(format!(
            "AURORA_GPU/AURORA_COMPUTE_MODE request GPU rendering, but AURORA_ORT_PROVIDERS={} forces CPU inference",
            ort.and_then(EnvVarSnapshot::value).unwrap_or("")
        ));
    }
    if mode_requires_gpu && force_cpu_on {
        warnings.push(
            "AURORA_COMPUTE_MODE=strict_gpu requires a GPU, but AURORA_PORTRAIT_FORCE_CPU is set"
                .to_owned(),
        );
    }
    if graph_off && mode_requires_gpu {
        warnings.push(
            "AURORA_COMPUTE_MODE=strict_gpu requires a GPU, but AURORA_NATIVE_CUDA_GRAPH disables native CUDA graph execution"
                .to_owned(),
        );
    }
    if graph_off && ort_gpu {
        warnings.push(
            "AURORA_ORT_PROVIDERS selects GPU providers, but AURORA_NATIVE_CUDA_GRAPH disables native CUDA graph execution"
                .to_owned(),
        );
    }
    warnings
}

/// Maps the portrait device vocabulary to the contract [`BackendKind`].
///
/// Kept here (not in `compute_bridge`, which is Windows-only) so the probe works
/// on every platform. Must stay in sync with `compute_bridge::from_portrait_backend`.
const fn from_portrait_backend(backend: PortraitBackend) -> BackendKind {
    match backend {
        PortraitBackend::Cpu => BackendKind::Cpu,
        PortraitBackend::Cuda => BackendKind::Cuda,
        PortraitBackend::Metal => BackendKind::Metal,
        PortraitBackend::Vulkan => BackendKind::Vulkan,
        PortraitBackend::Dx12 => BackendKind::Dx12,
        PortraitBackend::Hip => BackendKind::Hip,
        PortraitBackend::Sycl => BackendKind::Sycl,
        PortraitBackend::OpenCl => BackendKind::OpenCl,
        PortraitBackend::Npu => BackendKind::Npu,
    }
}

fn to_compute_backend(backend: PortraitBackend) -> ComputeDeviceBackend {
    match backend {
        PortraitBackend::Cpu => ComputeDeviceBackend::Cpu,
        PortraitBackend::Cuda => ComputeDeviceBackend::Cuda(0),
        PortraitBackend::Metal => ComputeDeviceBackend::Metal(0),
        PortraitBackend::Vulkan => ComputeDeviceBackend::Vulkan(0),
        PortraitBackend::Dx12 => ComputeDeviceBackend::Dx12(0),
        PortraitBackend::Hip => ComputeDeviceBackend::Hip(0),
        PortraitBackend::Sycl => ComputeDeviceBackend::Sycl(0),
        PortraitBackend::OpenCl => ComputeDeviceBackend::OpenCl(0),
        PortraitBackend::Npu => ComputeDeviceBackend::Npu(0),
    }
}

/// Builds a live [`Capabilities`] record from probed host adapters without
/// guessing or fabricating hardware capabilities.
pub fn host_compute_capabilities() -> Capabilities {
    let mut caps = Capabilities::none();
    for probe in probe_all_backends() {
        if probe.backend == PortraitBackend::Cpu {
            continue;
        }
        let dev_backend = to_compute_backend(probe.backend);
        let dev_kind = dev_backend.kind();
        // Only overwrite an existing slot if the new probe is usable or the
        // slot is currently empty.
        let already_usable = caps.gpu(dev_kind).is_some_and(GpuInfo::usable);
        if already_usable && !probe.driver_ready {
            continue;
        }
        let name: &'static str = Box::leak(probe.device_name.into_boxed_str());
        caps = caps.with_gpu(GpuInfo {
            backend: dev_backend,
            name,
            driver_ready: probe.driver_ready,
            kernel_compiled: probe.driver_ready,
            fp32: probe.supports_fp32,
            fp16: probe.supports_fp16,
            vram_bytes: probe.vram_bytes,
        });
    }
    caps
}

/// Probes the host once and installs live capabilities into
/// `crate::compute::policy`.
pub fn install_host_capabilities() {
    install_capabilities(host_compute_capabilities());
}

/// Produces a truthful capability and diagnostic report for the current host.
pub fn probe_host_platform(policy: BackendPolicy) -> PlatformCapabilityReport {
    let portrait_probes = probe_all_backends();
    let mut contract_capabilities: Vec<BackendCapability> = portrait_probes
        .iter()
        .map(|probe| BackendCapability {
            kind: from_portrait_backend(probe.backend),
            available: probe.driver_ready,
            device: (!probe.device_name.is_empty() && probe.device_name != "none")
                .then(|| probe.device_name.clone()),
            compute_capability: None,
            precision: if probe.supports_fp16 && probe.supports_fp32 {
                ContractPrecision::Mixed
            } else if probe.supports_fp16 {
                ContractPrecision::F16
            } else {
                ContractPrecision::F32
            },
        })
        .collect();

    #[cfg(feature = "wgpu-backend")]
    {
        for wgpu_cap in
            CrossPlatformGpuEngine::probe_capabilities(CrossPlatformGpuEngine::NATIVE_BACKENDS)
        {
            if !contract_capabilities
                .iter()
                .any(|c| c.kind == wgpu_cap.kind && c.available)
            {
                contract_capabilities.push(wgpu_cap);
            }
        }
    }

    let ort_providers = crate::aimask::ort::Runtime::get()
        .map(|rt| rt.provider_plan().labels())
        .unwrap_or_default();

    let auto_diagnostic = diagnose_backend_selection(policy, &contract_capabilities);
    let strict_gpu_diagnostic =
        diagnose_backend_selection(BackendPolicy::StrictGpu, &contract_capabilities);
    let env_conflicts = detect_compute_env_conflicts();

    PlatformCapabilityReport {
        portrait_probes,
        contract_capabilities,
        ort_providers,
        auto_diagnostic,
        strict_gpu_diagnostic,
        env_conflicts,
    }
}

/// Aggregates all AutoTune `CandidateSpec` entries across `aurora-portrait` and
/// `aurora-engine`.
pub fn engine_autotune_candidates() -> Vec<CandidateSpec> {
    let mut specs = all_autotune_candidates();
    #[cfg(feature = "wgpu-backend")]
    if let Ok(engine) =
        CrossPlatformGpuEngine::new(aurora_portrait::autotune::ExecutionMode::Strict)
    {
        specs.extend(engine.candidate_specs());
    }
    specs
}

/// Summarizes warm nanosecond timing samples into P50/P95/P99 milliseconds.
pub fn summarize_timings_ms(samples_ns: &[u64]) -> Option<TimingSummary> {
    TimingSummary::from_nanos(samples_ns)
}

#[allow(dead_code)]
fn _assert_precision_used(_: ComputePrecision) {}
#[allow(dead_code)]
fn _assert_kind_used(_: BackendKind) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_platform_report_lists_truthful_backends_and_candidates() {
        let report = probe_host_platform(BackendPolicy::Auto);
        assert!(
            report
                .contract_capabilities
                .iter()
                .any(|c| c.kind == BackendKind::Cpu && c.available),
            "CPU capability must always be available"
        );
        assert!(!report.auto_diagnostic.summary.is_empty());
        let caps = host_compute_capabilities();
        let _ = caps.any_gpu();
        let candidates = engine_autotune_candidates();
        assert!(candidates.len() >= 18);
    }

    #[test]
    fn env_conflict_detection_reports_opposite_cpu_gpu_directions() {
        // The detector reads CPU/GPU intent from named switches: `cpu`,
        // `cpu_only`, `strict_gpu`, a force-CPU flag, and provider lists.
        use super::{EnvVarSnapshot, detect_compute_env_conflicts_from};

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: None },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ]);
        assert!(
            warnings.is_empty(),
            "CPU render with no inference override is consistent"
        );

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: Some("1".to_owned()) },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot {
                name: "AURORA_ORT_PROVIDERS",
                value: Some("tensorrt,cuda,cpu".to_owned()),
            },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ]);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("AURORA_ORT_PROVIDERS"));
        assert!(warnings[0].contains("CPU-only"));

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cuda".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("0".to_owned()) },
        ]);
        assert!(
            warnings.iter().any(|w| w.contains("forces CPU inference")),
            "render GPU vs inference CPU must be reported"
        );
        assert!(
            !warnings.iter().any(|w| w.contains("native CUDA graph")),
            "CPU inference does not need a CUDA graph"
        );

        let warnings = detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("strict_gpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cuda".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("0".to_owned()) },
        ]);
        assert_eq!(warnings.len(), 2);
        assert!(warnings.iter().all(|w| w.contains("native CUDA graph")));
    }

    #[test]
    fn env_conflict_detection_ignores_consistent_or_unset_switches() {
        use super::{
            EnvVarSnapshot, detect_compute_env_conflicts, detect_compute_env_conflicts_from,
        };

        assert!(detect_compute_env_conflicts_from(&[]).is_empty());
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cuda".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("prefer_gpu".to_owned()) },
            EnvVarSnapshot {
                name: "AURORA_ORT_PROVIDERS",
                value: Some("cuda,cpu".to_owned()),
            },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("1".to_owned()) },
        ])
        .is_empty());
        // Force-CPU with CPU inference is consistent.
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: Some("1".to_owned()) },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("cpu_only".to_owned()) },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: Some("0".to_owned()) },
        ])
        .is_empty());
        // Strict GPU with CoreML inference is consistent as long as the native
        // CUDA graph path is not explicitly disabled.
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: Some("strict_gpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("coreml".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ])
        .is_empty());
        // Unset AURORA_COMPUTE_MODE never implies CPU-only: that would flag
        // every default host configuration as a conflict.
        assert!(detect_compute_env_conflicts_from(&[
            EnvVarSnapshot { name: "AURORA_GPU", value: None },
            EnvVarSnapshot { name: "AURORA_PORTRAIT_FORCE_CPU", value: None },
            EnvVarSnapshot { name: "AURORA_COMPUTE_MODE", value: None },
            EnvVarSnapshot { name: "AURORA_ORT_PROVIDERS", value: Some("cuda,cpu".to_owned()) },
            EnvVarSnapshot { name: "AURORA_NATIVE_CUDA_GRAPH", value: None },
        ])
        .is_empty());

        // Public entry point reads the live environment and never mutates it.
        let before = detect_compute_env_conflicts();
        let report = probe_host_platform(BackendPolicy::Auto);
        assert_eq!(
            report.env_conflicts, before,
            "report must expose the same warnings as the detector"
        );
        assert!(
            report.env_conflict_warnings() == report.env_conflicts.as_slice(),
            "alias must expose the same warnings"
        );
    }

    #[test]
    #[ignore = "Release hardware benchmark: run with --release -- --ignored --nocapture"]
    fn bench_crossplatform_1080p_and_4k() {
        use std::collections::HashMap;
        use std::time::Instant;

        use aurora_portrait::autotune::ExecutionMode;
        use aurora_portrait::compute_backend::{
            ComputeBackend, CpuComputeBackend, PixelOp, PixelStageFusion,
        };
        use aurora_portrait::native_infer_cuda::execute_graph_cuda;
        use aurora_portrait::native_infer_graph::{
            execute_graph, Graph, Node, OpKind, TensorBuffer, TensorShape,
        };
        use aurora_portrait::platform_runtime::FusionRouter;
        use aurora_portrait::simd_ops::execute_fused_simd;
        use aurora_portrait::Image;

        use crate::gpu_crossplatform::{
            demosaic_bayer_cpu_ref, detail_histogram_cpu_ref, develop_cpu_ref, CfaPattern,
            DevelopParams,
        };

        let report = probe_host_platform(BackendPolicy::Auto);
        println!("BENCH_HOST_SUMMARY: {}", report.auto_diagnostic.summary);
        for p in &report.portrait_probes {
            println!(
                "BENCH_PROBE backend={} ready={} device={} api={} status={}",
                p.backend, p.driver_ready, p.device_name, p.api_version, p.status
            );
        }

        let fusion = PixelStageFusion::new()
            .with_stage(PixelOp::Brightness { delta: 0.08 })
            .unwrap()
            .with_stage(PixelOp::Whiten { strength: 0.45 })
            .unwrap()
            .with_stage(PixelOp::Rosy { strength: 0.25 })
            .unwrap()
            .with_stage(PixelOp::Temperature {
                warmth: 0.12,
                tint: -0.05,
            })
            .unwrap()
            .with_stage(PixelOp::Saturation { amount: 0.15 })
            .unwrap();

        let mut router = FusionRouter::new();
        let mut cpu = CpuComputeBackend::new();

        for (label, w, h, iters) in [("1080p", 1920u32, 1080u32, 15usize), ("4K", 3840u32, 2160u32, 10usize)] {
            let mut pixels = vec![0u8; (w * h * 4) as usize];
            for (idx, chunk) in pixels.chunks_exact_mut(4).enumerate() {
                chunk[0] = ((idx * 17) % 256) as u8;
                chunk[1] = ((idx * 31) % 256) as u8;
                chunk[2] = ((idx * 43) % 256) as u8;
                chunk[3] = 255;
            }
            let img = Image::new(w, h, pixels).unwrap();
            let mp = (w as f64 * h as f64) / 1_000_000.0;

            // Scalar CPU
            let _ = cpu.dispatch_pixel_fusion(&img, &fusion).unwrap();
            let mut ns = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = cpu.dispatch_pixel_fusion(&img, &fusion).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_FUSION size={label} backend=cpu_scalar p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} mp_per_s={:.2}",
                s.p50_ms, s.p95_ms, s.p99_ms, mp * 1000.0 / s.p50_ms
            );

            // SIMD CPU
            let mut dst = vec![0u8; img.pixels.len()];
            execute_fused_simd(&fusion, &img.pixels, &mut dst).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                execute_fused_simd(&fusion, &img.pixels, &mut dst).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_FUSION size={label} backend=cpu_simd p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} mp_per_s={:.2}",
                s.p50_ms, s.p95_ms, s.p99_ms, mp * 1000.0 / s.p50_ms
            );

            // CUDA, Metal, WGPU Vulkan, WGPU DX12
            for b in [
                aurora_portrait::device::Backend::Cuda,
                aurora_portrait::device::Backend::Metal,
                aurora_portrait::device::Backend::Vulkan,
                aurora_portrait::device::Backend::Dx12,
            ] {
                if router
                    .dispatch_pixel_fusion(&img, &fusion, ExecutionMode::Strict, Some(b))
                    .is_ok()
                {
                    ns.clear();
                    let mut h2d = 0u64;
                    let mut d2h = 0u64;
                    for _ in 0..iters {
                        let t0 = Instant::now();
                        let res = router
                            .dispatch_pixel_fusion(&img, &fusion, ExecutionMode::Strict, Some(b))
                            .unwrap();
                        ns.push(t0.elapsed().as_nanos() as u64);
                        h2d = res.timing.h2d_bytes;
                        d2h = res.timing.d2h_bytes;
                    }
                    let s = TimingSummary::from_nanos(&ns).unwrap();
                    println!(
                        "BENCH_FUSION size={label} backend={b} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} mp_per_s={:.2} h2d_bytes={h2d} d2h_bytes={d2h}",
                        s.p50_ms, s.p95_ms, s.p99_ms, mp * 1000.0 / s.p50_ms
                    );
                }
            }
        }

        // CrossPlatformGpuEngine: demosaic, develop, detail+histogram at 1080p
        #[cfg(feature = "wgpu-backend")]
        if let Ok(mut gpu) = CrossPlatformGpuEngine::new(ExecutionMode::Strict) {
            let (w, h, iters) = (1920u32, 1080u32, 8usize);
            let bayer: Vec<f32> = (0..(w * h) as usize).map(|i| ((i % 256) as f32) / 255.0).collect();
            let dev_params = DevelopParams {
                wb: [1.1, 1.0, 1.2],
                exposure_ev: 0.25,
                highlights: 0.1,
                shadows: 0.1,
                contrast: 0.1,
                saturation: 0.1,
            };

            let rgba_lin = demosaic_bayer_cpu_ref(&bayer, w as usize, h as usize, CfaPattern::Rggb);
            let mut ns = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = demosaic_bayer_cpu_ref(&bayer, w as usize, h as usize, CfaPattern::Rggb);
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=demosaic size=1080p backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            let _ = gpu.demosaic(&bayer, w, h, CfaPattern::Rggb).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = gpu.demosaic(&bayer, w, h, CfaPattern::Rggb).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=demosaic size=1080p backend=wgpu_vulkan p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = develop_cpu_ref(&rgba_lin, &dev_params);
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=develop size=1080p backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            let dev_u8 = gpu.develop(&rgba_lin, &dev_params).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = gpu.develop(&rgba_lin, &dev_params).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=develop size=1080p backend=wgpu_vulkan p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = detail_histogram_cpu_ref(&dev_u8, w as usize, h as usize, 0.35);
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=detail_hist size=1080p backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );

            let _ = gpu.detail_histogram(&dev_u8, w, h, 0.35).unwrap();
            ns.clear();
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = gpu.detail_histogram(&dev_u8, w, h, 0.35).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_ENGINE stage=detail_hist size=1080p backend=wgpu_vulkan p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );
        }

        // NativeInferGraph Conv2D + SiLU benchmark (1x16x256x256 -> 1x16x256x256)
        let in_shape = TensorShape::new(1, 16, 256, 256);
        let w_shape = TensorShape::new(16, 16, 3, 3);
        let mut g = Graph::new();
        let x_id = g.fresh_id();
        g.declare_runtime_input(x_id);
        let w_id = g.add_constant(
            TensorBuffer::from_f32(w_shape, &vec![0.01f32; w_shape.numel()]).unwrap(),
        );
        let conv_out = g.fresh_id();
        g.add_node(Node::new(
            OpKind::Conv2d {
                stride: (1, 1),
                pad: (1, 1, 1, 1),
                dilation: (1, 1),
                weight: w_id,
                bias: None,
            },
            vec![x_id],
            conv_out,
            "conv",
        ));
        let silu_out = g.fresh_id();
        g.add_node(Node::new(OpKind::SiLU, vec![conv_out], silu_out, "silu"));
        g.set_outputs(vec![silu_out]);
        let mut runtime_inputs = HashMap::new();
        runtime_inputs.insert(
            x_id,
            TensorBuffer::from_f32(in_shape, &vec![0.5f32; in_shape.numel()]).unwrap(),
        );

        let _ = execute_graph(&g, &runtime_inputs).unwrap();
        let mut ns = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = execute_graph(&g, &runtime_inputs).unwrap();
            ns.push(t0.elapsed().as_nanos() as u64);
        }
        let s = TimingSummary::from_nanos(&ns).unwrap();
        println!(
            "BENCH_INFER shape=1x16x256x256 backend=cpu_ref p50_ms={:.3} p95_ms={:.3}",
            s.p50_ms, s.p95_ms
        );

        if execute_graph_cuda(&g, &runtime_inputs, ExecutionMode::Strict).is_ok() {
            ns.clear();
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = execute_graph_cuda(&g, &runtime_inputs, ExecutionMode::Strict).unwrap();
                ns.push(t0.elapsed().as_nanos() as u64);
            }
            let s = TimingSummary::from_nanos(&ns).unwrap();
            println!(
                "BENCH_INFER shape=1x16x256x256 backend=cuda p50_ms={:.3} p95_ms={:.3}",
                s.p50_ms, s.p95_ms
            );
        }
    }
}
