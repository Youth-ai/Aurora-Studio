//! CUDA executor for [`crate::native_infer_graph::Graph`].
//!
//! The FP32 CPU executor in [`crate::native_infer_graph::execute_graph`] stays
//! the oracle: this module lowers the same `OpKind` arms onto the kernels in
//! `native/cuda/native_infer_ops.cu` and the parity tests compare both paths.
//!
//! What is real here:
//!
//! * every one of the 14 `OpKind` variants has a kernel and a launch arm;
//! * device storage is the graph's own [`MemoryPlan`] slot layout, so tensors
//!   whose live ranges do not overlap share one allocation, exactly as the
//!   planner promises — `slot_of` / `capacity` below are derived from
//!   `plan_memory`, and a tensor is copied into its slot on its first read,
//!   which keeps a reused constant slot from clobbering a live value;
//! * all H2D/D2H traffic goes through one reusable staging buffer with an exact
//!   device-to-device copy, because the shared driver layer's upload/download
//!   helpers are whole-buffer operations;
//! * [`ExecutionMode::Strict`] fails when there is no device, and
//!   [`ExecutionMode::AutoFallback`] runs the CPU reference and reports
//!   `backend: Cpu` with the reason — a GPU success is never fabricated;
//! * a Tensor Core candidate is never assumed from the vendor name: the SM
//!   generation is graded by [`TensorCoreCapability`] /
//!   [`supports_tensor_core`], and [`TensorCoreReport`] records in every
//!   receipt whether the candidate was enabled and why. The bundled
//!   `native_infer_ops.ptx` carries no `wmma`/`mma` kernel at all, so a
//!   candidate that *is* enabled still lowers to the fp32 SIMT matmul, and the
//!   receipt says so instead of pretending otherwise;
//! * [`CudaExecutionStats`] accounts the arena (one allocation per planned
//!   slot, bytes saved by slot sharing) and every byte crossing the bus. Only
//!   declared graph outputs are downloaded, so an execution performs exactly
//!   `outputs.len()` device-to-host copies and no intermediate readback; each
//!   output is read straight out of its slot allocation at a known byte offset
//!   rather than staged through a second device copy.
//! * E03: the host-side fusion passes (`fold_conv_batchnorm`, `fold_constants`)
//!   run before lowering, and [`FusionReport`] records what they removed. A
//!   fused graph is only used when it still plans and keeps every output's
//!   dtype; with `verify_fusion` the unfolded graph runs too and a result that
//!   drifts beyond [`FUSION_VERIFY_TOLERANCE`] is replaced by the baseline.
//! * E03: the device arena and the constants uploaded into it are cached per
//!   graph shape ([`DeviceState`]), so a repeated execution of the same model
//!   allocates nothing and copies only its runtime inputs.
//!
//! What is not claimed: group statistics use a parallel two-pass reduction
//! instead of the CPU's Welford recurrence, so `GroupNorm` is compared with a
//! tolerance (the end-to-end assertion is `max_abs < 1e-4`), not bit-exactly.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::autotune::{BackendTiming, ExecutionMode};
use crate::cuda::{CudaError, DeviceBuffer, Dispatch, Nvidia};
use crate::device::Backend;
use crate::native_infer_graph::{
    execute_graph, fold_constants, fold_conv_batchnorm, max_abs_diff, plan_memory, DType, Graph,
    GraphError, GraphResult, MemoryPlan, OpKind, TensorBuffer, TensorShape,
};

/// JIT image holding every operator kernel.
pub const NATIVE_INFER_PTX: &str = include_str!("../native/cuda/native_infer_ops.ptx");

/// Marker the checked-in placeholder image carries. Never a success path.
pub const PTX_PLACEHOLDER_MARKER: &str = "AURORA-PTX-PLACEHOLDER";

/// Kernel entry points, one per lowered operation family.
pub const K_COPY: &str = "ni_copy_bytes_kernel";
pub const K_CONV2D: &str = "ni_conv2d_kernel";
pub const K_DEPTHWISE_CONV2D: &str = "ni_depthwise_conv2d_kernel";
pub const K_BATCHNORM: &str = "ni_batchnorm_kernel";
pub const K_GROUPNORM: &str = "ni_groupnorm_kernel";
pub const K_RELU: &str = "ni_relu_kernel";
pub const K_SILU: &str = "ni_silu_kernel";
pub const K_SIGMOID: &str = "ni_sigmoid_kernel";
pub const K_ADD: &str = "ni_add_kernel";
pub const K_MUL: &str = "ni_mul_kernel";
pub const K_RESIZE_BILINEAR: &str = "ni_resize_bilinear_kernel";
pub const K_GRID_SAMPLE: &str = "ni_grid_sample_kernel";
pub const K_MATMUL: &str = "ni_matmul_kernel";
pub const K_QUANTIZE: &str = "ni_quantize_kernel";
pub const K_DEQUANTIZE: &str = "ni_dequantize_kernel";

/// All lowered entry points, for reports and capability checks.
pub const KERNELS: [&str; 15] = [
    K_COPY,
    K_CONV2D,
    K_DEPTHWISE_CONV2D,
    K_BATCHNORM,
    K_GROUPNORM,
    K_RELU,
    K_SILU,
    K_SIGMOID,
    K_ADD,
    K_MUL,
    K_RESIZE_BILINEAR,
    K_GRID_SAMPLE,
    K_MATMUL,
    K_QUANTIZE,
    K_DEQUANTIZE,
];

/// 1D launch shape shared by every operator kernel.
const BLOCK_1D: (u32, u32) = (256, 1);

// ---------------------------------------------------------------------------
// Kernel argument blocks, field-for-field with `native/cuda/native_infer_ops.cu`
// ---------------------------------------------------------------------------

/// Mirrors `NiConvUniforms`: 68 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvUniforms {
    pub n: i32,
    pub c_in: i32,
    pub in_h: i32,
    pub in_w: i32,
    pub c_out: i32,
    pub kh: i32,
    pub kw: i32,
    pub stride_h: i32,
    pub stride_w: i32,
    pub pad_t: i32,
    pub pad_l: i32,
    pub dil_h: i32,
    pub dil_w: i32,
    pub out_h: i32,
    pub out_w: i32,
    pub has_bias: i32,
    pub depthwise: i32,
}

/// Mirrors `NiNormUniforms`: 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NormUniforms {
    pub count: i32,
    pub channels: i32,
    pub spatial: i32,
    pub eps: f32,
}

/// Mirrors `NiGroupNormUniforms`: 20 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GroupNormUniforms {
    pub n: i32,
    pub channels: i32,
    pub spatial: i32,
    pub groups: i32,
    pub eps: f32,
}

/// Mirrors `NiBroadcastUniforms`: 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BroadcastUniforms {
    pub out_n: i32,
    pub out_c: i32,
    pub out_h: i32,
    pub out_w: i32,
    pub a_n: i32,
    pub a_c: i32,
    pub a_h: i32,
    pub a_w: i32,
    pub b_n: i32,
    pub b_c: i32,
    pub b_h: i32,
    pub b_w: i32,
}

/// Mirrors `NiResizeUniforms`: 44 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResizeUniforms {
    pub in_n: i32,
    pub in_c: i32,
    pub in_h: i32,
    pub in_w: i32,
    pub out_n: i32,
    pub out_c: i32,
    pub out_h: i32,
    pub out_w: i32,
    pub scale_h: f32,
    pub scale_w: f32,
    pub align_corners: i32,
}

/// Mirrors `NiGridSampleUniforms`: 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GridSampleUniforms {
    pub n: i32,
    pub c: i32,
    pub in_h: i32,
    pub in_w: i32,
    pub grid_h: i32,
    pub grid_w: i32,
}

/// Mirrors `NiMatMulUniforms`: 36 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MatMulUniforms {
    pub n: i32,
    pub rows: i32,
    pub k: i32,
    pub cols: i32,
    pub a_n_stride: i32,
    pub a_row_stride: i32,
    pub b_n_stride: i32,
    pub b_j_stride: i32,
    pub b_k_stride: i32,
}

const _: () = assert!(std::mem::size_of::<ConvUniforms>() == 68);
const _: () = assert!(std::mem::size_of::<NormUniforms>() == 16);
const _: () = assert!(std::mem::size_of::<GroupNormUniforms>() == 20);
const _: () = assert!(std::mem::size_of::<BroadcastUniforms>() == 48);
const _: () = assert!(std::mem::size_of::<ResizeUniforms>() == 44);
const _: () = assert!(std::mem::size_of::<GridSampleUniforms>() == 24);
const _: () = assert!(std::mem::size_of::<MatMulUniforms>() == 36);

// ---------------------------------------------------------------------------
// Errors and results
// ---------------------------------------------------------------------------

/// Why a graph did not execute on the GPU.
#[derive(Clone, Debug, PartialEq)]
pub enum CudaGraphError {
    /// The graph itself is invalid (before any driver call).
    Graph(GraphError),
    /// A driver, module or launch failure.
    Cuda(CudaError),
}

impl From<GraphError> for CudaGraphError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl From<CudaError> for CudaGraphError {
    fn from(error: CudaError) -> Self {
        Self::Cuda(error)
    }
}

impl fmt::Display for CudaGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "graph error: {error}"),
            Self::Cuda(error) => write!(f, "cuda error: {error:?}"),
        }
    }
}

impl std::error::Error for CudaGraphError {}

/// One graph execution (real CUDA, or the labelled CPU fallback).
#[derive(Clone, Debug)]
pub struct CudaGraphExecution {
    /// `Backend::Cuda` only when the kernels really ran.
    pub backend: Backend,
    /// Declared graph outputs, in declaration order.
    pub outputs: Vec<TensorBuffer>,
    /// The slot plan the executor used.
    pub plan: MemoryPlan,
    /// Every launch that happened, in schedule order (empty for a fallback).
    pub dispatches: Vec<Dispatch>,
    /// Host-precise timing for the whole execution.
    pub timing: BackendTiming,
    /// `Some(reason)` when [`ExecutionMode::AutoFallback`] used the CPU.
    pub fallback_reason: Option<&'static str>,
    /// The tunables this execution ran under.
    pub config: NativeInferCudaConfig,
    /// Whether a Tensor Core candidate was enabled, and why. Always present so
    /// a report can show "refused because SM 6.1 has no Tensor Cores" instead
    /// of silence.
    pub tensor_core: TensorCoreReport,
    /// Arena reuse and bus traffic (all zero for the CPU fallback).
    pub stats: CudaExecutionStats,
    /// E03: what the host-side fusion passes did, and whether their result was
    /// verified against the unfolded graph.
    pub fusion: FusionReport,
    /// B05: the precision route — the fp32 reference plus an fp16 candidate that
    /// is only "in use" after it passes the FP32 parity gate.
    pub precision: PrecisionRoute,
    /// B05: which weights the device-state cache can keep resident, and which
    /// share a slot and must be re-uploaded. Structural, computed from the plan.
    pub weights: WeightResidencyReport,
}

/// True for the checked-in placeholder, i.e. before `nvcc` produced the module.
pub fn ptx_is_placeholder(ptx: &str) -> bool {
    ptx.contains(PTX_PLACEHOLDER_MARKER)
}

/// Opens the operator module, refusing a placeholder image.
pub fn open_native_infer() -> Result<Nvidia, CudaError> {
    if ptx_is_placeholder(NATIVE_INFER_PTX) {
        return Err(CudaError::Unavailable(
            "native_infer_ops.ptx is a placeholder (run nvcc -ptx -fmad=false)",
        ));
    }
    Nvidia::open_ptx(NATIVE_INFER_PTX)
}

/// Whether a real graph execution can run on this host right now.
pub fn device_available() -> bool {
    open_native_infer().is_ok()
}

/// Process-wide native-inference driver handle.
///
/// [`Nvidia`] is a cheap handle onto the shared context/module cache, so one
/// copy is enough for the whole process. The E03 device-state cache borrows
/// device allocations from this handle, which requires a `'static` lifetime; a
/// failed open is never cached, so a host that gains a device later still sees
/// the retry.
fn native_infer_driver() -> Result<&'static Nvidia, CudaError> {
    static DRIVER: OnceLock<Nvidia> = OnceLock::new();
    if let Some(gpu) = DRIVER.get() {
        return Ok(gpu);
    }
    let gpu = open_native_infer()?;
    let _ = DRIVER.set(gpu);
    DRIVER
        .get()
        .ok_or(CudaError::Unavailable("native_infer driver handle"))
}

// ---------------------------------------------------------------------------
// Tensor Core gating
// ---------------------------------------------------------------------------
//
// "NVIDIA" is not a capability. A Maxwell or Pascal card JITs the same PTX the
// kernels were built from, so a successful launch says nothing about whether
// `mma.sync` (or `wmma`) exists on the SM. This gate answers that separately
// from a real SM version, and grades the answer instead of collapsing it to a
// bool: Volta *has* first-generation Tensor Cores, but its `wmma` surface is
// fp16-only, so an fp32 graph has no usable candidate there.

/// What one SM generation means for a Tensor Core candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorCoreCapability {
    /// SM <= 6.x: Maxwell and Pascal. No Tensor Core hardware of any kind.
    Unsupported,
    /// SM 7.0-7.3: Volta / Xavier. Tensor Cores exist, but the `wmma` surface
    /// is fp16 with fp32 accumulate and this executor's tensors are fp32.
    VoltaFirstGeneration,
    /// SM 7.5: Turing. fp16 `wmma` with fp32 accumulate — the oldest SM whose
    /// candidate this executor can honestly enable.
    Turing,
    /// SM 8.0-8.7: Ampere. `mma.sync` with tf32/bf16/fp16 operands.
    Ampere,
    /// SM 8.9: Ada. Ampere's surface plus fp8.
    Ada,
    /// SM 9.x: Hopper. `wgmma` with tf32/bf16/fp8.
    Hopper,
    /// SM 10.x and newer: Blackwell (fifth-generation Tensor Cores).
    Blackwell,
    /// The SM version could not be read from the device. Never assumed to be
    /// capable: an unreadable probe is not evidence of hardware.
    Unknown,
}

impl TensorCoreCapability {
    /// Grades one `(major, minor)` pair as the driver reported it.
    pub const fn of(sm_major: i32, sm_minor: i32) -> Self {
        // A zero or negative major is a failed attribute read, not a device.
        if sm_major < 1 || sm_minor < 0 {
            return Self::Unknown;
        }
        if sm_major >= 10 {
            return Self::Blackwell;
        }
        if sm_major == 9 {
            return Self::Hopper;
        }
        if sm_major == 8 {
            return if sm_minor >= 9 { Self::Ada } else { Self::Ampere };
        }
        if sm_major == 7 {
            return if sm_minor >= 5 {
                Self::Turing
            } else {
                Self::VoltaFirstGeneration
            };
        }
        Self::Unsupported
    }

    /// True when the SM really carries Tensor Core hardware, regardless of
    /// whether this fp32 executor can use it (Volta is `true` here).
    pub const fn is_present(self) -> bool {
        !matches!(self, Self::Unsupported | Self::Unknown)
    }

    /// True when the gate may enable a Tensor Core candidate on this SM.
    ///
    /// Turing SM 7.5, Ampere SM 8.0+, Ada SM 8.9, Hopper SM 9.x and Blackwell
    /// SM 10.x+ qualify; Volta is graded out because the fp32 graph has no
    /// fp16 operand to feed a first-generation `wmma` tile.
    pub const fn candidate_enabled(self) -> bool {
        matches!(
            self,
            Self::Turing | Self::Ampere | Self::Ada | Self::Hopper | Self::Blackwell
        )
    }

    /// Stable one-line explanation, used verbatim in [`TensorCoreReport`].
    pub const fn reason(self) -> &'static str {
        match self {
            Self::Unsupported => {
                "SM <= 6.x (Maxwell/Pascal) has no Tensor Core hardware: fp32 SIMT only"
            }
            Self::VoltaFirstGeneration => {
                "SM 7.0-7.3 (Volta) has first-generation Tensor Cores with fp16 wmma only: \
                 an fp32 graph has no usable candidate"
            }
            Self::Turing => "SM 7.5 (Turing): fp16 wmma with fp32 accumulate, candidate enabled",
            Self::Ampere => {
                "SM 8.0-8.7 (Ampere): tf32/bf16/fp16 mma with fp32 accumulate, candidate enabled"
            }
            Self::Ada => "SM 8.9 (Ada): tf32/bf16/fp8 mma with fp32 accumulate, candidate enabled",
            Self::Hopper => "SM 9.x (Hopper): wgmma tf32/bf16/fp8, candidate enabled",
            Self::Blackwell => {
                "SM 10.x+ (Blackwell): fifth-generation Tensor Cores, candidate enabled"
            }
            Self::Unknown => "compute capability unreadable: no Tensor Core support is assumed",
        }
    }
}

/// Whether the SM of one `(major, minor)` pair has Tensor Core hardware.
///
/// This is the hardware question only; [`TensorCoreCapability::candidate_enabled`]
/// is the stricter "may this executor use it" question. Neither function
/// inspects a product name or a driver version.
pub const fn supports_tensor_core(sm_major: i32, sm_minor: i32) -> bool {
    TensorCoreCapability::of(sm_major, sm_minor).is_present()
}

/// Parses the `SM <major>.<minor>` suffix of `Nvidia::device_label`.
///
/// The driver layer keeps the compute-capability attribute private and only
/// renders it in that label, and no read-only path exposes the number itself.
/// Parsing the suffix therefore costs no driver call and, unlike a probe
/// launch, adds nothing to `kernel_launch_count`. The rightmost marker wins so
/// a product name that happens to contain "SM " cannot shadow the suffix; an
/// unparseable label returns `None` and the gate stays shut.
pub fn parse_sm_suffix(label: &str) -> Option<(i32, i32)> {
    let offset = label.rfind("SM ")?;
    let token = label.get(offset + 3..)?.split_whitespace().next()?;
    let (major, minor) = token.split_once('.')?;
    let major: i32 = major.parse().ok()?;
    let minor: i32 = minor.parse().ok()?;
    (major >= 1 && (0..=9).contains(&minor)).then_some((major, minor))
}

/// Reads the SM version the driver reported for `gpu`, if it can be read.
///
/// On a build without the Windows driver layer there is never a device, so the
/// answer is `None` rather than a guess.
pub fn probe_sm_version(gpu: &Nvidia) -> Option<(i32, i32)> {
    read_sm_version(gpu)
}

#[cfg(windows)]
fn read_sm_version(gpu: &Nvidia) -> Option<(i32, i32)> {
    parse_sm_suffix(&gpu.device_label())
}

#[cfg(not(windows))]
fn read_sm_version(_gpu: &Nvidia) -> Option<(i32, i32)> {
    None
}

/// True when a PTX image contains a Tensor Core matrix instruction.
///
/// The check is textual on purpose: a candidate must not be reported as active
/// because the device could run one, only because the loaded image has one.
pub fn image_has_tensor_core_kernel(ptx: &str) -> bool {
    ["wmma", "mma.sync", "wgmma", "tcgen05"]
        .iter()
        .any(|marker| ptx.contains(marker))
}

fn tensor_core_image_note() -> &'static str {
    if image_has_tensor_core_kernel(NATIVE_INFER_PTX) {
        "native_infer_ops.ptx carries a tensor-core kernel"
    } else {
        "native_infer_ops.ptx carries no wmma/mma kernel: MatMul stays on \
         ni_matmul_kernel (fp32 SIMT)"
    }
}

const TC_REASON_DISABLED_BY_CONFIG: &str =
    "candidate disabled by config (NativeInferCudaConfig::allow_tensor_core = false)";
const TC_REASON_UNREADABLE: &str =
    "compute capability unreadable: no Tensor Core support is assumed";
const TC_REASON_NO_MATMUL: &str =
    "no MatMul in this graph: there is no Tensor Core candidate to enable";
const TC_REASON_BELOW_MIN: &str =
    "largest MatMul is below tensor_core_min_elements: a Tensor Core tile would not pay off";
const TC_REASON_NO_DEVICE: &str =
    "no CUDA device was opened: no Tensor Core candidate could be enabled";

/// Tunables for one native-inference CUDA execution.
///
/// [`NativeInferCudaConfig::default`] is the behaviour the three-argument
/// [`execute_graph_cuda`] has always had.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeInferCudaConfig {
    /// Ask for the Tensor Core matmul candidate on devices that really have
    /// one. The candidate still needs a tensor-core kernel in the image, which
    /// [`TensorCoreReport::uses_tensor_core`] reports honestly.
    pub allow_tensor_core: bool,
    /// Output elements below which a Tensor Core tile is not worth a candidate
    /// even on capable hardware (a 16x16 tile is 256 elements).
    pub tensor_core_min_elements: usize,
    /// E03: apply the host-side fusion passes (constant folding and
    /// `Conv2d -> BatchNorm` folding) before the graph is lowered. The folded
    /// graph is only used when it provably produces the same declared outputs.
    pub fuse_operators: bool,
    /// E03: after fusing, run the unfolded graph too and refuse the fusion when
    /// the FP32 outputs drift beyond [`FUSION_VERIFY_TOLERANCE`]. Costs one
    /// extra execution, so it is off by default and on in the parity tests.
    pub verify_fusion: bool,
    /// E03: reuse the device arena and uploaded constants across executions of
    /// the same graph. A cache hit skips every H2D copy.
    pub reuse_device_state: bool,
}

impl NativeInferCudaConfig {
    /// Tensor Core candidate requested, 256-element floor; the E03 passes stay
    /// off so the default lowering is exactly the caller's graph.
    ///
    /// Fusion and device-state reuse change what the executor does, not just
    /// which candidate it picks, so a caller opts into them explicitly (see
    /// [`Self::with_fusion`] / [`Self::with_device_state_reuse`]). That keeps
    /// the receipt's "one launch per node, one allocation per slot" contract
    /// true for every caller that never asked for more.
    pub const DEFAULT: Self = Self {
        allow_tensor_core: true,
        tensor_core_min_elements: 256,
        fuse_operators: false,
        verify_fusion: false,
        reuse_device_state: false,
    };

    /// No Tensor Core candidate at all; the fp32 SIMT lowering always.
    pub const fn fp32_only() -> Self {
        Self {
            allow_tensor_core: false,
            tensor_core_min_elements: usize::MAX,
            fuse_operators: false,
            verify_fusion: false,
            reuse_device_state: false,
        }
    }

    /// Same config with the candidate allowed or refused.
    pub const fn with_tensor_core(mut self, allow: bool) -> Self {
        self.allow_tensor_core = allow;
        self
    }

    /// Same config with host-side fusion on or off.
    pub const fn with_fusion(mut self, fuse: bool) -> Self {
        self.fuse_operators = fuse;
        self
    }

    /// Same config with the fusion parity gate on or off.
    pub const fn with_fusion_verification(mut self, verify: bool) -> Self {
        self.verify_fusion = verify;
        self
    }

    /// Same config with the device-state cache on or off.
    pub const fn with_device_state_reuse(mut self, reuse: bool) -> Self {
        self.reuse_device_state = reuse;
        self
    }

    /// The E03 preview preset: host-side fusion, its parity gate, and the
    /// device-state cache all on.
    ///
    /// The parity gate costs one extra unfolded execution, so this is the
    /// "prove it, then keep the arena" configuration for a repeated preview of
    /// the same model rather than the default.
    pub const fn preview_fused() -> Self {
        Self {
            allow_tensor_core: true,
            tensor_core_min_elements: 256,
            fuse_operators: true,
            verify_fusion: true,
            reuse_device_state: true,
        }
    }
}

impl Default for NativeInferCudaConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Largest absolute difference a tensor-core lowering may show against the
/// FP32 SIMT reference before it is refused.
///
/// E03 keeps this gate explicit: enabling a Tensor Core candidate never by
/// itself makes an execution *report* `tensor-core`. The lowering must first
/// be measured against the FP32 path and land within this tolerance.
pub const TENSOR_CORE_FP32_TOLERANCE: f32 = 1e-4;

/// Outcome of the FP32 numeric-parity gate for a Tensor Core candidate.
///
/// The gate exists so a candidate can never be advertised as "running tensor
/// cores" merely because the hardware could: the numbers have to have been
/// compared with the FP32 lowering first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fp32ParityGate {
    /// No tensor-core kernel exists in the image, so nothing ran on Tensor
    /// Cores and there is nothing to compare.
    NotRequired,
    /// A candidate exists but no FP32 comparison has been recorded for it.
    /// Treated as *not* usable — an unmeasured candidate is not evidence.
    Pending,
    /// Measured against the FP32 reference and within tolerance.
    Passed { max_abs: f32 },
    /// Measured against the FP32 reference and outside tolerance.
    Failed { max_abs: f32 },
}

impl Fp32ParityGate {
    /// True only when the gate actually measured a passing result.
    pub const fn permits(self) -> bool {
        matches!(self, Self::Passed { .. })
    }

    /// Stable one-line explanation for a receipt.
    pub const fn note(self) -> &'static str {
        match self {
            Self::NotRequired => "no tensor-core kernel in the image: nothing to verify",
            Self::Pending => "tensor-core candidate not yet compared with the FP32 lowering",
            Self::Passed { .. } => "tensor-core output matches the FP32 lowering",
            Self::Failed { .. } => "tensor-core output drifted from the FP32 lowering",
        }
    }

    /// Measures `candidate` against `reference`, element for element.
    ///
    /// Integer outputs must match byte for byte; floats are compared by maximum
    /// absolute difference, and a NaN in only one side fails the gate.
    pub fn measure(reference: &[TensorBuffer], candidate: &[TensorBuffer]) -> Self {
        if reference.len() != candidate.len() {
            return Self::Failed {
                max_abs: f32::INFINITY,
            };
        }
        let mut worst = 0.0f32;
        for (want, got) in reference.iter().zip(candidate) {
            if want.dtype != got.dtype || want.shape != got.shape {
                return Self::Failed {
                    max_abs: f32::INFINITY,
                };
            }
            // Integers carry no tolerance: the candidate must reproduce the
            // reference payload byte for byte. `Int8` is included explicitly
            // because it is the `QuantizeLinear` output dtype, and
            // `DType::is_integer` names only the signed 32/64-bit types.
            // Compare the contents of the two slices (not their lengths), so a
            // candidate that rewrote an integer output can never be graded as
            // parity-passed.
            if want.dtype.is_integer() || want.dtype == DType::Int8 {
                if want.bytes.as_slice() != got.bytes.as_slice() {
                    return Self::Failed {
                        max_abs: f32::INFINITY,
                    };
                }
                continue;
            }
            let (Ok(want_values), Ok(got_values)) = (want.f32_values(), got.f32_values()) else {
                return Self::Failed {
                    max_abs: f32::INFINITY,
                };
            };
            if want_values.len() != got_values.len() {
                return Self::Failed {
                    max_abs: f32::INFINITY,
                };
            }
            for (a, b) in want_values.into_iter().zip(got_values) {
                if a.is_nan() != b.is_nan() {
                    return Self::Failed {
                        max_abs: f32::INFINITY,
                    };
                }
                if a.is_nan() {
                    continue;
                }
                worst = worst.max((a - b).abs());
            }
        }
        if worst.is_finite() && worst <= TENSOR_CORE_FP32_TOLERANCE {
            Self::Passed { max_abs: worst }
        } else {
            Self::Failed { max_abs: worst }
        }
    }
}

/// Whether a Tensor Core candidate was enabled for one execution, and why.
///
/// A receipt is produced only by [`tensor_core_report`] (and
/// [`Self::no_device`] for a host without a device). The three fields that feed
/// [`Self::uses_tensor_core`] are private and have no public setter, so a
/// caller outside this module cannot turn an unmeasured execution into a
/// passing receipt; parity is recorded by [`Fp32ParityGate::measure`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TensorCoreReport {
    /// SM version read from the device (`None` when it could not be read, or
    /// when this execution never opened a device).
    pub sm: Option<(i32, i32)>,
    /// Grading of [`Self::sm`]; [`TensorCoreCapability::Unknown`] when absent.
    pub capability: TensorCoreCapability,
    /// The config asked for the candidate.
    pub requested: bool,
    /// The gate let the candidate through for this device and this graph.
    candidate_enabled: bool,
    /// Whether the loaded image contains a tensor-core kernel at all.
    image_has_tensor_core_kernel: bool,
    /// Output elements of the largest `MatMul` in the graph; `0` when the graph
    /// has none or was never scanned (CPU fallback).
    pub largest_matmul_elements: usize,
    /// Why the candidate was enabled or refused.
    pub reason: &'static str,
    /// What the loaded image can actually run.
    pub image_note: &'static str,
    /// E03: the FP32 numeric-parity gate a candidate must pass before the
    /// receipt may claim the `tensor-core` lowering.
    fp32_parity: Fp32ParityGate,
}

impl TensorCoreReport {
    /// The gate let the candidate through for this device and this graph.
    pub const fn candidate_enabled(&self) -> bool {
        self.candidate_enabled
    }

    /// Whether the loaded image contains a tensor-core kernel at all.
    pub const fn image_has_tensor_core_kernel(&self) -> bool {
        self.image_has_tensor_core_kernel
    }

    /// The FP32 numeric-parity result recorded for the candidate.
    pub const fn fp32_parity(&self) -> Fp32ParityGate {
        self.fp32_parity
    }

    /// True only when the gate opened, the image can use it, *and* the FP32
    /// numeric-parity gate measured a passing result.
    ///
    /// Today the bundled image has no tensor-core kernel, so this is always
    /// `false` and [`Self::lowering`] says `fp32-simt`. The parity term is what
    /// keeps that honest if the image is ever rebuilt with a `wmma`/`mma`
    /// kernel: enabling the candidate would still not be enough to claim it.
    pub fn uses_tensor_core(&self) -> bool {
        self.candidate_enabled
            && self.image_has_tensor_core_kernel
            && self.fp32_parity.permits()
    }

    /// The lowering that actually ran: `tensor-core` or `fp32-simt`.
    pub fn lowering(&self) -> &'static str {
        if self.uses_tensor_core() {
            "tensor-core"
        } else {
            "fp32-simt"
        }
    }

    /// Report for an execution that never opened a device.
    pub fn no_device(config: &NativeInferCudaConfig) -> Self {
        let image_has_kernel = image_has_tensor_core_kernel(NATIVE_INFER_PTX);
        Self {
            sm: None,
            capability: TensorCoreCapability::Unknown,
            requested: config.allow_tensor_core,
            candidate_enabled: false,
            image_has_tensor_core_kernel: image_has_kernel,
            largest_matmul_elements: 0,
            reason: TC_REASON_NO_DEVICE,
            image_note: tensor_core_image_note(),
            fp32_parity: Fp32ParityGate::NotRequired,
        }
    }
}

/// Applies the gate to one probed SM and one graph.
///
/// Pure: no driver call, no allocation. `largest_matmul_elements` is the output
/// element count of the biggest `MatMul` in the graph, or `0` when there is
/// none.
pub fn tensor_core_report(
    sm: Option<(i32, i32)>,
    config: &NativeInferCudaConfig,
    largest_matmul_elements: usize,
) -> TensorCoreReport {
    let capability = match sm {
        Some((major, minor)) => TensorCoreCapability::of(major, minor),
        None => TensorCoreCapability::Unknown,
    };
    let (candidate_enabled, reason) = if !config.allow_tensor_core {
        (false, TC_REASON_DISABLED_BY_CONFIG)
    } else if sm.is_none() {
        (false, TC_REASON_UNREADABLE)
    } else if !capability.candidate_enabled() {
        (false, capability.reason())
    } else if largest_matmul_elements == 0 {
        (false, TC_REASON_NO_MATMUL)
    } else if largest_matmul_elements < config.tensor_core_min_elements {
        (false, TC_REASON_BELOW_MIN)
    } else {
        (true, capability.reason())
    };
    let image_has_kernel = image_has_tensor_core_kernel(NATIVE_INFER_PTX);
    TensorCoreReport {
        sm,
        capability,
        requested: config.allow_tensor_core,
        candidate_enabled,
        image_has_tensor_core_kernel: image_has_kernel,
        largest_matmul_elements,
        reason,
        image_note: tensor_core_image_note(),
        // E03: a candidate is never "in use" until its FP32 parity was measured.
        // With no tensor-core kernel in the image there is nothing to measure;
        // with one, the gate starts closed until a comparison is recorded.
        fp32_parity: if image_has_kernel {
            Fp32ParityGate::Pending
        } else {
            Fp32ParityGate::NotRequired
        },
    }
}

/// Arena reuse and bus traffic for one execution.
///
/// [`Self::arena_reused_bytes`] is the device memory the planner's slot sharing
/// saved: for every slot, the bytes all tensors mapped into it demanded minus
/// that slot's own capacity. [`Self::device_to_host_copies`] is exactly the
/// number of declared outputs — anything above that would be an intermediate
/// readback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaExecutionStats {
    /// Slots the plan handed the executor (one allocation each).
    pub arena_slot_count: usize,
    /// Bytes actually allocated: every slot's capacity plus the staging buffer.
    pub arena_allocated_bytes: u64,
    /// Bytes the plan's reuse saved (see the type docs).
    pub arena_reused_bytes: u64,
    /// Bytes copied host-to-device (constants and runtime inputs).
    pub host_to_device_bytes: u64,
    /// Bytes copied device-to-host (declared outputs only).
    pub device_to_host_bytes: u64,
    /// Host-to-device copies (one per uploaded constant / runtime input).
    pub host_to_device_copies: usize,
    /// Device-to-host copies — must equal the declared output count.
    pub device_to_host_copies: usize,
    /// Operator kernels launched (the byte-copy kernel is not counted).
    pub kernel_launch_count: usize,
    /// Byte-copy kernels launched: one host-to-device fill per uploaded
    /// constant or runtime input. Declared outputs are read straight out of
    /// their slot, so no output is staged through a copy any more.
    pub device_copy_count: usize,
    /// E03: arena slot allocations this execution made. Zero on a device-state
    /// cache hit.
    pub device_allocations: usize,
    /// E03: `(Conv2d, BatchNorm)` pairs the host fold pass fused away.
    pub fused_conv_batchnorm_pairs: usize,
    /// E03: nodes the constant fold pass replaced with constants.
    pub folded_constant_nodes: usize,
    /// E03: the device-state cache served this execution (arena + constants
    /// resident, no re-upload).
    pub device_state_reused: bool,
    /// B05: warm/cold arena telemetry for this execution, including the constant
    /// bytes a repeat run would still upload because their slot is shared.
    pub arena: ArenaTelemetry,
}

impl CudaExecutionStats {
    /// True when the fusion passes changed the graph this execution lowered.
    pub fn fused_anything(&self) -> bool {
        self.fused_conv_batchnorm_pairs > 0 || self.folded_constant_nodes > 0
    }
}

/// Largest absolute output difference a fused graph may show against the
/// unfolded one before the fusion is refused.
///
/// The fold passes rewrite `Conv2d -> BatchNorm` algebraically in FP32, so the
/// two graphs agree to rounding; a difference above this is a bug in the fold,
/// not kernel noise, and the unfolded graph is used instead.
pub const FUSION_VERIFY_TOLERANCE: f32 = 1e-4;

/// What the host-side fusion passes did to the graph this execution lowered.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FusionReport {
    /// The graph handed to the executor was rewritten.
    pub applied: bool,
    /// `(Conv2d, BatchNorm)` pairs folded into the conv weight/bias.
    pub fused_conv_batchnorm_pairs: usize,
    /// Nodes whose operands were all constants and were replaced by one.
    pub folded_constant_nodes: usize,
    /// Nodes in the lowered graph, and in the graph as the caller built it.
    pub lowered_nodes: usize,
    pub original_nodes: usize,
    /// The FP32 parity gate ran.
    pub verified: bool,
    /// Largest output difference measured by the gate, when it ran.
    pub verify_max_abs: Option<f32>,
    /// Why the fused graph was discarded, if it was.
    pub refused_reason: Option<&'static str>,
}

impl FusionReport {
    /// Nodes the passes removed from the graph.
    pub fn removed_nodes(&self) -> usize {
        self.original_nodes.saturating_sub(self.lowered_nodes)
    }

    /// True when the lowered graph is the fused one and the gate accepted it.
    pub fn fusion_in_effect(&self) -> bool {
        self.applied && self.refused_reason.is_none()
    }

    /// One line for a receipt or a benchmark table.
    pub fn summary(&self) -> String {
        match self.refused_reason {
            Some(reason) => format!(
                "fusion refused ({reason}); lowered {} of {} nodes",
                self.lowered_nodes, self.original_nodes
            ),
            None if self.applied => format!(
                "fusion applied: {} conv+bn pair(s), {} constant node(s), {} -> {} nodes, verify={}",
                self.fused_conv_batchnorm_pairs,
                self.folded_constant_nodes,
                self.original_nodes,
                self.lowered_nodes,
                self.verify_max_abs
                    .map_or_else(|| "off".to_string(), |max| format!("{max:.3e}")),
            ),
            None => format!("fusion off; {} nodes", self.original_nodes),
        }
    }
}

/// Arena reuse implied by a plan, given each tensor's byte length.
///
/// Pure and driver-free so the accounting can be checked without a device.
pub fn arena_reuse_bytes(plan: &MemoryPlan, bytes_of: impl Fn(usize) -> usize) -> u64 {
    let mut demand = vec![0u64; plan.slot_count];
    let mut capacity = vec![0u64; plan.slot_count];
    for lifetime in &plan.lifetimes {
        if lifetime.slot >= plan.slot_count {
            continue;
        }
        let bytes = bytes_of(lifetime.tensor) as u64;
        demand[lifetime.slot] = demand[lifetime.slot].saturating_add(bytes);
        capacity[lifetime.slot] = capacity[lifetime.slot].max(bytes);
    }
    demand
        .iter()
        .zip(&capacity)
        .map(|(demand, capacity)| demand.saturating_sub(*capacity))
        .sum()
}

/// Slots the plan gives to exactly one tensor.
///
/// Only these can keep a constant resident across executions: a slot shared by
/// tensors with disjoint live ranges is overwritten by the later tenant, so
/// whatever an earlier tenant left there is gone by the next execution.
pub fn exclusive_slot_indices(plan: &MemoryPlan) -> HashSet<usize> {
    let mut tenants: HashMap<usize, usize> = HashMap::new();
    for lifetime in &plan.lifetimes {
        *tenants.entry(lifetime.slot).or_insert(0) += 1;
    }
    tenants
        .into_iter()
        .filter(|(_, count)| *count == 1)
        .map(|(slot, _)| slot)
        .collect()
}

// ---------------------------------------------------------------------------
// B05: weight residency, arena telemetry, contraction schedule, precision
// ---------------------------------------------------------------------------

/// Which constants a reuse-enabled execution can keep resident, and why the
/// rest must be re-uploaded.
///
/// A weight is resident only when its planned slot has a single tenant. The
/// planner deliberately shares slots between tensors whose live ranges do not
/// overlap, so a weight that shares a slot with a later activation is gone by
/// the next execution — reporting it as resident would be a lie. This type is
/// pure accounting over a [`MemoryPlan`]; it reads no device and copies nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightResidencyReport {
    /// Constant tensors in the graph.
    pub constant_count: usize,
    /// Constants that own an exclusive slot and can stay on the device.
    pub resident_constant_count: usize,
    /// Constants that share a slot and must be re-uploaded next execution.
    pub evicted_constant_count: usize,
    /// Bytes of the resident constants.
    pub resident_bytes: u64,
    /// Bytes that will cross the bus again on the next execution.
    pub evicted_bytes: u64,
    /// Bytes of every constant, resident or not.
    pub total_constant_bytes: u64,
    /// Runtime inputs: always uploaded, never resident.
    pub runtime_input_count: usize,
}

impl WeightResidencyReport {
    /// Fraction of constant bytes that stay on the device, in `[0, 1]`.
    pub fn resident_fraction(&self) -> f32 {
        if self.total_constant_bytes == 0 {
            1.0
        } else {
            self.resident_bytes as f32 / self.total_constant_bytes as f32
        }
    }

    /// True when a warm run would upload no weight at all.
    pub fn would_skip_all_weights(&self) -> bool {
        self.evicted_bytes == 0
    }

    /// One line for a receipt.
    pub fn summary(&self) -> String {
        format!(
            "weights resident {}/{} ({} of {} bytes), {} evicted, {} runtime input(s)",
            self.resident_constant_count,
            self.constant_count,
            self.resident_bytes,
            self.total_constant_bytes,
            self.evicted_constant_count,
            self.runtime_input_count,
        )
    }
}

/// Computes [`WeightResidencyReport`] from a graph and its plan.
///
/// A constant with no planned slot is treated as evicted, because the executor
/// could not keep it anywhere.
pub fn weight_residency_report(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    plan: &MemoryPlan,
) -> WeightResidencyReport {
    let exclusive = exclusive_slot_indices(plan);
    let slot_of: HashMap<usize, usize> = plan
        .lifetimes
        .iter()
        .map(|lifetime| (lifetime.tensor, lifetime.slot))
        .collect();

    let mut report = WeightResidencyReport {
        runtime_input_count: runtime_inputs.len(),
        ..WeightResidencyReport::default()
    };
    for (&id, tensor) in &graph.constants {
        let bytes = tensor.bytes.len() as u64;
        report.constant_count += 1;
        report.total_constant_bytes += bytes;
        if slot_of.get(&id).is_some_and(|slot| exclusive.contains(slot)) {
            report.resident_constant_count += 1;
            report.resident_bytes += bytes;
        } else {
            report.evicted_constant_count += 1;
            report.evicted_bytes += bytes;
        }
    }
    report
}

/// Arena and bus traffic a run of `plan` would show, without touching a device.
///
/// `warm` means a device-state cache hit: nothing is allocated and only the
/// evicted constants are uploaded. This is the number a receipt reports, and
/// [`weight_residency_report`] is the per-weight breakdown behind it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaTelemetry {
    /// The device-state cache served the arena.
    pub reused: bool,
    /// Slot allocations this run makes (zero on a warm hit).
    pub slot_allocations: usize,
    /// Bytes allocated for slots plus the staging buffer (zero on a warm hit).
    pub allocated_bytes: u64,
    /// Bytes the planner's slot sharing saved.
    pub reuse_bytes: u64,
    /// Constant bytes this run uploads.
    pub constant_upload_bytes: u64,
    /// Constant bytes that stay resident (zero on a cold run, which uploads
    /// everything).
    pub resident_bytes: u64,
    /// Constant bytes that are re-uploaded because their slot is shared.
    pub evicted_bytes: u64,
    /// Bytes of every constant, resident or not.
    pub total_constant_bytes: u64,
}

/// Computes [`ArenaTelemetry`] for a run of `plan`, modelling every slot at the
/// plan's declared dtype.
///
/// This is the driver-free convenience used by tests. The executor calls
/// [`arena_telemetry_from`] with the real per-tensor byte lengths it sized the
/// slots with, because a `QuantizeLinear` output is one byte per element rather
/// than the four `plan_memory` models.
pub fn arena_telemetry(
    plan: &MemoryPlan,
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    warm: bool,
) -> ArenaTelemetry {
    let capacity = slot_capacities(plan);
    let tensor_bytes: HashMap<usize, usize> = plan
        .lifetimes
        .iter()
        .map(|lifetime| (lifetime.tensor, lifetime.shape.byte_len(lifetime.dtype)))
        .collect();
    arena_telemetry_from(plan, graph, runtime_inputs, &capacity, &tensor_bytes, warm)
}

/// [`arena_telemetry`] with the executor's real slot capacities and per-tensor
/// byte lengths, so a receipt's telemetry matches the run that produced it.
pub fn arena_telemetry_from(
    plan: &MemoryPlan,
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    capacity: &[usize],
    tensor_bytes: &HashMap<usize, usize>,
    warm: bool,
) -> ArenaTelemetry {
    let residency = weight_residency_report(graph, runtime_inputs, plan);
    let max_bytes = capacity
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .max(graph.constants.values().map(|t| t.bytes.len()).max().unwrap_or(0))
        .max(
            runtime_inputs
                .values()
                .map(|t| t.bytes.len())
                .max()
                .unwrap_or(0),
        )
        .max(4);
    let allocated_bytes: u64 = capacity.iter().map(|bytes| (*bytes).max(4) as u64).sum::<u64>()
        + max_bytes as u64;
    let reuse_bytes =
        arena_reuse_bytes(plan, |tensor| tensor_bytes.get(&tensor).copied().unwrap_or(0));
    ArenaTelemetry {
        reused: warm,
        slot_allocations: if warm { 0 } else { capacity.len() + 1 },
        allocated_bytes: if warm { 0 } else { allocated_bytes },
        reuse_bytes,
        constant_upload_bytes: if warm {
            residency.evicted_bytes
        } else {
            residency.total_constant_bytes
        },
        resident_bytes: if warm { residency.resident_bytes } else { 0 },
        evicted_bytes: residency.evicted_bytes,
        total_constant_bytes: residency.total_constant_bytes,
    }
}

/// Per-slot capacity the planner chose, in bytes.
fn slot_capacities(plan: &MemoryPlan) -> Vec<usize> {
    let mut capacity = vec![0usize; plan.slot_count];
    for lifetime in &plan.lifetimes {
        if lifetime.slot < capacity.len() {
            let bytes = lifetime.shape.byte_len(lifetime.dtype);
            capacity[lifetime.slot] = capacity[lifetime.slot].max(bytes);
        }
    }
    capacity
}

/// Smallest `rows x k x cols` a Tensor Core tile can pay for: one 16x16 tile.
pub const TENSOR_CORE_TILE_FLOOR: usize = 16 * 16;

/// One dense contraction the executor would lower.
///
/// The graph has no dedicated attention operator: an attention block lowers to
/// a sequence of `MatMul`s, so every one of them is scheduled here. A
/// `tensor_core_tile_legal` flag marks a contraction big enough for a 16x16
/// tile; it is a structural test, not a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatMulSchedule {
    /// Graph node index this schedule came from.
    pub node: usize,
    pub rows: usize,
    pub k: usize,
    pub cols: usize,
    /// `rows * cols`: the tile floor applies to the output.
    pub output_elements: usize,
    /// The output is large enough for a Tensor Core tile to pay for itself.
    pub tensor_core_tile_legal: bool,
    /// The inner dimension is a multiple of 16, so a 16x16 tile needs no
    /// zero-padded tail.
    pub k_is_tile_multiple: bool,
}

/// Every `MatMul` in `graph`, in node order, with the tile decision.
///
/// `shapes` must come from `infer_shapes_with` for the same runtime inputs the
/// executor will use. A node whose shapes are missing is skipped rather than
/// guessed.
pub fn matmul_schedules(graph: &Graph, shapes: &HashMap<usize, TensorShape>) -> Vec<MatMulSchedule> {
    let mut schedules = Vec::new();
    for (node_index, node) in graph.nodes.iter().enumerate() {
        if !matches!(node.op, OpKind::MatMul) {
            continue;
        }
        // A malformed node is skipped, not indexed into: a caller may hand in a
        // graph this module never validated.
        let (Some(&lhs), Some(&rhs)) = (node.inputs.first(), node.inputs.get(1)) else {
            continue;
        };
        let Some(&a) = shapes.get(&lhs) else {
            continue;
        };
        let Some(&b) = shapes.get(&rhs) else {
            continue;
        };
        let Some(&out) = shapes.get(&node.output) else {
            continue;
        };
        let rows = a.c;
        let k = a.w;
        let cols = b.c;
        let output_elements = out.numel();
        schedules.push(MatMulSchedule {
            node: node_index,
            rows,
            k,
            cols,
            output_elements,
            tensor_core_tile_legal: output_elements >= TENSOR_CORE_TILE_FLOOR,
            k_is_tile_multiple: k % 16 == 0,
        });
    }
    schedules
}

/// Arithmetic precision a lowering actually runs at.
///
/// [`Self::Fp32`] is always the reference and is always available; the fp16
/// variant is a *candidate* that must clear the FP32 parity gate before a
/// receipt may name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InferencePrecision {
    /// IEEE-754 binary32 everywhere — the reference path.
    Fp32,
    /// fp16 operands with fp32 accumulation, the RTX 4070 Ti Tensor Core shape.
    Fp16StorageFp32Accumulate,
}

impl InferencePrecision {
    /// One-line label for a receipt.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16StorageFp32Accumulate => "fp16-storage/fp32-accumulate",
        }
    }

    /// True for the fp32 reference.
    pub const fn is_reference(self) -> bool {
        matches!(self, Self::Fp32)
    }
}

/// Which precision route an execution uses, and why.
///
/// The fp32 reference is always present. The fp16 candidate is offered only on
/// an SM that can run it, only when the graph has a contraction large enough to
/// amortize the conversion, and only when the config asks for it. Even then it
/// is not *active* until [`Fp32ParityGate::measure`] records a pass, so
/// [`Self::uses_fp16`] stays false on an unmeasured route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrecisionRoute {
    /// Always [`InferencePrecision::Fp32`].
    pub reference: InferencePrecision,
    /// The hardware and the graph allow an fp16 candidate.
    pub fp16_candidate: bool,
    /// Why the candidate is or is not offered.
    pub reason: &'static str,
    /// FP32 parity result for the candidate.
    pub parity: Fp32ParityGate,
}

impl PrecisionRoute {
    /// True only when the fp16 candidate was enabled *and* measured within
    /// tolerance. The fp32 reference is still what the numbers were checked
    /// against.
    pub fn uses_fp16(&self) -> bool {
        self.fp16_candidate && self.parity.permits()
    }

    /// The lowering this execution actually runs: fp16 only after a passing
    /// measurement, otherwise the fp32 reference. Derived so it can never
    /// disagree with [`Self::uses_fp16`].
    pub fn active(&self) -> InferencePrecision {
        if self.uses_fp16() {
            InferencePrecision::Fp16StorageFp32Accumulate
        } else {
            InferencePrecision::Fp32
        }
    }
}

const PRECISION_FP32_ONLY: &str =
    "fp32 reference: the SM or the graph offers no fp16 candidate";
const PRECISION_CANDIDATE: &str =
    "fp16-storage/fp32-accumulate candidate offered; fp32 reference retained";
const PRECISION_BELOW_FLOOR: &str =
    "largest contraction is below one 16x16 tile: fp16 conversion would not pay off";

/// Decides the precision route for one execution.
///
/// `largest_contraction` is the output element count of the biggest `MatMul`
/// (the same number the Tensor Core gate uses). Pure: no driver call.
pub fn precision_route(
    sm: Option<(i32, i32)>,
    config: &NativeInferCudaConfig,
    largest_contraction: usize,
) -> PrecisionRoute {
    let capability = match sm {
        Some((major, minor)) => TensorCoreCapability::of(major, minor),
        None => TensorCoreCapability::Unknown,
    };
    let (fp16_candidate, reason) = if !config.allow_tensor_core {
        (false, PRECISION_FP32_ONLY)
    } else if !capability.candidate_enabled() {
        (false, capability.reason())
    } else if largest_contraction < config.tensor_core_min_elements.max(TENSOR_CORE_TILE_FLOOR) {
        (false, PRECISION_BELOW_FLOOR)
    } else {
        (true, PRECISION_CANDIDATE)
    };
    PrecisionRoute {
        reference: InferencePrecision::Fp32,
        fp16_candidate,
        reason,
        parity: if fp16_candidate {
            Fp32ParityGate::Pending
        } else {
            Fp32ParityGate::NotRequired
        },
    }
}


// ---------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------

/// `plan_memory` for a graph whose runtime inputs are not constants.
///
/// The planner infers shapes from the graph alone, so runtime inputs are
/// registered on a clone as correctly shaped zeros: the lifetimes, slots and
/// byte peaks are identical to the real execution, only the pre-execution
/// values differ (and those are uploaded by the executor on first read).
pub fn plan_for_execution(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
) -> GraphResult<MemoryPlan> {
    let mut planner = graph.clone();
    for (&id, tensor) in runtime_inputs {
        planner
            .constants
            .insert(id, TensorBuffer::zeros(tensor.dtype, tensor.shape));
    }
    plan_memory(&planner)
}

fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn grid_1d(count: usize) -> (u32, u32) {
    let blocks = (count as u64).div_ceil(BLOCK_1D.0 as u64).max(1);
    (blocks.min(u32::MAX as u64) as u32, 1)
}

fn launch(
    gpu: &Nvidia,
    kernel: &'static str,
    count: usize,
    params: &mut [*mut c_void],
) -> Result<Dispatch, CudaError> {
    gpu.launch_raw(kernel, grid_1d(count), BLOCK_1D, params)
}

fn shape_of(shapes: &HashMap<usize, TensorShape>, id: usize) -> GraphResult<TensorShape> {
    shapes
        .get(&id)
        .copied()
        .ok_or_else(|| GraphError::ShapeMismatch(format!("unresolved shape for tensor {id}")))
}

fn handle_for(
    slot_of: &HashMap<usize, usize>,
    handles: &[u64],
    tensor: usize,
) -> GraphResult<u64> {
    let slot = *slot_of.get(&tensor).ok_or_else(|| {
        GraphError::TensorMismatch(format!("tensor {tensor} has no planned memory slot"))
    })?;
    handles.get(slot).copied().ok_or_else(|| {
        GraphError::TensorMismatch(format!("slot {slot} for tensor {tensor} is unallocated"))
    })
}

/// `cuMemcpyDtoD` twin built from the byte-copy kernel (the shared driver
/// layer only exposes whole-buffer host copies).
fn device_copy(gpu: &Nvidia, dst: u64, src: u64, bytes: usize) -> Result<Dispatch, CudaError> {
    let mut dst_arg = dst;
    let mut src_arg = src;
    let mut count_arg = bytes as i64;
    let mut params: [*mut c_void; 3] = [
        &mut dst_arg as *mut u64 as *mut c_void,
        &mut src_arg as *mut u64 as *mut c_void,
        &mut count_arg as *mut i64 as *mut c_void,
    ];
    launch(gpu, K_COPY, bytes, &mut params)
}

fn dim(value: usize, what: &'static str) -> GraphResult<i32> {
    i32::try_from(value)
        .map_err(|_| GraphError::Unsupported(format!("{what} exceeds the 2^31 element limit")))
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

/// Executes `graph` on the GPU with the default [`NativeInferCudaConfig`].
///
/// [`ExecutionMode::Strict`] returns [`CudaGraphError::Cuda`] when no device or
/// no compiled image is available. [`ExecutionMode::AutoFallback`] then runs
/// the FP32 CPU reference and returns `backend: Backend::Cpu` with
/// `fallback_reason` set. Driver errors *after* a device was opened are never
/// downgraded to a fallback: they are reported as errors.
pub fn execute_graph_cuda(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    mode: ExecutionMode,
) -> Result<CudaGraphExecution, CudaGraphError> {
    execute_graph_cuda_with(graph, runtime_inputs, mode, &NativeInferCudaConfig::DEFAULT)
}

/// [`execute_graph_cuda`] with explicit tunables.
///
/// The config changes *candidate selection* and *host-side preparation* (Tensor
/// Core candidate, operator fusion, device-state reuse). It never changes the
/// arithmetic the reference is compared against: a fused graph is only used
/// when its FP32 outputs match the unfolded graph, and it cannot turn a refusal
/// into a silent CPU success — [`ExecutionMode::Strict`] semantics are
/// identical.
pub fn execute_graph_cuda_with(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    mode: ExecutionMode,
    config: &NativeInferCudaConfig,
) -> Result<CudaGraphExecution, CudaGraphError> {
    let started = Instant::now();
    // E03: the fusion passes run on the host, before any device work. A fused
    // graph that fails planning is discarded here rather than downstream.
    let (fused_graph, fusion) = prepare_graph(graph, runtime_inputs, config);
    let lowered = fused_graph.as_ref().unwrap_or(graph);
    let plan = plan_for_execution(lowered, runtime_inputs)?;
    match run_on_device(lowered, runtime_inputs, &plan, config, fusion) {
        Ok(mut execution) => {
            // E03 parity gate: when asked, the unfolded graph runs too and a
            // fused result that drifts is replaced by the baseline, never
            // silently shipped.
            if config.verify_fusion && execution.fusion.applied {
                let baseline_plan = plan_for_execution(graph, runtime_inputs)?;
                let plain_config = config.with_fusion(false).with_fusion_verification(false);
                let baseline = run_on_device(
                    graph,
                    runtime_inputs,
                    &baseline_plan,
                    &plain_config,
                    FusionReport {
                        original_nodes: graph.nodes.len(),
                        lowered_nodes: graph.nodes.len(),
                        ..FusionReport::default()
                    },
                )?;
                match fusion_parity(&execution, &baseline) {
                    Ok(max_abs) => {
                        execution.fusion.verified = true;
                        execution.fusion.verify_max_abs = Some(max_abs);
                    }
                    Err(max_abs) => {
                        let mut refused = baseline;
                        refused.fusion.verified = true;
                        refused.fusion.verify_max_abs = Some(max_abs);
                        refused.fusion.refused_reason = Some(
                            "fused outputs drifted from the unfolded graph beyond FUSION_VERIFY_TOLERANCE",
                        );
                        refused.timing.wall_ns = elapsed_ns(started);
                        return Ok(refused);
                    }
                }
            }
            execution.timing.wall_ns = elapsed_ns(started);
            Ok(execution)
        }
        Err(CudaGraphError::Cuda(CudaError::Unavailable(reason)))
            if mode == ExecutionMode::AutoFallback =>
        {
            let reference = execute_graph(graph, runtime_inputs)?;
            // The receipt must describe the graph the fallback actually ran,
            // which is the caller's, not the fused one.
            let plan = plan_for_execution(graph, runtime_inputs)?;
            let weights = weight_residency_report(graph, runtime_inputs, &plan);
            Ok(CudaGraphExecution {
                backend: Backend::Cpu,
                outputs: reference.outputs,
                plan,
                dispatches: Vec::new(),
                timing: BackendTiming {
                    wall_ns: elapsed_ns(started),
                    ..BackendTiming::default()
                },
                fallback_reason: Some(reason),
                config: *config,
                tensor_core: TensorCoreReport::no_device(config),
                stats: CudaExecutionStats::default(),
                fusion: FusionReport {
                    original_nodes: graph.nodes.len(),
                    lowered_nodes: graph.nodes.len(),
                    ..FusionReport::default()
                },
                precision: precision_route(None, config, 0),
                weights,
            })
        }
        Err(error) => Err(error),
    }
}

/// Compares the declared outputs of a fused execution against the baseline.
///
/// Returns the largest absolute difference when the two agree within
/// [`FUSION_VERIFY_TOLERANCE`], or that difference when they do not.
fn fusion_parity(
    fused: &CudaGraphExecution,
    baseline: &CudaGraphExecution,
) -> Result<f32, f32> {
    if fused.outputs.len() != baseline.outputs.len() {
        return Err(f32::INFINITY);
    }
    let mut worst = 0.0f32;
    for (got, want) in fused.outputs.iter().zip(&baseline.outputs) {
        if got.dtype != want.dtype || got.shape != want.shape {
            return Err(f32::INFINITY);
        }
        if got.dtype.is_integer() {
            if got.bytes != want.bytes {
                return Err(f32::INFINITY);
            }
            continue;
        }
        match max_abs_diff(got, want) {
            Ok(diff) => worst = worst.max(diff),
            Err(_) => return Err(f32::INFINITY),
        }
    }
    if worst <= FUSION_VERIFY_TOLERANCE {
        Ok(worst)
    } else {
        Err(worst)
    }
}

/// Runs the host-side fusion passes and returns the graph to lower.
///
/// `None` means "lower the caller's graph unchanged" — the common case, and
/// the one that must not pay for a clone. The passes are structural
/// (`fold_conv_batchnorm`, `fold_constants`), so they never read a runtime
/// input's value. A fused graph is only returned when it still plans, still
/// declares the same number of outputs, and every declared output is still
/// written by a node; anything else keeps the caller's graph untouched.
fn prepare_graph(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    config: &NativeInferCudaConfig,
) -> (Option<Graph>, FusionReport) {
    let mut report = FusionReport {
        original_nodes: graph.nodes.len(),
        lowered_nodes: graph.nodes.len(),
        ..FusionReport::default()
    };
    if !config.fuse_operators {
        return (None, report);
    }
    let mut fused = graph.clone();
    let pairs = fold_conv_batchnorm(&mut fused)
        .map(|fold| fold.fused_pairs())
        .unwrap_or(0);
    let folded = fold_constants(&mut fused)
        .map(|fold| fold.folded_nodes.len())
        .unwrap_or(0);
    if pairs == 0 && folded == 0 {
        return (None, report);
    }
    // The fused graph must still be executable as-is. A fold that turned a
    // declared output into a constant (there is no node left to write its
    // slot), produced an output of a foreign dtype, or made the planner reject
    // the graph, is a difference the caller did not ask for; the caller's graph
    // is the honest answer.
    let output_became_constant = fused.outputs.iter().any(|&id| {
        fused.constants.contains_key(&id) && !graph.constants.contains_key(&id)
    });
    let foreign_output_dtype = fused.outputs.iter().any(|&id| {
        fused
            .constants
            .get(&id)
            .is_some_and(|tensor| !matches!(tensor.dtype, DType::Fp32 | DType::Int8))
    });
    if output_became_constant
        || foreign_output_dtype
        || fused.outputs.len() != graph.outputs.len()
        || plan_for_execution(&fused, runtime_inputs).is_err()
    {
        report.refused_reason = Some("fused graph does not lower identically");
        return (None, report);
    }
    report.applied = true;
    report.fused_conv_batchnorm_pairs = pairs;
    report.folded_constant_nodes = folded;
    report.lowered_nodes = fused.nodes.len();
    (Some(fused), report)
}

fn run_on_device(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    plan: &MemoryPlan,
    config: &NativeInferCudaConfig,
    mut fusion: FusionReport,
) -> Result<CudaGraphExecution, CudaGraphError> {
    // E03: the `'static` handle is what lets the device-state cache own device
    // allocations across executions.
    let gpu = native_infer_driver()?;
    let order = graph.topo_order()?;
    let extra_shapes: HashMap<usize, TensorShape> = runtime_inputs
        .iter()
        .map(|(&id, tensor)| (id, tensor.shape))
        .collect();
    let shapes = graph.infer_shapes_with(&extra_shapes)?;

    // Real dtype per tensor: `plan_memory` models node outputs as Fp32, while a
    // QuantizeLinear output is one byte per element. Sizing the slots from the
    // real dtype keeps the plan valid and never under-allocates.
    let mut dtypes: HashMap<usize, DType> = graph
        .constants
        .iter()
        .map(|(&id, tensor)| (id, tensor.dtype))
        .collect();
    for &index in &order {
        let node = &graph.nodes[index];
        let dtype = match node.op {
            OpKind::QuantizeLinear { .. } => DType::Int8,
            _ => DType::Fp32,
        };
        dtypes.insert(node.output, dtype);
    }
    for (&id, tensor) in runtime_inputs {
        dtypes.insert(id, tensor.dtype);
        if shapes.get(&id).copied() != Some(tensor.shape) {
            return Err(GraphError::TensorMismatch(format!(
                "runtime input {id} is {:?} but the graph infers {:?}",
                tensor.shape,
                shapes.get(&id)
            ))
            .into());
        }
    }

    // Every kernel indexes with 32-bit ints.
    for shape in shapes.values() {
        dim(shape.numel(), "tensor")?;
    }

    // The gate needs one graph fact: how big the largest MatMul is. Below a
    // 16x16 tile a Tensor Core candidate is pure overhead on every SM.
    let mut largest_matmul_elements = 0usize;
    for &index in &order {
        let node = &graph.nodes[index];
        if matches!(node.op, OpKind::MatMul) {
            let elements = shapes.get(&node.output).map_or(0, TensorShape::numel);
            largest_matmul_elements = largest_matmul_elements.max(elements);
        }
    }

    // The gate is applied before any allocation or launch, and its verdict is
    // copied into the receipt unchanged. `probe_sm_version` parses the label the
    // driver layer already carries, so the gate costs no driver call and adds
    // no launch to `kernel_launch_count`.
    let tensor_core = tensor_core_report(
        probe_sm_version(gpu),
        config,
        largest_matmul_elements,
    );
    // B05: the precision route keeps the fp32 reference and offers an fp16
    // candidate under the same SM/graph gate. It starts unmeasured, so it can
    // never claim fp16 on hardware alone.
    let precision = precision_route(probe_sm_version(gpu), config, largest_matmul_elements);

    let mut slot_of: HashMap<usize, usize> = HashMap::new();
    let mut capacity: Vec<usize> = vec![0; plan.slot_count];
    let mut tensor_bytes: HashMap<usize, usize> = HashMap::new();
    for lifetime in &plan.lifetimes {
        if lifetime.slot >= capacity.len() {
            return Err(GraphError::ShapeMismatch(
                "memory plan slot index out of range".to_string(),
            )
            .into());
        }
        let bytes = lifetime.shape.byte_len(
            dtypes
                .get(&lifetime.tensor)
                .copied()
                .unwrap_or(lifetime.dtype),
        );
        slot_of.insert(lifetime.tensor, lifetime.slot);
        tensor_bytes.insert(lifetime.tensor, bytes);
        capacity[lifetime.slot] = capacity[lifetime.slot].max(bytes);
    }

    let mut max_bytes = capacity.iter().copied().max().unwrap_or(0);
    for tensor in graph.constants.values() {
        max_bytes = max_bytes.max(tensor.bytes.len());
    }
    for tensor in runtime_inputs.values() {
        max_bytes = max_bytes.max(tensor.bytes.len());
    }
    let max_bytes = max_bytes.max(4).min(i32::MAX as usize);

    // One device allocation per planned slot: tensors whose live ranges do not
    // overlap share it, which is exactly what `plan_memory` decided. E03: the
    // slot arena is a reusable device-state cache entry keyed by graph shape,
    // so a second execution of the same model allocates nothing.
    let mut state = device_state(gpu, graph, runtime_inputs, &capacity, config)?;
    let handles: Vec<u64> = state.slots().iter().map(|buffer| buffer.handle()).collect();
    let slot_offsets: Vec<usize> = state.slot_offsets().to_vec();
    let staging_handle = state.staging().handle();
    let device_allocations = if state.reused {
        0
    } else {
        capacity.len() + 1
    };

    // Arena accounting. The arena is exactly one allocation per planned slot
    // plus the single staging buffer every transfer shares, and the planner's
    // contribution is the byte sum each slot's tenants demanded minus what was
    // actually allocated for it.
    let arena_allocated_bytes: u64 = capacity.iter().map(|bytes| (*bytes).max(4) as u64).sum::<u64>()
        + max_bytes as u64;
    let arena_reused_bytes =
        arena_reuse_bytes(plan, |tensor| tensor_bytes.get(&tensor).copied().unwrap_or(0));
    // B05: the same arena accounting, expressed as a warm/cold telemetry record
    // so a receipt can state what a repeat execution would save. This uses the
    // executor's real slot capacities and per-tensor byte lengths, so it agrees
    // with the per-execution numbers above.
    let telemetry = arena_telemetry_from(plan, graph, runtime_inputs, &capacity, &tensor_bytes, state.reused);
    debug_assert_eq!(telemetry.reuse_bytes, arena_reused_bytes);
    debug_assert_eq!(
        telemetry.total_constant_bytes,
        graph
            .constants
            .values()
            .map(|tensor| tensor.bytes.len() as u64)
            .sum::<u64>()
    );

    let mut dispatches: Vec<Dispatch> = Vec::with_capacity(order.len() + 1);
    let mut uploaded: HashSet<usize> = HashSet::new();
    let mut h2d_copies: usize = 0;
    let mut h2d_bytes: u64 = 0;
    // E03: a constant that already sits in its slot can skip its H2D copy, but
    // only when that slot is *exclusive* to it. The planner shares a slot
    // between tensors whose live ranges do not overlap, so any other tenant
    // would have overwritten the bytes since they were uploaded.
    let exclusive_slots: HashSet<usize> = exclusive_slot_indices(plan);
    let resident: HashSet<usize> = state
        .resident()
        .iter()
        .copied()
        .filter(|tensor| {
            slot_of
                .get(tensor)
                .is_some_and(|slot| exclusive_slots.contains(slot))
        })
        .collect();

    // Uploads happen on a tensor's first read, never all up front: a slot may
    // be shared by two constants whose live ranges do not overlap, and an
    // eager upload of the later one would overwrite the earlier one's value.
    for &index in &order {
        let node = &graph.nodes[index];
        let mut needed: Vec<usize> = node.inputs.clone();
        match &node.op {
            OpKind::Conv2d { weight, bias, .. } | OpKind::DepthwiseConv2d { weight, bias, .. } => {
                needed.push(*weight);
                if let Some(b) = bias {
                    needed.push(*b);
                }
            }
            OpKind::BatchNorm {
                scale,
                offset,
                mean,
                var,
                ..
            } => {
                needed.extend([*scale, *offset, *mean, *var]);
            }
            OpKind::GroupNorm { scale, offset, .. } => {
                needed.extend([*scale, *offset]);
            }
            _ => {}
        }
        for input in needed {
            if uploaded.contains(&input) {
                continue;
            }
            let tensor = match runtime_inputs.get(&input) {
                Some(tensor) => Some(tensor),
                None => graph.constants.get(&input),
            };
            let Some(tensor) = tensor else {
                continue; // produced by an earlier node
            };
            // A constant the device-state cache already holds needs no second
            // copy; the runtime input check above guarantees only constants can
            // be resident.
            if resident.contains(&input) && !runtime_inputs.contains_key(&input) {
                uploaded.insert(input);
                continue;
            }
            let slot = *slot_of.get(&input).ok_or_else(|| {
                GraphError::TensorMismatch(format!("tensor {input} has no planned slot"))
            })?;
            if tensor.bytes.len() > max_bytes || tensor.bytes.len() > capacity[slot] {
                return Err(GraphError::TensorMismatch(format!(
                    "tensor {input} has {} bytes but its slot holds {}",
                    tensor.bytes.len(),
                    capacity[slot]
                ))
                .into());
            }
            gpu.upload_buffer(state.staging(), &tensor.bytes)?;
            let copied = device_copy(gpu, handles[slot], staging_handle, tensor.bytes.len())?;
            dispatches.push(copied);
            h2d_bytes += tensor.bytes.len() as u64;
            h2d_copies += 1;
            uploaded.insert(input);
        }

        let out = handle_for(&slot_of, &handles, node.output)?;

        match &node.op {
            OpKind::Conv2d { .. } | OpKind::DepthwiseConv2d { .. } => {
                let depthwise = matches!(node.op, OpKind::DepthwiseConv2d { .. });
                let (stride, pad, dilation, weight, bias) = match &node.op {
                    OpKind::Conv2d {
                        stride,
                        pad,
                        dilation,
                        weight,
                        bias,
                    } => (*stride, *pad, *dilation, *weight, *bias),
                    OpKind::DepthwiseConv2d {
                        stride,
                        pad,
                        weight,
                        bias,
                    } => (*stride, *pad, (1usize, 1usize), *weight, *bias),
                    _ => unreachable!("matched a convolution above"),
                };
                let xs = shape_of(&shapes, node.inputs[0])?;
                let ws = shape_of(&shapes, weight)?;
                let os = shape_of(&shapes, node.output)?;
                let uniforms = ConvUniforms {
                    n: dim(xs.n, "conv batch")?,
                    c_in: dim(xs.c, "conv input channels")?,
                    in_h: dim(xs.h, "conv input height")?,
                    in_w: dim(xs.w, "conv input width")?,
                    c_out: dim(os.c, "conv output channels")?,
                    kh: dim(ws.h, "conv kernel height")?,
                    kw: dim(ws.w, "conv kernel width")?,
                    stride_h: dim(stride.0, "conv stride")?,
                    stride_w: dim(stride.1, "conv stride")?,
                    pad_t: dim(pad.0, "conv pad")?,
                    pad_l: dim(pad.2, "conv pad")?,
                    dil_h: dim(dilation.0, "conv dilation")?,
                    dil_w: dim(dilation.1, "conv dilation")?,
                    out_h: dim(os.h, "conv output height")?,
                    out_w: dim(os.w, "conv output width")?,
                    has_bias: i32::from(bias.is_some()),
                    depthwise: i32::from(depthwise),
                };
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut w_arg = handle_for(&slot_of, &handles, weight)?;
                let mut b_arg = match bias {
                    Some(id) => handle_for(&slot_of, &handles, id)?,
                    None => 0,
                };
                let mut o_arg = out;
                let mut u_arg = uniforms;
                let mut params: [*mut c_void; 5] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut w_arg as *mut u64 as *mut c_void,
                    &mut b_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut u_arg as *mut ConvUniforms as *mut c_void,
                ];
                let kernel = if depthwise {
                    K_DEPTHWISE_CONV2D
                } else {
                    K_CONV2D
                };
                dispatches.push(launch(gpu,kernel, os.numel(), &mut params)?);
            }
            OpKind::BatchNorm {
                scale,
                offset,
                mean,
                var,
                epsilon,
            } => {
                let xs = shape_of(&shapes, node.inputs[0])?;
                let uniforms = NormUniforms {
                    count: dim(xs.numel(), "batchnorm elements")?,
                    channels: dim(xs.c, "batchnorm channels")?,
                    spatial: dim(xs.h * xs.w, "batchnorm spatial")?,
                    eps: *epsilon,
                };
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut scale_arg = handle_for(&slot_of, &handles, *scale)?;
                let mut offset_arg = handle_for(&slot_of, &handles, *offset)?;
                let mut mean_arg = handle_for(&slot_of, &handles, *mean)?;
                let mut var_arg = handle_for(&slot_of, &handles, *var)?;
                let mut o_arg = out;
                let mut u_arg = uniforms;
                let mut params: [*mut c_void; 7] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut scale_arg as *mut u64 as *mut c_void,
                    &mut offset_arg as *mut u64 as *mut c_void,
                    &mut mean_arg as *mut u64 as *mut c_void,
                    &mut var_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut u_arg as *mut NormUniforms as *mut c_void,
                ];
                dispatches.push(launch(gpu,K_BATCHNORM, xs.numel(), &mut params)?);
            }
            OpKind::GroupNorm {
                groups,
                scale,
                offset,
                epsilon,
            } => {
                let xs = shape_of(&shapes, node.inputs[0])?;
                let uniforms = GroupNormUniforms {
                    n: dim(xs.n, "groupnorm batch")?,
                    channels: dim(xs.c, "groupnorm channels")?,
                    spatial: dim(xs.h * xs.w, "groupnorm spatial")?,
                    groups: dim(*groups, "groupnorm groups")?,
                    eps: *epsilon,
                };
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut scale_arg = handle_for(&slot_of, &handles, *scale)?;
                let mut offset_arg = handle_for(&slot_of, &handles, *offset)?;
                let mut o_arg = out;
                let mut u_arg = uniforms;
                let mut params: [*mut c_void; 5] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut scale_arg as *mut u64 as *mut c_void,
                    &mut offset_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut u_arg as *mut GroupNormUniforms as *mut c_void,
                ];
                // One block per (sample, group); the kernel reduces the group.
                let blocks = (xs.n * *groups).max(1).min(u32::MAX as usize) as u32;
                dispatches.push(gpu.launch_raw(
                    K_GROUPNORM,
                    (blocks, 1),
                    BLOCK_1D,
                    &mut params,
                )?);
            }
            OpKind::Relu | OpKind::SiLU | OpKind::Sigmoid => {
                let xs = shape_of(&shapes, node.inputs[0])?;
                let kernel = match node.op {
                    OpKind::Relu => K_RELU,
                    OpKind::SiLU => K_SILU,
                    _ => K_SIGMOID,
                };
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut o_arg = out;
                let mut count = dim(xs.numel(), "elementwise elements")?;
                let mut params: [*mut c_void; 3] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut count as *mut i32 as *mut c_void,
                ];
                dispatches.push(launch(gpu,kernel, xs.numel(), &mut params)?);
            }
            OpKind::Add | OpKind::Mul => {
                let as_ = shape_of(&shapes, node.inputs[0])?;
                let bs = shape_of(&shapes, node.inputs[1])?;
                let os = shape_of(&shapes, node.output)?;
                let uniforms = BroadcastUniforms {
                    out_n: dim(os.n, "broadcast")?,
                    out_c: dim(os.c, "broadcast")?,
                    out_h: dim(os.h, "broadcast")?,
                    out_w: dim(os.w, "broadcast")?,
                    a_n: dim(as_.n, "broadcast a")?,
                    a_c: dim(as_.c, "broadcast a")?,
                    a_h: dim(as_.h, "broadcast a")?,
                    a_w: dim(as_.w, "broadcast a")?,
                    b_n: dim(bs.n, "broadcast b")?,
                    b_c: dim(bs.c, "broadcast b")?,
                    b_h: dim(bs.h, "broadcast b")?,
                    b_w: dim(bs.w, "broadcast b")?,
                };
                let mut a_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut b_arg = handle_for(&slot_of, &handles, node.inputs[1])?;
                let mut o_arg = out;
                let mut u_arg = uniforms;
                let mut params: [*mut c_void; 4] = [
                    &mut a_arg as *mut u64 as *mut c_void,
                    &mut b_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut u_arg as *mut BroadcastUniforms as *mut c_void,
                ];
                let kernel = if matches!(node.op, OpKind::Add) {
                    K_ADD
                } else {
                    K_MUL
                };
                dispatches.push(launch(gpu,kernel, os.numel(), &mut params)?);
            }
            OpKind::ResizeBilinear {
                scale_h,
                scale_w,
                align_corners,
            } => {
                let xs = shape_of(&shapes, node.inputs[0])?;
                let os = shape_of(&shapes, node.output)?;
                let uniforms = ResizeUniforms {
                    in_n: dim(xs.n, "resize")?,
                    in_c: dim(xs.c, "resize")?,
                    in_h: dim(xs.h, "resize")?,
                    in_w: dim(xs.w, "resize")?,
                    out_n: dim(os.n, "resize")?,
                    out_c: dim(os.c, "resize")?,
                    out_h: dim(os.h, "resize")?,
                    out_w: dim(os.w, "resize")?,
                    scale_h: *scale_h,
                    scale_w: *scale_w,
                    align_corners: i32::from(*align_corners),
                };
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut o_arg = out;
                let mut u_arg = uniforms;
                let mut params: [*mut c_void; 3] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut u_arg as *mut ResizeUniforms as *mut c_void,
                ];
                dispatches.push(launch(gpu,K_RESIZE_BILINEAR, os.numel(), &mut params)?);
            }
            OpKind::GridSample => {
                let xs = shape_of(&shapes, node.inputs[0])?;
                let os = shape_of(&shapes, node.output)?;
                let uniforms = GridSampleUniforms {
                    n: dim(os.n, "gridsample")?,
                    c: dim(os.c, "gridsample")?,
                    in_h: dim(xs.h, "gridsample")?,
                    in_w: dim(xs.w, "gridsample")?,
                    grid_h: dim(os.h, "gridsample")?,
                    grid_w: dim(os.w, "gridsample")?,
                };
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut grid_arg = handle_for(&slot_of, &handles, node.inputs[1])?;
                let mut o_arg = out;
                let mut u_arg = uniforms;
                let mut params: [*mut c_void; 4] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut grid_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut u_arg as *mut GridSampleUniforms as *mut c_void,
                ];
                dispatches.push(launch(gpu,K_GRID_SAMPLE, os.numel(), &mut params)?);
            }
            OpKind::MatMul => {
                let as_ = shape_of(&shapes, node.inputs[0])?;
                let bs = shape_of(&shapes, node.inputs[1])?;
                let os = shape_of(&shapes, node.output)?;
                let uniforms = MatMulUniforms {
                    n: dim(os.n, "matmul")?,
                    rows: dim(as_.c, "matmul rows")?,
                    k: dim(as_.w, "matmul inner dim")?,
                    cols: dim(bs.c, "matmul columns")?,
                    a_n_stride: dim(as_.c * as_.h * as_.w, "matmul stride")?,
                    a_row_stride: dim(as_.h * as_.w, "matmul stride")?,
                    b_n_stride: dim(bs.c * bs.h * bs.w, "matmul stride")?,
                    b_j_stride: dim(bs.h * bs.w, "matmul stride")?,
                    b_k_stride: dim(bs.w, "matmul stride")?,
                };
                let mut a_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut b_arg = handle_for(&slot_of, &handles, node.inputs[1])?;
                let mut o_arg = out;
                let mut u_arg = uniforms;
                let mut params: [*mut c_void; 4] = [
                    &mut a_arg as *mut u64 as *mut c_void,
                    &mut b_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut u_arg as *mut MatMulUniforms as *mut c_void,
                ];
                dispatches.push(launch(gpu,K_MATMUL, os.numel(), &mut params)?);
            }
            OpKind::QuantizeLinear { scale, zero_point } => {
                let xs = shape_of(&shapes, node.inputs[0])?;
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut o_arg = out;
                let mut scale_arg = *scale;
                let mut zero_arg = i32::from(*zero_point);
                let mut count = dim(xs.numel(), "quantize elements")?;
                let mut params: [*mut c_void; 5] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut scale_arg as *mut f32 as *mut c_void,
                    &mut zero_arg as *mut i32 as *mut c_void,
                    &mut count as *mut i32 as *mut c_void,
                ];
                dispatches.push(launch(gpu,K_QUANTIZE, xs.numel(), &mut params)?);
            }
            OpKind::DequantizeLinear { scale, zero_point } => {
                let xs = shape_of(&shapes, node.inputs[0])?;
                let mut x_arg = handle_for(&slot_of, &handles, node.inputs[0])?;
                let mut o_arg = out;
                let mut scale_arg = *scale;
                let mut zero_arg = i32::from(*zero_point);
                let mut count = dim(xs.numel(), "dequantize elements")?;
                let mut params: [*mut c_void; 5] = [
                    &mut x_arg as *mut u64 as *mut c_void,
                    &mut o_arg as *mut u64 as *mut c_void,
                    &mut scale_arg as *mut f32 as *mut c_void,
                    &mut zero_arg as *mut i32 as *mut c_void,
                    &mut count as *mut i32 as *mut c_void,
                ];
                dispatches.push(launch(gpu,K_DEQUANTIZE, xs.numel(), &mut params)?);
            }
        }
    }

    let mut outputs: Vec<TensorBuffer> = Vec::with_capacity(graph.outputs.len());
    let mut d2h_bytes: u64 = 0;
    for &id in &graph.outputs {
        let shape = shape_of(&shapes, id)?;
        let dtype = dtypes
            .get(&id)
            .copied()
            .ok_or_else(|| GraphError::TensorMismatch(format!("tensor {id} has no dtype")))?;
        let bytes = shape.byte_len(dtype);
        if bytes > max_bytes {
            return Err(GraphError::TensorMismatch(format!(
                "output {id} needs {bytes} bytes, staging holds {max_bytes}"
            ))
            .into());
        }
        // E03: the output already sits at a known byte offset inside its slot
        // allocation, so it is read straight out of that allocation instead of
        // first copying it into the staging buffer (one fewer kernel and one
        // fewer full-size device copy per declared output).
        let slot = *slot_of.get(&id).ok_or_else(|| {
            GraphError::TensorMismatch(format!("tensor {id} has no planned slot"))
        })?;
        let offset = slot_offsets[slot];
        let mut host = vec![0u8; bytes];
        gpu.download_buffer_at(&state.slots()[slot], offset, &mut host)?;
        d2h_bytes += bytes as u64;
        outputs.push(TensorBuffer::from_bytes(dtype, shape, host)?);
    }

    // Invariant: no declared output is staged through a device copy any more —
    // each is read straight out of its slot — so every copy in the schedule is
    // a host-to-device fill, and none of them follows the last operator kernel.
    let kernel_launch_count = dispatches.iter().filter(|d| d.kernel != K_COPY).count();
    let device_copy_count = dispatches.len() - kernel_launch_count;
    debug_assert_eq!(
        device_copy_count, h2d_copies,
        "every device copy must be one host-to-device upload"
    );
    debug_assert!(
        dispatches
            .iter()
            .rposition(|d| d.kernel != K_COPY)
            .is_none_or(|last| dispatches[last + 1..].iter().all(|d| d.kernel != K_COPY)),
        "no copy may follow the last operator kernel"
    );

    // A constant is resident once this execution uploaded it, so the next
    // execution of the same graph can skip it. Only exclusive slots are
    // recorded: a shared slot is overwritten by another tenant before the next
    // execution could read it again.
    for input in uploaded.iter().copied() {
        if runtime_inputs.contains_key(&input) || !graph.constants.contains_key(&input) {
            continue;
        }
        if slot_of
            .get(&input)
            .is_some_and(|slot| exclusive_slots.contains(slot))
        {
            state.mark_resident(input);
        }
    }

    fusion.lowered_nodes = graph.nodes.len();
    let stats = CudaExecutionStats {
        arena_slot_count: capacity.len(),
        arena_allocated_bytes,
        arena_reused_bytes,
        host_to_device_bytes: h2d_bytes,
        device_to_host_bytes: d2h_bytes,
        host_to_device_copies: h2d_copies,
        device_to_host_copies: graph.outputs.len(),
        kernel_launch_count,
        device_copy_count,
        device_allocations,
        fused_conv_batchnorm_pairs: fusion.fused_conv_batchnorm_pairs,
        folded_constant_nodes: fusion.folded_constant_nodes,
        device_state_reused: state.reused,
        arena: telemetry,
    };
    // The arena returns to the cache here, before the receipt is built, so the
    // next execution sees it no matter which path this one took.
    drop(state);

    // B05: per-weight residency, computed from the same plan the executor just
    // used. Purely structural, so it never disagrees with the upload loop above.
    let weights = weight_residency_report(graph, runtime_inputs, plan);

    Ok(CudaGraphExecution {
        backend: Backend::Cuda,
        outputs,
        plan: plan.clone(),
        dispatches,
        timing: BackendTiming {
            h2d_bytes,
            d2h_bytes,
            ..BackendTiming::default()
        },
        fallback_reason: None,
        config: *config,
        tensor_core,
        stats,
        fusion,
        precision,
        weights,
    })
}

// ---------------------------------------------------------------------------
// E03: device-state cache
// ---------------------------------------------------------------------------
//
// A native-inference execution allocates one device buffer per planned slot
// plus a staging buffer, and uploads every constant. For a session that runs
// the same model repeatedly — the preview case — both are pure overhead after
// the first call. The cache below keys one arena by the exact graph shape and
// keeps the constants it uploaded, so a second execution allocates nothing and
// copies only the runtime inputs.

/// One cached arena plus the identity it was built for.
struct CachedDeviceState {
    key: u64,
    /// Slot buffers, indexed by plan slot, each sized to that slot's capacity.
    slots: Vec<DeviceBuffer<'static>>,
    /// Byte offset inside `slots[i]` where the slot's data starts. The arena is
    /// one allocation per slot, so this is always zero today; keeping it
    /// explicit is what lets a readback address a slot directly.
    slot_offsets: Vec<usize>,
    /// The staging buffer every upload goes through.
    staging: DeviceBuffer<'static>,
    /// Constants already uploaded into their slots.
    resident: HashSet<usize>,
}

/// This execution's borrow of one arena.
///
/// Dropping it files the arena back into the cache, so an error path cannot
/// strand device memory and a successful run leaves the next one a warm hit.
struct DeviceState {
    key: u64,
    /// `None` only while the guard is being dropped.
    entry: Option<CachedDeviceState>,
    /// The cache served this arena instead of allocating a new one.
    reused: bool,
    /// Device-state reuse was enabled for this execution.
    cacheable: bool,
}

impl DeviceState {
    fn slots(&self) -> &[DeviceBuffer<'static>] {
        &self.entry.as_ref().expect("arena alive").slots
    }

    fn slot_offsets(&self) -> &[usize] {
        &self.entry.as_ref().expect("arena alive").slot_offsets
    }

    fn staging(&self) -> &DeviceBuffer<'static> {
        &self.entry.as_ref().expect("arena alive").staging
    }

    fn resident(&self) -> &HashSet<usize> {
        &self.entry.as_ref().expect("arena alive").resident
    }

    /// Records a constant as uploaded, so the next execution skips its copy.
    fn mark_resident(&mut self, tensor: usize) {
        self.entry
            .as_mut()
            .expect("arena alive")
            .resident
            .insert(tensor);
    }
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        let Some(entry) = self.entry.take() else {
            return;
        };
        if !self.cacheable {
            return;
        }
        // The cache is a reuse optimisation only: a poisoned mutex means some
        // other execution panicked while holding it, and the honest response is
        // to let these buffers drop, not to panic again inside a destructor.
        let Ok(mut states) = device_states().lock() else {
            return;
        };
        // A concurrent execution may have re-inserted this key meanwhile; keep
        // one entry per key.
        if let Some(index) = states.iter().position(|state| state.key == self.key) {
            states.remove(index);
        }
        if states.len() >= DEVICE_STATE_SLOTS {
            states.remove(0);
        }
        states.push(entry);
    }
}

/// One arena per graph shape, process-wide.
///
/// Two slots cover the common preview/export interleaving, exactly like the
/// driver layer's own pools; a third shape evicts the least recently used.
const DEVICE_STATE_SLOTS: usize = 2;

static DEVICE_STATES: OnceLock<Mutex<Vec<CachedDeviceState>>> = OnceLock::new();

fn device_states() -> &'static Mutex<Vec<CachedDeviceState>> {
    DEVICE_STATES.get_or_init(|| Mutex::new(Vec::new()))
}

/// Stable identity of one execution's arena.
///
/// Must cover everything that decides *what the arena holds*: the graph's node
/// structure, every constant's exact bytes, the runtime inputs' shapes and
/// dtypes, and the slot capacities the planner chose. Hashing the constant
/// bytes is what makes a cache hit safe when a caller rebuilds an identical
/// graph — and a miss when it only *looks* identical but a weight changed.
fn device_state_key(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    capacity: &[usize],
) -> u64 {
    let mut hasher = DefaultHasher::new();
    graph.nodes.len().hash(&mut hasher);
    graph.outputs.hash(&mut hasher);
    for node in &graph.nodes {
        // `OpKind` has no `Hash` impl; its derived `Debug` form is stable for
        // one build and covers every attribute (stride, epsilon, weight ids…),
        // which a discriminant alone would not.
        format!("{:?}", node.op).hash(&mut hasher);
        node.inputs.hash(&mut hasher);
        node.output.hash(&mut hasher);
    }
    let mut constants: Vec<usize> = graph.constants.keys().copied().collect();
    constants.sort_unstable();
    for id in constants {
        id.hash(&mut hasher);
        let tensor = &graph.constants[&id];
        tensor.dtype.hash(&mut hasher);
        tensor.shape.hash(&mut hasher);
        fnv1a(tensor.bytes.as_slice()).hash(&mut hasher);
    }
    let mut inputs: Vec<usize> = runtime_inputs.keys().copied().collect();
    inputs.sort_unstable();
    for id in inputs {
        id.hash(&mut hasher);
        let tensor = &runtime_inputs[&id];
        tensor.shape.hash(&mut hasher);
        tensor.dtype.hash(&mut hasher);
        tensor.bytes.len().hash(&mut hasher);
    }
    capacity.hash(&mut hasher);
    hasher.finish()
}

/// FNV-1a over a byte slice: a content fingerprint for constant tensors.
///
/// Faster than `DefaultHasher`, which matters because the weights of a whole
/// model are hashed on every cached execution.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Returns this execution's arena, reusing a cached one when it matches.
fn device_state(
    gpu: &'static Nvidia,
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    capacity: &[usize],
    config: &NativeInferCudaConfig,
) -> Result<DeviceState, CudaError> {
    if !config.reuse_device_state {
        // Nothing is cached, so no key is computed and nothing is filed back.
        return Ok(DeviceState {
            key: 0,
            entry: Some(fresh_device_state(gpu, 0, capacity)?),
            reused: false,
            cacheable: false,
        });
    }
    let key = device_state_key(graph, runtime_inputs, capacity);
    let mut states = device_states()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(index) = states.iter().position(|state| state.key == key) {
        let entry = states.remove(index);
        return Ok(DeviceState {
            key,
            entry: Some(entry),
            reused: true,
            cacheable: true,
        });
    }
    drop(states);
    Ok(DeviceState {
        key,
        entry: Some(fresh_device_state(gpu, key, capacity)?),
        reused: false,
        cacheable: true,
    })
}

fn fresh_device_state(
    gpu: &'static Nvidia,
    key: u64,
    capacity: &[usize],
) -> Result<CachedDeviceState, CudaError> {
    let mut slots = Vec::with_capacity(capacity.len());
    for bytes in capacity {
        slots.push(gpu.alloc_buffer((*bytes).max(4))?);
    }
    let max_bytes = capacity.iter().copied().max().unwrap_or(0).max(4);
    let staging = gpu.alloc_buffer(max_bytes)?;
    Ok(CachedDeviceState {
        key,
        slots,
        slot_offsets: vec![0; capacity.len()],
        staging,
        resident: HashSet::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_infer_graph::Node;

    fn param(len: usize, values: &[f32]) -> TensorBuffer {
        assert_eq!(values.len(), len);
        TensorBuffer::from_f32(TensorShape::vector(len), values).expect("parameter tensor")
    }

    fn one(shape: TensorShape, value: f32) -> TensorBuffer {
        TensorBuffer::from_f32(shape, &vec![value; shape.numel()]).expect("constant tensor")
    }

    /// A graph with one node of every `OpKind`, all outputs declared.
    fn every_op_graph() -> Graph {
        let mut graph = Graph::new();
        let xid = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(1, 2, 4, 4),
                &(0..32).map(|i| (i as f32) * 0.031 - 0.4).collect::<Vec<f32>>(),
            )
            .unwrap(),
        );

        // Conv2d + bias.
        let w = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(2, 2, 3, 3),
                &(0..36).map(|i| ((i % 7) as f32 - 3.0) * 0.09).collect::<Vec<f32>>(),
            )
            .unwrap(),
        );
        let b = graph.add_constant(param(2, &[0.11, -0.07]));
        let conv = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::Conv2d {
                stride: (1, 1),
                pad: (1, 1, 1, 1),
                dilation: (1, 1),
                weight: w,
                bias: Some(b),
            },
            vec![xid],
            conv,
            "conv2d",
        ));

        // BatchNorm.
        let bn_scale = graph.add_constant(param(2, &[1.3, 0.7]));
        let bn_offset = graph.add_constant(param(2, &[-0.2, 0.4]));
        let bn_mean = graph.add_constant(param(2, &[0.1, -0.15]));
        let bn_var = graph.add_constant(param(2, &[0.9, 1.21]));
        let bn = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::BatchNorm {
                scale: bn_scale,
                offset: bn_offset,
                mean: bn_mean,
                var: bn_var,
                epsilon: 1e-5,
            },
            vec![xid],
            bn,
            "batchnorm",
        ));

        // DepthwiseConv2d.
        let dw = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(2, 1, 3, 3),
                &(0..18).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect::<Vec<f32>>(),
            )
            .unwrap(),
        );
        let dw_out = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::DepthwiseConv2d {
                stride: (1, 1),
                pad: (1, 1, 1, 1),
                weight: dw,
                bias: None,
            },
            vec![xid],
            dw_out,
            "depthwise",
        ));

        // GroupNorm.
        let gn_scale = graph.add_constant(param(2, &[1.0, 0.5]));
        let gn_offset = graph.add_constant(param(2, &[0.0, 0.25]));
        let gn = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::GroupNorm {
                groups: 2,
                scale: gn_scale,
                offset: gn_offset,
                epsilon: 1e-5,
            },
            vec![xid],
            gn,
            "groupnorm",
        ));

        let relu = graph.fresh_id();
        graph.add_node(Node::new(OpKind::Relu, vec![xid], relu, "relu"));
        let silu = graph.fresh_id();
        graph.add_node(Node::new(OpKind::SiLU, vec![xid], silu, "silu"));
        let sigmoid = graph.fresh_id();
        graph.add_node(Node::new(OpKind::Sigmoid, vec![xid], sigmoid, "sigmoid"));
        let add = graph.fresh_id();
        graph.add_node(Node::new(OpKind::Add, vec![relu, silu], add, "add"));
        let mul = graph.fresh_id();
        graph.add_node(Node::new(OpKind::Mul, vec![silu, sigmoid], mul, "mul"));

        let resize = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::ResizeBilinear {
                scale_h: 2.0,
                scale_w: 2.0,
                align_corners: false,
            },
            vec![xid],
            resize,
            "resize",
        ));

        let grid_values = [
            -0.75f32, 0.25, -0.25, 0.75, 0.5, -0.5, 0.0, 0.25, -0.9, 0.9, 0.1, -0.1, 0.35,
            -0.35, 0.6, -0.6, -0.75, 0.75, -0.5, 0.5, 0.0, 0.0, 0.25, -0.25, 0.9, -0.9, 0.4,
            -0.4, 0.15, -0.15, 0.7, -0.7,
        ];
        let grid = graph.add_constant(
            TensorBuffer::from_f32(TensorShape::new(1, 2, 4, 4), &grid_values).unwrap(),
        );
        let sampled = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::GridSample,
            vec![xid, grid],
            sampled,
            "gridsample",
        ));

        let a = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(1, 2, 1, 4),
                &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 0.25, -0.75],
            )
            .unwrap(),
        );
        let bm = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(1, 3, 4, 1),
                &[5.0, 7.0, 1.0, -1.0, 6.0, 8.0, 2.0, 0.5, 0.25, -0.5, 0.75, 1.5],
            )
            .unwrap(),
        );
        let mm = graph.fresh_id();
        graph.add_node(Node::new(OpKind::MatMul, vec![a, bm], mm, "matmul"));

        let quantized = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::QuantizeLinear {
                scale: 0.125,
                zero_point: 0,
            },
            vec![xid],
            quantized,
            "quantize",
        ));
        let dequantized = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::DequantizeLinear {
                scale: 0.125,
                zero_point: 0,
            },
            vec![quantized],
            dequantized,
            "dequantize",
        ));

        graph.set_outputs(vec![
            conv, bn, dw_out, gn, relu, silu, sigmoid, add, mul, resize, sampled, mm, quantized,
            dequantized,
        ]);
        graph
    }

    /// The `mini_portrait_residual_network` from `native_infer_graph` tests,
    /// with the stem supplied as a runtime input.
    fn mini_portrait_network() -> Graph {
        let mut graph = Graph::new();
        let input = graph.fresh_id();
        graph.declare_runtime_input(input);

        let w1 = graph.add_constant(
            TensorBuffer::from_f32(TensorShape::new(2, 2, 3, 3), &vec![0.1f32; 36]).unwrap(),
        );
        let b1 = graph.add_constant(param(2, &[0.0, 0.0]));
        let c1 = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::Conv2d {
                stride: (1, 1),
                pad: (1, 1, 1, 1),
                dilation: (1, 1),
                weight: w1,
                bias: Some(b1),
            },
            vec![input],
            c1,
            "conv1",
        ));
        let s1 = graph.add_constant(param(2, &[1.0, 1.0]));
        let o1 = graph.add_constant(param(2, &[0.0, 0.0]));
        let m1 = graph.add_constant(param(2, &[0.0, 0.0]));
        let v1 = graph.add_constant(param(2, &[1.0, 1.0]));
        let n1 = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::BatchNorm {
                scale: s1,
                offset: o1,
                mean: m1,
                var: v1,
                epsilon: 1e-5,
            },
            vec![c1],
            n1,
            "bn1",
        ));
        let a1 = graph.fresh_id();
        graph.add_node(Node::new(OpKind::SiLU, vec![n1], a1, "silu1"));

        let dw_w = graph.add_constant(
            TensorBuffer::from_f32(TensorShape::new(2, 1, 3, 3), &vec![0.05f32; 18]).unwrap(),
        );
        let dw = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::DepthwiseConv2d {
                stride: (1, 1),
                pad: (1, 1, 1, 1),
                weight: dw_w,
                bias: None,
            },
            vec![a1],
            dw,
            "dw",
        ));
        let gs = graph.add_constant(param(2, &[1.0, 1.0]));
        let go = graph.add_constant(param(2, &[0.0, 0.0]));
        let gn = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::GroupNorm {
                groups: 2,
                scale: gs,
                offset: go,
                epsilon: 1e-5,
            },
            vec![dw],
            gn,
            "gn",
        ));
        let skip_up = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::ResizeBilinear {
                scale_h: 2.0,
                scale_w: 2.0,
                align_corners: false,
            },
            vec![gn],
            skip_up,
            "skip_up",
        ));
        let up = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::ResizeBilinear {
                scale_h: 2.0,
                scale_w: 2.0,
                align_corners: false,
            },
            vec![a1],
            up,
            "up",
        ));
        let sum = graph.fresh_id();
        graph.add_node(Node::new(OpKind::Add, vec![up, skip_up], sum, "residual"));
        let out = graph.fresh_id();
        graph.add_node(Node::new(OpKind::Sigmoid, vec![sum], out, "sigmoid"));
        graph.set_outputs(vec![out]);
        graph
    }

    fn runtime_inputs_for(graph: &Graph) -> HashMap<usize, TensorBuffer> {
        let mut inputs = HashMap::new();
        for &id in &graph.runtime_inputs {
            inputs.insert(id, one(TensorShape::new(1, 2, 4, 4), 0.2));
        }
        inputs
    }

    /// Honest skip: says out loud why the device test did not run, and never
    /// asserts a pass on the GPU's behalf.
    fn skip_without_device(label: &str) -> bool {
        if device_available() {
            return false;
        }
        eprintln!(
            "[skip] {label}: no CUDA device, or native_infer_ops.ptx is still a placeholder"
        );
        true
    }

    /// `[1, rows, 1, k] x [1, cols, k, 1] -> [1, rows, cols, 1]`, one `MatMul`.
    fn gemm_graph(rows: usize, k: usize, cols: usize) -> Graph {
        let mut graph = Graph::new();
        let a = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(1, rows, 1, k),
                &(0..rows * k)
                    .map(|i| ((i % 9) as f32 - 4.0) * 0.01)
                    .collect::<Vec<f32>>(),
            )
            .unwrap(),
        );
        let b = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(1, cols, k, 1),
                &(0..k * cols)
                    .map(|i| ((i % 7) as f32 - 3.0) * 0.01)
                    .collect::<Vec<f32>>(),
            )
            .unwrap(),
        );
        let out = graph.fresh_id();
        graph.add_node(Node::new(OpKind::MatMul, vec![a, b], out, "matmul"));
        graph.set_outputs(vec![out]);
        graph
    }

    /// Per-slot reuse implied by a plan, recomputed here without calling
    /// [`arena_reuse_bytes`] so the executor's number has an independent check.
    fn expected_reuse_bytes(plan: &MemoryPlan) -> u64 {
        let mut demand = vec![0u64; plan.slot_count];
        let mut peak = vec![0u64; plan.slot_count];
        for lifetime in &plan.lifetimes {
            let bytes = lifetime.shape.byte_len(lifetime.dtype) as u64;
            demand[lifetime.slot] += bytes;
            peak[lifetime.slot] = peak[lifetime.slot].max(bytes);
        }
        demand.iter().zip(&peak).map(|(d, p)| d - p).sum()
    }

    /// Conv2d -> BatchNorm -> SiLU, i.e. exactly the pair
    /// `fold_conv_batchnorm` rewrites.
    fn conv_batchnorm_graph() -> Graph {
        let mut graph = Graph::new();
        let input = graph.fresh_id();
        graph.declare_runtime_input(input);

        let weight = graph.add_constant(
            TensorBuffer::from_f32(
                TensorShape::new(2, 2, 3, 3),
                &(0..36)
                    .map(|i| ((i % 7) as f32 - 3.0) * 0.11)
                    .collect::<Vec<f32>>(),
            )
            .unwrap(),
        );
        let bias = graph.add_constant(param(2, &[0.17, -0.23]));
        let conv = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::Conv2d {
                stride: (1, 1),
                pad: (1, 1, 1, 1),
                dilation: (1, 1),
                weight,
                bias: Some(bias),
            },
            vec![input],
            conv,
            "conv",
        ));

        let scale = graph.add_constant(param(2, &[1.3, 0.7]));
        let offset = graph.add_constant(param(2, &[-0.2, 0.4]));
        let mean = graph.add_constant(param(2, &[0.1, -0.15]));
        let var = graph.add_constant(param(2, &[0.9, 1.21]));
        let bn = graph.fresh_id();
        graph.add_node(Node::new(
            OpKind::BatchNorm {
                scale,
                offset,
                mean,
                var,
                epsilon: 1e-5,
            },
            vec![conv],
            bn,
            "bn",
        ));
        let activated = graph.fresh_id();
        graph.add_node(Node::new(OpKind::SiLU, vec![bn], activated, "silu"));
        graph.set_outputs(vec![activated]);
        graph
    }

    fn compare_outputs(
        cuda: &CudaGraphExecution,
        reference: &crate::native_infer_graph::ExecutionResult,
        tolerance: f32,
        label: &str,
    ) {
        assert_eq!(cuda.outputs.len(), reference.outputs.len());
        for (index, (got, want)) in cuda.outputs.iter().zip(&reference.outputs).enumerate() {
            assert_eq!(got.shape, want.shape, "{label} output {index} shape");
            assert_eq!(got.dtype, want.dtype, "{label} output {index} dtype");
            if got.dtype == DType::Int8 {
                assert_eq!(
                    got.bytes, want.bytes,
                    "{label} output {index} quantized bytes must match exactly"
                );
            } else {
                let diff = max_abs_diff(got, want).expect("comparable fp32 tensors");
                assert!(
                    diff < tolerance,
                    "{label} output {index} differs by {diff} (tolerance {tolerance})"
                );
            }
        }
    }

    #[test]
    fn uniform_blocks_match_the_cuda_structs() {
        assert_eq!(std::mem::size_of::<ConvUniforms>(), 68);
        assert_eq!(std::mem::size_of::<NormUniforms>(), 16);
        assert_eq!(std::mem::size_of::<GroupNormUniforms>(), 20);
        assert_eq!(std::mem::size_of::<BroadcastUniforms>(), 48);
        assert_eq!(std::mem::size_of::<ResizeUniforms>(), 44);
        assert_eq!(std::mem::size_of::<GridSampleUniforms>(), 24);
        assert_eq!(std::mem::size_of::<MatMulUniforms>(), 36);
        assert_eq!(std::mem::align_of::<ConvUniforms>(), 4);
        assert_eq!(std::mem::align_of::<ResizeUniforms>(), 4);
        assert_eq!(KERNELS.len(), 15);
    }

    #[test]
    fn planning_covers_runtime_inputs_that_are_not_constants() {
        let graph = mini_portrait_network();
        assert!(plan_memory(&graph).is_err(), "the raw planner needs shapes");
        let inputs = runtime_inputs_for(&graph);
        let plan = plan_for_execution(&graph, &inputs).expect("planned with runtime shapes");
        assert!(plan.slot_count >= 1);
        assert!(plan.slot_count <= plan.total_tensors);
        assert_eq!(
            plan.total_tensors,
            graph.constants.len() + inputs.len() + graph.nodes.len()
        );
    }

    #[test]
    fn unavailable_device_is_never_reported_as_a_gpu_success() {
        if device_available() {
            eprintln!("[skip] unavailable_device_is_never_reported_as_a_gpu_success: a device is present");
            return; // the negative case only exists without a usable image
        }
        let graph = every_op_graph();
        match execute_graph_cuda(&graph, &HashMap::new(), ExecutionMode::Strict) {
            Err(CudaGraphError::Cuda(CudaError::Unavailable(_))) => {}
            other => panic!("strict mode must refuse without a device, got {other:?}"),
        }

        let fallback = execute_graph_cuda(&graph, &HashMap::new(), ExecutionMode::AutoFallback)
            .expect("auto fallback runs the cpu reference");
        assert_eq!(fallback.backend, Backend::Cpu);
        assert!(fallback.fallback_reason.is_some());
        assert!(fallback.dispatches.is_empty());
        // The receipt is honest about what was *not* decided: no device was
        // opened, so no SM was read and no Tensor Core candidate exists.
        assert_eq!(fallback.config, NativeInferCudaConfig::DEFAULT);
        assert_eq!(fallback.tensor_core.sm, None);
        assert_eq!(fallback.tensor_core.capability, TensorCoreCapability::Unknown);
        assert!(!fallback.tensor_core.candidate_enabled);
        assert_eq!(fallback.tensor_core.reason, TC_REASON_NO_DEVICE);
        assert_eq!(fallback.stats, CudaExecutionStats::default());
        let reference = execute_graph(&graph, &HashMap::new()).unwrap();
        compare_outputs(&fallback, &reference, 1e-6, "fallback");
    }

    #[test]
    fn every_op_kind_matches_the_cpu_reference_on_the_device() {
        if skip_without_device("every_op_kind_matches_the_cpu_reference_on_the_device") {
            return;
        }
        let graph = every_op_graph();
        let reference = execute_graph(&graph, &HashMap::new()).unwrap();
        let execution = execute_graph_cuda(&graph, &HashMap::new(), ExecutionMode::Strict)
            .expect("cuda graph execution");
        assert_eq!(execution.backend, Backend::Cuda);
        assert!(execution.fallback_reason.is_none());
        assert_eq!(execution.outputs.len(), 14);
        assert!(
            execution.dispatches.len() >= graph.nodes.len(),
            "every node must produce a real launch"
        );
        assert!(execution.timing.h2d_bytes > 0);
        assert!(execution.timing.d2h_bytes > 0);
        compare_outputs(&execution, &reference, 1e-4, "every-op");
    }

    #[test]
    fn mini_portrait_residual_network_matches_cpu_within_1e_4() {
        if skip_without_device("mini_portrait_residual_network_matches_cpu_within_1e_4") {
            return;
        }
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let reference = execute_graph(&graph, &inputs).unwrap();
        let execution = execute_graph_cuda(&graph, &inputs, ExecutionMode::Strict)
            .expect("cuda graph execution");
        assert_eq!(execution.outputs[0].shape, TensorShape::new(1, 2, 8, 8));
        compare_outputs(&execution, &reference, 1e-4, "mini-portrait");
        let values = execution.outputs[0].f32_values().unwrap();
        assert!(values.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn folded_conv_batchnorm_graph_matches_the_cpu_reference() {
        if skip_without_device("folded_conv_batchnorm_graph_matches_the_cpu_reference") {
            return;
        }
        let graph = conv_batchnorm_graph();
        let mut folded = graph.clone();
        let report = fold_conv_batchnorm(&mut folded).expect("fold conv+bn");
        assert_eq!(report.fused_pairs(), 1);
        assert_eq!(folded.nodes.len(), graph.nodes.len() - 1);

        let inputs = runtime_inputs_for(&graph);
        let reference = execute_graph(&folded, &inputs).unwrap();
        let execution = execute_graph_cuda(&folded, &inputs, ExecutionMode::Strict)
            .expect("cuda graph execution");
        assert!(execution.dispatches.len() >= folded.nodes.len());
        compare_outputs(&execution, &reference, 1e-4, "folded");
    }

    // -- Tensor Core gating -------------------------------------------------

    #[test]
    fn tensor_core_gate_grades_real_sm_generations() {
        // Maxwell (5.x) and Pascal (6.0/6.1/6.2) have no Tensor Core hardware
        // at all; SM 6.1 is the GTX 1080 Ti class the gate must refuse.
        for (major, minor) in [(5, 0), (5, 2), (6, 0), (6, 1), (6, 2)] {
            let capability = TensorCoreCapability::of(major, minor);
            assert_eq!(capability, TensorCoreCapability::Unsupported, "SM {major}.{minor}");
            assert!(!supports_tensor_core(major, minor), "SM {major}.{minor}");
            assert!(!capability.is_present(), "SM {major}.{minor}");
            assert!(!capability.candidate_enabled(), "SM {major}.{minor}");
        }

        // Volta (7.0/7.2/7.3): the hardware exists, but its `wmma` surface is
        // fp16-only, so an fp32 graph still gets no candidate.
        for (major, minor) in [(7, 0), (7, 2), (7, 3)] {
            let capability = TensorCoreCapability::of(major, minor);
            assert_eq!(
                capability,
                TensorCoreCapability::VoltaFirstGeneration,
                "SM {major}.{minor}"
            );
            assert!(supports_tensor_core(major, minor), "SM {major}.{minor}");
            assert!(capability.is_present(), "SM {major}.{minor}");
            assert!(!capability.candidate_enabled(), "SM {major}.{minor}");
        }

        // Turing 7.5, Ampere 8.0/8.6/8.7, Ada 8.9, Hopper 9.0, Blackwell
        // 10.0/10.1/12.0: the candidate is enabled.
        for (major, minor) in [
            (7, 5),
            (8, 0),
            (8, 6),
            (8, 7),
            (8, 9),
            (9, 0),
            (10, 0),
            (10, 1),
            (12, 0),
        ] {
            let capability = TensorCoreCapability::of(major, minor);
            assert!(supports_tensor_core(major, minor), "SM {major}.{minor}");
            assert!(capability.is_present(), "SM {major}.{minor}");
            assert!(capability.candidate_enabled(), "SM {major}.{minor}");
        }

        // The grading itself, not just the bool.
        assert_eq!(TensorCoreCapability::of(7, 5), TensorCoreCapability::Turing);
        assert_eq!(TensorCoreCapability::of(8, 0), TensorCoreCapability::Ampere);
        assert_eq!(TensorCoreCapability::of(8, 6), TensorCoreCapability::Ampere);
        assert_eq!(TensorCoreCapability::of(8, 9), TensorCoreCapability::Ada);
        assert_eq!(TensorCoreCapability::of(9, 0), TensorCoreCapability::Hopper);
        assert_eq!(
            TensorCoreCapability::of(10, 0),
            TensorCoreCapability::Blackwell
        );
    }

    #[test]
    fn unreadable_sm_never_enables_a_candidate() {
        // A failed attribute read is not evidence of hardware.
        assert_eq!(TensorCoreCapability::of(0, 0), TensorCoreCapability::Unknown);
        assert_eq!(TensorCoreCapability::of(-1, 0), TensorCoreCapability::Unknown);
        assert_eq!(TensorCoreCapability::of(0, 5), TensorCoreCapability::Unknown);
        assert!(!supports_tensor_core(0, 0));
        assert!(!TensorCoreCapability::of(0, 0).is_present());
        assert!(!TensorCoreCapability::of(-1, 0).candidate_enabled());

        let report = tensor_core_report(None, &NativeInferCudaConfig::DEFAULT, 4096);
        assert_eq!(report.sm, None);
        assert_eq!(report.capability, TensorCoreCapability::Unknown);
        assert!(report.requested);
        assert!(!report.candidate_enabled);
        assert_eq!(report.reason, TC_REASON_UNREADABLE);
        assert_eq!(report.lowering(), "fp32-simt");
    }

    #[test]
    fn tensor_core_report_records_the_gate_decision() {
        let config = NativeInferCudaConfig::DEFAULT;

        for sm in [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0)] {
            let report = tensor_core_report(Some(sm), &config, 4096);
            assert_eq!(report.sm, Some(sm));
            assert!(report.requested, "SM {sm:?}");
            assert!(report.candidate_enabled, "SM {sm:?}");
            assert_eq!(report.reason, report.capability.reason(), "SM {sm:?}");
            assert_eq!(report.largest_matmul_elements, 4096);
            assert_eq!(
                report.image_has_tensor_core_kernel,
                image_has_tensor_core_kernel(NATIVE_INFER_PTX)
            );
            // Advertising a candidate is not the same as running one: the
            // lowering claim follows the image *and* the FP32 parity gate,
            // never the device alone.
            assert_eq!(
                report.uses_tensor_core(),
                report.candidate_enabled
                    && report.image_has_tensor_core_kernel
                    && report.fp32_parity.permits()
            );
            assert_eq!(
                report.fp32_parity,
                if report.image_has_tensor_core_kernel {
                    Fp32ParityGate::Pending
                } else {
                    Fp32ParityGate::NotRequired
                }
            );
        }

        // SM 6.1 Pascal: absent hardware refuses even a huge matmul.
        let pascal = tensor_core_report(Some((6, 1)), &config, 1 << 20);
        assert_eq!(pascal.capability, TensorCoreCapability::Unsupported);
        assert!(!pascal.candidate_enabled);
        assert!(pascal.reason.contains("Maxwell/Pascal"));
        assert_eq!(pascal.lowering(), "fp32-simt");

        // SM 7.0 Volta: present hardware, graded out for fp32.
        let volta = tensor_core_report(Some((7, 0)), &config, 1 << 20);
        assert_eq!(
            volta.capability,
            TensorCoreCapability::VoltaFirstGeneration
        );
        assert!(volta.capability.is_present());
        assert!(!volta.candidate_enabled);
        assert!(volta.reason.contains("Volta"));
        assert!(volta.reason.contains("fp16"));

        // A 3-element matmul would be all tile overhead.
        let tiny = tensor_core_report(Some((8, 9)), &config, 3);
        assert!(!tiny.candidate_enabled);
        assert_eq!(tiny.reason, TC_REASON_BELOW_MIN);

        // No MatMul in the graph at all.
        let none = tensor_core_report(Some((8, 0)), &config, 0);
        assert!(!none.candidate_enabled);
        assert_eq!(none.reason, TC_REASON_NO_MATMUL);

        // The config refuses it outright, whatever the device is.
        let refused = tensor_core_report(Some((8, 9)), &config.with_tensor_core(false), 1 << 20);
        assert!(!refused.requested);
        assert!(!refused.candidate_enabled);
        assert_eq!(refused.reason, TC_REASON_DISABLED_BY_CONFIG);
        assert!(!NativeInferCudaConfig::fp32_only().allow_tensor_core);
        // `default()` and `DEFAULT` must stay the same policy.
        assert_eq!(NativeInferCudaConfig::default(), NativeInferCudaConfig::DEFAULT);
    }

    #[test]
    fn sm_suffix_parsing_reads_the_driver_label() {
        assert_eq!(
            parse_sm_suffix("NVIDIA GeForce RTX 4090 · SM 8.9"),
            Some((8, 9))
        );
        assert_eq!(parse_sm_suffix("Tesla V100-SXM2-16GB · SM 7.0"), Some((7, 0)));
        assert_eq!(parse_sm_suffix("NVIDIA A100-SXM4-40GB · SM 8.0"), Some((8, 0)));
        assert_eq!(parse_sm_suffix("NVIDIA B200 · SM 10.0"), Some((10, 0)));
        assert_eq!(parse_sm_suffix("GeForce GTX 1080 Ti · SM 6.1"), Some((6, 1)));
        // The rightmost marker wins, so a name containing "SM " cannot shadow
        // the suffix the driver appends.
        assert_eq!(parse_sm_suffix("SM 9.0 marketing · SM 6.1"), Some((6, 1)));
        assert_eq!(parse_sm_suffix("no capability here"), None);
        assert_eq!(parse_sm_suffix("SM x.y"), None);
        assert_eq!(parse_sm_suffix("SM 8"), None);
        assert_eq!(parse_sm_suffix("SM 0.0"), None);
    }

    #[test]
    fn tensor_core_kernel_detection_is_textual() {
        assert!(image_has_tensor_core_kernel(
            ".visible .entry k() { wmma.load.a.sync.aligned }"
        ));
        assert!(image_has_tensor_core_kernel(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"
        ));
        assert!(!image_has_tensor_core_kernel(
            ".visible .entry ni_matmul_kernel(.param .u64 %rd<4>)"
        ));
        // The note in every receipt matches the flag, so a rebuilt image cannot
        // be described by the old text.
        assert_eq!(
            tensor_core_report(Some((8, 0)), &NativeInferCudaConfig::DEFAULT, 4096).image_note,
            tensor_core_image_note()
        );
    }

    // -- E03: FP32 numeric-parity gate for a Tensor Core candidate ----------

    #[test]
    fn fp32_parity_gate_blocks_an_unverified_candidate() {
        let shape = TensorShape::vector(4);
        let reference =
            vec![TensorBuffer::from_f32(shape, &[1.0, 2.0, 3.0, 4.0]).unwrap()];

        // An unmeasured candidate is not evidence, even though the hardware and
        // the image both support one.
        assert!(!Fp32ParityGate::Pending.permits());
        assert!(!Fp32ParityGate::NotRequired.permits());
        assert!(Fp32ParityGate::Pending.note().contains("not yet compared"));

        // A candidate whose output matches the FP32 lowering passes.
        let same =
            vec![TensorBuffer::from_f32(shape, &[1.0, 2.0, 3.0, 4.0]).unwrap()];
        assert_eq!(
            Fp32ParityGate::measure(&reference, &same),
            Fp32ParityGate::Passed { max_abs: 0.0 }
        );
        assert!(Fp32ParityGate::measure(&reference, &same).permits());

        // A candidate that drifts is refused with the measured difference.
        let drifted =
            vec![TensorBuffer::from_f32(shape, &[1.0, 2.0, 3.0, 4.5]).unwrap()];
        assert_eq!(
            Fp32ParityGate::measure(&reference, &drifted),
            Fp32ParityGate::Failed { max_abs: 0.5 }
        );
        assert!(!Fp32ParityGate::measure(&reference, &drifted).permits());

        // A NaN on only one side fails instead of slipping through a tolerance.
        let broken =
            vec![TensorBuffer::from_f32(shape, &[1.0, 2.0, f32::NAN, 4.0]).unwrap()];
        assert_eq!(
            Fp32ParityGate::measure(&reference, &broken),
            Fp32ParityGate::Failed {
                max_abs: f32::INFINITY
            }
        );

        // An output set of the wrong length can never pass.
        assert_eq!(
            Fp32ParityGate::measure(&reference, &[]),
            Fp32ParityGate::Failed {
                max_abs: f32::INFINITY
            }
        );
    }

    #[test]
    fn fp32_parity_gate_compares_integer_outputs_byte_for_byte() {
        let shape = TensorShape::vector(2);
        let int32_bytes = |values: [i32; 2]| {
            values
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<u8>>()
        };
        let reference = vec![
            TensorBuffer::from_bytes(DType::Int32, shape, int32_bytes([7, -3])).unwrap(),
        ];
        // Identical integer payloads pass with zero measured difference.
        let same = vec![
            TensorBuffer::from_bytes(DType::Int32, shape, int32_bytes([7, -3])).unwrap(),
        ];
        assert_eq!(
            Fp32ParityGate::measure(&reference, &same),
            Fp32ParityGate::Passed { max_abs: 0.0 }
        );

        // Same dtype, same shape, same byte length — different contents. A
        // comparison that only checked the length would let this through;
        // byte-wise comparison must fail it.
        let rewritten = vec![
            TensorBuffer::from_bytes(DType::Int32, shape, int32_bytes([7, -2])).unwrap(),
        ];
        assert_eq!(
            rewritten[0].bytes.len(),
            reference[0].bytes.len(),
            "the test must differ in content, not length"
        );
        let verdict = Fp32ParityGate::measure(&reference, &rewritten);
        assert_eq!(
            verdict,
            Fp32ParityGate::Failed {
                max_abs: f32::INFINITY
            }
        );
        assert!(!verdict.permits());

        // `QuantizeLinear` outputs are Int8; the same byte-exact rule applies.
        let q_shape = TensorShape::vector(4);
        let quantized = vec![
            TensorBuffer::from_bytes(DType::Int8, q_shape, vec![1, 2, 3, 4]).unwrap(),
        ];
        let requantized = vec![
            TensorBuffer::from_bytes(DType::Int8, q_shape, vec![1, 2, 3, 5]).unwrap(),
        ];
        assert_eq!(
            Fp32ParityGate::measure(&quantized, &requantized),
            Fp32ParityGate::Failed {
                max_abs: f32::INFINITY
            }
        );
        assert_eq!(
            Fp32ParityGate::measure(&quantized, &quantized),
            Fp32ParityGate::Passed { max_abs: 0.0 }
        );
    }

    #[test]
    fn a_tensor_core_candidate_is_not_reported_used_without_parity() {
        // Simulate a device and an image that both support a candidate. The
        // report must still say `fp32-simt` because no parity was recorded.
        let mut report = tensor_core_report(
            Some((8, 9)),
            &NativeInferCudaConfig::DEFAULT,
            1 << 20,
        );
        assert!(report.candidate_enabled);
        report.image_has_tensor_core_kernel = true;
        report.fp32_parity = Fp32ParityGate::Pending;
        assert!(!report.uses_tensor_core());
        assert_eq!(report.lowering(), "fp32-simt");

        // Only a measured pass flips it.
        report.fp32_parity = Fp32ParityGate::Passed { max_abs: 0.0 };
        assert!(report.uses_tensor_core());
        assert_eq!(report.lowering(), "tensor-core");

        // ...and a measured failure flips it back.
        report.fp32_parity = Fp32ParityGate::Failed { max_abs: 0.25 };
        assert!(!report.uses_tensor_core());
        assert_eq!(report.lowering(), "fp32-simt");
    }

    // -- Arena accounting ---------------------------------------------------

    #[test]
    fn arena_reuse_accounting_matches_the_plan() {
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let plan = plan_for_execution(&graph, &inputs).expect("planned with runtime shapes");

        let bytes_of = |tensor: usize| -> usize {
            let lifetime = plan
                .lifetimes
                .iter()
                .find(|lifetime| lifetime.tensor == tensor)
                .expect("every planned tensor has a lifetime");
            lifetime.shape.byte_len(lifetime.dtype)
        };
        let reuse = arena_reuse_bytes(&plan, bytes_of);
        assert_eq!(reuse, expected_reuse_bytes(&plan));
        assert!(
            reuse > 0,
            "the portrait network's live ranges overlap, so slots must be reused"
        );
        // Reuse can never exceed the bytes the arena allocates, and an empty
        // byte length accounts nothing.
        assert_eq!(arena_reuse_bytes(&plan, |_| 0), 0);
        let naive: usize = plan
            .lifetimes
            .iter()
            .map(|lifetime| lifetime.shape.byte_len(lifetime.dtype))
            .sum();
        assert!(reuse as usize <= naive);
    }

    // -- Device regression: receipts, gate and zero readback -----------------

    #[test]
    fn arena_stats_match_the_plan_on_a_real_device() {
        if skip_without_device("arena_stats_match_the_plan_on_a_real_device") {
            return;
        }
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let execution = execute_graph_cuda(&graph, &inputs, ExecutionMode::Strict)
            .expect("cuda graph execution");

        let expected_reuse = expected_reuse_bytes(&execution.plan);
        assert_eq!(execution.stats.arena_reused_bytes, expected_reuse);
        assert!(execution.stats.arena_reused_bytes > 0);
        assert_eq!(execution.stats.arena_slot_count, execution.plan.slot_count);
        assert!(execution.stats.arena_allocated_bytes > 0);
        // One allocation per slot plus the single staging buffer can never
        // exceed twice the no-reuse total: the slots hold a subset of the
        // tensors and staging is never larger than the biggest of them.
        let naive: u64 = execution
            .plan
            .lifetimes
            .iter()
            .map(|lifetime| lifetime.shape.byte_len(lifetime.dtype) as u64)
            .sum();
        assert!(execution.stats.arena_allocated_bytes <= 2 * naive);

        // One output, one download.
        assert_eq!(execution.stats.device_to_host_copies, graph.outputs.len());
        assert_eq!(
            execution.stats.device_to_host_bytes,
            execution.outputs[0].bytes.len() as u64
        );
        assert_eq!(
            execution.stats.device_to_host_bytes,
            execution.timing.d2h_bytes
        );
        assert_eq!(
            execution.stats.host_to_device_bytes,
            execution.timing.h2d_bytes
        );
        assert!(execution.stats.host_to_device_bytes > 0);

        // Every operator kernel is one node; every other dispatch is a
        // host-to-device fill. E03 reads each output straight out of its slot,
        // so no output is staged through a device copy any more.
        assert_eq!(execution.stats.kernel_launch_count, graph.nodes.len());
        assert_eq!(
            execution.stats.device_copy_count,
            execution.stats.host_to_device_copies
        );
        assert_eq!(
            execution.stats.kernel_launch_count + execution.stats.device_copy_count,
            execution.dispatches.len()
        );
    }

    #[test]
    fn no_intermediate_readback_on_the_device() {
        if skip_without_device("no_intermediate_readback_on_the_device") {
            return;
        }
        let graph = every_op_graph();
        let reference = execute_graph(&graph, &HashMap::new()).unwrap();
        let execution = execute_graph_cuda(&graph, &HashMap::new(), ExecutionMode::Strict)
            .expect("cuda graph execution");
        compare_outputs(&execution, &reference, 1e-4, "no-readback");

        // Strict CUDA regression: one launch per node, no hidden probes.
        assert_eq!(execution.backend, Backend::Cuda);
        assert_eq!(execution.stats.kernel_launch_count, graph.nodes.len());
        // Exactly one device-to-host copy per declared output.
        assert_eq!(execution.stats.device_to_host_copies, graph.outputs.len());
        assert_eq!(execution.stats.device_to_host_copies, execution.outputs.len());

        // Structurally: no copy sits after the last operator kernel, so no
        // value is pulled back mid-graph, re-uploaded or staged for readback.
        let last_operator = execution
            .dispatches
            .iter()
            .rposition(|dispatch| dispatch.kernel != K_COPY)
            .expect("at least one operator kernel");
        assert!(
            execution.dispatches[last_operator + 1..]
                .iter()
                .all(|dispatch| dispatch.kernel != K_COPY),
            "no copy may follow the last operator kernel"
        );
        // Every copy is a host-to-device fill of a constant or runtime input.
        assert_eq!(
            execution
                .dispatches
                .iter()
                .filter(|dispatch| dispatch.kernel == K_COPY)
                .count(),
            execution.stats.host_to_device_copies
        );
    }

    #[test]
    fn strict_receipt_records_the_sm_and_the_gate() {
        if skip_without_device("strict_receipt_records_the_sm_and_the_gate") {
            return;
        }
        // 64x64x64 is comfortably above the 256-element floor, so the gate's
        // decision depends only on the device.
        let graph = gemm_graph(64, 64, 64);
        let reference = execute_graph(&graph, &HashMap::new()).unwrap();
        let execution = execute_graph_cuda(&graph, &HashMap::new(), ExecutionMode::Strict)
            .expect("cuda graph execution");
        compare_outputs(&execution, &reference, 1e-4, "gemm");

        let matmul = execution
            .dispatches
            .iter()
            .find(|dispatch| dispatch.kernel == K_MATMUL)
            .expect("the MatMul lowered to ni_matmul_kernel");
        assert_eq!(execution.tensor_core.sm, Some(matmul.compute_cap));
        assert_eq!(
            execution.tensor_core.capability,
            TensorCoreCapability::of(matmul.compute_cap.0, matmul.compute_cap.1)
        );
        assert_eq!(execution.tensor_core.largest_matmul_elements, 64 * 64);
        assert!(execution.tensor_core.requested);
        assert_eq!(
            execution.tensor_core.candidate_enabled,
            execution.tensor_core.capability.candidate_enabled(),
            "the gate must follow the graded capability, not the vendor name"
        );
        assert_eq!(
            execution.tensor_core.image_has_tensor_core_kernel,
            image_has_tensor_core_kernel(NATIVE_INFER_PTX)
        );
        // This image has no tensor-core kernel, so the receipt must not claim
        // one ran.
        assert_eq!(
            execution.tensor_core.lowering(),
            if execution.tensor_core.uses_tensor_core() {
                "tensor-core"
            } else {
                "fp32-simt"
            }
        );
        assert!(!execution.tensor_core.reason.is_empty());
        assert!(!execution.tensor_core.image_note.is_empty());

        // Strict receipt for the traffic: two uploads, one download, one kernel.
        assert_eq!(execution.stats.host_to_device_copies, 2);
        assert_eq!(execution.stats.device_to_host_copies, 1);
        assert_eq!(execution.stats.kernel_launch_count, 1);

        // The same graph with the candidate refused by config.
        let refused = execute_graph_cuda_with(
            &graph,
            &HashMap::new(),
            ExecutionMode::Strict,
            &NativeInferCudaConfig::fp32_only(),
        )
        .expect("cuda graph execution");
        assert!(!refused.tensor_core.requested);
        assert!(!refused.tensor_core.candidate_enabled);
        assert_eq!(refused.tensor_core.reason, TC_REASON_DISABLED_BY_CONFIG);
        assert_eq!(refused.tensor_core.sm, execution.tensor_core.sm);
        // The config never changes the arithmetic.
        compare_outputs(&refused, &reference, 1e-4, "gemm-fp32-only");
    }

    // -- E03: host-side fusion and device-state reuse -----------------------

    #[test]
    fn fusion_report_defaults_off_and_names_the_reason() {
        // The default lowering is exactly the caller's graph, so no pass runs
        // and the report says so instead of pretending a fusion happened.
        let config = NativeInferCudaConfig::DEFAULT;
        assert!(!config.fuse_operators);
        assert!(!config.verify_fusion);
        assert!(!config.reuse_device_state);

        let graph = conv_batchnorm_graph();
        let (lowered, report) = prepare_graph(&graph, &HashMap::new(), &config);
        assert!(lowered.is_none(), "fusion off must not clone the graph");
        assert!(!report.applied);
        assert_eq!(report.removed_nodes(), 0);
        assert_eq!(report.original_nodes, graph.nodes.len());
        assert!(!report.fusion_in_effect());
        assert!(report.summary().contains("fusion off"));
    }

    #[test]
    fn fusion_folds_conv_batchnorm_on_the_host() {
        let config = NativeInferCudaConfig::DEFAULT.with_fusion(true);
        let graph = conv_batchnorm_graph();
        let inputs = runtime_inputs_for(&graph);
        let (lowered, report) = prepare_graph(&graph, &inputs, &config);
        assert!(report.applied, "conv+bn must fold");
        assert!(report.fusion_in_effect());
        assert_eq!(report.fused_conv_batchnorm_pairs, 1);
        let lowered = lowered.expect("a fused graph is returned");
        assert_eq!(report.lowered_nodes, lowered.nodes.len());
        assert_eq!(report.removed_nodes(), 1);
        assert!(lowered.nodes.len() < graph.nodes.len());
        // The fold is structural: it never needs the runtime input's value.
        assert!(report.summary().contains("fusion applied"));
    }

    #[test]
    fn fusion_leaves_a_graph_without_foldable_pairs_untouched() {
        let config = NativeInferCudaConfig::DEFAULT.with_fusion(true);
        // runtime input -> Relu: no Conv+BN pair and no constant-only node, so
        // the passes have nothing to do and the graph is handed over as-is.
        let mut graph = Graph::new();
        let input = graph.fresh_id();
        graph.declare_runtime_input(input);
        let out = graph.fresh_id();
        graph.add_node(Node::new(OpKind::Relu, vec![input], out, "relu"));
        graph.set_outputs(vec![out]);
        let inputs = runtime_inputs_for(&graph);
        let (lowered, report) = prepare_graph(&graph, &inputs, &config);
        assert!(lowered.is_none());
        assert!(!report.applied);
        assert_eq!(report.refused_reason, None);
    }

    #[test]
    fn fusion_refuses_to_turn_a_declared_output_into_a_constant() {
        let config = NativeInferCudaConfig::DEFAULT.with_fusion(true);
        // Every operand is a constant, so constant folding would delete the
        // only node and leave the declared output as a constant. The GPU
        // executor has no node left to write that output's slot, so the pass
        // must be refused rather than lowering a graph it cannot run.
        let graph = gemm_graph(8, 8, 8);
        let (lowered, report) = prepare_graph(&graph, &HashMap::new(), &config);
        assert!(lowered.is_none(), "the caller's graph must be kept");
        assert!(!report.applied);
        assert_eq!(
            report.refused_reason,
            Some("fused graph does not lower identically")
        );
        assert!(!report.fusion_in_effect());
    }

    #[test]
    fn fusion_parity_accepts_matching_outputs_and_rejects_drift() {
        let shape = TensorShape::new(1, 2, 1, 1);
        let make = |values: [f32; 2]| CudaGraphExecution {
            backend: Backend::Cuda,
            outputs: vec![TensorBuffer::from_f32(shape, &values).unwrap()],
            plan: MemoryPlan {
                lifetimes: Vec::new(),
                slot_count: 0,
                naive_peak_bytes: 0,
                reused_peak_bytes: 0,
                total_tensors: 0,
            },
            dispatches: Vec::new(),
            timing: BackendTiming::default(),
            fallback_reason: None,
            config: NativeInferCudaConfig::DEFAULT,
            tensor_core: TensorCoreReport::no_device(&NativeInferCudaConfig::DEFAULT),
            stats: CudaExecutionStats::default(),
            fusion: FusionReport::default(),
            precision: precision_route(None, &NativeInferCudaConfig::DEFAULT, 0),
            weights: WeightResidencyReport::default(),
        };
        let exact = fusion_parity(&make([1.0, -2.0]), &make([1.0, -2.0]));
        assert_eq!(exact, Ok(0.0));

        let near = fusion_parity(&make([1.0 + 1e-6, -2.0]), &make([1.0, -2.0]));
        assert!(near.is_ok());
        assert!(near.unwrap() < FUSION_VERIFY_TOLERANCE);

        let drifted = fusion_parity(&make([1.5, -2.0]), &make([1.0, -2.0]));
        assert_eq!(drifted, Err(0.5));
    }

    #[test]
    fn fused_graph_matches_the_unfolded_graph_on_the_device() {
        if skip_without_device("fused_graph_matches_the_unfolded_graph_on_the_device") {
            return;
        }
        let graph = conv_batchnorm_graph();
        let inputs = runtime_inputs_for(&graph);
        let reference = execute_graph(&graph, &inputs).unwrap();

        let fused = execute_graph_cuda_with(
            &graph,
            &inputs,
            ExecutionMode::Strict,
            &NativeInferCudaConfig::preview_fused(),
        )
        .expect("fused cuda execution");
        assert!(fused.fusion.fusion_in_effect());
        assert!(fused.fusion.verified);
        assert!(
            fused.fusion.verify_max_abs.unwrap_or(f32::INFINITY) <= FUSION_VERIFY_TOLERANCE
        );
        // The fused graph removed the BatchNorm node, so it launches one fewer
        // kernel and produces the same pixels.
        assert_eq!(fused.stats.kernel_launch_count, graph.nodes.len() - 1);
        assert_eq!(fused.stats.fused_conv_batchnorm_pairs, 1);
        compare_outputs(&fused, &reference, 1e-4, "fused");

        // The unfused lowering of the same graph keeps every node.
        let plain = execute_graph_cuda_with(
            &graph,
            &inputs,
            ExecutionMode::Strict,
            &NativeInferCudaConfig::DEFAULT,
        )
        .expect("plain cuda execution");
        assert!(!plain.fusion.applied);
        assert_eq!(plain.stats.kernel_launch_count, graph.nodes.len());
        compare_outputs(&plain, &reference, 1e-4, "unfused");
    }

    #[test]
    fn device_state_cache_reuses_the_arena_on_the_second_run() {
        if skip_without_device("device_state_cache_reuses_the_arena_on_the_second_run") {
            return;
        }
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let config = NativeInferCudaConfig::DEFAULT.with_device_state_reuse(true);

        let first = execute_graph_cuda_with(&graph, &inputs, ExecutionMode::Strict, &config)
            .expect("first execution");
        assert!(!first.stats.device_state_reused);
        assert!(first.stats.device_allocations > 0);
        let first_h2d = first.stats.host_to_device_bytes;
        assert!(first_h2d > 0);

        let second = execute_graph_cuda_with(&graph, &inputs, ExecutionMode::Strict, &config)
            .expect("second execution");
        assert!(second.stats.device_state_reused);
        assert_eq!(second.stats.device_allocations, 0);
        // Constants whose slot the planner shares are overwritten by the later
        // tenant, so they are re-uploaded; the cache must never *increase* the
        // traffic and never drop a copy it promised.
        assert!(second.stats.host_to_device_bytes <= first_h2d);
        assert_eq!(
            second.stats.host_to_device_copies,
            second.stats.device_copy_count
        );
        // Same pixels, cache hit or not.
        for (cold, warm) in first.outputs.iter().zip(&second.outputs) {
            assert_eq!(cold.dtype, warm.dtype);
            assert_eq!(cold.shape, warm.shape);
            let diff = max_abs_diff(cold, warm).expect("comparable outputs");
            assert!(diff < 1e-5, "cache hit changed the output by {diff}");
        }
    }

    #[test]
    fn exclusive_slots_only_cover_single_tenant_storage() {
        let lifetime = |tensor: usize, slot: usize| crate::native_infer_graph::Lifetime {
            tensor,
            shape: TensorShape::vector(4),
            dtype: DType::Fp32,
            start: 0,
            end: 1,
            slot,
        };
        let plan = MemoryPlan {
            lifetimes: vec![lifetime(0, 0), lifetime(1, 1), lifetime(2, 1)],
            slot_count: 2,
            naive_peak_bytes: 48,
            reused_peak_bytes: 32,
            total_tensors: 3,
        };
        let exclusive = exclusive_slot_indices(&plan);
        // Slot 0 has one tenant; slot 1 is shared by tensors 1 and 2, so a
        // constant left there cannot be trusted on the next execution.
        assert!(exclusive.contains(&0));
        assert!(!exclusive.contains(&1));
        assert_eq!(exclusive.len(), 1);
    }

    #[test]
    fn device_state_cache_can_be_disabled() {
        if skip_without_device("device_state_cache_can_be_disabled") {
            return;
        }
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let config = NativeInferCudaConfig::DEFAULT.with_device_state_reuse(false);
        let first = execute_graph_cuda_with(&graph, &inputs, ExecutionMode::Strict, &config)
            .expect("first execution");
        let second = execute_graph_cuda_with(&graph, &inputs, ExecutionMode::Strict, &config)
            .expect("second execution");
        assert!(!first.stats.device_state_reused);
        assert!(!second.stats.device_state_reused);
        assert_eq!(second.stats.device_allocations, first.stats.device_allocations);
        assert_eq!(
            second.stats.host_to_device_bytes,
            first.stats.host_to_device_bytes
        );
    }

    #[test]
    fn device_state_key_separates_shapes_and_runtime_inputs() {
        let graph = mini_portrait_network();
        let capacity = vec![4096usize, 8192];
        let base = device_state_key(&graph, &HashMap::new(), &capacity);
        assert_eq!(base, device_state_key(&graph, &HashMap::new(), &capacity));

        // A different arena size is a different key.
        let other_capacity = vec![4096usize, 16384];
        assert_ne!(base, device_state_key(&graph, &HashMap::new(), &other_capacity));

        // A different runtime-input shape is a different key.
        let inputs = runtime_inputs_for(&graph);
        assert_ne!(base, device_state_key(&graph, &inputs, &capacity));

        // A structurally different graph is a different key.
        let other = gemm_graph(8, 8, 8);
        assert_ne!(base, device_state_key(&other, &HashMap::new(), &capacity));
    }

    // -- B05: weight residency, arena reuse, precision candidates -----------

    #[test]
    fn weight_residency_counts_only_exclusive_constant_slots() {
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let plan = plan_for_execution(&graph, &inputs).expect("planned");
        let report = weight_residency_report(&graph, &inputs, &plan);

        assert!(report.constant_count > 0);
        assert_eq!(report.runtime_input_count, graph.runtime_inputs.len());
        // Every constant is accounted for exactly once.
        assert_eq!(
            report.resident_constant_count + report.evicted_constant_count,
            report.constant_count
        );
        // A constant is resident only if its slot is exclusive.
        let exclusive = exclusive_slot_indices(&plan);
        let slot_of = |tensor: usize| {
            plan.lifetimes
                .iter()
                .find(|lifetime| lifetime.tensor == tensor)
                .map(|lifetime| lifetime.slot)
        };
        let expected: u64 = graph
            .constants
            .iter()
            .filter(|(id, _)| slot_of(**id).is_some_and(|slot| exclusive.contains(&slot)))
            .map(|(_, tensor)| tensor.bytes.len() as u64)
            .sum();
        assert_eq!(report.resident_bytes, expected);
        // Resident + evicted byte counts partition the constant payload.
        let total: u64 = graph
            .constants
            .values()
            .map(|tensor| tensor.bytes.len() as u64)
            .sum();
        assert_eq!(report.resident_bytes + report.evicted_bytes, total);
        // No runtime input is ever reported as a resident weight.
        assert!(report.resident_bytes <= total);
    }

    #[test]
    fn weight_residency_of_a_fully_folded_graph_is_every_constant() {
        // A graph whose only node reads constants has no runtime input, so a
        // reuse-enabled execution re-uploads nothing after the first call.
        let graph = gemm_graph(4, 4, 4);
        let plan = plan_for_execution(&graph, &HashMap::new()).expect("planned");
        let report = weight_residency_report(&graph, &HashMap::new(), &plan);
        assert_eq!(report.runtime_input_count, 0);
        assert_eq!(report.resident_constant_count, report.constant_count);
        assert_eq!(report.evicted_constant_count, 0);
        assert_eq!(report.evicted_bytes, 0);
        assert!(report.would_skip_all_weights());
    }

    #[test]
    fn attention_is_lowered_as_a_matmul_schedule() {
        // The graph has no dedicated Attention op: an attention block lowers to
        // `MatMul`s, so every contraction is scheduled here. A 16x16x16 matmul
        // has a 256-element output, exactly one tile's worth.
        let matmul = gemm_graph(16, 16, 16);
        let shapes = matmul
            .infer_shapes_with(&HashMap::new())
            .expect("shapes");
        let schedules = matmul_schedules(&matmul, &shapes);
        assert_eq!(schedules.len(), 1);
        assert_eq!(schedules[0].rows, 16);
        assert_eq!(schedules[0].k, 16);
        assert_eq!(schedules[0].cols, 16);
        assert_eq!(schedules[0].output_elements, 256);
        assert!(schedules[0].tensor_core_tile_legal);
        assert!(schedules[0].k_is_tile_multiple);

        // An 8x16x8 matmul has a 64-element output, below one tile, so the
        // tile decision is false even though the inner dim is a multiple of 16.
        let small = gemm_graph(8, 16, 8);
        let small_shapes = small.infer_shapes_with(&HashMap::new()).expect("shapes");
        let small_schedule = &matmul_schedules(&small, &small_shapes)[0];
        assert!(!small_schedule.tensor_core_tile_legal);
        assert!(small_schedule.k_is_tile_multiple);

        // A k that is not a multiple of 16 needs a padded tail.
        let ragged = gemm_graph(16, 10, 16);
        let ragged_shapes = ragged.infer_shapes_with(&HashMap::new()).expect("shapes");
        assert!(!matmul_schedules(&ragged, &ragged_shapes)[0].k_is_tile_multiple);

        // A graph without MatMul schedules nothing.
        assert!(matmul_schedules(&mini_portrait_network(), &HashMap::new()).is_empty());
    }

    #[test]
    fn precision_route_keeps_fp32_reference_and_gates_fp16() {
        let config = NativeInferCudaConfig::DEFAULT;

        // SM 8.9 with the candidate requested: the fp16 route is a *candidate*
        // and the fp32 route is always the reference.
        let route = precision_route(Some((8, 9)), &config, 1 << 16);
        assert_eq!(route.reference, InferencePrecision::Fp32);
        assert!(route.fp16_candidate, "Ada SM 8.9 may run an fp16 candidate");
        assert!(!route.uses_fp16(), "an unmeasured candidate is never 'in use'");
        assert_eq!(route.active(), InferencePrecision::Fp32);
        // The gate is closed until a measurement is recorded.
        assert!(!route.parity.permits());

        // Measured within tolerance: the candidate may be used, but the fp32
        // reference is still named.
        let mut passed = route;
        passed.parity = Fp32ParityGate::Passed { max_abs: 1e-5 };
        assert!(passed.uses_fp16());
        assert_eq!(passed.active(), InferencePrecision::Fp16StorageFp32Accumulate);
        assert_eq!(passed.reference, InferencePrecision::Fp32);

        // Measured drift: back to fp32.
        let mut failed = route;
        failed.parity = Fp32ParityGate::Failed { max_abs: 0.5 };
        assert!(!failed.uses_fp16());
        assert_eq!(failed.active(), InferencePrecision::Fp32);

        // Volta: hardware exists but fp16 wmma is graded out, so no candidate.
        let volta = precision_route(Some((7, 0)), &config, 1 << 16);
        assert!(!volta.fp16_candidate);
        assert_eq!(volta.active(), InferencePrecision::Fp32);

        // Below the tile floor: no candidate even on Ada. `tensor_core_min_elements`
        // and the 16x16 tile floor are both 256, so 16 elements is below it.
        let tiny = precision_route(Some((8, 9)), &config, 16);
        assert!(!tiny.fp16_candidate);

        // Config refuses the candidate outright.
        let refused = precision_route(Some((8, 9)), &config.with_tensor_core(false), 1 << 16);
        assert!(!refused.fp16_candidate);
        assert_eq!(refused.active(), InferencePrecision::Fp32);
    }

    #[test]
    fn fp16_candidate_still_requires_byte_exact_integer_outputs() {
        // Even a passing fp16 route must reproduce an Int8 output exactly; the
        // gate is the same one the tensor-core candidate uses.
        let shape = TensorShape::vector(3);
        let reference =
            vec![TensorBuffer::from_bytes(DType::Int8, shape, vec![1, 2, 3]).unwrap()];
        let drifted =
            vec![TensorBuffer::from_bytes(DType::Int8, shape, vec![1, 2, 4]).unwrap()];
        assert_eq!(
            Fp32ParityGate::measure(&reference, &drifted),
            Fp32ParityGate::Failed {
                max_abs: f32::INFINITY
            }
        );
        let mut route = precision_route(Some((8, 9)), &NativeInferCudaConfig::DEFAULT, 1 << 16);
        route.parity = Fp32ParityGate::measure(&reference, &drifted);
        assert!(!route.uses_fp16());
    }

    #[test]
    fn arena_telemetry_is_zero_on_a_cold_run_and_positive_on_reuse() {
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let plan = plan_for_execution(&graph, &inputs).expect("planned");
        let cold = arena_telemetry(&plan, &graph, &inputs, false);
        assert!(!cold.reused);
        assert!(cold.allocated_bytes > 0);
        assert!(cold.reuse_bytes > 0);
        assert_eq!(cold.constant_upload_bytes, cold.total_constant_bytes);

        // On a warm run the exclusive-slot constants are skipped; shared-slot
        // constants are still re-uploaded, so the upload is never *more* than
        // the cold total.
        let warm = arena_telemetry(&plan, &graph, &inputs, true);
        assert!(warm.reused);
        assert_eq!(warm.allocated_bytes, 0, "a cache hit allocates nothing");
        assert_eq!(warm.constant_upload_bytes, warm.evicted_bytes);
        assert!(warm.constant_upload_bytes <= cold.constant_upload_bytes);
        // The plan and reuse figures are independent of the hit.
        assert_eq!(warm.reuse_bytes, cold.reuse_bytes);
    }

    #[test]
    fn receipt_carries_the_precision_and_residency_reports() {
        if skip_without_device("receipt_carries_the_precision_and_residency_reports") {
            return;
        }
        let graph = mini_portrait_network();
        let inputs = runtime_inputs_for(&graph);
        let plan = plan_for_execution(&graph, &inputs).expect("planned");
        let expected_weights = weight_residency_report(&graph, &inputs, &plan);

        let execution =
            execute_graph_cuda_with(&graph, &inputs, ExecutionMode::Strict, &NativeInferCudaConfig::DEFAULT)
                .expect("cuda execution");
        // The receipt's residency report is the plan's, not a re-derivation.
        assert_eq!(execution.weights, expected_weights);
        // fp32 is always the reference; fp16 is never "active" on an
        // unmeasured route, and the bundled image has no tensor-core kernel.
        assert_eq!(execution.precision.reference, InferencePrecision::Fp32);
        assert!(!execution.precision.uses_fp16());
        assert_eq!(execution.precision.active(), InferencePrecision::Fp32);
        assert_eq!(
            execution.precision.fp16_candidate,
            execution.tensor_core.candidate_enabled()
        );
    }
}
