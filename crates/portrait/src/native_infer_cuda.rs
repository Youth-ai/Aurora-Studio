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
//!   `outputs.len()` device-to-host copies and no intermediate readback.
//!
//! What is not claimed: group statistics use a parallel two-pass reduction
//! instead of the CPU's Welford recurrence, so `GroupNorm` is compared with a
//! tolerance (the end-to-end assertion is `max_abs < 1e-4`), not bit-exactly.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fmt;
use std::time::Instant;

use crate::autotune::{BackendTiming, ExecutionMode};
use crate::cuda::{CudaError, Dispatch, Nvidia};
use crate::device::Backend;
use crate::native_infer_graph::{
    execute_graph, plan_memory, DType, Graph, GraphError, GraphResult, MemoryPlan, OpKind,
    TensorBuffer, TensorShape,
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
}

impl NativeInferCudaConfig {
    /// Tensor Core candidate requested, 256-element floor.
    pub const DEFAULT: Self = Self {
        allow_tensor_core: true,
        tensor_core_min_elements: 256,
    };

    /// No Tensor Core candidate at all; the fp32 SIMT lowering always.
    pub const fn fp32_only() -> Self {
        Self {
            allow_tensor_core: false,
            tensor_core_min_elements: usize::MAX,
        }
    }

    /// Same config with the candidate allowed or refused.
    pub const fn with_tensor_core(mut self, allow: bool) -> Self {
        self.allow_tensor_core = allow;
        self
    }
}

impl Default for NativeInferCudaConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Whether a Tensor Core candidate was enabled for one execution, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorCoreReport {
    /// SM version read from the device (`None` when it could not be read, or
    /// when this execution never opened a device).
    pub sm: Option<(i32, i32)>,
    /// Grading of [`Self::sm`]; [`TensorCoreCapability::Unknown`] when absent.
    pub capability: TensorCoreCapability,
    /// The config asked for the candidate.
    pub requested: bool,
    /// The gate let the candidate through for this device and this graph.
    pub candidate_enabled: bool,
    /// Whether the loaded image contains a tensor-core kernel at all.
    pub image_has_tensor_core_kernel: bool,
    /// Output elements of the largest `MatMul` in the graph; `0` when the graph
    /// has none or was never scanned (CPU fallback).
    pub largest_matmul_elements: usize,
    /// Why the candidate was enabled or refused.
    pub reason: &'static str,
    /// What the loaded image can actually run.
    pub image_note: &'static str,
}

impl TensorCoreReport {
    /// True only when the gate opened *and* the image can use it. Today the
    /// bundled image has no tensor-core kernel, so this is always `false` and
    /// the lowering field below says `fp32-simt`.
    pub fn uses_tensor_core(&self) -> bool {
        self.candidate_enabled && self.image_has_tensor_core_kernel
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
        Self {
            sm: None,
            capability: TensorCoreCapability::Unknown,
            requested: config.allow_tensor_core,
            candidate_enabled: false,
            image_has_tensor_core_kernel: image_has_tensor_core_kernel(NATIVE_INFER_PTX),
            largest_matmul_elements: 0,
            reason: TC_REASON_NO_DEVICE,
            image_note: tensor_core_image_note(),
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
    TensorCoreReport {
        sm,
        capability,
        requested: config.allow_tensor_core,
        candidate_enabled,
        image_has_tensor_core_kernel: image_has_tensor_core_kernel(NATIVE_INFER_PTX),
        largest_matmul_elements,
        reason,
        image_note: tensor_core_image_note(),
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
    /// Byte-copy kernels launched (staging H2D fills and D2H output copies).
    pub device_copy_count: usize,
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
/// The config only changes *candidate selection* (today: whether a Tensor Core
/// matmul candidate may be considered). It never changes the arithmetic the
/// reference is compared against, and it cannot turn a refusal into a silent
/// CPU success: [`ExecutionMode::Strict`] semantics are identical.
pub fn execute_graph_cuda_with(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    mode: ExecutionMode,
    config: &NativeInferCudaConfig,
) -> Result<CudaGraphExecution, CudaGraphError> {
    let plan = plan_for_execution(graph, runtime_inputs)?;
    let started = Instant::now();
    match run_on_device(graph, runtime_inputs, &plan, config) {
        Ok(mut execution) => {
            execution.timing.wall_ns = elapsed_ns(started);
            Ok(execution)
        }
        Err(CudaGraphError::Cuda(CudaError::Unavailable(reason)))
            if mode == ExecutionMode::AutoFallback =>
        {
            let reference = execute_graph(graph, runtime_inputs)?;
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
            })
        }
        Err(error) => Err(error),
    }
}

fn run_on_device(
    graph: &Graph,
    runtime_inputs: &HashMap<usize, TensorBuffer>,
    plan: &MemoryPlan,
    config: &NativeInferCudaConfig,
) -> Result<CudaGraphExecution, CudaGraphError> {
    let gpu = open_native_infer()?;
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
        probe_sm_version(&gpu),
        config,
        largest_matmul_elements,
    );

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
    // overlap share it, which is exactly what `plan_memory` decided.
    let mut slot_buffers = Vec::with_capacity(capacity.len());
    for bytes in &capacity {
        slot_buffers.push(gpu.alloc_buffer((*bytes).max(4))?);
    }
    let handles: Vec<u64> = slot_buffers
        .iter()
        .map(|buffer| buffer.handle())
        .collect();
    let staging = gpu.alloc_buffer(max_bytes)?;
    let staging_handle = staging.handle();

    // Arena accounting. The arena is exactly one allocation per planned slot
    // plus the single staging buffer every transfer shares, and the planner's
    // contribution is the byte sum each slot's tenants demanded minus what was
    // actually allocated for it.
    let arena_allocated_bytes: u64 = capacity.iter().map(|bytes| (*bytes).max(4) as u64).sum::<u64>()
        + max_bytes as u64;
    let arena_reused_bytes =
        arena_reuse_bytes(plan, |tensor| tensor_bytes.get(&tensor).copied().unwrap_or(0));

    let mut dispatches: Vec<Dispatch> = Vec::with_capacity(order.len() + 1);
    let mut uploaded: HashSet<usize> = HashSet::new();
    let mut h2d_bytes: u64 = 0;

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
            gpu.upload_buffer(&staging, &tensor.bytes)?;
            let copied = device_copy(&gpu, handles[slot], staging_handle, tensor.bytes.len())?;
            dispatches.push(copied);
            h2d_bytes += tensor.bytes.len() as u64;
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
                dispatches.push(launch(&gpu, kernel, os.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, K_BATCHNORM, xs.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, kernel, xs.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, kernel, os.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, K_RESIZE_BILINEAR, os.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, K_GRID_SAMPLE, os.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, K_MATMUL, os.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, K_QUANTIZE, xs.numel(), &mut params)?);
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
                dispatches.push(launch(&gpu, K_DEQUANTIZE, xs.numel(), &mut params)?);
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
        let source = handle_for(&slot_of, &handles, id)?;
        dispatches.push(device_copy(&gpu, staging_handle, source, bytes)?);
        let mut host = vec![0u8; bytes];
        gpu.download_buffer(&staging, &mut host)?;
        d2h_bytes += bytes as u64;
        outputs.push(TensorBuffer::from_bytes(dtype, shape, host)?);
    }

    // Invariant: the only device-to-host copies are the declared outputs, and
    // they all follow the last operator kernel. An intermediate readback would
    // break both halves — the count and its position in the schedule.
    let kernel_launch_count = dispatches.iter().filter(|d| d.kernel != K_COPY).count();
    let device_copy_count = dispatches.len() - kernel_launch_count;
    debug_assert_eq!(
        dispatches
            .iter()
            .rposition(|d| d.kernel != K_COPY)
            .map_or(graph.outputs.len(), |last| dispatches[last + 1..]
                .iter()
                .filter(|d| d.kernel == K_COPY)
                .count()),
        graph.outputs.len(),
        "device-to-host copies must be exactly the declared outputs"
    );

    let stats = CudaExecutionStats {
        arena_slot_count: capacity.len(),
        arena_allocated_bytes,
        arena_reused_bytes,
        host_to_device_bytes: h2d_bytes,
        device_to_host_bytes: d2h_bytes,
        host_to_device_copies: uploaded.len(),
        device_to_host_copies: graph.outputs.len(),
        kernel_launch_count,
        device_copy_count,
    };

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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_infer_graph::{fold_conv_batchnorm, max_abs_diff, Node};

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
            // lowering claim follows the image, never the device.
            assert_eq!(
                report.uses_tensor_core(),
                report.candidate_enabled && report.image_has_tensor_core_kernel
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

        // Every operator kernel is one node; every other dispatch is a copy.
        assert_eq!(execution.stats.kernel_launch_count, graph.nodes.len());
        assert_eq!(
            execution.stats.device_copy_count,
            execution.stats.host_to_device_copies + execution.stats.device_to_host_copies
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

        // Structurally: every download sits after the last operator kernel, so
        // no value is pulled back mid-graph and re-uploaded.
        let last_operator = execution
            .dispatches
            .iter()
            .rposition(|dispatch| dispatch.kernel != K_COPY)
            .expect("at least one operator kernel");
        let tail = &execution.dispatches[last_operator + 1..];
        assert_eq!(tail.len(), graph.outputs.len());
        assert!(tail.iter().all(|dispatch| dispatch.kernel == K_COPY));
        // All uploads happen up front or on first read, never after that tail.
        assert_eq!(
            execution.dispatches[..=last_operator]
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
}
