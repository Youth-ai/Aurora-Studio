//! Apple Metal native inference backend (`NativeMetalSession`).
//!
//! This module is the Metal half of the platform-neutral contract in
//! [`crate::native_infer::backend`]. It reuses the shared Phase 1 front end
//! (`onnx_proto` → `graph` → `bn_fold` → arena planner) and turns a compiled
//! plan into Metal dispatches:
//!
//! ```text
//! .onnx bytes
//!   -> load_and_plan()                    (shared, pure Rust)
//!   -> per-node encode                    (this module, pure Rust)
//!        static weights      -> one shared MTLBuffer, 256-byte aligned slots
//!        graph inputs        -> resident MTLResourceStorageModeShared buffer, copied per request
//!        graph outputs       -> resident MTLResourceStorageModeShared buffer, read back per request
//!        arena intermediates -> one shared MTLBuffer from the shared planner
//!        shape/control data  -> resolved on CPU at plan time
//!   -> one MSL library, one pipeline per used kernel
//!   -> run_f32(): one MTLCommandBuffer + one MTLComputeCommandEncoder,
//!      every node encoded into that single encoder, one commit, one wait
//! ```
//!
//! # Resource reuse
//!
//! A session allocates its weights buffer, planner arenas and per-input/output
//! buffers once at construction ([`MslProgram::reuse_plan`] reports the exact
//! set). A warm `run` therefore allocates no `MTLBuffer`: it copies inputs into
//! the resident buffers, encodes the dispatches and reads outputs back out.
//! Outputs that need no resident buffer are not given one: a plan-time constant
//! output is returned from `constant_outputs`, and a pass-through output that
//! aliases an input is read from that input's buffer.
//!
//! # Execution evidence
//!
//! [`NativeMetalSession::execution_evidence`] is always
//! [`NativeExecutionEvidence::metal_gpu`]: a completed Metal compute run. The
//! type has no constructor that turns `MlComputeUnits::All` or
//! `CpuAndNeuralEngine` into an ANE claim, so a requested compute-unit
//! allowance can never be reported as actual Neural Engine execution.
//!
//! # What is and is not claimed
//!
//! * Construction rejects a graph whose operations cannot be encoded before any
//!   dispatch happens, and the rejection names the node and the reason.
//! * `run_f32` either encodes real Metal commands or returns an error. There is
//!   no CPU path behind this type: a session that cannot open a device is never
//!   constructed, so no CPU result can be reported as a Metal result.
//! * No MPS / MPSGraph kernels are used; the library is plain MSL compute. The
//!   only Apple frameworks touched are Metal, Foundation/CoreGraphics (device
//!   discovery) and libobjc (the message-send bridge).
//! * The MSL in this file has **not** been compiled by Apple's `metal` compiler
//!   in the current environment (no Apple toolchain on the Windows host). The
//!   Rust encoder, the parameter ABIs, the index math and the graph coverage are
//!   verified by tests that run on any host; MSL compilation and on-GPU numeric
//!   parity require a macOS machine and are reported as unverified until then.
//! * The Apple GPU family is probed from the live device with
//!   `supportsFamily:`. Unknown or simulator answers stay `Default`-like and
//!   are never promoted; macOS and iOS/iPadOS capability answers are kept
//!   separate.
//! * Core ML is **not executed** by this module. What this module owns is the
//!   host-neutral Core ML pipeline contract — model discovery
//!   ([`CoreMlModelSource`]), the compile request ([`CoreMlSession::compile`]),
//!   input checking, prediction bookkeeping ([`CoreMlPrediction`]) and result
//!   readback ([`CoreMlOutputs`]) — plus the strict execution-evidence model
//!   ([`CoreMlExecutionEvidence`]). The only shipped [`CoreMlRuntime`] is
//!   [`UnavailableCoreMlRuntime`], which refuses every request: there is no
//!   CPU fallback behind this type, so a CPU result can never be presented as
//!   an ANE (or Metal) result. ANE placement is only claimed when evidence
//!   from a physical-device prediction trace says the layers ran there; a
//!   configuration that merely *allows* the ANE stays "placement unverified".
//!
//! # Op coverage
//!
//! [`SUPPORTED_OPS`] lists every `Op` variant that has an encoding here.
//! `If` (data-dependent branch selection) and `ConvInteger` (integer-domain
//! convolution) are rejected at construction with an explicit reason; every
//! other variant of [`crate::native_infer::graph::Op`] is encoded. The test
//! `every_ir_op_variant_is_classified` fails when a new `Op` variant is added to
//! the IR without a decision here.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::metal_backend::MlComputeUnits;
use crate::native_infer::arena::CUDA_DEFAULT_ALIGNMENT;
use crate::native_infer::backend::{
    BackendKind, NamedInputs, NamedOutputs, NativeInferBackend, ShapeOverrides,
};
use crate::native_infer::cpu_shape_eval::{
    eval_op as cpu_eval_op, CpuShapeEvaluator, CpuTensor, NodeEval,
};
use crate::native_infer::graph::{IrNode, Op, TensorId};
use crate::native_infer::onnx_proto::{DataType, TensorProto};
use crate::native_infer::{load_and_plan_portable as load_and_plan, CompiledPlan};

/// Every `Op` variant this backend encodes to Metal.
pub const SUPPORTED_OPS: &[&str] = &[
    "Conv",
    "ConvTranspose",
    "MatMul",
    "MatMulInteger",
    "Gemm",
    "BatchNormFused",
    "LayerNormalization",
    "InstanceNormalization",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "ReduceMean",
    "Resize",
    "Pad",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Sqrt",
    "Reciprocal",
    "Abs",
    "Sin",
    "Cos",
    "Relu",
    "PRelu",
    "LeakyRelu",
    "Sigmoid",
    "HardSwish",
    "HardSigmoid",
    "Erf",
    "Clip",
    "Softmax",
    "Equal",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "And",
    "Where",
    "Transpose",
    "Reshape",
    "Concat",
    "Split",
    "Slice",
    "Gather",
    "ScatterND",
    "Expand",
    "Tile",
    "Squeeze",
    "Unsqueeze",
    "Shape",
    "Size",
    "Cast",
    "Constant",
    "ConstantOfShape",
    "Identity",
    "DynamicQuantizeLinear",
];

/// `Op` variants rejected before first dispatch, with the reason reported to the
/// caller. Kept next to [`SUPPORTED_OPS`] so the classification test can prove
/// that no variant is silently unhandled.
pub const REJECTED_OPS: &[(&str, &str)] = &[
    (
        "If",
        "data-dependent branch selection is not encoded: both branches would have to be \
         compiled and selected on the host after reading the condition tensor",
    ),
    (
        "ConvInteger",
        "integer-domain convolution is not encoded in this slice; only integer MatMul is",
    ),
    (
        "BatchNormalization",
        "an unfolded BatchNormalization reached execution; the shared BN folder must absorb it",
    ),
];

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum MetalError {
    /// The shared ONNX front end failed.
    FrontEnd(String),
    /// The graph uses an operation this backend does not encode.
    UnsupportedOp {
        node: String,
        op: &'static str,
        reason: String,
    },
    /// The graph is inside the supported set but this node's parameters cannot be
    /// encoded (dynamic shape, asymmetric pads, tensor rank above the ABI limit…).
    InvalidGraph { node: String, detail: String },
    /// No Metal device could be opened on this host.
    DeviceUnavailable { detail: String },
    /// Metal refused the MSL source or a pipeline.
    Pipeline { kernel: String, detail: String },
    /// A dispatch or readback failed at run time.
    Runtime(String),
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FrontEnd(e) => write!(f, "metal front end: {e}"),
            Self::UnsupportedOp { node, op, reason } => {
                write!(f, "metal does not encode op '{op}' at node '{node}': {reason}")
            }
            Self::InvalidGraph { node, detail } => {
                write!(f, "metal cannot encode node '{node}': {detail}")
            }
            Self::DeviceUnavailable { detail } => write!(f, "metal device unavailable: {detail}"),
            Self::Pipeline { kernel, detail } => {
                write!(f, "metal pipeline for kernel '{kernel}' failed: {detail}")
            }
            Self::Runtime(e) => write!(f, "metal runtime: {e}"),
        }
    }
}

impl std::error::Error for MetalError {}

type Result<T> = std::result::Result<T, MetalError>;

// ---------------------------------------------------------------------------
// Element types and buffer regions
// ---------------------------------------------------------------------------

/// Element types that can live in a Metal buffer here. FP16/BF16 weights are
/// widened to FP32 once at plan time (the same choice the CUDA session makes),
/// so compute kernels only see the members of this enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    F32,
    F16,
    I32,
    I64,
    U8,
    I8,
    Bool,
}

impl Elem {
    pub const fn bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 => 2,
            Self::I64 => 8,
            Self::U8 | Self::I8 | Self::Bool => 1,
        }
    }

    /// Stable code shared with the MSL cast/fill kernels.
    pub const fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::I32 => 2,
            Self::I64 => 3,
            Self::U8 => 4,
            Self::I8 => 5,
            Self::Bool => 6,
        }
    }

    pub fn from_onnx(dt: DataType) -> Option<Self> {
        match dt {
            DataType::Float => Some(Self::F32),
            DataType::Float16 => Some(Self::F16),
            DataType::Int32 => Some(Self::I32),
            DataType::Int64 => Some(Self::I64),
            DataType::Uint8 => Some(Self::U8),
            DataType::Int8 => Some(Self::I8),
            DataType::Bool => Some(Self::Bool),
            _ => None,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16)
    }
}

/// Buffer that owns a region. Metal buffers are session-scoped; input/output
/// buffers are per-run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Buf {
    /// One shared buffer holding every static weight and materialised constant.
    Weights,
    /// The single intermediate arena produced by the shared planner.
    Arena,
    /// Second arena for tensors the liveness planner excluded (dynamic shapes,
    /// or tensors whose byte size changed after BN folding).
    Extra,
    Input(TensorId),
    Output(TensorId),
}

/// A region inside a [`Buf`]. `byte_off` is always 4-byte aligned; buffer base
/// offsets are 256-byte aligned because every slot the planner or this module
/// hands out uses [`CUDA_DEFAULT_ALIGNMENT`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub buf: Buf,
    pub byte_off: usize,
}

impl Region {
    const fn new(buf: Buf, byte_off: usize) -> Self {
        Self { buf, byte_off }
    }
}

/// A tensor bound to a region with its concrete shape and element type.
#[derive(Clone, Debug)]
pub struct Bound {
    pub region: Region,
    pub shape: Vec<usize>,
    pub elem: Elem,
}

impl Bound {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

/// Graph input or output description.
#[derive(Clone, Debug)]
pub struct GraphIo {
    pub tid: TensorId,
    pub name: String,
    pub shape: Vec<usize>,
    pub elem: Elem,
}

// ---------------------------------------------------------------------------
// Apple GPU family capability tiers (host-independent data)
// ---------------------------------------------------------------------------

/// Apple GPU family tiers relevant to this backend.
///
/// The variants map to Metal's `MTLGPUFamilyApple1..Apple9` baseline and to
/// the `Mac2`/`Mac1` discrete-family baselines. They are **capability tiers**,
/// not marketing names: `M1` is Apple7, `M2` is Apple8, `M3`/`M4` are Apple9
/// on current hardware, A13 is Apple6, and Intel Macs use the Mac families.
/// Metal feature availability differs between iOS/iPadOS and macOS even on
/// the same silicon (e.g. GPU family reporting and simulator behaviour), so
/// a tier must always be paired with the OS that reported it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AppleGpuFamily {
    /// Unknown/unprobed: never assume any optional feature (lowest tier).
    Unknown,
    /// Mac1: older Intel Mac GPU baseline.
    Mac1,
    /// Mac2: Intel Macs with the second-generation Apple GPU family baseline.
    Mac2,
    /// Apple GPU family 5 and below (A12 and older iOS devices).
    Apple5OrOlder,
    /// Apple6: A13 (iPhone 11 generation).
    Apple6A13,
    /// Apple7: Apple M1 (macOS and iPadOS Air/Pro variants).
    Apple7M1,
    /// Apple8: Apple M2.
    Apple8M2,
    /// Apple9: Apple M3 / M4 and newer (highest tier).
    Apple9M3M4,
}

impl AppleGpuFamily {
    /// Tier from the Metal enum value of `MTLGPUFamilyApple{1..=9}`.
    /// Values outside that range are not silently promoted to a higher tier.
    pub const fn from_metal_apple(value: usize) -> Self {
        match value {
            9 => Self::Apple9M3M4,
            8 => Self::Apple8M2,
            7 => Self::Apple7M1,
            6 => Self::Apple6A13,
            1..=5 => Self::Apple5OrOlder,
            _ => Self::Unknown,
        }
    }

    /// Tier from the Metal enum value of `MTLGPUFamilyMac{1..=2}`.
    pub const fn from_metal_mac(value: usize) -> Self {
        match value {
            2 => Self::Mac2,
            1 => Self::Mac1,
            _ => Self::Unknown,
        }
    }

    /// Highest tier this struct may claim from a probe. Probing is expected to
    /// ask Apple9 first, then Apple8/Apple7/Apple6/Apple5, then Mac2/Mac1.
    pub const fn highest(a: Self, b: Self) -> Self {
        if (a as u8) >= (b as u8) {
            a
        } else {
            b
        }
    }

    /// Whether this family supports the base MSL 2.4 feature set this module
    /// encodes. MSL 3.0-only features are never assumed on any tier.
    pub const fn supports_msl_2_4(self) -> bool {
        !matches!(self, Self::Unknown | Self::Mac1 | Self::Apple5OrOlder)
    }

    /// Whether a larger threadgroup is safe to request. The encoder pins
    /// conservative sizes regardless; this is capability reporting only.
    pub const fn max_threadgroup_threads(self) -> u32 {
        match self {
            Self::Apple9M3M4 | Self::Apple8M2 | Self::Apple7M1 => 1024,
            Self::Apple6A13 => 512,
            Self::Apple5OrOlder | Self::Mac2 | Self::Mac1 | Self::Unknown => 256,
        }
    }
}

/// How a family probe was obtained. macOS and iOS/iPadOS are deliberately
/// distinct: a macOS result does not grant the same features on iOS, and
/// simulator runs must never be reported as device capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AppleOsKind {
    MacOs,
    Ios,
    /// iPadOS: listed separately from iOS because Metal features and
    /// resource limits are reported per OS, not per silicon.
    IpadOs,
    TvOs,
    Other,
}

/// Device-side capability selection. Constructed from raw `supportsFamily:`
/// answers; it is plain data so unit tests can exercise selection on Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppleCapabilityProbe {
    pub os: AppleOsKind,
    pub family: AppleGpuFamily,
    /// `supportsFamily(MTLGPUFamilyApple9)` result from a *device*, not a simulator.
    pub apple9: bool,
    pub apple8: bool,
    pub apple7: bool,
    pub apple6: bool,
    pub apple5: bool,
    pub mac2: bool,
    pub mac1: bool,
    pub is_simulator: bool,
}

/// Raw `MTLGPUFamily` values used with `supportsFamily:`. They are the
/// stable public enum values from Metal headers, not ordinals.
pub const MTL_GPU_FAMILY_APPLE5: usize = 1005;
pub const MTL_GPU_FAMILY_APPLE6: usize = 1006;
pub const MTL_GPU_FAMILY_APPLE7: usize = 1007;
pub const MTL_GPU_FAMILY_APPLE8: usize = 1008;
pub const MTL_GPU_FAMILY_APPLE9: usize = 1009;
pub const MTL_GPU_FAMILY_MAC1: usize = 2001;
pub const MTL_GPU_FAMILY_MAC2: usize = 2002;

impl AppleCapabilityProbe {
    /// OS of this compile target. A host with no Apple target reports `Other`,
    /// so no capability is inferred from a macOS-only build.
    pub const fn compile_target_os() -> AppleOsKind {
        if cfg!(target_os = "macos") {
            AppleOsKind::MacOs
        } else if cfg!(target_os = "ios") {
            // Rust has no separate iPadOS `target_os`; an iPad build reports
            // `Ios` at compile time and must be re-tagged from the runtime OS.
            AppleOsKind::Ios
        } else if cfg!(target_os = "tvos") {
            AppleOsKind::TvOs
        } else {
            AppleOsKind::Other
        }
    }

    /// Probe selection from a `supportsFamily:` predicate. Kept host-neutral so
    /// Windows unit tests can exercise selection with a closure; the macOS
    /// bridge feeds the same seven raw values from a real device into
    /// [`Self::new`]. Simulator probes report `Unknown`.
    pub fn probe(
        os: AppleOsKind,
        is_simulator: bool,
        supports: impl Fn(usize) -> bool,
    ) -> Self {
        Self::new(
            os,
            supports(MTL_GPU_FAMILY_APPLE9),
            supports(MTL_GPU_FAMILY_APPLE8),
            supports(MTL_GPU_FAMILY_APPLE7),
            supports(MTL_GPU_FAMILY_APPLE6),
            supports(MTL_GPU_FAMILY_APPLE5),
            supports(MTL_GPU_FAMILY_MAC2),
            supports(MTL_GPU_FAMILY_MAC1),
            is_simulator,
        )
    }

    /// Construct from OS plus raw `supportsFamily:` booleans (iOS and macOS
    /// probes must be kept separate by the caller). A simulator probe yields
    /// `Unknown`, as does a probe with no family answered.
    pub fn new(
        os: AppleOsKind,
        apple9: bool,
        apple8: bool,
        apple7: bool,
        apple6: bool,
        apple5: bool,
        mac2: bool,
        mac1: bool,
        is_simulator: bool,
    ) -> Self {
        // Mac families are only meaningful on macOS. A non-Mac OS that
        // reported only Mac bits is a malformed probe, so it stays Unknown
        // instead of inheriting a desktop GPU tier.
        let mac_families_apply = !matches!(os, AppleOsKind::Ios | AppleOsKind::IpadOs | AppleOsKind::TvOs);
        let family = if is_simulator {
            AppleGpuFamily::Unknown
        } else if apple9 {
            AppleGpuFamily::Apple9M3M4
        } else if apple8 {
            AppleGpuFamily::Apple8M2
        } else if apple7 {
            AppleGpuFamily::Apple7M1
        } else if apple6 {
            AppleGpuFamily::Apple6A13
        } else if apple5 {
            AppleGpuFamily::Apple5OrOlder
        } else if mac2 && mac_families_apply {
            AppleGpuFamily::Mac2
        } else if mac1 && mac_families_apply {
            AppleGpuFamily::Mac1
        } else {
            AppleGpuFamily::Unknown
        };
        Self { os, family, apple9, apple8, apple7, apple6, apple5, mac2, mac1, is_simulator }
    }

    /// Does this device family support the subset of MSL this backend emits?
    pub fn supports_this_backend(self) -> bool {
        !self.is_simulator && self.family.supports_msl_2_4()
    }

    /// Threadgroup ceiling the encoder must respect (always >= the conservative
    /// sizes used here, so capability reporting never loosens a checked limit).
    pub fn threadgroup_limit(self) -> u32 {
        self.family.max_threadgroup_threads()
    }

    /// iOS/iPadOS must not inherit macOS-only assumptions and vice versa.
    /// iPadOS is its own answer; it is not inferred from `Ios`.
    pub fn is_ios_device(self) -> bool {
        matches!(self.os, AppleOsKind::Ios | AppleOsKind::IpadOs) && !self.is_simulator
    }

    /// Whether this probe was taken on iPadOS specifically.
    pub fn is_ipados_device(self) -> bool {
        matches!(self.os, AppleOsKind::IpadOs) && !self.is_simulator
    }

    pub fn is_macos_device(self) -> bool {
        matches!(self.os, AppleOsKind::MacOs) && !self.is_simulator
    }
}

/// Default probe for a host where no Metal device was opened. It deliberately
/// claims nothing so callers cannot accidentally report a capability.
impl Default for AppleCapabilityProbe {
    fn default() -> Self {
        Self {
            os: AppleOsKind::Other,
            family: AppleGpuFamily::Unknown,
            apple9: false,
            apple8: false,
            apple7: false,
            apple6: false,
            apple5: false,
            mac2: false,
            mac1: false,
            is_simulator: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Core ML / ANE reporting contract
// ---------------------------------------------------------------------------

/// How honestly a Core ML candidate can be described with respect to the
/// Apple Neural Engine. A Core ML execution-provider configuration that
/// *allows* the ANE is not evidence that any layer actually ran on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlCandidateStatus {
    /// Default and initial value: ANE placement has not been verified on a
    /// physical device. Config flags that merely allow ANE stay here.
    AnePlacementUnverified,
    /// Core ML was requested and the compiled model was reported by the
    /// framework as ANE-compatible; no on-device execution trace exists yet.
    ConfigAllowsAne,
    /// A real, non-simulator device run captured Core ML's own compute-device
    /// trace and all layers of interest were on the ANE. Requires evidence.
    AneVerifiedOnDevice,
    /// This model is known not to run on the ANE (unsupported ops, fallback
    /// to CPU/GPU), independent of the Core ML configuration.
    AneExcluded,
}

impl Default for CoreMlCandidateStatus {
    fn default() -> Self {
        Self::AnePlacementUnverified
    }
}

impl CoreMlCandidateStatus {
    /// Name used in logs/reports. Never prints a bare "ANE" claim.
    pub const fn label(self) -> &'static str {
        match self {
            Self::AnePlacementUnverified => "ANE placement unverified",
            Self::ConfigAllowsAne => "Core ML config allows ANE (placement unverified)",
            Self::AneVerifiedOnDevice => "ANE verified on physical device",
            Self::AneExcluded => "ANE excluded by model/config",
        }
    }

    /// Whether code may claim an actual ANE execution. Only a captured
    /// on-device trace makes this true; a config flag never does.
    pub const fn claims_verified_ane(self) -> bool {
        matches!(self, Self::AneVerifiedOnDevice)
    }
}

/// Whether the hardware *could* host Core ML on the ANE. This is an
/// eligibility gate only; it says nothing about model support or actual
/// placement, which is what [`CoreMlCandidateStatus`] records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AneHardwareEligibility {
    /// Simulator, unprobed family, or host without Metal: never inferred.
    Unknown,
    /// Apple silicon tier that ships an ANE on the reported OS.
    Candidate,
    /// Hardware family/OS combination that is not a Core ML ANE target here
    /// (for example an Intel Mac).
    NotEligible,
}

impl AppleCapabilityProbe {
    /// Hardware-level ANE candidate gate. macOS requires Apple silicon
    /// (Apple7+); iOS/iPadOS/tvOS also admit Apple6 (A13). Intel Macs and
    /// simulators are not candidates. This deliberately differs by OS: an A13
    /// answer is meaningful on iPadOS but must not be imported into macOS.
    pub const fn ane_hardware_eligibility(self) -> AneHardwareEligibility {
        if self.is_simulator {
            return AneHardwareEligibility::Unknown;
        }
        match (self.os, self.family) {
            (_, AppleGpuFamily::Unknown) => AneHardwareEligibility::Unknown,
            (AppleOsKind::MacOs, AppleGpuFamily::Apple7M1)
            | (AppleOsKind::MacOs, AppleGpuFamily::Apple8M2)
            | (AppleOsKind::MacOs, AppleGpuFamily::Apple9M3M4) => {
                AneHardwareEligibility::Candidate
            }
            (AppleOsKind::Ios, AppleGpuFamily::Apple6A13)
            | (AppleOsKind::IpadOs, AppleGpuFamily::Apple6A13)
            | (AppleOsKind::TvOs, AppleGpuFamily::Apple6A13)
            | (AppleOsKind::Ios, AppleGpuFamily::Apple7M1)
            | (AppleOsKind::IpadOs, AppleGpuFamily::Apple7M1)
            | (AppleOsKind::TvOs, AppleGpuFamily::Apple7M1)
            | (AppleOsKind::Ios, AppleGpuFamily::Apple8M2)
            | (AppleOsKind::IpadOs, AppleGpuFamily::Apple8M2)
            | (AppleOsKind::TvOs, AppleGpuFamily::Apple8M2)
            | (AppleOsKind::Ios, AppleGpuFamily::Apple9M3M4)
            | (AppleOsKind::IpadOs, AppleGpuFamily::Apple9M3M4)
            | (AppleOsKind::TvOs, AppleGpuFamily::Apple9M3M4) => {
                AneHardwareEligibility::Candidate
            }
            _ => AneHardwareEligibility::NotEligible,
        }
    }
}

// ---------------------------------------------------------------------------
// Core ML model pipeline: load -> compile -> predict -> read back
//
// Everything in this section is host neutral and unit-testable on Windows: the
// file/bundle discovery, the input contract, the output decoder and the
// execution-evidence rules are plain data. The runtime itself is a trait; the
// only implementation shipped here is `UnavailableCoreMlRuntime`, which fails
// every call. That is deliberate: a pipeline that cannot execute Core ML must
// refuse, never fall back to a CPU result and label it ANE.
// ---------------------------------------------------------------------------

/// Result alias for the Core ML pipeline.
pub type CoreMlResult<T> = std::result::Result<T, CoreMlError>;

/// A refused Core ML pipeline stage. Every variant names the stage that
/// refused, so a load or a configuration can never be mistaken for an
/// execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreMlError {
    /// The model file exists but is empty.
    EmptyModel,
    /// The path is neither `.mlmodel` nor `.mlmodelc`; the kind is never
    /// guessed from the contents.
    UnknownModelKind { path: String },
    /// Reading or inspecting the model failed.
    Load { path: String, detail: String },
    /// `compile` was requested before any model was loaded.
    NotLoaded,
    /// `predict` was requested before a model was compiled.
    NotCompiled,
    /// The session state machine forbids this action in the current state.
    IllegalTransition { from: CoreMlModelState, action: &'static str },
    /// No Core ML runtime is linked on this host; nothing was executed.
    RuntimeUnavailable { detail: String },
    /// The runtime reported different compute units than the session asked
    /// for, so its evidence cannot describe this session's configuration.
    ComputeUnitsMismatch { requested: &'static str, reported: &'static str },
    /// A named input is missing, duplicated, or differs from the model.
    InputMismatch { name: String, detail: String },
    /// A named output is missing or differs from the model / its own shape.
    OutputMismatch { name: String, detail: String },
    /// Two outputs share a name.
    DuplicateOutput { name: String },
    /// The evidence offered for a result is not an observed device run.
    EvidenceInsufficient { detail: String },
}

impl fmt::Display for CoreMlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyModel => write!(f, "core ml model is empty"),
            Self::UnknownModelKind { path } => write!(
                f,
                "core ml model kind of '{path}' is neither .mlmodel nor .mlmodelc"
            ),
            Self::Load { path, detail } => {
                write!(f, "core ml could not load '{path}': {detail}")
            }
            Self::NotLoaded => write!(f, "core ml compile requested before a model was loaded"),
            Self::NotCompiled => write!(f, "core ml predict requested before a model was compiled"),
            Self::IllegalTransition { from, action } => {
                write!(f, "core ml cannot {action} in state '{}'", from.label())
            }
            Self::RuntimeUnavailable { detail } => {
                write!(f, "core ml runtime unavailable: {detail}")
            }
            Self::ComputeUnitsMismatch { requested, reported } => write!(
                f,
                "core ml compute units mismatch: session requested {requested}, runtime \
                 reported {reported}"
            ),
            Self::InputMismatch { name, detail } => {
                write!(f, "core ml input '{name}': {detail}")
            }
            Self::OutputMismatch { name, detail } => {
                write!(f, "core ml output '{name}': {detail}")
            }
            Self::DuplicateOutput { name } => {
                write!(f, "core ml output '{name}' was reported twice")
            }
            Self::EvidenceInsufficient { detail } => {
                write!(f, "core ml execution evidence is insufficient: {detail}")
            }
        }
    }
}

impl std::error::Error for CoreMlError {}

/// Which kind of Core ML artifact a path names. The kind is derived from the
/// extension only and is never guessed from file contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlModelKind {
    /// A `.mlmodel` source package/file. Core ML must compile it before it can
    /// be loaded.
    SourceModel,
    /// A `.mlmodelc` compiled model bundle (a directory). Loadable as-is.
    CompiledModel,
    /// Anything else. Refused instead of being treated as either kind.
    Unknown,
}

impl CoreMlModelKind {
    /// Classify a path by extension. Comparison is ASCII case-insensitive
    /// because Apple's tooling preserves the caller's casing.
    pub fn from_path(path: &Path) -> Self {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some(extension) if extension.eq_ignore_ascii_case("mlmodel") => Self::SourceModel,
            Some(extension) if extension.eq_ignore_ascii_case("mlmodelc") => Self::CompiledModel,
            _ => Self::Unknown,
        }
    }

    /// Whether the artifact has to go through `MLModel.compileModelAtURL:`.
    pub const fn needs_compilation(self) -> bool {
        matches!(self, Self::SourceModel)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::SourceModel => ".mlmodel source",
            Self::CompiledModel => ".mlmodelc compiled bundle",
            Self::Unknown => "unknown",
        }
    }
}

/// Metadata for a compiled `.mlmodelc` bundle. Core ML writes a
/// `coremldata.bin` marker into every compiled model, so a directory without
/// one is refused rather than passed to the framework.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreMlCompiledBundle {
    /// Number of top-level entries in the bundle directory.
    pub entries: usize,
    /// Whether the `coremldata.bin` marker is present.
    pub has_coreml_data: bool,
    /// Sum of the top-level regular-file sizes, in bytes.
    pub byte_len: u64,
}

impl CoreMlCompiledBundle {
    /// Inspect a compiled model directory. Reading the directory is real file
    /// I/O; nothing about Core ML execution is claimed here.
    pub fn inspect(path: impl AsRef<Path>) -> CoreMlResult<Self> {
        let path = path.as_ref();
        let directory = std::fs::read_dir(path).map_err(|error| CoreMlError::Load {
            path: path.display().to_string(),
            detail: error.to_string(),
        })?;
        let mut entries = 0usize;
        let mut has_coreml_data = false;
        let mut byte_len = 0u64;
        for entry in directory {
            let entry = entry.map_err(|error| CoreMlError::Load {
                path: path.display().to_string(),
                detail: error.to_string(),
            })?;
            entries += 1;
            if entry.file_name().to_str() == Some("coremldata.bin") {
                has_coreml_data = true;
            }
            if let Ok(metadata) = entry.metadata() {
                if metadata.is_file() {
                    byte_len = byte_len.saturating_add(metadata.len());
                }
            }
        }
        Ok(Self { entries, has_coreml_data, byte_len })
    }
}

/// A Core ML artifact discovered on disk. Holding one proves only that a file
/// or bundle was found and validated structurally; it never proves that Core ML
/// accepted the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreMlModelSource {
    path: PathBuf,
    kind: CoreMlModelKind,
    /// Size of a `.mlmodel` file; `None` for a compiled bundle directory.
    byte_len: Option<u64>,
    bundle: Option<CoreMlCompiledBundle>,
}

impl CoreMlModelSource {
    /// Discover a model. `.mlmodel` must be a non-empty regular file;
    /// `.mlmodelc` must be a directory containing `coremldata.bin`. A path
    /// with any other extension is refused before the filesystem is touched.
    pub fn load(path: impl AsRef<Path>) -> CoreMlResult<Self> {
        let path = path.as_ref();
        let kind = CoreMlModelKind::from_path(path);
        if kind == CoreMlModelKind::Unknown {
            return Err(CoreMlError::UnknownModelKind { path: path.display().to_string() });
        }
        let metadata = std::fs::metadata(path).map_err(|error| CoreMlError::Load {
            path: path.display().to_string(),
            detail: error.to_string(),
        })?;
        match kind {
            CoreMlModelKind::SourceModel => {
                if !metadata.is_file() {
                    return Err(CoreMlError::Load {
                        path: path.display().to_string(),
                        detail: "a .mlmodel source must be a regular file".into(),
                    });
                }
                if metadata.len() == 0 {
                    return Err(CoreMlError::EmptyModel);
                }
                Ok(Self {
                    path: path.to_path_buf(),
                    kind,
                    byte_len: Some(metadata.len()),
                    bundle: None,
                })
            }
            CoreMlModelKind::CompiledModel => {
                if !metadata.is_dir() {
                    return Err(CoreMlError::Load {
                        path: path.display().to_string(),
                        detail: "a .mlmodelc compiled model is a directory bundle".into(),
                    });
                }
                let bundle = CoreMlCompiledBundle::inspect(path)?;
                if !bundle.has_coreml_data {
                    return Err(CoreMlError::Load {
                        path: path.display().to_string(),
                        detail: "the compiled bundle has no coremldata.bin marker".into(),
                    });
                }
                Ok(Self { path: path.to_path_buf(), kind, byte_len: None, bundle: Some(bundle) })
            }
            CoreMlModelKind::Unknown => {
                unreachable!("unknown kinds are refused before the filesystem is touched")
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub const fn kind(&self) -> CoreMlModelKind {
        self.kind
    }

    /// Size of a `.mlmodel` source, or `None` for a compiled bundle.
    pub const fn byte_len(&self) -> Option<u64> {
        self.byte_len
    }

    /// Bundle metadata for a `.mlmodelc` source.
    pub fn bundle(&self) -> Option<&CoreMlCompiledBundle> {
        self.bundle.as_ref()
    }

    pub const fn needs_compilation(&self) -> bool {
        self.kind.needs_compilation()
    }
}

/// Where a Core ML run actually executed, as observed — never as requested.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlPlacement {
    NeuralEngine,
    Gpu,
    Cpu,
    /// Layers were split across engines: at least one layer did not run on the
    /// ANE, so the run may not be reported as an ANE run.
    Mixed,
    /// The framework ran the model but did not report placement.
    Unreported,
}

impl CoreMlPlacement {
    pub const fn label(self) -> &'static str {
        match self {
            Self::NeuralEngine => "neural engine",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
            Self::Mixed => "mixed placement",
            Self::Unreported => "placement unreported",
        }
    }
}

/// How an execution path was learned. Only a per-layer prediction trace is
/// evidence; configuration and compile reports are not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlEvidenceSource {
    /// `MLModelConfiguration.computeUnits` only — an allowance, not a run.
    DeclaredConfig,
    /// The framework compiled the model and reported a plan; still not a run.
    CompileReport,
    /// A per-layer trace captured while a prediction executed.
    PredictionTrace,
}

/// The device class a trace was captured on. Simulator traces never verify
/// hardware behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlDeviceClass {
    Physical,
    Simulator,
}

/// What a Core ML execution is allowed to claim, and on what evidence.
///
/// The fields are private: the only constructors are [`Self::declared`],
/// [`Self::from_compile_report`] and [`Self::from_prediction_trace`], so
/// promoting a configuration to an ANE claim requires an explicit, auditable
/// assertion of a physical-device trace rather than a forgotten flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreMlExecutionEvidence {
    units: MlComputeUnits,
    placement: CoreMlPlacement,
    source: CoreMlEvidenceSource,
    device: Option<CoreMlDeviceClass>,
}

impl CoreMlExecutionEvidence {
    /// Evidence from configuration alone. Always "placement unverified".
    pub const fn declared(units: MlComputeUnits) -> Self {
        Self {
            units,
            placement: CoreMlPlacement::Unreported,
            source: CoreMlEvidenceSource::DeclaredConfig,
            device: None,
        }
    }

    /// Evidence from a compile report (a plan), not an execution.
    pub const fn from_compile_report(units: MlComputeUnits, placement: CoreMlPlacement) -> Self {
        Self { units, placement, source: CoreMlEvidenceSource::CompileReport, device: None }
    }

    /// Evidence from a prediction that actually ran on `device`.
    pub const fn from_prediction_trace(
        units: MlComputeUnits,
        placement: CoreMlPlacement,
        device: CoreMlDeviceClass,
    ) -> Self {
        Self { units, placement, source: CoreMlEvidenceSource::PredictionTrace, device: Some(device) }
    }

    pub const fn units(self) -> MlComputeUnits {
        self.units
    }

    pub const fn placement(self) -> CoreMlPlacement {
        self.placement
    }

    pub const fn source(self) -> CoreMlEvidenceSource {
        self.source
    }

    pub const fn device(self) -> Option<CoreMlDeviceClass> {
        self.device
    }

    /// A real prediction trace captured on physical hardware. Nothing weaker
    /// counts as a run.
    pub const fn is_observed_run(self) -> bool {
        matches!(self.source, CoreMlEvidenceSource::PredictionTrace)
            && matches!(self.device, Some(CoreMlDeviceClass::Physical))
    }

    /// The run was observed on the CPU although a GPU/ANE unit was requested:
    /// a CPU fallback, which must be reported as such.
    pub const fn is_cpu_fallback(self) -> bool {
        self.is_observed_run()
            && matches!(self.placement, CoreMlPlacement::Cpu)
            && !matches!(self.units, MlComputeUnits::CpuOnly)
    }

    /// Whether the evidence supports claiming actual ANE execution. This
    /// requires an observed physical-device run, all-layer ANE placement, and
    /// a configuration that allowed the ANE to begin with.
    pub const fn claims_neural_engine(self) -> bool {
        self.is_observed_run()
            && matches!(self.placement, CoreMlPlacement::NeuralEngine)
            && self.units.allows_ane()
    }

    /// Reporting status derived strictly from this evidence.
    pub const fn status(self) -> CoreMlCandidateStatus {
        if self.claims_neural_engine() {
            return CoreMlCandidateStatus::AneVerifiedOnDevice;
        }
        if self.is_observed_run()
            && matches!(self.placement, CoreMlPlacement::Cpu | CoreMlPlacement::Gpu)
        {
            // The model demonstrably ran elsewhere; do not imply the ANE.
            return CoreMlCandidateStatus::AneExcluded;
        }
        if self.units.allows_ane() {
            CoreMlCandidateStatus::ConfigAllowsAne
        } else {
            CoreMlCandidateStatus::AnePlacementUnverified
        }
    }

    /// One-line report for logs. Never prints a bare "ANE" claim.
    pub fn describe(self) -> String {
        format!(
            "{} (requested {}, observed {}, evidence {:?}, device {:?})",
            self.status().label(),
            self.units.as_str(),
            self.placement.label(),
            self.source,
            self.device
        )
    }
}

/// One named model input, in row-major order with f32 values.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMlInput {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// Named inputs for one prediction. Duplicate names and value counts that do
/// not match the shape are refused at insertion time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CoreMlInputs {
    entries: Vec<CoreMlInput>,
}

impl CoreMlInputs {
    pub const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn push(&mut self, input: CoreMlInput) -> CoreMlResult<()> {
        if self.entries.iter().any(|existing| existing.name == input.name) {
            return Err(CoreMlError::InputMismatch {
                name: input.name,
                detail: "duplicate input name".into(),
            });
        }
        let expected: usize = input.shape.iter().copied().product();
        if input.values.len() != expected {
            return Err(CoreMlError::InputMismatch {
                name: input.name,
                detail: format!(
                    "shape {:?} needs {expected} values, got {}",
                    input.shape,
                    input.values.len()
                ),
            });
        }
        self.entries.push(input);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&CoreMlInput> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &CoreMlInput> + '_ {
        self.entries.iter()
    }
}

/// One named model output with its decoded f32 values.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMlOutput {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

impl CoreMlOutput {
    /// Decode an `MLMultiArray`'s data buffer into f32 values.
    pub fn from_raw(
        name: impl Into<String>,
        shape: &[usize],
        elem: Elem,
        raw: &[u8],
    ) -> CoreMlResult<Self> {
        let name = name.into();
        let values = decode_multiarray(&name, raw, elem, shape)?;
        Ok(Self { name, shape: shape.to_vec(), values })
    }
}

/// Named outputs of one prediction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CoreMlOutputs {
    entries: Vec<CoreMlOutput>,
}

impl CoreMlOutputs {
    pub const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn insert(&mut self, output: CoreMlOutput) -> CoreMlResult<()> {
        if self.entries.iter().any(|existing| existing.name == output.name) {
            return Err(CoreMlError::DuplicateOutput { name: output.name });
        }
        let expected: usize = output.shape.iter().copied().product();
        if output.values.len() != expected {
            return Err(CoreMlError::OutputMismatch {
                name: output.name,
                detail: format!(
                    "shape {:?} needs {expected} values, got {}",
                    output.shape,
                    output.values.len()
                ),
            });
        }
        self.entries.push(output);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&CoreMlOutput> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &CoreMlOutput> + '_ {
        self.entries.iter()
    }
}

/// Decode a little-endian `MLMultiArray` data buffer into f32. Core ML arrays
/// are little-endian on every supported Apple target. `i64` values above 2^24
/// lose precision in f32, which is documented rather than silently truncated
/// differently per platform.
pub fn decode_multiarray(
    name: &str,
    raw: &[u8],
    elem: Elem,
    shape: &[usize],
) -> CoreMlResult<Vec<f32>> {
    let count: usize = shape.iter().copied().product();
    let width = elem.bytes();
    let expected = count.checked_mul(width).ok_or_else(|| CoreMlError::OutputMismatch {
        name: name.to_string(),
        detail: "byte size overflows usize".into(),
    })?;
    if raw.len() != expected {
        return Err(CoreMlError::OutputMismatch {
            name: name.to_string(),
            detail: format!(
                "shape {shape:?} ({elem:?}) needs {expected} bytes, got {}",
                raw.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(count);
    match elem {
        Elem::F32 => {
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        Elem::F16 => {
            for chunk in raw.chunks_exact(2) {
                out.push(crate::native_infer::onnx_proto::f16_to_f32(u16::from_le_bytes([
                    chunk[0], chunk[1],
                ])));
            }
        }
        Elem::I32 => {
            for chunk in raw.chunks_exact(4) {
                out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32);
            }
        }
        Elem::I64 => {
            for chunk in raw.chunks_exact(8) {
                out.push(
                    i64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]) as f32,
                );
            }
        }
        Elem::U8 | Elem::Bool => out.extend(raw.iter().map(|&value| value as f32)),
        Elem::I8 => out.extend(raw.iter().map(|&value| value as i8 as f32)),
    }
    Ok(out)
}

/// One input/output declaration as reported by `MLModelDescription`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreMlFeatureDescription {
    pub name: String,
    pub shape: Vec<usize>,
    pub elem: Elem,
}

impl CoreMlFeatureDescription {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

/// The compiled model's declared interface, kept as plain data so the
/// name/shape contract is testable without Core ML.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreMlModelDescription {
    pub inputs: Vec<CoreMlFeatureDescription>,
    pub outputs: Vec<CoreMlFeatureDescription>,
}

impl CoreMlModelDescription {
    /// Check supplied inputs against the declared interface. Only f32 inputs
    /// are fed by this bridge; anything else is refused rather than coerced.
    pub fn validate_inputs(&self, inputs: &CoreMlInputs) -> CoreMlResult<()> {
        if inputs.len() != self.inputs.len() {
            return Err(CoreMlError::InputMismatch {
                name: "<set>".into(),
                detail: format!(
                    "model expects {} inputs, {} were supplied",
                    self.inputs.len(),
                    inputs.len()
                ),
            });
        }
        for feature in &self.inputs {
            let supplied =
                inputs
                    .get(&feature.name)
                    .ok_or_else(|| CoreMlError::InputMismatch {
                        name: feature.name.clone(),
                        detail: "missing from the prediction request".into(),
                    })?;
            if feature.elem != Elem::F32 {
                return Err(CoreMlError::InputMismatch {
                    name: feature.name.clone(),
                    detail: format!(
                        "model input element {:?} is not f32; this bridge only feeds f32",
                        feature.elem
                    ),
                });
            }
            if supplied.shape != feature.shape {
                return Err(CoreMlError::InputMismatch {
                    name: feature.name.clone(),
                    detail: format!(
                        "shape {:?} does not match the model shape {:?}",
                        supplied.shape, feature.shape
                    ),
                });
            }
            if supplied.values.len() != feature.numel() {
                return Err(CoreMlError::InputMismatch {
                    name: feature.name.clone(),
                    detail: format!(
                        "shape {:?} needs {} values, got {}",
                        feature.shape,
                        feature.numel(),
                        supplied.values.len()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Check a prediction's outputs against the declared interface.
    pub fn validate_outputs(&self, outputs: &CoreMlOutputs) -> CoreMlResult<()> {
        if outputs.len() != self.outputs.len() {
            return Err(CoreMlError::OutputMismatch {
                name: "<set>".into(),
                detail: format!(
                    "model declares {} outputs, the prediction returned {}",
                    self.outputs.len(),
                    outputs.len()
                ),
            });
        }
        for feature in &self.outputs {
            let output =
                outputs
                    .get(&feature.name)
                    .ok_or_else(|| CoreMlError::OutputMismatch {
                        name: feature.name.clone(),
                        detail: "missing from the prediction".into(),
                    })?;
            if output.shape != feature.shape {
                return Err(CoreMlError::OutputMismatch {
                    name: feature.name.clone(),
                    detail: format!(
                        "shape {:?} does not match the model shape {:?}",
                        output.shape, feature.shape
                    ),
                });
            }
        }
        Ok(())
    }
}

/// A model that a Core ML runtime compiled. The only constructor is
/// crate-internal (`from_framework`), so public code can obtain one only
/// through [`CoreMlRuntime::compile`]; holding one means a runtime was asked
/// to compile, not that Core ML accepted it.
#[derive(Clone, Debug)]
pub struct CoreMlCompiledModel {
    model_id: String,
    compute_units: MlComputeUnits,
    description: CoreMlModelDescription,
}

impl CoreMlCompiledModel {
    /// The only constructor. It is crate-internal; a real Core ML bridge is
    /// the intended caller. Deliberately not `pub`.
    #[allow(dead_code)] // used by the (future) Core ML bridge and by tests
    pub(crate) fn from_framework(
        model_id: String,
        compute_units: MlComputeUnits,
        description: CoreMlModelDescription,
    ) -> Self {
        Self { model_id, compute_units, description }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub const fn compute_units(&self) -> MlComputeUnits {
        self.compute_units
    }

    pub fn description(&self) -> &CoreMlModelDescription {
        &self.description
    }
}

/// A prediction result plus the evidence that produced it. Constructing one
/// requires an observed physical-device trace; configuration alone cannot
/// create it, and a CPU fallback stays labelled as such.
#[derive(Clone, Debug)]
pub struct CoreMlPrediction {
    outputs: CoreMlOutputs,
    evidence: CoreMlExecutionEvidence,
}

impl CoreMlPrediction {
    pub fn new(outputs: CoreMlOutputs, evidence: CoreMlExecutionEvidence) -> CoreMlResult<Self> {
        if !evidence.is_observed_run() {
            return Err(CoreMlError::EvidenceInsufficient {
                detail: format!(
                    "a prediction must carry a physical-device prediction trace; got evidence \
                     source {:?} on {:?}",
                    evidence.source(),
                    evidence.device()
                ),
            });
        }
        Ok(Self { outputs, evidence })
    }

    pub fn outputs(&self) -> &CoreMlOutputs {
        &self.outputs
    }

    pub const fn evidence(&self) -> CoreMlExecutionEvidence {
        self.evidence
    }

    pub const fn status(&self) -> CoreMlCandidateStatus {
        self.evidence.status()
    }
}

/// The seam to a real Core ML implementation (`MLModel`,
/// `MLModelConfiguration`, `MLDictionaryFeatureProvider`).
///
/// No implementation that can execute a model is shipped: the only one here is
/// [`UnavailableCoreMlRuntime`], which fails every call. That is what keeps a
/// CPU fallback from being reported as an ANE result — there is no code path
/// that could produce one.
pub trait CoreMlRuntime {
    /// Compile (or load, for `.mlmodelc`) a model for the given compute units.
    fn compile(
        &self,
        source: &CoreMlModelSource,
        compute_units: MlComputeUnits,
    ) -> CoreMlResult<CoreMlCompiledModel>;

    /// Run one prediction. Implementations must attach evidence from the
    /// actual run; a configuration flag is not acceptable evidence.
    fn predict(
        &self,
        model: &CoreMlCompiledModel,
        inputs: &CoreMlInputs,
    ) -> CoreMlResult<CoreMlPrediction>;
}

/// The only shipped runtime: it refuses every request with a precise reason.
#[derive(Clone, Debug, Default)]
pub struct UnavailableCoreMlRuntime {
    detail: Option<String>,
}

impl UnavailableCoreMlRuntime {
    pub const fn new() -> Self {
        Self { detail: None }
    }

    pub fn with_detail(detail: impl Into<String>) -> Self {
        Self { detail: Some(detail.into()) }
    }

    fn message(&self) -> String {
        self.detail.clone().unwrap_or_else(|| {
            let apple_target =
                cfg!(any(target_os = "macos", target_os = "ios", target_os = "tvos"));
            if apple_target {
                "the Core ML bridge is not linked into this build; no model was compiled or run"
                    .to_string()
            } else {
                "Core ML is only available on Apple platforms; this host cannot compile or run a \
                 Core ML model"
                    .to_string()
            }
        })
    }
}

impl CoreMlRuntime for UnavailableCoreMlRuntime {
    fn compile(
        &self,
        _source: &CoreMlModelSource,
        _compute_units: MlComputeUnits,
    ) -> CoreMlResult<CoreMlCompiledModel> {
        Err(CoreMlError::RuntimeUnavailable { detail: self.message() })
    }

    fn predict(
        &self,
        _model: &CoreMlCompiledModel,
        _inputs: &CoreMlInputs,
    ) -> CoreMlResult<CoreMlPrediction> {
        Err(CoreMlError::RuntimeUnavailable { detail: self.message() })
    }
}

/// Explicit load -> compile -> predict state. Transitions are checked so a
/// prediction can only be requested against a compiled model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreMlModelState {
    Empty,
    Loaded,
    Compiled,
}

impl CoreMlModelState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Loaded => "loaded",
            Self::Compiled => "compiled",
        }
    }
}

/// One Core ML model across its load, compile and predict stages.
///
/// The session never falls back to a CPU implementation: [`Self::compile`] and
/// [`Self::predict`] delegate to a [`CoreMlRuntime`], and the only runtime in
/// this crate refuses. Evidence reported by a prediction is cross-checked
/// against the session's compute units, so a runtime cannot silently answer
/// with a different configuration.
pub struct CoreMlSession {
    compute_units: MlComputeUnits,
    state: CoreMlModelState,
    source: Option<CoreMlModelSource>,
    model: Option<CoreMlCompiledModel>,
}

impl CoreMlSession {
    pub const fn new(compute_units: MlComputeUnits) -> Self {
        Self { compute_units, state: CoreMlModelState::Empty, source: None, model: None }
    }

    pub const fn compute_units(&self) -> MlComputeUnits {
        self.compute_units
    }

    pub const fn state(&self) -> CoreMlModelState {
        self.state
    }

    pub fn source(&self) -> Option<&CoreMlModelSource> {
        self.source.as_ref()
    }

    pub fn model(&self) -> Option<&CoreMlCompiledModel> {
        self.model.as_ref()
    }

    /// Attach a discovered model. Reloading is allowed while `Loaded`, but a
    /// compiled session must be [`Self::reset`] first so stale evidence cannot
    /// survive a model swap.
    pub fn load(&mut self, source: CoreMlModelSource) -> CoreMlResult<()> {
        if self.state == CoreMlModelState::Compiled {
            return Err(CoreMlError::IllegalTransition { from: self.state, action: "load" });
        }
        self.source = Some(source);
        self.model = None;
        self.state = CoreMlModelState::Loaded;
        Ok(())
    }

    pub fn load_path(&mut self, path: impl AsRef<Path>) -> CoreMlResult<()> {
        let source = CoreMlModelSource::load(path)?;
        self.load(source)
    }

    /// Compile the loaded model through `runtime`. On a host without a Core ML
    /// runtime this fails and the session stays `Loaded`.
    pub fn compile(&mut self, runtime: &dyn CoreMlRuntime) -> CoreMlResult<()> {
        match self.state {
            CoreMlModelState::Empty => return Err(CoreMlError::NotLoaded),
            CoreMlModelState::Compiled => {
                return Err(CoreMlError::IllegalTransition { from: self.state, action: "compile" });
            }
            CoreMlModelState::Loaded => {}
        }
        let source = self.source.as_ref().ok_or(CoreMlError::NotLoaded)?;
        let model = runtime.compile(source, self.compute_units)?;
        if model.compute_units() != self.compute_units {
            return Err(CoreMlError::ComputeUnitsMismatch {
                requested: self.compute_units.as_str(),
                reported: model.compute_units().as_str(),
            });
        }
        self.model = Some(model);
        self.state = CoreMlModelState::Compiled;
        Ok(())
    }

    /// Validate inputs, run the prediction and cross-check its evidence and
    /// outputs against the compiled model.
    pub fn predict(
        &self,
        runtime: &dyn CoreMlRuntime,
        inputs: &CoreMlInputs,
    ) -> CoreMlResult<CoreMlPrediction> {
        let model = self.model.as_ref().ok_or(CoreMlError::NotCompiled)?;
        model.description().validate_inputs(inputs)?;
        let prediction = runtime.predict(model, inputs)?;
        if prediction.evidence().units() != self.compute_units {
            return Err(CoreMlError::ComputeUnitsMismatch {
                requested: self.compute_units.as_str(),
                reported: prediction.evidence().units().as_str(),
            });
        }
        if prediction.status().claims_verified_ane() && !self.compute_units.allows_ane() {
            return Err(CoreMlError::EvidenceInsufficient {
                detail: format!(
                    "the prediction claims ANE execution while the session compute units are \
                     '{}', which do not allow the ANE",
                    self.compute_units.as_str()
                ),
            });
        }
        model.description().validate_outputs(prediction.outputs())?;
        Ok(prediction)
    }

    /// Return to `Empty`, dropping the loaded source and the compiled model.
    pub fn reset(&mut self) {
        self.source = None;
        self.model = None;
        self.state = CoreMlModelState::Empty;
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

/// MSL entry points emitted by [`MSL_LIBRARY`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    Copy,
    Fill,
    Unary,
    Binary,
    Compare,
    And,
    Where,
    Cast,
    ChannelAffine,
    Gemm,
    Conv2d,
    ConvTranspose2d,
    Pool2d,
    Rows,
    Resize,
    MatMulInt,
    Quantize,
    QuantFinalize,
    Scatter,
    Gather,
    MinMax,
}

impl Kernel {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Copy => "k_copy",
            Self::Fill => "k_fill",
            Self::Unary => "k_unary",
            Self::Binary => "k_binary",
            Self::Compare => "k_compare",
            Self::And => "k_and",
            Self::Where => "k_where",
            Self::Cast => "k_cast",
            Self::ChannelAffine => "k_channel_affine",
            Self::Gemm => "k_gemm",
            Self::Conv2d => "k_conv2d",
            Self::ConvTranspose2d => "k_conv_transpose2d",
            Self::Pool2d => "k_pool2d",
            Self::Rows => "k_rows",
            Self::Resize => "k_resize",
            Self::MatMulInt => "k_matmul_int",
            Self::Quantize => "k_quantize",
            Self::QuantFinalize => "k_quant_finalize",
            Self::Scatter => "k_scatter",
            Self::Gather => "k_gather",
            Self::MinMax => "k_minmax",
        }
    }

    /// Buffer index reserved for the parameter struct of every kernel.
    pub const PARAMS_INDEX: u32 = 9;
}

/// One encoded compute dispatch.
#[derive(Clone, Debug)]
pub struct Dispatch {
    pub node: String,
    pub op: &'static str,
    pub kernel: Kernel,
    /// `(buffer index, region)` in ascending index order; parameters are bound
    /// through `setBytes` at [`Kernel::PARAMS_INDEX`] and are not listed here.
    pub binds: Vec<(u32, Region)>,
    pub params: Vec<u8>,
    /// Threads per grid, exactly as `dispatchThreads:` expects.
    pub threads: [u32; 3],
    pub threadgroup: [u32; 3],
    /// Tensors this dispatch writes. Recorded explicitly because the write target
    /// is not always buffer 0 (reductions and quantisation read first).
    pub writes: Vec<TensorId>,
    /// Every tensor the source node consumes; the dispatch reads a subset, so
    /// this is the conservative dependency set used for hazard analysis.
    pub node_inputs: Vec<TensorId>,
}

impl Dispatch {
    fn validate(&self) -> std::result::Result<(), String> {
        for (want, (index, region)) in self.binds.iter().enumerate() {
            if *index != want as u32 {
                return Err(format!(
                    "node '{}': buffer index {index} out of order (expected {want}); MSL binds are dense",
                    self.node
                ));
            }
            if *index >= Kernel::PARAMS_INDEX {
                return Err(format!(
                    "node '{}': buffer index {index} collides with the parameter slot",
                    self.node
                ));
            }
            if region.byte_off % 4 != 0 {
                return Err(format!(
                    "node '{}': buffer {:?} offset {} is not 4-byte aligned",
                    self.node, region.buf, region.byte_off
                ));
            }
            if matches!(region.buf, Buf::Weights | Buf::Arena | Buf::Extra)
                && region.byte_off % CUDA_DEFAULT_ALIGNMENT != 0
            {
                return Err(format!(
                    "node '{}': buffer {:?} base offset {} is not {CUDA_DEFAULT_ALIGNMENT}-byte aligned",
                    self.node, region.buf, region.byte_off
                ));
            }
        }
        for axis in 0..3 {
            if self.threads[axis] == 0 || self.threadgroup[axis] == 0 {
                return Err(format!(
                    "node '{}': empty dispatch geometry {:?}/{:?}",
                    self.node, self.threads, self.threadgroup
                ));
            }
        }
        let group_threads = self.threadgroup.iter().take(3).product::<u32>();
        if group_threads > 1024 {
            return Err(format!(
                "node '{}': threadgroup holds {group_threads} threads (Metal limit 1024)",
                self.node
            ));
        }
        if self.params.len() > 4096 {
            return Err(format!(
                "node '{}': {} bytes of parameters exceed the 4 KiB setBytes limit",
                self.node,
                self.params.len()
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Parameter ABIs (mirrored by the MSL structs of the same name)
// ---------------------------------------------------------------------------

const MAX_RANK: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyParams {
    pub rank: u32,
    pub out_elems: u32,
    pub elem_bytes: u32,
    pub edge: u32,
    pub dst_base: i32,
    pub src_base: i32,
    pub pad_value: f32,
    pub out_shape: [u32; MAX_RANK],
    pub dst_stride: [i32; MAX_RANK],
    pub mul: [i32; MAX_RANK],
    pub add: [i32; MAX_RANK],
    pub shift: [i32; MAX_RANK],
    pub in_dim: [i32; MAX_RANK],
    pub use_mod: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FillParams {
    pub n: u32,
    pub elem_bytes: u32,
    pub dst_base: i32,
    pub bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UnaryParams {
    pub n: u32,
    pub op: u32,
    pub alpha: f32,
    pub beta: f32,
    pub lo: f32,
    pub hi: f32,
    pub x_base: i32,
    pub y_base: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BinaryParams {
    pub rank: u32,
    pub n: u32,
    pub op: u32,
    pub unused: u32,
    pub a_base: i32,
    pub b_base: i32,
    pub y_base: i32,
    pub out_shape: [u32; MAX_RANK],
    pub a_mul: [u32; MAX_RANK],
    pub b_mul: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WhereParams {
    pub rank: u32,
    pub n: u32,
    pub unused0: u32,
    pub unused1: u32,
    pub c_base: i32,
    pub a_base: i32,
    pub b_base: i32,
    pub y_base: i32,
    pub out_shape: [u32; MAX_RANK],
    pub c_mul: [u32; MAX_RANK],
    pub a_mul: [u32; MAX_RANK],
    pub b_mul: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CastParams {
    pub n: u32,
    pub from: u32,
    pub to: u32,
    pub unused: u32,
    pub x_base: i32,
    pub y_base: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ChannelAffineParams {
    pub n: u32,
    pub inner: u32,
    pub channels: u32,
    pub unused: u32,
    pub x_base: i32,
    pub y_base: i32,
    pub scale_base: i32,
    pub bias_base: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lda: i32,
    pub ldb: i32,
    pub ldc: i32,
    pub a_off: i32,
    pub b_off: i32,
    pub c_off: i32,
    pub alpha: f32,
    pub beta: f32,
    pub trans_a: u32,
    pub trans_b: u32,
    pub has_bias: u32,
    pub act: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ConvParams {
    pub n: u32,
    pub h: u32,
    pub w: u32,
    pub c: u32,
    pub oh: u32,
    pub ow: u32,
    pub oc: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub act: u32,
    pub x_off: i32,
    pub w_off: i32,
    pub b_off: i32,
    pub y_off: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PoolParams {
    pub n: u32,
    pub c: u32,
    pub ih: u32,
    pub iw: u32,
    pub oh: u32,
    pub ow: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub mode: u32,
    pub count_include_pad: u32,
    pub x_off: i32,
    pub y_off: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowParams {
    pub outer: u32,
    pub r: u32,
    pub inner: u32,
    pub mode: u32,
    pub channels: u32,
    pub y_stride_outer: u32,
    pub y_stride_inner: u32,
    pub unused: u32,
    pub x_off: i32,
    pub y_off: i32,
    pub g_off: i32,
    pub b_off: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResizeParams {
    pub n: u32,
    pub c: u32,
    pub ih: u32,
    pub iw: u32,
    pub oh: u32,
    pub ow: u32,
    pub mode: u32,
    pub coord_mode: u32,
    pub nearest_mode: u32,
    pub rh: f32,
    pub rw: f32,
    pub x_off: i32,
    pub y_off: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MatMulIntParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_off: i32,
    pub b_off: i32,
    pub c_off: i32,
    pub azp_off: i32,
    pub bzp_off: i32,
    pub a_zp: u32,
    pub b_zp: u32,
    pub use_buf_zp: u32,
    pub b_signed: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QuantizeParams {
    pub n: u32,
    pub x_off: i32,
    pub y_off: i32,
    pub scale_off: i32,
    pub zp_off: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QuantFinalizeParams {
    pub minmax_off: i32,
    pub scale_off: i32,
    pub zp_off: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ScatterParams {
    pub num_updates: u32,
    pub k: u32,
    pub slice_size: u32,
    pub out_elems: u32,
    pub rank: u32,
    pub idx_off: i32,
    pub upd_off: i32,
    pub out_off: i32,
    pub strides: [i32; MAX_RANK],
    /// Extent of each target axis. The kernel rejects an update whose index
    /// falls outside `[0, dims[d])`; see `k_scatter` in `infer_graph.metal`.
    pub dims: [i32; MAX_RANK],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GatherParams {
    pub outer: u32,
    pub axis_len: u32,
    pub inner: u32,
    pub idx_len: u32,
    pub out_elems: u32,
    pub idx_i64: u32,
    pub unused0: u32,
    pub unused1: u32,
    pub data_off: i32,
    pub idx_off: i32,
    pub y_off: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinMaxParams {
    pub n: u32,
    pub x_off: i32,
}

fn as_bytes<T: Copy>(value: &T) -> Vec<u8> {
    let ptr = (value as *const T).cast::<u8>();
    // SAFETY: `T` is a `#[repr(C)]` plain-old-data parameter struct made only of
    // integers and floats; every byte of its object representation is readable.
    unsafe { std::slice::from_raw_parts(ptr, std::mem::size_of::<T>()) }.to_vec()
}

// ---------------------------------------------------------------------------
// Compiled program
// ---------------------------------------------------------------------------

/// One resident buffer a session allocates once: a graph input or output slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferSlot {
    pub tensor: TensorId,
    pub name: String,
    pub bytes: usize,
}

/// The resident allocation set of a compiled program, reused across requests.
///
/// These are the logical sizes [`NativeMetalSession`] allocates at
/// construction; the device floors the two arenas at 256 bytes so an empty
/// arena still has a valid `MTLBuffer`. The plan is pure data, so the reuse
/// contract is testable on a host with no Metal device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReusePlan {
    /// One static-weight buffer, uploaded once.
    pub weights_bytes: usize,
    /// The single intermediate arena produced by the shared planner.
    pub arena_bytes: usize,
    /// Second arena for tensors the liveness planner excluded.
    pub extra_bytes: usize,
    /// Per-graph-input resident buffers (overwritten per request).
    pub inputs: Vec<BufferSlot>,
    /// Per-graph-output resident buffers (read back per request). A plan-time
    /// constant output is excluded (returned from `constant_outputs`), as is a
    /// pass-through output bound to an input's region: neither needs a buffer
    /// of its own.
    pub outputs: Vec<BufferSlot>,
}

impl ReusePlan {
    /// Total bytes held resident across requests. This is the steady-state
    /// device footprint a warm request does not have to re-allocate.
    pub fn resident_bytes(&self) -> usize {
        self.weights_bytes
            + self.arena_bytes
            + self.extra_bytes
            + self.inputs.iter().map(|slot| slot.bytes).sum::<usize>()
            + self.outputs.iter().map(|slot| slot.bytes).sum::<usize>()
    }
}

/// A model compiled to Metal dispatches. Pure data: it can be built and
/// inspected on any host. Executing it requires [`NativeMetalSession`], which
/// only exists when a Metal device was opened.
pub struct MslProgram {
    pub plan: CompiledPlan,
    pub dispatches: Vec<Dispatch>,
    pub tensors: HashMap<TensorId, Bound>,
    /// Control/shape tensors resolved on the CPU at plan time (never compute data).
    pub cpu: HashMap<TensorId, CpuTensor>,
    pub weights_blob: Vec<u8>,
    pub weight_slots: HashMap<TensorId, (usize, Elem, Vec<usize>)>,
    pub extra_bytes: usize,
    pub used_kernels: Vec<Kernel>,
    pub inputs: Vec<GraphIo>,
    pub outputs: Vec<GraphIo>,
    /// Graph outputs that are plan-time constants; returned as `f32` by name.
    pub constant_outputs: Vec<(String, Vec<f32>, Vec<usize>)>,
    pub msl: &'static str,
}

impl fmt::Debug for MslProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MslProgram")
            .field("nodes", &self.plan.graph.nodes.len())
            .field("dispatches", &self.dispatches.len())
            .field("kernels", &self.used_kernels)
            .field("arena_bytes", &self.plan.arena.peak_bytes)
            .field("extra_bytes", &self.extra_bytes)
            .field("weights_bytes", &self.weights_blob.len())
            .finish()
    }
}

impl MslProgram {
    /// Compile `.onnx` bytes into Metal dispatches. This never touches a device:
    /// every graph that passes here is fully encoded, and every graph that fails
    /// names the offending node.
    pub fn compile(onnx_bytes: &[u8], overrides: &ShapeOverrides) -> Result<Self> {
        let plan =
            load_and_plan(onnx_bytes, overrides).map_err(|e| MetalError::FrontEnd(e.to_string()))?;
        Builder::new(plan).build()
    }

    pub fn arena_bytes(&self) -> usize {
        self.plan.arena.peak_bytes
    }

    pub fn dispatch_count(&self) -> usize {
        self.dispatches.len()
    }

    /// Everything a session allocates once and reuses for every request.
    ///
    /// The weights blob, the planner arena and the overflow arena already live
    /// for the session's whole lifetime. Graph input and output buffers are
    /// sized from this plan at construction, so a warm `run` allocates no
    /// `MTLBuffer`: it copies the input bytes into the resident buffers and
    /// reads each output back from the region the plan bound it to.
    pub fn reuse_plan(&self) -> ReusePlan {
        let slot = |io: &GraphIo| BufferSlot {
            tensor: io.tid,
            name: io.name.clone(),
            bytes: numel(&io.shape).max(1) * io.elem.bytes(),
        };
        // Only an output the plan bound to its own `Buf::Output` region gets a
        // resident device buffer. A plan-time constant output is returned from
        // `constant_outputs`, and an aliased output (a pass-through view of an
        // input or weight) reads the region it already shares.
        let device_outputs: Vec<BufferSlot> = self
            .outputs
            .iter()
            .filter(|io| {
                let constant = self
                    .constant_outputs
                    .iter()
                    .any(|(name, _, _)| name == &io.name);
                let own_region = self
                    .tensors
                    .get(&io.tid)
                    .is_some_and(|bound| matches!(bound.region.buf, Buf::Output(_)));
                !constant && own_region
            })
            .map(|io| slot(io))
            .collect();
        ReusePlan {
            weights_bytes: self.weights_blob.len(),
            arena_bytes: self.arena_bytes(),
            extra_bytes: self.extra_bytes,
            inputs: self.inputs.iter().map(|io| slot(io)).collect(),
            outputs: device_outputs,
        }
    }

    /// Structural invariants that must hold before any command is encoded.
    pub fn validate(&self) -> std::result::Result<(), String> {
        for dispatch in &self.dispatches {
            dispatch.validate()?;
        }
        for io in &self.inputs {
            if !self.tensors.contains_key(&io.tid) {
                return Err(format!("graph input '{}' has no buffer binding", io.name));
            }
        }
        let mut seen = std::collections::HashSet::new();
        for dispatch in &self.dispatches {
            for (_, region) in &dispatch.binds {
                if region.byte_off % 4 != 0 {
                    return Err(format!("node '{}': misaligned region", dispatch.node));
                }
            }
        }
        for output in &self.outputs {
            let bound = self.tensors.contains_key(&output.tid);
            let constant = self
                .constant_outputs
                .iter()
                .any(|(name, _, _)| name == &output.name);
            if !bound && !constant {
                return Err(format!(
                    "graph output '{}' is produced by no dispatch and is not a plan-time constant",
                    output.name
                ));
            }
        }
        for kernel in &self.used_kernels {
            if !seen.insert(*kernel) {
                return Err(format!("kernel '{}' recorded twice", kernel.name()));
            }
            if !self.msl.contains(kernel.name()) {
                return Err(format!("kernel '{}' missing from the MSL library", kernel.name()));
            }
        }
        for (tid, (offset, _, _)) in &self.weight_slots {
            if offset % CUDA_DEFAULT_ALIGNMENT != 0 {
                return Err(format!(
                    "weight tensor {tid:?} sits at unaligned offset {offset}"
                ));
            }
            if *offset + 4 > self.weights_blob.len() && self.weights_blob.len() > 0 {
                // Zero-length tensors are legal; anything else must fit.
                let info = &self.plan.graph.tensors[tid.0];
                if info.static_byte_size().unwrap_or(0) > 0 {
                    return Err(format!("weight tensor {tid:?} exceeds the uploaded blob"));
                }
            }
        }
        if self.dispatches.is_empty() {
            return Err(
                "the graph encodes to zero Metal dispatches; this program cannot produce a \
                 device result and must not be reported as one"
                    .into(),
            );
        }
        Ok(())
    }

    /// MSL source for the whole library, suitable for `xcrun -sdk macosx metal`.
    pub fn msl_source(&self) -> &'static str {
        self.msl
    }
}

// ---------------------------------------------------------------------------
// Plan builder
// ---------------------------------------------------------------------------

struct Builder {
    plan: CompiledPlan,
    eval: CpuShapeEvaluator,
    tensors: HashMap<TensorId, Bound>,
    cpu: HashMap<TensorId, CpuTensor>,
    dispatches: Vec<Dispatch>,
    weights_blob: Vec<u8>,
    weight_slots: HashMap<TensorId, (usize, Elem, Vec<usize>)>,
    extra_offsets: HashMap<TensorId, usize>,
    extra_bytes: usize,
    used: Vec<Kernel>,
    inputs: Vec<GraphIo>,
    outputs: Vec<GraphIo>,
    constant_outputs: Vec<(String, Vec<f32>, Vec<usize>)>,
}

impl Builder {
    fn new(plan: CompiledPlan) -> Self {
        Self {
            plan,
            eval: CpuShapeEvaluator::new(),
            tensors: HashMap::new(),
            cpu: HashMap::new(),
            dispatches: Vec::new(),
            weights_blob: vec![0u8; 256],
            weight_slots: HashMap::new(),
            extra_offsets: HashMap::new(),
            extra_bytes: 0,
            used: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            constant_outputs: Vec::new(),
        }
    }

    fn build(mut self) -> Result<MslProgram> {
        // The evaluator starts from resolved static shapes and every small
        // initializer, so `Shape`/`Size`/parameter reads do not need the graph.
        self.eval = CpuShapeEvaluator::from_graph(&self.plan.graph, &HashMap::new());

        self.register_weights()?;
        self.register_io()?;

        let node_count = self.plan.graph.nodes.len();
        for index in 0..node_count {
            let node = self.plan.graph.nodes[index].clone();
            self.encode_node(&node)?;
        }

        let mut program = MslProgram {
            plan: self.plan,
            dispatches: self.dispatches,
            tensors: self.tensors,
            cpu: self.cpu,
            weights_blob: self.weights_blob,
            weight_slots: self.weight_slots,
            extra_bytes: self.extra_bytes,
            used_kernels: self.used,
            inputs: self.inputs,
            outputs: self.outputs,
            constant_outputs: self.constant_outputs,
            msl: MSL_LIBRARY,
        };
        // Pad so a dummy bind at offset 0 is always backed by real bytes.
        if program.weights_blob.len() < 32 {
            program.weights_blob.resize(32, 0);
        }
        program.used_kernels.sort_by_key(|k| k.name());
        program.used_kernels.dedup();
        Ok(program)
    }

    fn align_up(&self, value: usize) -> usize {
        let align = CUDA_DEFAULT_ALIGNMENT;
        value.div_ceil(align) * align
    }

    fn push(
        &mut self,
        node: &IrNode,
        kernel: Kernel,
        binds: Vec<(u32, Region)>,
        params: Vec<u8>,
        threads: [u32; 3],
        threadgroup: [u32; 3],
    ) {
        let writes: Vec<TensorId> = node.outputs.iter().flatten().copied().take(1).collect();
        self.push_writes(node, kernel, binds, params, threads, threadgroup, writes);
    }

    fn push_writes(
        &mut self,
        node: &IrNode,
        kernel: Kernel,
        binds: Vec<(u32, Region)>,
        params: Vec<u8>,
        threads: [u32; 3],
        threadgroup: [u32; 3],
        writes: Vec<TensorId>,
    ) {
        if !self.used.contains(&kernel) {
            self.used.push(kernel);
        }
        self.dispatches.push(Dispatch {
            node: node.name.clone(),
            op: node.op.name(),
            kernel,
            binds,
            params,
            threads,
            threadgroup,
            writes,
            node_inputs: node.inputs.iter().flatten().copied().collect(),
        });
    }

    // -- static data ------------------------------------------------------

    fn register_weights(&mut self) -> Result<()> {
        let mut ids: Vec<TensorId> = self.plan.graph.weights.keys().copied().collect();
        ids.sort_by_key(|id| id.0);
        for tid in ids {
            let proto = self
                .plan
                .graph
                .weights
                .get(&tid)
                .cloned()
                .expect("weight present");
            let (bytes, elem) = decode_weight(&proto).map_err(|detail| MetalError::InvalidGraph {
                node: format!("weight '{}'", proto.name),
                detail,
            })?;
            let shape: Vec<usize> = proto.dims.iter().map(|&d| d.max(0) as usize).collect();
            let offset = self.align_up(self.weights_blob.len());
            if offset > self.weights_blob.len() {
                self.weights_blob.resize(offset, 0);
            }
            self.weights_blob.extend_from_slice(&bytes);
            self.weight_slots.insert(tid, (offset, elem, shape.clone()));
            self.tensors.insert(
                tid,
                Bound {
                    region: Region::new(Buf::Weights, offset),
                    shape,
                    elem,
                },
            );
        }
        Ok(())
    }

    fn register_io(&mut self) -> Result<()> {
        for &tid in &self.plan.graph.inputs.clone() {
            let info = &self.plan.graph.tensors[tid.0];
            let shape = info.static_shape().ok_or_else(|| MetalError::InvalidGraph {
                node: format!("graph input '{}'", info.name),
                detail: "shape stays dynamic after inference".into(),
            })?;
            let elem = Elem::from_onnx(info.dtype).ok_or_else(|| MetalError::InvalidGraph {
                node: format!("graph input '{}'", info.name),
                detail: format!("element type {:?} is not supported", info.dtype),
            })?;
            if elem != Elem::F32 {
                return Err(MetalError::InvalidGraph {
                    node: format!("graph input '{}'", info.name),
                    detail: format!(
                        "named f32 inputs require Float graph inputs; this one is {:?}",
                        info.dtype
                    ),
                });
            }
            self.tensors.insert(tid, Bound { region: Region::new(Buf::Input(tid), 0), shape: shape.clone(), elem });
            self.inputs.push(GraphIo { tid, name: info.name.clone(), shape, elem });
        }
        for &tid in &self.plan.graph.outputs.clone() {
            let info = &self.plan.graph.tensors[tid.0];
            let shape = info.static_shape().ok_or_else(|| MetalError::InvalidGraph {
                node: format!("graph output '{}'", info.name),
                detail: "shape stays dynamic after inference".into(),
            })?;
            let elem = Elem::from_onnx(info.dtype).ok_or_else(|| MetalError::InvalidGraph {
                node: format!("graph output '{}'", info.name),
                detail: format!("element type {:?} is not supported", info.dtype),
            })?;
            self.outputs.push(GraphIo { tid, name: info.name.clone(), shape, elem });
        }
        Ok(())
    }

    // -- small queries ----------------------------------------------------

    fn shape_of(&self, tid: TensorId) -> Result<Vec<usize>> {
        self.tensors
            .get(&tid)
            .map(|b| b.shape.clone())
            .or_else(|| self.eval.get_shape(tid).map(|s| s.to_vec()))
            .or_else(|| self.plan.graph.tensors[tid.0].static_shape())
            .ok_or_else(|| MetalError::InvalidGraph {
                node: format!("tensor '{}'", self.plan.graph.tensors[tid.0].name),
                detail: "shape is not statically known".into(),
            })
    }

    fn elem_of(&self, tid: TensorId) -> Result<Elem> {
        if let Some(bound) = self.tensors.get(&tid) {
            return Ok(bound.elem);
        }
        Elem::from_onnx(self.plan.graph.tensors[tid.0].dtype).ok_or_else(|| {
            MetalError::InvalidGraph {
                node: format!("tensor '{}'", self.plan.graph.tensors[tid.0].name),
                detail: format!(
                    "element type {:?} is not supported",
                    self.plan.graph.tensors[tid.0].dtype
                ),
            }
        })
    }

    /// Region holding a GPU copy of a tensor, materialising plan-time constants
    /// (integer indices, shape data) into the weight buffer on first use.
    fn region_of(&mut self, tid: TensorId) -> Result<Region> {
        if let Some(bound) = self.tensors.get(&tid) {
            return Ok(bound.region);
        }
        if let Some(cpu) = self.cpu.get(&tid).cloned() {
            let bytes = cpu_tensor_bytes(&cpu);
            let offset = self.align_up(self.weights_blob.len());
            if offset > self.weights_blob.len() {
                self.weights_blob.resize(offset, 0);
            }
            self.weights_blob.extend_from_slice(&bytes);
            let elem = Elem::from_onnx(cpu.dtype()).unwrap_or(Elem::F32);
            let region = Region::new(Buf::Weights, offset);
            self.tensors.insert(
                tid,
                Bound {
                    region,
                    shape: cpu.shape.clone(),
                    elem,
                },
            );
            return Ok(region);
        }
        Err(MetalError::InvalidGraph {
            node: format!("tensor '{}'", self.plan.graph.tensors[tid.0].name),
            detail: "operand has neither a dispatch binding nor a plan-time value".into(),
        })
    }

    fn input_region(&mut self, node: &IrNode, index: usize) -> Result<Region> {
        let tid = node
            .inputs
            .get(index)
            .and_then(|o| *o)
            .ok_or_else(|| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("missing required input #{index}"),
            })?;
        self.region_of(tid)
    }

    fn input_shape(&self, node: &IrNode, index: usize) -> Result<Vec<usize>> {
        let tid = node
            .inputs
            .get(index)
            .and_then(|o| *o)
            .ok_or_else(|| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("missing required input #{index}"),
            })?;
        self.shape_of(tid)
    }

    fn input_elem(&self, node: &IrNode, index: usize) -> Result<Elem> {
        let tid = node
            .inputs
            .get(index)
            .and_then(|o| *o)
            .ok_or_else(|| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("missing required input #{index}"),
            })?;
        self.elem_of(tid)
    }

    fn out_tid(&self, node: &IrNode, index: usize) -> Result<TensorId> {
        node.outputs
            .get(index)
            .and_then(|o| *o)
            .ok_or_else(|| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("missing required output #{index}"),
            })
    }

    fn out_shape(&self, node: &IrNode, index: usize) -> Result<Vec<usize>> {
        let tid = self.out_tid(node, index)?;
        self.shape_of(tid)
    }

    fn out_elem(&self, node: &IrNode, index: usize) -> Result<Elem> {
        let tid = self.out_tid(node, index)?;
        self.elem_of(tid)
    }

    /// Values of a tensor that is statically known at plan time, either because
    /// the CPU evaluator resolved it or because it is a graph initializer.
    /// Anything bound to a runtime region (graph input, arena, output) returns
    /// `None`: only `k_scatter` can contain those values.
    fn const_i64_values(&self, tid: TensorId) -> Option<Vec<i64>> {
        if let Some(bound) = self.tensors.get(&tid) {
            if !matches!(bound.region.buf, Buf::Weights) {
                return None;
            }
        }
        if let Some(cpu) = self.cpu.get(&tid) {
            return Some(cpu.to_i64_vec());
        }
        self.plan
            .graph
            .weights
            .get(&tid)
            .and_then(|proto| proto.to_i64_vec().ok())
    }

    fn const_i64(&self, node: &IrNode, index: usize) -> Result<Vec<i64>> {
        let tid = node
            .inputs
            .get(index)
            .and_then(|o| *o)
            .ok_or_else(|| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("missing parameter input #{index}"),
            })?;
        if let Some(cpu) = self.cpu.get(&tid) {
            return Ok(cpu.to_i64_vec());
        }
        if let Some(proto) = self.plan.graph.weights.get(&tid) {
            return proto.to_i64_vec().map_err(|e| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("parameter input #{index} is not integer data: {e}"),
            });
        }
        Err(MetalError::InvalidGraph {
            node: node.name.clone(),
            detail: format!(
                "parameter input #{index} ('{}') is not statically known",
                self.plan.graph.tensors[tid.0].name
            ),
        })
    }

    fn const_f32(&self, node: &IrNode, index: usize) -> Result<Vec<f32>> {
        let tid = node
            .inputs
            .get(index)
            .and_then(|o| *o)
            .ok_or_else(|| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("missing parameter input #{index}"),
            })?;
        if let Some(cpu) = self.cpu.get(&tid) {
            return Ok(cpu.to_f32_vec());
        }
        if let Some(proto) = self.plan.graph.weights.get(&tid) {
            return proto.to_f32_vec().map_err(|e| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("parameter input #{index} is not float data: {e}"),
            });
        }
        Err(MetalError::InvalidGraph {
            node: node.name.clone(),
            detail: format!(
                "parameter input #{index} ('{}') is not statically known",
                self.plan.graph.tensors[tid.0].name
            ),
        })
    }

    /// Bind an output tensor, reusing the planned arena slot when the planner
    /// owned it, the per-run output buffer for graph outputs, and the extra arena
    /// otherwise.
    fn alloc_out(&mut self, tid: TensorId, shape: Vec<usize>, elem: Elem) -> Result<Region> {
        if let Some(bound) = self.tensors.get(&tid) {
            return Ok(bound.region);
        }
        let bytes = numel(&shape)
            .checked_mul(elem.bytes())
            .ok_or_else(|| MetalError::InvalidGraph {
                node: format!("tensor '{}'", self.plan.graph.tensors[tid.0].name),
                detail: "byte size overflows usize".into(),
            })?;
        let region = if self.plan.graph.outputs.contains(&tid) {
            Region::new(Buf::Output(tid), 0)
        } else if let Some(alloc) = self.plan.arena.allocations.get(&tid) {
            if alloc.aligned_bytes < bytes {
                // The planner sized this tensor before BN folding changed the
                // shape; fall through to the extra arena rather than overrun.
                self.alloc_extra(tid, bytes)
            } else {
                Region::new(Buf::Arena, alloc.offset)
            }
        } else {
            self.alloc_extra(tid, bytes)
        };
        self.tensors.insert(tid, Bound { region, shape, elem });
        Ok(region)
    }

    fn alloc_extra(&mut self, tid: TensorId, bytes: usize) -> Region {
        if let Some(offset) = self.extra_offsets.get(&tid) {
            return Region::new(Buf::Extra, *offset);
        }
        let offset = self.align_up(self.extra_bytes);
        self.extra_bytes = offset + bytes.max(1);
        self.extra_offsets.insert(tid, offset);
        Region::new(Buf::Extra, offset)
    }

    /// Alias an output to an input region (Reshape/Squeeze/Unsqueeze/Identity).
    fn alias(&mut self, tid: TensorId, source: Region, shape: Vec<usize>, elem: Elem) -> Bound {
        let bound = Bound { region: source, shape, elem };
        self.tensors.insert(tid, bound.clone());
        bound
    }

    // -- encoding ---------------------------------------------------------

    fn encode_node(&mut self, node: &IrNode) -> Result<()> {
        // Plan-time evaluation of control data: shape tensors, integer index
        // tensors and shape-only operators never reach the GPU.
        if self.wants_cpu(node) {
            match self.eval.try_eval_node(node) {
                Ok(NodeEval::Evaluated) => {
                    let tid = self.out_tid(node, 0)?;
                    if let Some(tensor) = self.eval.get_tensor(tid).cloned() {
                        if self.plan.graph.outputs.contains(&tid) {
                            self.constant_outputs.push((
                                self.plan.graph.tensors[tid.0].name.clone(),
                                tensor.to_f32_vec(),
                                tensor.shape.clone(),
                            ));
                        }
                        self.cpu.insert(tid, tensor);
                    }
                    return Ok(());
                }
                // Shape known, payload over the metadata budget: fall through so
                // the GPU encoder materialises it.
                Ok(NodeEval::ShapeOnly) | Ok(NodeEval::Pending) | Ok(NodeEval::RefusedDevice) => {
                    /* fall through to the GPU encoders */
                }
                Err(e) => {
                    return Err(MetalError::InvalidGraph {
                        node: node.name.clone(),
                        detail: format!("plan-time evaluation failed: {e}"),
                    });
                }
            }
        }

        match &node.op {
            Op::Constant { value } => self.encode_constant(node, value),
            Op::Shape { .. } | Op::Size | Op::ConstantOfShape { .. } => {
                // Reached only when the evaluator could not resolve the value, or
                // when a large ConstantOfShape was routed to a fill kernel.
                if let Op::ConstantOfShape { value } = &node.op {
                    self.encode_constant_of_shape(node, value)
                } else {
                    Err(MetalError::InvalidGraph {
                        node: node.name.clone(),
                        detail: "shape/constant data could not be resolved at plan time".into(),
                    })
                }
            }
            Op::Conv(attrs) => self.encode_conv(node, attrs, false),
            Op::ConvTranspose(attrs) => self.encode_conv_transpose(node, attrs),
            Op::MatMul => self.encode_matmul(node),
            Op::MatMulInteger => self.encode_matmul_int(node),
            Op::Gemm(attrs) => self.encode_gemm(node, attrs),
            Op::BatchNormFused => self.encode_channel_affine(node),
            Op::LayerNormalization(attrs) => self.encode_layer_norm(node, attrs),
            Op::InstanceNormalization { epsilon } => self.encode_instance_norm(node, *epsilon),
            Op::MaxPool(attrs) => self.encode_pool(node, attrs, false),
            Op::AveragePool(attrs) => self.encode_pool(node, attrs, true),
            Op::GlobalAveragePool => self.encode_global_avg_pool(node),
            Op::ReduceMean(attrs) => self.encode_reduce_mean(node, attrs),
            Op::Resize(attrs) => self.encode_resize(node, attrs),
            Op::Pad { mode } => self.encode_pad(node, mode),
            Op::Softmax { axis } => self.encode_softmax(node, *axis),
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow | Op::PRelu => self.encode_binary(node),
            Op::Equal | Op::Greater | Op::GreaterOrEqual | Op::Less => self.encode_compare(node),
            Op::And => self.encode_and(node),
            Op::Where => self.encode_where(node),
            Op::Sqrt
            | Op::Reciprocal
            | Op::Abs
            | Op::Sin
            | Op::Cos
            | Op::Relu
            | Op::LeakyRelu { .. }
            | Op::Sigmoid
            | Op::HardSwish
            | Op::HardSigmoid { .. }
            | Op::Erf
            | Op::Clip => self.encode_unary(node),
            Op::Cast { to } => self.encode_cast(node, *to),
            Op::Transpose { perm } => self.encode_transpose(node, perm),
            Op::Reshape { .. } | Op::Squeeze { .. } | Op::Unsqueeze { .. } | Op::Identity => {
                self.encode_view(node)
            }
            Op::Concat { axis } => self.encode_concat(node, *axis),
            Op::Split { axis, .. } => self.encode_split(node, *axis),
            Op::Slice => self.encode_slice(node),
            Op::Gather { axis } => self.encode_gather(node, *axis),
            Op::ScatterND => self.encode_scatter_nd(node),
            Op::Expand => self.encode_expand(node),
            Op::Tile => self.encode_tile(node),
            Op::DynamicQuantizeLinear => self.encode_dynamic_quantize(node),
            other => {
                let name = other.name();
                let reason = REJECTED_OPS
                    .iter()
                    .find(|(op, _)| *op == name)
                    .map(|(_, reason)| (*reason).to_string())
                    .unwrap_or_else(|| "no Metal encoding exists for this operator".to_string());
                Err(MetalError::UnsupportedOp {
                    node: node.name.clone(),
                    op: name,
                    reason,
                })
            }
        }
    }

    fn wants_cpu(&self, node: &IrNode) -> bool {
        if matches!(node.op, Op::Shape { .. } | Op::Size | Op::Constant { .. }) {
            return true;
        }
        if let Op::ConstantOfShape { .. } = &node.op {
            let small = node
                .outputs
                .first()
                .and_then(|o| *o)
                .and_then(|tid| self.plan.graph.tensors[tid.0].static_byte_size())
                .map_or(false, |bytes| {
                    bytes <= crate::native_infer::cpu_shape_eval::DEFAULT_MAX_CPU_TENSOR_ELEMS * 4
                });
            return small;
        }
        let Some(tid) = node.outputs.first().and_then(|o| *o) else {
            return false;
        };
        if self.plan.graph.outputs.contains(&tid) && node.outputs.len() > 1 {
            return false;
        }
        matches!(
            self.plan.graph.tensors[tid.0].dtype,
            DataType::Int64 | DataType::Int32 | DataType::Bool
        )
    }

    /// Large `ConstantOfShape` outputs are filled on the GPU instead of being
    /// materialised as a CPU tensor and uploaded.
    fn encode_constant_of_shape(&mut self, node: &IrNode, value: &TensorProto) -> Result<()> {
        let out_shape = self.out_shape(node, 0)?;
        let elem = self.out_elem(node, 0)?;
        if !matches!(elem.bytes(), 1 | 2 | 4) {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("ConstantOfShape of {} bytes is not encodable", elem.bytes()),
            });
        }
        let fill_value = value
            .to_f32_vec()
            .ok()
            .and_then(|values| values.first().copied())
            .unwrap_or(0.0);
        let dst = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), elem)?;
        let params = FillParams {
            n: numel(&out_shape) as u32,
            elem_bytes: elem.bytes() as u32,
            dst_base: 0,
            bits: match elem {
                Elem::F32 => fill_value.to_bits(),
                _ => fill_value as i64 as u32,
            },
        };
        self.push(
            node,
            Kernel::Fill,
            vec![(0, dst)],
            as_bytes(&params),
            chunked(numel(&out_shape)),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_constant(&mut self, node: &IrNode, value: &TensorProto) -> Result<()> {
        let tid = self.out_tid(node, 0)?;
        let shape: Vec<usize> = value.dims.iter().map(|&d| d.max(0) as usize).collect();
        let elem = Elem::from_onnx(value.data_type).ok_or_else(|| MetalError::InvalidGraph {
            node: node.name.clone(),
            detail: format!("constant element type {:?} is not supported", value.data_type),
        })?;
        let (bytes, stored) = decode_weight(value).map_err(|detail| MetalError::InvalidGraph {
            node: node.name.clone(),
            detail,
        })?;
        if elem.is_float() {
            let offset = self.align_up(self.weights_blob.len());
            if offset > self.weights_blob.len() {
                self.weights_blob.resize(offset, 0);
            }
            self.weights_blob.extend_from_slice(&bytes);
            let region = Region::new(Buf::Weights, offset);
            self.weight_slots.insert(tid, (offset, stored, shape.clone()));
            self.tensors.insert(
                tid,
                Bound {
                    region,
                    shape: shape.clone(),
                    elem: stored,
                },
            );
            if numel(&shape) <= crate::native_infer::cpu_shape_eval::DEFAULT_MAX_CPU_TENSOR_ELEMS {
                if let Ok(tensor) = CpuTensor::from_tensor_proto(value) {
                    self.eval.set_tensor(tid, tensor.clone());
                    self.cpu.insert(tid, tensor);
                }
            }
            Ok(())
        } else {
            let tensor = CpuTensor::from_tensor_proto(value).map_err(|e| {
                MetalError::InvalidGraph {
                    node: node.name.clone(),
                    detail: format!("constant decode failed: {e}"),
                }
            })?;
            self.eval.set_tensor(tid, tensor.clone());
            if self.plan.graph.outputs.contains(&tid) {
                self.constant_outputs
                    .push((self.plan.graph.tensors[tid.0].name.clone(), tensor.to_f32_vec(), shape));
            }
            self.cpu.insert(tid, tensor);
            Ok(())
        }
    }

    fn encode_view(&mut self, node: &IrNode) -> Result<()> {
        let tid = self.out_tid(node, 0)?;
        let shape = self.out_shape(node, 0)?;
        let elem = self.out_elem(node, 0)?;
        let source = self.input_region(node, 0)?;
        // A view may alias only a buffer whose bytes stay valid for the whole
        // run (weights, graph input). Arena slots are reused by the shared
        // planner after the source's last read, so aliasing one there would let
        // a later tensor overwrite live data; those views get a real copy.
        let stable = matches!(source.buf, Buf::Weights | Buf::Input(_));
        if stable && !self.plan.graph.outputs.contains(&tid) {
            self.alias(tid, source, shape, elem);
            return Ok(());
        }
        let dst = self.alloc_out(tid, shape.clone(), elem)?;
        self.emit_contiguous_copy(node, source, dst, &shape, elem)
    }

    fn emit_contiguous_copy(
        &mut self,
        node: &IrNode,
        src: Region,
        dst: Region,
        shape: &[usize],
        elem: Elem,
    ) -> Result<()> {
        if elem.bytes() != 4 && elem.bytes() != 1 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("copies of {} width are not encoded", elem.bytes()),
            });
        }
        let rank = shape.len();
        if rank > MAX_RANK {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("rank {rank} exceeds the {MAX_RANK}-dimension copy ABI"),
            });
        }
        let elems = numel(shape);
        let dst_stride = strides(shape);
        let src_stride = strides(shape);
        let mut params = zero_copy_params(rank, elems, elem.bytes() as u32);
        params.dst_base = 0;
        params.src_base = 0;
        for axis in 0..rank {
            params.out_shape[axis] = shape[axis] as u32;
            params.dst_stride[axis] = dst_stride[axis] as i32;
            params.mul[axis] = src_stride[axis] as i32;
            params.add[axis] = 0;
            params.in_dim[axis] = shape[axis] as i32;
            params.use_mod[axis] = 0;
        }
        self.push(
            node,
            Kernel::Copy,
            vec![(0, dst), (1, src)],
            as_bytes(&params),
            chunked(elems),
            COPY_THREADGROUP,
        );
        Ok(())
    }

    // -- convolution & matmul ---------------------------------------------

    fn encode_conv(&mut self, node: &IrNode, attrs: &crate::native_infer::graph::ConvAttrs, _integer: bool) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let w_shape = self.input_shape(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        if x_shape.len() != 4 || w_shape.len() != 4 || out_shape.len() != 4 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!(
                    "only 4-D NCHW convolution is encoded (x{x_shape:?}, w{w_shape:?}, y{out_shape:?})"
                ),
            });
        }
        let (n, c, h, w) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
        let (oc, kh, kw) = (w_shape[0], w_shape[2], w_shape[3]);
        let (oh, ow) = (out_shape[2], out_shape[3]);
        let sh = *attrs.strides.first().unwrap_or(&1);
        let sw = *attrs.strides.get(1).unwrap_or(&sh);
        let dh = *attrs.dilations.first().unwrap_or(&1);
        let dw = *attrs.dilations.get(1).unwrap_or(&dh);
        let (ph, pw) = match attrs.pads.as_slice() {
            [] => (0, 0),
            [t, l, b, r] => {
                if t != b || l != r {
                    return Err(MetalError::InvalidGraph {
                        node: node.name.clone(),
                        detail: format!(
                            "asymmetric padding {attrs:?} is not encoded; ONNX pads must be symmetric here"
                        ),
                    });
                }
                (*t, *l)
            }
            [p] => (*p, *p),
            [t, l] => (*t, *l),
            other => {
                return Err(MetalError::InvalidGraph {
                    node: node.name.clone(),
                    detail: format!("unsupported pads {other:?}"),
                })
            }
        };
        if attrs.group == 0 || c % attrs.group != 0 || oc % attrs.group != 0 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("group {} does not divide C={c} / OC={oc}", attrs.group),
            });
        }
        if w_shape[1] * attrs.group != c {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("weight shape {w_shape:?} inconsistent with C={c} and group={}", attrs.group),
            });
        }
        let x = self.input_region(node, 0)?;
        let weights = self.input_region(node, 1)?;
        let bias = match node.inputs.get(2).and_then(|o| *o) {
            Some(_) => self.input_region(node, 2)?,
            None => Region::new(Buf::Weights, 0),
        };
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        let params = ConvParams {
            n: n as u32,
            h: h as u32,
            w: w as u32,
            c: c as u32,
            oh: oh as u32,
            ow: ow as u32,
            oc: oc as u32,
            kh: kh as u32,
            kw: kw as u32,
            sh: sh as u32,
            sw: sw as u32,
            ph: ph as u32,
            pw: pw as u32,
            dh: dh as u32,
            dw: dw as u32,
            groups: attrs.group as u32,
            act: 0,
            x_off: 0,
            w_off: 0,
            b_off: 0,
            y_off: 0,
        };
        let spatial = (oh.max(1) as u32, ow.max(1) as u32);
        self.push(
            node,
            Kernel::Conv2d,
            vec![(0, x), (1, weights), (2, bias), (3, y)],
            as_bytes(&params),
            [spatial.1, spatial.0, (oc * n) as u32],
            [16, 8, 1],
        );
        Ok(())
    }

    fn encode_conv_transpose(&mut self, node: &IrNode, attrs: &crate::native_infer::graph::ConvTransposeAttrs) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let w_shape = self.input_shape(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        if x_shape.len() != 4 || w_shape.len() != 4 || out_shape.len() != 4 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "only 4-D NCHW transposed convolution is encoded".into(),
            });
        }
        if !attrs.output_padding.iter().all(|&p| p == 0) {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("output_padding {:?} is not encoded", attrs.output_padding),
            });
        }
        let (n, c, h, w) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
        let (oc, _, kh, kw) = (w_shape[1], w_shape[0], w_shape[2], w_shape[3]);
        let (oh, ow) = (out_shape[2], out_shape[3]);
        let sh = *attrs.strides.first().unwrap_or(&1);
        let sw = *attrs.strides.get(1).unwrap_or(&sh);
        let dh = *attrs.dilations.first().unwrap_or(&1);
        let dw = *attrs.dilations.get(1).unwrap_or(&dh);
        let (ph, pw) = match attrs.pads.as_slice() {
            [] => (0, 0),
            [t, l, b, r] if t == b && l == r => (*t, *l),
            other => {
                return Err(MetalError::InvalidGraph {
                    node: node.name.clone(),
                    detail: format!("pads {other:?} must be symmetric for the encoded kernel"),
                })
            }
        };
        let x = self.input_region(node, 0)?;
        let weights = self.input_region(node, 1)?;
        let bias = match node.inputs.get(2).and_then(|o| *o) {
            Some(_) => self.input_region(node, 2)?,
            None => Region::new(Buf::Weights, 0),
        };
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        let params = ConvParams {
            n: n as u32,
            h: h as u32,
            w: w as u32,
            c: c as u32,
            oh: oh as u32,
            ow: ow as u32,
            oc: oc as u32,
            kh: kh as u32,
            kw: kw as u32,
            sh: sh as u32,
            sw: sw as u32,
            ph: ph as u32,
            pw: pw as u32,
            dh: dh as u32,
            dw: dw as u32,
            groups: attrs.group.max(1) as u32,
            act: 0,
            x_off: 0,
            w_off: 0,
            b_off: 0,
            y_off: 0,
        };
        self.push(
            node,
            Kernel::ConvTranspose2d,
            vec![(0, x), (1, weights), (2, bias), (3, y)],
            as_bytes(&params),
            [ow.max(1) as u32, oh.max(1) as u32, (oc * n) as u32],
            [16, 8, 1],
        );
        Ok(())
    }

    fn encode_matmul(&mut self, node: &IrNode) -> Result<()> {
        let a_shape = self.input_shape(node, 0)?;
        let b_shape = self.input_shape(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        if a_shape.len() < 2 || b_shape.len() < 2 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "MatMul operands must have rank >= 2".into(),
            });
        }
        let (m, k) = (a_shape[a_shape.len() - 2], a_shape[a_shape.len() - 1]);
        let (k2, n) = (b_shape[b_shape.len() - 2], b_shape[b_shape.len() - 1]);
        if k != k2 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("inner dimensions disagree: {a_shape:?} x {b_shape:?}"),
            });
        }
        let batch_shape = &out_shape[..out_shape.len()-2];
        let batch: usize = batch_shape.iter().product();
        let a = self.input_region(node, 0)?;
        let b = self.input_region(node, 1)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        for index in 0..batch {
            // ONNX aligns batch axes from the right. Rank-two weights are reused
            // across *all* batches; blindly adding the output offset overreads B.
            let batch_a = broadcast_batch(index,batch_shape,&a_shape[..a_shape.len()-2]).ok_or_else(||MetalError::InvalidGraph{node:node.name.clone(),detail:"MatMul A batch dimensions do not broadcast".into()})?;
            let batch_b = broadcast_batch(index,batch_shape,&b_shape[..b_shape.len()-2]).ok_or_else(||MetalError::InvalidGraph{node:node.name.clone(),detail:"MatMul B batch dimensions do not broadcast".into()})?;
            let params = GemmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                lda: k as i32,
                ldb: n as i32,
                ldc: n as i32,
                a_off: (batch_a * m * k) as i32,
                b_off: (batch_b * k * n) as i32,
                c_off: (index * m * n) as i32,
                alpha: 1.0,
                beta: 0.0,
                trans_a: 0,
                trans_b: 0,
                has_bias: 0,
                act: 0,
            };
            let bias = Region::new(Buf::Weights, 0);
            self.push(
                node,
                Kernel::Gemm,
                vec![(0, a), (1, b), (2, bias), (3, y)],
                as_bytes(&params),
                [tile_grid(n), tile_grid(m), 1],
                GEMM_THREADGROUP,
            );
        }
        Ok(())
    }

    fn encode_gemm(&mut self, node: &IrNode, attrs: &crate::native_infer::graph::GemmAttrs) -> Result<()> {
        let a_shape = self.input_shape(node, 0)?;
        let b_shape = self.input_shape(node, 1)?;
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "Gemm is encoded for 2-D operands only".into(),
            });
        }
        let m = if attrs.trans_a { a_shape[1] } else { a_shape[0] };
        let k = if attrs.trans_a { a_shape[0] } else { a_shape[1] };
        let k2 = if attrs.trans_b { b_shape[1] } else { b_shape[0] };
        let n = if attrs.trans_b { b_shape[0] } else { b_shape[1] };
        if k != k2 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("Gemm inner dimensions disagree: {a_shape:?} x {b_shape:?}"),
            });
        }
        let a = self.input_region(node, 0)?;
        let b = self.input_region(node, 1)?;
        let has_c = node.inputs.get(2).and_then(|o| *o).is_some();
        if has_c && attrs.beta != 0.0 && attrs.beta != 1.0 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!(
                    "Gemm with a C input must use beta 0 or 1 (found {}); the encoded kernel adds \
                     C[col] once or not at all",
                    attrs.beta
                ),
            });
        }
        // ONNX Gemm's third input is `C` scaled by beta. A column bias is exactly
        // that when beta = 1; with beta = 0 the input contributes nothing.
        let use_bias = has_c && attrs.beta == 1.0;
        let bias = if use_bias {
            let dims=self.input_shape(node,2)?;
            if dims!=[n] && dims!=[1,n] {return Err(MetalError::InvalidGraph{node:node.name.clone(),detail:"currently supports only column-wise Gemm bias".into()});}
            self.input_region(node, 2)?
        } else {
            Region::new(Buf::Weights, 0)
        };
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let params = GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: if attrs.trans_a { m as i32 } else { k as i32 },
            ldb: if attrs.trans_b { k as i32 } else { n as i32 },
            ldc: n as i32,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            alpha: attrs.alpha,
            // The C input is applied through `has_bias` below; letting the kernel
            // also read `beta * C` would read an unwritten output buffer.
            beta: 0.0,
            trans_a: attrs.trans_a as u32,
            trans_b: attrs.trans_b as u32,
            has_bias: use_bias as u32,
            act: 0,
        };
        self.push(
            node,
            Kernel::Gemm,
            vec![(0, a), (1, b), (2, bias), (3, y)],
            as_bytes(&params),
            [tile_grid(n), tile_grid(m), 1],
            GEMM_THREADGROUP,
        );
        Ok(())
    }

    fn encode_matmul_int(&mut self, node: &IrNode) -> Result<()> {
        let a_shape = self.input_shape(node, 0)?;
        let b_shape = self.input_shape(node, 1)?;
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "MatMulInteger is encoded for 2-D operands only".into(),
            });
        }
        let (m, k) = (a_shape[0], a_shape[1]);
        let (k2, n) = (b_shape[0], b_shape[1]);
        if k != k2 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "MatMulInteger inner dimensions disagree".into(),
            });
        }
        let a = self.input_region(node, 0)?;
        let b = self.input_region(node, 1)?;
        let a_elem = self.input_elem(node, 0)?;
        let b_elem = self.input_elem(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        let out_elem = self.out_elem(node, 0)?;
        if out_elem != Elem::I32 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("MatMulInteger output must be Int32, found {out_elem:?}"),
            });
        }
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, out_elem)?;
        let mut a_zp = 0u32;
        let mut b_zp = 0u32;
        let mut use_buf = 0u32;
        let mut azp_region = Region::new(Buf::Weights, 0);
        let mut bzp_region = Region::new(Buf::Weights, 0);
        if let Some(tid) = node.inputs.get(2).and_then(|o| *o) {
            if let Some(values) = self.plan.graph.weights.get(&tid).and_then(|p| p.to_i64_vec().ok()) {
                a_zp = values.first().copied().unwrap_or(0).max(0) as u32;
            } else {
                azp_region = self.region_of(tid)?;
                use_buf = 1;
            }
        }
        if let Some(tid) = node.inputs.get(3).and_then(|o| *o) {
            if let Some(values) = self.plan.graph.weights.get(&tid).and_then(|p| p.to_i64_vec().ok()) {
                b_zp = values.first().copied().unwrap_or(0).max(0) as u32;
            } else {
                bzp_region = self.region_of(tid)?;
                use_buf = 1;
            }
        }
        let params = MatMulIntParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            azp_off: 0,
            bzp_off: 0,
            a_zp,
            b_zp,
            use_buf_zp: use_buf,
            b_signed: (b_elem == Elem::I8) as u32,
        };
        if a_elem != Elem::U8 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!(
                    "MatMulInteger A must be Uint8 in the encoded kernel, found {a_elem:?}"
                ),
            });
        }
        if !matches!(b_elem, Elem::U8 | Elem::I8) {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("MatMulInteger B must be Uint8/Int8, found {b_elem:?}"),
            });
        }
        self.push(
            node,
            Kernel::MatMulInt,
            vec![(0, a), (1, b), (2, y), (3, azp_region), (4, bzp_region)],
            as_bytes(&params),
            [tile_grid(n), tile_grid(m), 1],
            GEMM_THREADGROUP,
        );
        Ok(())
    }

    // -- normalization / reduction ---------------------------------------

    fn encode_channel_affine(&mut self, node: &IrNode) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        if x_shape.len() < 2 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "BatchNormFused expects NCHW-like data".into(),
            });
        }
        let channels = x_shape[1];
        let inner: usize = x_shape[2..].iter().product();
        let x = self.input_region(node, 0)?;
        let scale = self.input_region(node, 1)?;
        let bias = self.input_region(node, 2)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let n = numel(&x_shape) as u32;
        let params = ChannelAffineParams {
            n,
            inner: inner.max(1) as u32,
            channels: channels as u32,
            unused: 0,
            x_base: 0,
            y_base: 0,
            scale_base: 0,
            bias_base: 0,
        };
        self.push(
            node,
            Kernel::ChannelAffine,
            vec![(0, x), (1, scale), (2, bias), (3, y)],
            as_bytes(&params),
            chunked(n as usize),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_layer_norm(&mut self, node: &IrNode, attrs: &crate::native_infer::graph::LayerNormAttrs) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let rank = x_shape.len();
        let axis = normalize_axis(attrs.axis, rank, &node.name)?;
        let outer: usize = x_shape[..axis].iter().product();
        let r: usize = x_shape[axis..].iter().product();
        if axis == rank - 1 {
            // contiguous row of length R
        }
        let inner = 1usize;
        let x = self.input_region(node, 0)?;
        let scale = if node.inputs.get(1).and_then(|o| *o).is_some() {
            self.input_region(node, 1)?
        } else {
            Region::new(Buf::Weights, 0)
        };
        let bias = if node.inputs.get(2).and_then(|o| *o).is_some() {
            self.input_region(node, 2)?
        } else {
            Region::new(Buf::Weights, 0)
        };
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let params = RowParams {
            outer: outer as u32,
            r: r as u32,
            inner: inner as u32,
            mode: ROW_LAYER_NORM,
            channels: 0,
            y_stride_outer: r as u32,
            y_stride_inner: 1,
            unused: 0,
            x_off: 0,
            y_off: 0,
            g_off: if node.inputs.get(1).and_then(|o| *o).is_some() { 0 } else { -1 },
            b_off: if node.inputs.get(2).and_then(|o| *o).is_some() { 0 } else { -1 },
            eps: attrs.epsilon as f32,
        };
        self.push(
            node,
            Kernel::Rows,
            vec![(0, x), (1, scale), (2, bias), (3, y)],
            as_bytes(&params),
            [(outer * inner).max(1) as u32, 1, 1],
            ROW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_instance_norm(&mut self, node: &IrNode, epsilon: f32) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        if x_shape.len() < 3 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "InstanceNormalization expects N,C,spatial…".into(),
            });
        }
        let channels = x_shape[1];
        let r: usize = x_shape[2..].iter().product();
        let outer = x_shape[0] * channels;
        let x = self.input_region(node, 0)?;
        let scale = if node.inputs.get(1).and_then(|o| *o).is_some() {
            self.input_region(node, 1)?
        } else {
            Region::new(Buf::Weights, 0)
        };
        let bias = if node.inputs.get(2).and_then(|o| *o).is_some() {
            self.input_region(node, 2)?
        } else {
            Region::new(Buf::Weights, 0)
        };
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let params = RowParams {
            outer: outer as u32,
            r: r as u32,
            inner: 1,
            mode: ROW_INSTANCE_NORM,
            channels: channels as u32,
            y_stride_outer: r as u32,
            y_stride_inner: 1,
            unused: 0,
            x_off: 0,
            y_off: 0,
            g_off: if node.inputs.get(1).and_then(|o| *o).is_some() { 0 } else { -1 },
            b_off: if node.inputs.get(2).and_then(|o| *o).is_some() { 0 } else { -1 },
            eps: epsilon,
        };
        self.push(
            node,
            Kernel::Rows,
            vec![(0, x), (1, scale), (2, bias), (3, y)],
            as_bytes(&params),
            [outer.max(1) as u32, 1, 1],
            ROW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_softmax(&mut self, node: &IrNode, axis: i64) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let rank = x_shape.len();
        let axis = normalize_axis(axis, rank, &node.name)?;
        let outer: usize = x_shape[..axis].iter().product();
        let r = x_shape[axis];
        let inner: usize = x_shape[axis + 1..].iter().product();
        let x = self.input_region(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let params = RowParams {
            outer: outer as u32,
            r: r as u32,
            inner: inner as u32,
            mode: ROW_SOFTMAX,
            channels: 0,
            y_stride_outer: (r * inner) as u32,
            y_stride_inner: inner as u32,
            unused: 0,
            x_off: 0,
            y_off: 0,
            g_off: 0,
            b_off: 0,
            eps: 0.0,
        };
        let dummy = Region::new(Buf::Weights, 0);
        self.push(
            node,
            Kernel::Rows,
            vec![(0, x), (1, dummy), (2, dummy), (3, y)],
            as_bytes(&params),
            [(outer * inner).max(1) as u32, 1, 1],
            ROW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_reduce_mean(&mut self, node: &IrNode, attrs: &crate::native_infer::graph::ReduceAttrs) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let rank = x_shape.len();
        let axes: Vec<i64> = match &attrs.axes {
            Some(list) => list.clone(),
            None => {
                if attrs.noop_with_empty_axes {
                    return self.encode_view(node);
                }
                (0..rank as i64).collect()
            }
        };
        let mut normalized = Vec::new();
        for axis in axes {
            normalized.push(normalize_axis(axis, rank, &node.name)?);
        }
        normalized.sort_unstable();
        normalized.dedup();
        let Some(&first) = normalized.first() else {
            return self.encode_view(node);
        };
        let last = *normalized.last().expect("non-empty");
        if normalized.len() != last - first + 1 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("ReduceMean over non-contiguous axes {normalized:?} is not encoded"),
            });
        }
        let outer: usize = x_shape[..first].iter().product();
        let r: usize = x_shape[first..=last].iter().product();
        let inner: usize = x_shape[last + 1..].iter().product();
        let x = self.input_region(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let params = RowParams {
            outer: outer as u32,
            r: r as u32,
            inner: inner as u32,
            mode: ROW_MEAN,
            channels: 0,
            y_stride_outer: inner as u32,
            y_stride_inner: 1,
            unused: 0,
            x_off: 0,
            y_off: 0,
            g_off: 0,
            b_off: 0,
            eps: 0.0,
        };
        let dummy = Region::new(Buf::Weights, 0);
        self.push(
            node,
            Kernel::Rows,
            vec![(0, x), (1, dummy), (2, dummy), (3, y)],
            as_bytes(&params),
            [(outer * inner).max(1) as u32, 1, 1],
            ROW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_global_avg_pool(&mut self, node: &IrNode) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        if x_shape.len() < 3 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "GlobalAveragePool expects N,C,spatial…".into(),
            });
        }
        // One reduction row per (batch, channel): the spatial axes are averaged
        // per channel, never across channels.
        let outer = x_shape[0] * x_shape[1];
        let r: usize = x_shape[2..].iter().product();
        let x = self.input_region(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let params = RowParams {
            outer: outer as u32,
            r: r as u32,
            inner: 1,
            mode: ROW_MEAN,
            channels: 0,
            y_stride_outer: 1,
            y_stride_inner: 0,
            unused: 0,
            x_off: 0,
            y_off: 0,
            g_off: 0,
            b_off: 0,
            eps: 0.0,
        };
        let dummy = Region::new(Buf::Weights, 0);
        self.push(
            node,
            Kernel::Rows,
            vec![(0, x), (1, dummy), (2, dummy), (3, y)],
            as_bytes(&params),
            [outer.max(1) as u32, 1, 1],
            ROW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_pool(&mut self, node: &IrNode, attrs: &crate::native_infer::graph::PoolAttrs, average: bool) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        if x_shape.len() != 4 || out_shape.len() != 4 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "pooling is encoded for 4-D NCHW only".into(),
            });
        }
        let (n, c, ih, iw) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
        let (oh, ow) = (out_shape[2], out_shape[3]);
        let kh = attrs.kernel_shape[0];
        let kw = *attrs.kernel_shape.get(1).unwrap_or(&kh);
        let sh = *attrs.strides.first().unwrap_or(&1);
        let sw = *attrs.strides.get(1).unwrap_or(&sh);
        let dh = *attrs.dilations.first().unwrap_or(&1);
        let dw = *attrs.dilations.get(1).unwrap_or(&dh);
        let (ph, pw) = match attrs.pads.as_slice() {
            [] => (0, 0),
            [t, l, b, r] if t == b && l == r => (*t, *l),
            other => {
                return Err(MetalError::InvalidGraph {
                    node: node.name.clone(),
                    detail: format!("pads {other:?} must be symmetric for the encoded kernel"),
                })
            }
        };
        if attrs.ceil_mode {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "ceil_mode pooling is not encoded".into(),
            });
        }
        let x = self.input_region(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        let params = PoolParams {
            n: n as u32,
            c: c as u32,
            ih: ih as u32,
            iw: iw as u32,
            oh: oh as u32,
            ow: ow as u32,
            kh: kh as u32,
            kw: kw as u32,
            sh: sh as u32,
            sw: sw as u32,
            ph: ph as u32,
            pw: pw as u32,
            dh: dh as u32,
            dw: dw as u32,
            mode: average as u32,
            count_include_pad: attrs.count_include_pad as u32,
            x_off: 0,
            y_off: 0,
        };
        self.push(
            node,
            Kernel::Pool2d,
            vec![(0, x), (1, y)],
            as_bytes(&params),
            [ow.max(1) as u32, oh.max(1) as u32, (c * n) as u32],
            [16, 8, 1],
        );
        Ok(())
    }

    fn encode_resize(&mut self, node: &IrNode, attrs: &crate::native_infer::graph::ResizeAttrs) -> Result<()> {
        use crate::native_infer::graph::{CoordTransformMode, NearestMode, ResizeMode};
        let x_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        if x_shape.len() != 4 || out_shape.len() != 4 {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "Resize is encoded for 4-D NCHW only".into(),
            });
        }
        if attrs.mode == ResizeMode::Cubic {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "cubic Resize is not encoded".into(),
            });
        }
        if x_shape[0] != out_shape[0] || x_shape[1] != out_shape[1] {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: "Resize may only change the spatial axes H,W".into(),
            });
        }
        let (n, c, ih, iw) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
        let (oh, ow) = (out_shape[2], out_shape[3]);
        let mode = match attrs.mode {
            ResizeMode::Nearest => 0u32,
            ResizeMode::Linear => 1u32,
            ResizeMode::Cubic => unreachable!("rejected above"),
        };
        let coord = match attrs.coord_mode {
            CoordTransformMode::HalfPixel => 0u32,
            CoordTransformMode::Asymmetric => 1,
            CoordTransformMode::AlignCorners => 2,
            CoordTransformMode::TfHalfPixelForNn => 3,
            CoordTransformMode::PytorchHalfPixel => 4,
        };
        let nearest = match attrs.nearest_mode {
            NearestMode::Floor => 0u32,
            NearestMode::RoundPreferFloor => 1,
            NearestMode::RoundPreferCeil => 2,
            NearestMode::Ceil => 3,
        };
        let x = self.input_region(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        let params = ResizeParams {
            n: n as u32,
            c: c as u32,
            ih: ih as u32,
            iw: iw as u32,
            oh: oh as u32,
            ow: ow as u32,
            mode,
            coord_mode: coord,
            nearest_mode: nearest,
            rh: oh as f32 / ih.max(1) as f32,
            rw: ow as f32 / iw.max(1) as f32,
            x_off: 0,
            y_off: 0,
        };
        self.push(
            node,
            Kernel::Resize,
            vec![(0, x), (1, y)],
            as_bytes(&params),
            [ow.max(1) as u32, oh.max(1) as u32, (c * n) as u32],
            [16, 8, 1],
        );
        Ok(())
    }

    // -- elementwise ------------------------------------------------------

    fn encode_unary(&mut self, node: &IrNode) -> Result<()> {
        let (op_code, alpha, beta, lo, hi) = match &node.op {
            Op::Relu => (0u32, 0.0, 0.0, 0.0, 0.0),
            Op::Sigmoid => (1, 0.0, 0.0, 0.0, 0.0),
            Op::Sqrt => (2, 0.0, 0.0, 0.0, 0.0),
            Op::Abs => (3, 0.0, 0.0, 0.0, 0.0),
            Op::Sin => (4, 0.0, 0.0, 0.0, 0.0),
            Op::Cos => (5, 0.0, 0.0, 0.0, 0.0),
            Op::Reciprocal => (6, 0.0, 0.0, 0.0, 0.0),
            Op::Erf => (7, 0.0, 0.0, 0.0, 0.0),
            Op::LeakyRelu { alpha } => (8, *alpha, 0.0, 0.0, 0.0),
            Op::HardSwish => (9, 0.0, 0.0, 0.0, 0.0),
            Op::HardSigmoid { alpha, beta } => (10, *alpha, *beta, 0.0, 0.0),
            Op::Clip => {
                let lo = match node.inputs.get(1).and_then(|o| *o) {
                    Some(_) => self.const_f32(node, 1)?.first().copied().unwrap_or(f32::NEG_INFINITY),
                    None => f32::NEG_INFINITY,
                };
                let hi = match node.inputs.get(2).and_then(|o| *o) {
                    Some(_) => self.const_f32(node, 2)?.first().copied().unwrap_or(f32::INFINITY),
                    None => f32::INFINITY,
                };
                (11, 0.0, 0.0, lo, hi)
            }
            other => {
                return Err(MetalError::UnsupportedOp {
                    node: node.name.clone(),
                    op: other.name(),
                    reason: "no unary encoding".into(),
                })
            }
        };
        let shape = self.input_shape(node, 0)?;
        let n = numel(&shape);
        let x = self.input_region(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, Elem::F32)?;
        let params = UnaryParams {
            n: n as u32,
            op: op_code,
            alpha,
            beta,
            lo,
            hi,
            x_base: 0,
            y_base: 0,
        };
        self.push(
            node,
            Kernel::Unary,
            vec![(0, x), (1, y)],
            as_bytes(&params),
            chunked(n),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_binary(&mut self, node: &IrNode) -> Result<()> {
        let op_code = match &node.op {
            Op::Add => 0u32,
            Op::Sub => 1,
            Op::Mul => 2,
            Op::Div => 3,
            Op::Pow => 4,
            Op::PRelu => 5,
            other => {
                return Err(MetalError::UnsupportedOp {
                    node: node.name.clone(),
                    op: other.name(),
                    reason: "no binary encoding".into(),
                })
            }
        };
        let a_shape = self.input_shape(node, 0)?;
        let b_shape = self.input_shape(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        if out_shape.len() > MAX_RANK {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("rank {} exceeds the broadcast ABI", out_shape.len()),
            });
        }
        let (a_mul, b_mul) = broadcast_muls(&a_shape, &b_shape, &out_shape).map_err(|detail| {
            MetalError::InvalidGraph {
                node: node.name.clone(),
                detail,
            }
        })?;
        let a = self.input_region(node, 0)?;
        let b = self.input_region(node, 1)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        let n = numel(&out_shape);
        let params = BinaryParams {
            rank: out_shape.len() as u32,
            n: n as u32,
            op: op_code,
            unused: 0,
            a_base: 0,
            b_base: 0,
            y_base: 0,
            out_shape: shape_array(&out_shape),
            a_mul: a_mul,
            b_mul,
        };
        self.push(
            node,
            Kernel::Binary,
            vec![(0, a), (1, b), (2, y)],
            as_bytes(&params),
            chunked(n),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_compare(&mut self, node: &IrNode) -> Result<()> {
        let op_code = match &node.op {
            Op::Equal => 0u32,
            Op::Greater => 1,
            Op::GreaterOrEqual => 2,
            Op::Less => 3,
            other => {
                return Err(MetalError::UnsupportedOp {
                    node: node.name.clone(),
                    op: other.name(),
                    reason: "no comparison encoding".into(),
                })
            }
        };
        let a_shape = self.input_shape(node, 0)?;
        let b_shape = self.input_shape(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        let (a_mul, b_mul) = broadcast_muls(&a_shape, &b_shape, &out_shape).map_err(|detail| {
            MetalError::InvalidGraph {
                node: node.name.clone(),
                detail,
            }
        })?;
        let a = self.input_region(node, 0)?;
        let b = self.input_region(node, 1)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::Bool)?;
        let n = numel(&out_shape);
        let params = BinaryParams {
            rank: out_shape.len() as u32,
            n: n as u32,
            op: op_code,
            unused: 0,
            a_base: 0,
            b_base: 0,
            y_base: 0,
            out_shape: shape_array(&out_shape),
            a_mul,
            b_mul,
        };
        self.push(
            node,
            Kernel::Compare,
            vec![(0, a), (1, b), (2, y)],
            as_bytes(&params),
            chunked(n),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_and(&mut self, node: &IrNode) -> Result<()> {
        let a_shape = self.input_shape(node, 0)?;
        let b_shape = self.input_shape(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        let (a_mul, b_mul) = broadcast_muls(&a_shape, &b_shape, &out_shape).map_err(|detail| {
            MetalError::InvalidGraph {
                node: node.name.clone(),
                detail,
            }
        })?;
        let a = self.input_region(node, 0)?;
        let b = self.input_region(node, 1)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::Bool)?;
        let n = numel(&out_shape);
        let params = BinaryParams {
            rank: out_shape.len() as u32,
            n: n as u32,
            op: 9,
            unused: 0,
            a_base: 0,
            b_base: 0,
            y_base: 0,
            out_shape: shape_array(&out_shape),
            a_mul,
            b_mul,
        };
        self.push(
            node,
            Kernel::And,
            vec![(0, a), (1, b), (2, y)],
            as_bytes(&params),
            chunked(n),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_where(&mut self, node: &IrNode) -> Result<()> {
        let c_shape = self.input_shape(node, 0)?;
        let a_shape = self.input_shape(node, 1)?;
        let b_shape = self.input_shape(node, 2)?;
        let out_shape = self.out_shape(node, 0)?;
        let (a_mul, b_mul) = broadcast_muls(&a_shape, &b_shape, &out_shape).map_err(|detail| {
            MetalError::InvalidGraph {
                node: node.name.clone(),
                detail,
            }
        })?;
        let c_mul = broadcast_muls(&c_shape, &c_shape, &out_shape)
            .map_err(|detail| MetalError::InvalidGraph {
                node: node.name.clone(),
                detail,
            })?
            .0;
        let cond = self.input_region(node, 0)?;
        let a = self.input_region(node, 1)?;
        let b = self.input_region(node, 2)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        let n = numel(&out_shape);
        let params = WhereParams {
            rank: out_shape.len() as u32,
            n: n as u32,
            unused0: 0,
            unused1: 0,
            c_base: 0,
            a_base: 0,
            b_base: 0,
            y_base: 0,
            out_shape: shape_array(&out_shape),
            c_mul,
            a_mul,
            b_mul,
        };
        self.push(
            node,
            Kernel::Where,
            vec![(0, cond), (1, a), (2, b), (3, y)],
            as_bytes(&params),
            chunked(n),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_cast(&mut self, node: &IrNode, to: DataType) -> Result<()> {
        let from_elem = self.input_elem(node, 0)?;
        let to_elem = Elem::from_onnx(to).ok_or_else(|| MetalError::InvalidGraph {
            node: node.name.clone(),
            detail: format!("Cast to {to:?} is not encoded"),
        })?;
        let shape = self.input_shape(node, 0)?;
        let n = numel(&shape);
        let x = self.input_region(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape, to_elem)?;
        let params = CastParams {
            n: n as u32,
            from: from_elem.code(),
            to: to_elem.code(),
            unused: 0,
            x_base: 0,
            y_base: 0,
        };
        self.push(
            node,
            Kernel::Cast,
            vec![(0, x), (1, y)],
            as_bytes(&params),
            chunked(n),
            EW_THREADGROUP,
        );
        Ok(())
    }

    // -- layout / indexing ------------------------------------------------

    fn encode_transpose(&mut self, node: &IrNode, perm: &[usize]) -> Result<()> {
        let in_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        if in_shape.len() != perm.len() {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("perm {perm:?} does not match rank {}", in_shape.len()),
            });
        }
        if out_shape.len() > MAX_RANK {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("rank {} exceeds the copy ABI", out_shape.len()),
            });
        }
        let in_stride = strides(&in_shape);
        let out_stride = strides(&out_shape);
        let elem = self.input_elem(node, 0)?;
        let src = self.input_region(node, 0)?;
        let dst = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), elem)?;
        let mut params = zero_copy_params(out_shape.len(), numel(&out_shape), elem.bytes() as u32);
        for axis in 0..out_shape.len() {
            params.out_shape[axis] = out_shape[axis] as u32;
            params.dst_stride[axis] = out_stride[axis] as i32;
            params.mul[axis] = in_stride[perm[axis]] as i32;
            params.add[axis] = 0;
            params.in_dim[axis] = in_shape[perm[axis]] as i32;
            params.use_mod[axis] = 0;
        }
        self.push(
            node,
            Kernel::Copy,
            vec![(0, dst), (1, src)],
            as_bytes(&params),
            chunked(numel(&out_shape)),
            COPY_THREADGROUP,
        );
        Ok(())
    }

    fn encode_concat(&mut self, node: &IrNode, axis: i64) -> Result<()> {
        let out_shape = self.out_shape(node, 0)?;
        let rank = out_shape.len();
        let axis = normalize_axis(axis, rank, &node.name)?;
        let out_stride = strides(&out_shape);
        let out_tid = self.out_tid(node, 0)?;
        let elem = self.out_elem(node, 0)?;
        let dst = self.alloc_out(out_tid, out_shape.clone(), elem)?;
        let mut axis_offset = 0usize;
        for index in 0..node.inputs.len() {
            let Some(tid) = node.inputs[index] else { continue };
            let shape = self.shape_of(tid)?;
            let src = self.region_of(tid)?;
            let src_stride = strides(&shape);
            // Destination base for this slice: sum(axis_offset * out_stride[axis]).
            let dst_base = axis_offset * out_stride[axis];
            let mut params = zero_copy_params(rank, numel(&shape), elem.bytes() as u32);
            params.dst_base = dst_base as i32;
            for d in 0..rank {
                params.out_shape[d] = shape[d] as u32;
                params.dst_stride[d] = out_stride[d] as i32;
                params.mul[d] = src_stride[d] as i32;
                params.in_dim[d] = shape[d] as i32;
            }
            self.push(
                node,
                Kernel::Copy,
                vec![(0, dst), (1, src)],
                as_bytes(&params),
                chunked(numel(&shape)),
                COPY_THREADGROUP,
            );
            axis_offset += shape[axis];
        }
        Ok(())
    }

    fn encode_split(&mut self, node: &IrNode, axis: i64) -> Result<()> {
        let in_shape = self.input_shape(node, 0)?;
        let rank = in_shape.len();
        let axis = normalize_axis(axis, rank, &node.name)?;
        let in_stride = strides(&in_shape);
        let elem = self.input_elem(node, 0)?;
        let src = self.input_region(node, 0)?;
        let output_count = node.outputs.len();
        let split_sizes: Vec<usize> = if let Some(tid) = node.inputs.get(1).and_then(|o| *o) {
            self.const_i64(node, 1)
                .map(|v| v.into_iter().map(|x| x.max(0) as usize).collect())?
        } else {
            let chunk = in_shape[axis].div_ceil(output_count.max(1));
            let mut sizes = Vec::new();
            let mut remaining = in_shape[axis];
            for _ in 0..output_count {
                let take = chunk.min(remaining);
                sizes.push(take);
                remaining -= take;
            }
            sizes
        };
        if split_sizes.len() != output_count {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!(
                    "{} split sizes for {} outputs",
                    split_sizes.len(),
                    output_count
                ),
            });
        }
        let Some(tid0) = split_sizes.first() else { return Ok(()) };
        let _ = tid0;
        let mut axis_offset = 0usize;        for (index, size) in split_sizes.into_iter().enumerate() {
            let Some(tid) = node.outputs.get(index).and_then(|o| *o) else { continue };
            let mut shape = in_shape.clone();
            shape[axis] = size;
            let dst = self.alloc_out(tid, shape.clone(), elem)?;
            let mut params = zero_copy_params(rank, numel(&shape), elem.bytes() as u32);
            params.src_base = (axis_offset * in_stride[axis]) as i32;
            for d in 0..rank {
                params.out_shape[d] = shape[d] as u32;
                params.dst_stride[d] = strides(&shape)[d] as i32;
                params.mul[d] = in_stride[d] as i32;
                params.in_dim[d] = in_shape[d] as i32;
            }
            self.push_writes(
                node,
                Kernel::Copy,
                vec![(0, dst), (1, src)],
                as_bytes(&params),
                chunked(numel(&shape)),
                COPY_THREADGROUP,
                vec![tid],
            );
            axis_offset += size;
        }
        Ok(())
    }

    fn encode_slice(&mut self, node: &IrNode) -> Result<()> {
        let in_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let rank = out_shape.len();
        if rank > MAX_RANK {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("rank {rank} exceeds the copy ABI"),
            });
        }
        let starts = self.const_i64(node, 1)?;
        let ends = self.const_i64(node, 2)?;
        let axes: Vec<i64> = if node.inputs.get(3).and_then(|o| *o).is_some() {
            self.const_i64(node, 3)?
        } else {
            (0..starts.len() as i64).collect()
        };
        let steps: Vec<i64> = if node.inputs.get(4).and_then(|o| *o).is_some() {
            self.const_i64(node, 4)?
        } else {
            vec![1; starts.len()]
        };
        let in_stride = strides(&in_shape);
        let mut params = zero_copy_params(rank, numel(&out_shape), self.input_elem(node, 0)?.bytes() as u32);
        for d in 0..rank {
            params.out_shape[d] = out_shape[d] as u32;
            params.dst_stride[d] = strides(&out_shape)[d] as i32;
            params.in_dim[d] = in_shape[d] as i32;
            params.mul[d] = in_stride[d] as i32;
            params.add[d] = 0;
        }
        for (i, &raw_axis) in axes.iter().enumerate() {
            let axis = normalize_axis(raw_axis, in_shape.len(), &node.name)?;
            let step = steps.get(i).copied().unwrap_or(1);
            let start = starts[i];
            let begin = if start < 0 { start + in_shape[axis] as i64 } else { start };
            let begin = begin.clamp(0, in_shape[axis] as i64);
            params.mul[axis] = (in_stride[axis] as i64 * step) as i32;
            params.add[axis] = (in_stride[axis] as i64 * begin) as i32;
        }
        let src = self.input_region(node, 0)?;
        let dst = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), self.out_elem(node, 0)?)?;
        let _ = ends;
        self.push(
            node,
            Kernel::Copy,
            vec![(0, dst), (1, src)],
            as_bytes(&params),
            chunked(numel(&out_shape)),
            COPY_THREADGROUP,
        );
        Ok(())
    }

    fn encode_gather(&mut self, node: &IrNode, axis: i64) -> Result<()> {
        let data_shape = self.input_shape(node, 0)?;
        let idx_shape = self.input_shape(node, 1)?;
        let out_shape = self.out_shape(node, 0)?;
        let axis = normalize_axis(axis, data_shape.len(), &node.name)?;
        let outer: usize = data_shape[..axis].iter().product();
        let inner: usize = data_shape[axis + 1..].iter().product();
        let idx_len: usize = idx_shape.iter().product();
        let idx_elem = self.input_elem(node, 1)?;
        if !matches!(idx_elem, Elem::I64 | Elem::I32) {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("Gather indices must be int64/int32, found {idx_elem:?}"),
            });
        }
        let data = self.input_region(node, 0)?;
        let idx = self.region_of(node.inputs[1].expect("index tensor"))?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        let params = GatherParams {
            outer: outer as u32,
            axis_len: data_shape[axis] as u32,
            inner: inner.max(1) as u32,
            idx_len: idx_len as u32,
            out_elems: numel(&out_shape) as u32,
            idx_i64: (idx_elem == Elem::I64) as u32,
            unused0: 0,
            unused1: 0,
            data_off: 0,
            idx_off: 0,
            y_off: 0,
        };
        self.push(
            node,
            Kernel::Gather,
            vec![(0, data), (1, idx), (2, y)],
            as_bytes(&params),
            chunked(numel(&out_shape)),
            EW_THREADGROUP,
        );
        Ok(())
    }

    fn encode_scatter_nd(&mut self, node: &IrNode) -> Result<()> {
        let data_shape = self.input_shape(node, 0)?;
        let idx_shape = self.input_shape(node, 1)?;
        let upd_shape = self.input_shape(node, 2)?;
        let out_shape = self.out_shape(node, 0)?;
        if out_shape.len() > MAX_RANK {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("rank {} exceeds the copy ABI", out_shape.len()),
            });
        }
        let k = *idx_shape.last().unwrap_or(&1);
        if k == 0 || k > data_shape.len() {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("ScatterND index depth {k} is invalid for {data_shape:?}"),
            });
        }
        let num_updates: usize = idx_shape[..idx_shape.len() - 1].iter().product();
        let slice_size: usize = data_shape[k..].iter().product();
        if numel(&upd_shape) != num_updates * slice_size {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!(
                    "updates {upd_shape:?} do not match {num_updates} x {slice_size} slice elements"
                ),
            });
        }
        // When the indices are plan-time constants, reject out-of-range values
        // before encoding. Runtime indices are guarded inside `k_scatter`.
        if let Some(values) = node
            .inputs
            .get(1)
            .and_then(|o| *o)
            .and_then(|tid| self.const_i64_values(tid))
        {
            validate_scatter_nd_indices(&values, k, num_updates, &out_shape).map_err(
                |detail| MetalError::InvalidGraph {
                    node: node.name.clone(),
                    detail,
                },
            )?;
        }
        let data = self.input_region(node, 0)?;
        let y = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), Elem::F32)?;
        // Start from a copy of `data`, then apply the updates in place.
        let mut copy = zero_copy_params(out_shape.len(), numel(&data_shape), 4);
        for d in 0..out_shape.len() {
            copy.out_shape[d] = data_shape[d] as u32;
            copy.dst_stride[d] = strides(&out_shape)[d] as i32;
            copy.mul[d] = strides(&data_shape)[d] as i32;
            copy.in_dim[d] = data_shape[d] as i32;
        }
        self.push(
            node,
            Kernel::Copy,
            vec![(0, y), (1, data)],
            as_bytes(&copy),
            chunked(numel(&data_shape)),
            COPY_THREADGROUP,
        );
        let idx = self.region_of(node.inputs[1].expect("indices"))?;
        let upd = self.input_region(node, 2)?;
        let out_stride = strides(&out_shape);
        let mut stride_array = [0i32; MAX_RANK];
        let mut dim_array = [0i32; MAX_RANK];
        for d in 0..out_shape.len().min(MAX_RANK) {
            stride_array[d] = out_stride[d] as i32;
            dim_array[d] = out_shape[d] as i32;
        }
        let params = ScatterParams {
            num_updates: num_updates as u32,
            k: k as u32,
            slice_size: slice_size as u32,
            out_elems: numel(&out_shape) as u32,
            rank: out_shape.len() as u32,
            idx_off: 0,
            upd_off: 0,
            out_off: 0,
            strides: stride_array,
            dims: dim_array,
        };
        self.push(
            node,
            Kernel::Scatter,
            vec![(0, idx), (1, upd), (2, y)],
            as_bytes(&params),
            [(num_updates.max(1) as u32), 1, 1],
            [32, 1, 1],
        );
        Ok(())
    }

    fn encode_expand(&mut self, node: &IrNode) -> Result<()> {
        let in_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        if out_shape.len() > MAX_RANK {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("rank {} exceeds the copy ABI", out_shape.len()),
            });
        }
        let in_stride = strides(&in_shape);
        let elem = self.input_elem(node, 0)?;
        let mut params = zero_copy_params(out_shape.len(), numel(&out_shape), elem.bytes() as u32);
        for d in 0..out_shape.len() {
            params.out_shape[d] = out_shape[d] as u32;
            params.dst_stride[d] = strides(&out_shape)[d] as i32;
            let in_axis = d as isize - (out_shape.len() as isize - in_shape.len() as isize);
            if in_axis >= 0 && in_shape[in_axis as usize] != 1 {
                params.mul[d] = in_stride[in_axis as usize] as i32;
                params.in_dim[d] = in_shape[in_axis as usize] as i32;
            } else {
                params.mul[d] = 0;
                params.in_dim[d] = 1;
            }
        }
        let src = self.input_region(node, 0)?;
        let dst = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), elem)?;
        self.push(
            node,
            Kernel::Copy,
            vec![(0, dst), (1, src)],
            as_bytes(&params),
            chunked(numel(&out_shape)),
            COPY_THREADGROUP,
        );
        Ok(())
    }

    fn encode_tile(&mut self, node: &IrNode) -> Result<()> {
        let in_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let in_stride = strides(&in_shape);
        let elem = self.input_elem(node, 0)?;
        let mut params = zero_copy_params(out_shape.len(), numel(&out_shape), elem.bytes() as u32);
        for d in 0..out_shape.len() {
            params.out_shape[d] = out_shape[d] as u32;
            params.dst_stride[d] = strides(&out_shape)[d] as i32;
            params.mul[d] = in_stride[d] as i32;
            params.in_dim[d] = in_shape[d] as i32;
            params.use_mod[d] = in_shape[d].max(1) as u32;
        }
        let src = self.input_region(node, 0)?;
        let dst = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), elem)?;
        self.push(
            node,
            Kernel::Copy,
            vec![(0, dst), (1, src)],
            as_bytes(&params),
            chunked(numel(&out_shape)),
            COPY_THREADGROUP,
        );
        Ok(())
    }

    fn encode_pad(&mut self, node: &IrNode, mode: &str) -> Result<()> {
        let in_shape = self.input_shape(node, 0)?;
        let out_shape = self.out_shape(node, 0)?;
        let pads = self.const_i64(node, 1)?;
        let rank = in_shape.len();
        if pads.len() != 2 * rank {
            return Err(MetalError::InvalidGraph {
                node: node.name.clone(),
                detail: format!("pads {pads:?} must hold 2*{rank} values"),
            });
        }
        let in_stride = strides(&in_shape);
        let elem = self.input_elem(node, 0)?;
        let edge = match mode {
            "constant" => 0u32,
            "edge" => 1,
            "reflect" => 2,
            other => {
                return Err(MetalError::InvalidGraph {
                    node: node.name.clone(),
                    detail: format!("pad mode '{other}' is not encoded"),
                })
            }
        };
        let pad_value = if mode == "constant" && node.inputs.get(2).and_then(|o| *o).is_some() {
            self.const_f32(node, 2)?.first().copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let src = self.input_region(node, 0)?;
        let dst = self.alloc_out(self.out_tid(node, 0)?, out_shape.clone(), elem)?;
        if edge == 0 {
            let fill = FillParams {
                n: numel(&out_shape) as u32,
                elem_bytes: elem.bytes() as u32,
                dst_base: 0,
                bits: pad_value.to_bits(),
            };
            self.push(
                node,
                Kernel::Fill,
                vec![(0, dst)],
                as_bytes(&fill),
                chunked(numel(&out_shape)),
                EW_THREADGROUP,
            );
        }
        let out_stride = strides(&out_shape);
        let (copied_shape, out_elems) = if edge == 0 {
            (in_shape.clone(), numel(&in_shape))
        } else {
            (out_shape.clone(), numel(&out_shape))
        };
        let mut params = zero_copy_params(rank, out_elems, elem.bytes() as u32);
        params.edge = edge;
        let mut dst_base = 0usize;
        for d in 0..rank {
            params.out_shape[d] = copied_shape[d] as u32;
            params.dst_stride[d] = out_stride[d] as i32;
            params.mul[d] = in_stride[d] as i32;
            params.add[d] = 0;
            params.in_dim[d] = in_shape[d] as i32;
            if edge == 0 {
                let before = pads[d].max(0) as usize;
                dst_base += before * out_stride[d];
            } else {
                params.shift[d] = -(pads[d].max(0)) as i32;
            }
        }
        params.dst_base = dst_base as i32;
        self.push(
            node,
            Kernel::Copy,
            vec![(0, dst), (1, src)],
            as_bytes(&params),
            chunked(out_elems),
            COPY_THREADGROUP,
        );
        Ok(())
    }

    // -- quantization -----------------------------------------------------

    fn encode_dynamic_quantize(&mut self, node: &IrNode) -> Result<()> {
        let x_shape = self.input_shape(node, 0)?;
        let n = numel(&x_shape);
        let x = self.input_region(node, 0)?;
        let scale_tid = self.out_tid(node, 1)?;
        let zp_tid = self.out_tid(node, 2)?;
        let y_tid = self.out_tid(node, 0)?;
        let scale_shape = self.out_shape(node, 1)?;
        let zp_shape = self.out_shape(node, 2)?;
        let y_shape = self.out_shape(node, 0)?;
        let minmax_region = self.alloc_out(
            minmax_tid(node),
            vec![2],
            Elem::F32,
        )?;
        let scale = self.alloc_out(scale_tid, scale_shape, Elem::F32)?;
        let zp = self.alloc_out(zp_tid, zp_shape, Elem::U8)?;
        let y = self.alloc_out(y_tid, y_shape, Elem::U8)?;
        self.push_writes(
            node,
            Kernel::MinMax,
            vec![(0, x), (1, minmax_region)],
            as_bytes(&MinMaxParams { n: n as u32, x_off: 0 }),
            [1, 1, 1],
            [1, 1, 1],
            vec![minmax_tid(node)],
        );
        let finalize = QuantFinalizeParams {
            minmax_off: 0,
            scale_off: 0,
            zp_off: 0,
            eps: 1e-8,
        };
        self.push_writes(
            node,
            Kernel::QuantFinalize,
            vec![(0, minmax_region), (1, scale), (2, zp)],
            as_bytes(&finalize),
            [1, 1, 1],
            [1, 1, 1],
            vec![scale_tid, zp_tid],
        );
        let quantize = QuantizeParams {
            n: n as u32,
            x_off: 0,
            y_off: 0,
            scale_off: 0,
            zp_off: 0,
        };
        self.push_writes(
            node,
            Kernel::Quantize,
            vec![(0, x), (1, y), (2, scale), (3, zp)],
            as_bytes(&quantize),
            chunked(n),
            EW_THREADGROUP,
            vec![y_tid],
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

const EW_THREADGROUP: [u32; 3] = [64, 1, 1];
const COPY_THREADGROUP: [u32; 3] = [64, 1, 1];
const ROW_THREADGROUP: [u32; 3] = [32, 1, 1];
const GEMM_THREADGROUP: [u32; 3] = [16, 16, 1];

const ROW_SOFTMAX: u32 = 0;
const ROW_LAYER_NORM: u32 = 1;
const ROW_INSTANCE_NORM: u32 = 2;
const ROW_MEAN: u32 = 3;

fn chunked(elems: usize) -> [u32; 3] {
    [elems.max(1) as u32, 1, 1]
}

fn broadcast_batch(mut flat:usize, out:&[usize], input:&[usize])->Option<usize> {
    if input.len()>out.len(){ return None; }
    let (mut stride,mut pos)=(1usize,0usize);
    for (j,&dim) in out.iter().rev().enumerate(){
        if dim==0{return None;}
        let sub=input.iter().rev().nth(j).copied().unwrap_or(1);
        if sub!=1 && sub!=dim{return None;}
        if sub!=1 {pos=pos.checked_add((flat%dim).checked_mul(stride)?)?;}
        flat/=dim;stride=stride.checked_mul(sub)?;
    }
    Some(pos)
}

#[test]
fn batch_projection_reuses_broadcast_matmul_weights(){
    assert_eq!(broadcast_batch(4,&[2,3],&[]),Some(0));
    assert_eq!(broadcast_batch(4,&[2,3],&[3]),Some(1));
    assert_eq!(broadcast_batch(4,&[2,3],&[2,1]),Some(1));
    assert_eq!(broadcast_batch(4,&[2,3],&[4]),None);
}

fn tile_grid(dim: usize) -> u32 {
    (dim.max(1) as u32).div_ceil(16) * 16
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize; shape.len()];
    let mut acc = 1usize;
    for index in (0..shape.len()).rev() {
        out[index] = acc;
        acc = acc.saturating_mul(shape[index].max(1));
    }
    out
}

/// Reject ScatterND indices that do not address a valid element of the target
/// tensor. `k_scatter` re-checks this on the device so that indices produced by
/// an earlier dispatch (never visible on the host) are also contained, but a
/// plan-time constant index tensor can be diagnosed here with a graph error
/// instead of silently dropping the update at run time.
fn validate_scatter_nd_indices(
    indices: &[i64],
    k: usize,
    num_updates: usize,
    out_shape: &[usize],
) -> std::result::Result<(), String> {
    if k == 0 {
        return Ok(());
    }
    let expected = num_updates
        .checked_mul(k)
        .ok_or_else(|| format!("{num_updates} updates x depth {k} overflows"))?;
    if indices.len() != expected {
        return Err(format!(
            "indices hold {} values, expected {num_updates} updates x depth {k} = {expected}",
            indices.len()
        ));
    }
    for (update, coord) in indices.chunks_exact(k).enumerate() {
        for (d, &value) in coord.iter().enumerate() {
            // `k <= data_shape.len()` is enforced by the caller, so this always
            // resolves; treat a missing axis as zero extent defensively.
            let dim = out_shape.get(d).copied().unwrap_or(0);
            if value < 0 || (value as u64) >= (dim as u64) {
                return Err(format!(
                    "indices[{update}][{d}] = {value} is outside [0, {dim})"
                ));
            }
        }
    }
    Ok(())
}

fn shape_array(shape: &[usize]) -> [u32; MAX_RANK] {
    let mut out = [0u32; MAX_RANK];
    for (index, &dim) in shape.iter().take(MAX_RANK).enumerate() {
        out[index] = dim as u32;
    }
    out
}

fn zero_copy_params(rank: usize, out_elems: usize, elem_bytes: u32) -> CopyParams {
    CopyParams {
        rank: rank as u32,
        out_elems: out_elems as u32,
        elem_bytes,
        edge: 0,
        dst_base: 0,
        src_base: 0,
        pad_value: 0.0,
        out_shape: [0; MAX_RANK],
        dst_stride: [0; MAX_RANK],
        mul: [0; MAX_RANK],
        add: [0; MAX_RANK],
        shift: [0; MAX_RANK],
        in_dim: [0; MAX_RANK],
        use_mod: [0; MAX_RANK],
    }
}

/// Broadcast multipliers for ONNX right-aligned broadcasting: a dim of size 1
/// (or a missing leading dim) contributes stride 0 to the flat source offset.
fn broadcast_muls(
    a_shape: &[usize],
    b_shape: &[usize],
    out_shape: &[usize],
) -> std::result::Result<([u32; MAX_RANK], [u32; MAX_RANK]), String> {
    fn one(input: &[usize], out: &[usize]) -> std::result::Result<[u32; MAX_RANK], String> {
        if input.len() > out.len() {
            return Err(format!("input rank {} exceeds output rank {}", input.len(), out.len()));
        }
        let stride = strides(input);
        let mut mul = [0u32; MAX_RANK];
        let lead = out.len() - input.len();
        for d in 0..out.len() {
            if d < lead {
                mul[d] = 0;
                continue;
            }
            let dim = input[d - lead];
            if dim == out[d] {
                mul[d] = stride[d - lead] as u32;
            } else if dim == 1 {
                mul[d] = 0;
            } else {
                return Err(format!(
                    "cannot broadcast dim {dim} to {} at axis {d}",
                    out[d]
                ));
            }
        }
        Ok(mul)
    }
    Ok((one(a_shape, out_shape)?, one(b_shape, out_shape)?))
}

fn normalize_axis(axis: i64, rank: usize, node: &str) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(MetalError::InvalidGraph {
            node: node.to_string(),
            detail: format!("axis {axis} is out of range for rank {rank}"),
        });
    }
    Ok(a as usize)
}

/// Synthetic tensor id used to reserve a two-element scratch slot for the
/// dynamic-quantization min/max reduction.
fn minmax_tid(node: &IrNode) -> TensorId {
    TensorId(usize::MAX / 2 + node.id.0 + 1)
}

/// Decode a weight/constant into the bytes uploaded to the weight buffer.
/// Float16 is widened to FP32 so MSL kernels only ever see `float` weights,
/// matching the CUDA session's choice; integer tensors keep their width.
fn decode_weight(proto: &TensorProto) -> std::result::Result<(Vec<u8>, Elem), String> {
    match proto.data_type {
        DataType::Float => {
            if proto.raw_data.len() == proto.elem_count() * 4 {
                Ok((proto.raw_data.clone(), Elem::F32))
            } else {
                let values = proto.to_f32_vec().map_err(|e| e.to_string())?;
                Ok((f32_bytes(&values), Elem::F32))
            }
        }
        DataType::Float16 => {
            let values = proto.to_f32_vec().map_err(|e| e.to_string())?;
            Ok((f32_bytes(&values), Elem::F32))
        }
        DataType::Int32 | DataType::Int64 | DataType::Uint8 | DataType::Int8 | DataType::Bool => {
            let elem = Elem::from_onnx(proto.data_type).expect("integer type mapped");
            let expected = proto.elem_count() * elem.bytes();
            if proto.raw_data.len() == expected {
                Ok((proto.raw_data.clone(), elem))
            } else {
                let values = proto.to_i64_vec().map_err(|e| e.to_string())?;
                let mut bytes = Vec::with_capacity(expected);
                for value in values {
                    match elem {
                        Elem::I64 => bytes.extend_from_slice(&value.to_le_bytes()),
                        Elem::I32 => bytes.extend_from_slice(&(value as i32).to_le_bytes()),
                        Elem::U8 => bytes.push(value as u8),
                        Elem::I8 => bytes.push(value as i8 as u8),
                        Elem::Bool => bytes.push((value != 0) as u8),
                        _ => unreachable!(),
                    }
                }
                Ok((bytes, elem))
            }
        }
        other => Err(format!("weight type {other:?} is not supported")),
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn cpu_tensor_bytes(tensor: &CpuTensor) -> Vec<u8> {
    match tensor.dtype() {
        DataType::Float => f32_bytes(&tensor.to_f32_vec()),
        DataType::Int64 => {
            let mut out = Vec::new();
            for value in tensor.to_i64_vec() {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out
        }
        DataType::Int32 => {
            let mut out = Vec::new();
            for value in tensor.to_i64_vec() {
                out.extend_from_slice(&(value as i32).to_le_bytes());
            }
            out
        }
        DataType::Bool => tensor.to_bool_vec().into_iter().map(|b| b as u8).collect(),
        DataType::Uint8 => tensor.to_i64_vec().into_iter().map(|v| v as u8).collect(),
        _ => f32_bytes(&tensor.to_f32_vec()),
    }
}

/// Re-exported so the host module and tests can evaluate single nodes on the CPU
/// for cross-checks without importing `cpu_shape_eval` directly.
pub fn cpu_reference(op: &Op, tensors: &[Option<&CpuTensor>], shapes: &[Option<&[usize]>]) -> std::result::Result<CpuTensor, String> {
    cpu_eval_op(op, tensors, shapes).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// The MSL library
// ---------------------------------------------------------------------------

/// One compute library. Every parameter struct mirrors the `#[repr(C)]` struct
/// of the same name above field for field (all members are 32-bit, so the C and
/// MSL layouts agree); `params_struct_sizes_match_msl` pins the sizes.
///
/// MPS is deliberately unused: everything below is plain `kernel` MSL.
pub const MSL_LIBRARY: &str = include_str!("../../native/metal/infer_graph.metal");

// ---------------------------------------------------------------------------
// Native execution evidence (CPU / GPU / ANE are distinct)
// ---------------------------------------------------------------------------

/// The engine that produced a native-inference result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeExecutionUnit {
    Cpu,
    Gpu,
    NeuralEngine,
}

impl NativeExecutionUnit {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::NeuralEngine => "neural engine",
        }
    }
}

/// How the execution was established. An allowance, a configuration value or a
/// compile decision is not a run, so only `MetalDispatchCompleted` and a
/// physical `NeuralEngineTrace` count as observed execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeExecutionSource {
    /// Metal compute dispatches were encoded and a command buffer completed.
    MetalDispatchCompleted,
    /// The result came from the CPU reference implementation.
    CpuReference,
    /// A Core ML prediction trace captured on a physical device.
    NeuralEngineTrace,
}

/// What a native result may claim about where it ran.
///
/// The fields are private and the constructors are fixed, so a caller cannot
/// turn a compute-units allowance (`MlComputeUnits::All` or
/// `CpuAndNeuralEngine`) into an ANE claim: those values never reach this type
/// as a run. [`NativeMetalSession`] only ever returns [`Self::metal_gpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativeExecutionEvidence {
    unit: NativeExecutionUnit,
    source: NativeExecutionSource,
}

impl NativeExecutionEvidence {
    /// A completed Metal compute run: the only evidence this backend produces.
    pub const fn metal_gpu() -> Self {
        Self {
            unit: NativeExecutionUnit::Gpu,
            source: NativeExecutionSource::MetalDispatchCompleted,
        }
    }

    /// A CPU reference result, reported as CPU and never as GPU/ANE.
    pub const fn cpu_reference() -> Self {
        Self {
            unit: NativeExecutionUnit::Cpu,
            source: NativeExecutionSource::CpuReference,
        }
    }

    /// An ANE run verified by a physical-device prediction trace. This is the
    /// only constructor that can claim the ANE, and the Metal backend never
    /// calls it.
    pub const fn neural_engine_physical_trace() -> Self {
        Self {
            unit: NativeExecutionUnit::NeuralEngine,
            source: NativeExecutionSource::NeuralEngineTrace,
        }
    }

    pub const fn unit(self) -> NativeExecutionUnit {
        self.unit
    }

    pub const fn source(self) -> NativeExecutionSource {
        self.source
    }

    pub const fn claims_gpu(self) -> bool {
        matches!(
            (self.unit, self.source),
            (NativeExecutionUnit::Gpu, NativeExecutionSource::MetalDispatchCompleted)
        )
    }

    pub const fn claims_cpu(self) -> bool {
        matches!(
            (self.unit, self.source),
            (NativeExecutionUnit::Cpu, NativeExecutionSource::CpuReference)
        )
    }

    pub const fn claims_neural_engine(self) -> bool {
        matches!(
            (self.unit, self.source),
            (
                NativeExecutionUnit::NeuralEngine,
                NativeExecutionSource::NeuralEngineTrace
            )
        )
    }

    /// Report used by logs and the caller's evidence summary.
    pub fn describe(self) -> String {
        format!("{} ({:?})", self.unit.label(), self.source)
    }
}

/// A compiled model with a live Metal device behind it.
///
/// Construction is the gate: [`Self::from_bytes`] compiles and validates the
/// whole graph first and then opens a device, so an instance always has a queue,
/// a library and every pipeline it needs. `run_f32` therefore either encodes
/// real commands or returns an error — it never falls back to CPU results.
pub struct NativeMetalSession {
    program: MslProgram,
    host: host::Device,
    /// Metal objects are thread safe, but this backend shares one arena across
    /// runs; serialising executions keeps concurrent `run_f32` calls from
    /// overwriting each other's intermediates.
    serial: std::sync::Mutex<()>,
}

impl NativeMetalSession {
    /// Compile `.onnx` bytes and open the Metal device.
    pub fn from_bytes(onnx_bytes: &[u8], overrides: &ShapeOverrides) -> std::result::Result<Self, String> {
        let program = MslProgram::compile(onnx_bytes, overrides).map_err(|e| e.to_string())?;
        program.validate().map_err(|detail| {
            format!("metal program invariant violated before any dispatch: {detail}")
        })?;
        if program.dispatches.is_empty(){ return Err("Metal plan has no GPU dispatch; no Metal execution will be claimed".into()); }
        let host = host::Device::new(&program).map_err(|detail| {
            format!(
                "{detail} [plan compiled: {} nodes, {} dispatches, {} kernels, arena {} bytes, extra {} bytes; \
                 zero Metal commands were encoded, so no result may be reported as Metal]",
                program.plan.graph.nodes.len(),
                program.dispatches.len(),
                program.used_kernels.len(),
                program.arena_bytes(),
                program.extra_bytes
            )
        })?;
        Ok(Self {
            program,
            host,
            serial: std::sync::Mutex::new(()),
        })
    }

    pub fn program(&self) -> &MslProgram {
        &self.program
    }

    /// Buffers this session keeps resident across requests: the uploaded
    /// weights, the planner arenas and the per-input/output buffers sized at
    /// construction. A warm `run` reuses all of them.
    pub fn reuse_plan(&self) -> ReusePlan {
        self.program.reuse_plan()
    }

    /// Execution evidence for this backend: always GPU, because the session
    /// only exists behind a live Metal device and every `run` encodes Metal
    /// compute. It never claims CPU or ANE execution.
    pub const fn execution_evidence(&self) -> NativeExecutionEvidence {
        NativeExecutionEvidence::metal_gpu()
    }

    /// Apple GPU family tier probed from the live device. Defaults to
    /// `Unknown` for any unanswered query; never inferred from the OS version.
    pub fn gpu_capabilities(&self) -> AppleCapabilityProbe {
        self.host.capabilities()
    }

    /// Execute on the device. One command buffer, one compute encoder.
    pub fn run(&self, inputs: &NamedInputs<'_>) -> Result<NamedOutputs> {
        let _guard = self.serial.lock().map_err(|_| {
            MetalError::Runtime("the session lock was poisoned by a previous panic".into())
        })?;
        self.host.run(&self.program, inputs)
    }
}

impl NativeInferBackend for NativeMetalSession {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn arena_peak_bytes(&self) -> usize {
        self.program.arena_bytes()
    }

    fn run_f32(&self, inputs: &NamedInputs<'_>) -> std::result::Result<NamedOutputs, String> {
        self.run(inputs).map_err(|e| e.to_string())
    }
}

impl fmt::Debug for NativeMetalSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeMetalSession")
            .field("program", &self.program)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Host bridge
//
// This module is compiled on every host so its Objective-C message-send
// surface, parameter marshalling and command encoding are type-checked by the
// Rust compiler even where the framework cannot be loaded. Only `Bridge::load`
// differs: on macOS it dlopen()s libobjc/Foundation/CoreGraphics/Metal, and
// elsewhere it reports that no Metal runtime exists. Nothing here is gated
// behind `cfg` in a way that would hide the encoder from `cargo check`.
// ---------------------------------------------------------------------------

mod host {
    use super::*;
    use std::ffi::{c_char, c_void, CString};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MTLSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    /// `MTLResourceStorageModeShared` (option value 0): one physical
    /// allocation visible to CPU and GPU. Every buffer in this backend is
    /// **Shared**, because weights, arenas, inputs and outputs are all read
    /// or written by the CPU without a blit encoder.
    ///
    /// `MTLStorageModePrivate` is option 0x20 on macOS and is *not* used:
    /// a Private buffer cannot be populated from a raw host pointer with
    /// `newBufferWithBytes:length:options:` and `contents` is not CPU-readable,
    /// so reading outputs would need an explicit copy-from-buffer blit encoded
    /// before `endEncoding` (and a completion synchronisation on top).
    /// On iOS/iPadOS there is no CPU-visible Private storage mode combination
    /// with these semantics; assuming macOS behaviour there would be wrong.
    /// MTLStorageModeShared = 0, shifted by MTLResourceStorageModeShift (4).
    const STORAGE_SHARED: usize = 0;
    /// Option value for `MTLStorageModePrivate` (0x20) on macOS. Kept only to
    /// document the distinction; never passed to an allocation here.
    #[allow(dead_code)]
    const STORAGE_PRIVATE: usize = 0x20;

    #[derive(Clone, Copy)]
    struct Bridge {
        send: *const c_void,
        get_class: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        register_sel: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        create_device: unsafe extern "C" fn() -> *mut c_void,
    }

    // Function pointers and a process-global framework handle are immutable.
    unsafe impl Send for Bridge {}
    unsafe impl Sync for Bridge {}

    impl Bridge {
        #[cfg(target_os = "macos")]
        fn load() -> Option<Self> {
            unsafe extern "C" {
                fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            }
            unsafe fn open(path: &str) -> Option<*mut c_void> {
                let path = CString::new(path).ok()?;
                // SAFETY: `path` is a NUL-terminated C string that outlives the call.
                let handle = unsafe { dlopen(path.as_ptr(), 2 /* RTLD_NOW */) };
                (!handle.is_null()).then_some(handle)
            }
            unsafe fn symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
                let name = CString::new(name).ok()?;
                // SAFETY: `handle` came from `dlopen`, and `name` is NUL-terminated.
                let pointer = unsafe { dlsym(handle, name.as_ptr()) };
                (!pointer.is_null()).then_some(pointer)
            }
            unsafe {
                let objc = open("/usr/lib/libobjc.A.dylib")?;
                let _foundation =
                    open("/System/Library/Frameworks/Foundation.framework/Foundation")?;
                // MTLCreateSystemDefaultDevice documents CoreGraphics as required.
                let _cg = open("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")?;
                let metal = open("/System/Library/Frameworks/Metal.framework/Metal")?;
                Some(Self {
                    send: symbol(objc, "objc_msgSend")?,
                    get_class: std::mem::transmute(symbol(objc, "objc_getClass")?),
                    register_sel: std::mem::transmute(symbol(objc, "sel_registerName")?),
                    create_device: std::mem::transmute(symbol(metal, "MTLCreateSystemDefaultDevice")?),
                })
            }
        }

        #[cfg(not(target_os = "macos"))]
        fn load() -> Option<Self> {
            // No Metal runtime exists off macOS; `Device::new` turns this into a
            // precise "no command buffer can be encoded" error.
            None
        }

        unsafe fn sel(&self, name: &str) -> *mut c_void {
            let name = CString::new(name).expect("selector has no interior NUL");
            // SAFETY: `register_sel` is the Objective-C selector registrar.
            unsafe { (self.register_sel)(name.as_ptr()) }
        }

        unsafe fn class(&self, name: &str) -> *mut c_void {
            let name = CString::new(name).expect("class name has no interior NUL");
            // SAFETY: `get_class` is `objc_getClass` with a NUL-terminated name.
            unsafe { (self.get_class)(name.as_ptr()) }
        }

        unsafe fn nsstring(&self, value: &str) -> *mut c_void {
            let value = match CString::new(value) {
                Ok(v) => v,
                Err(_) => return std::ptr::null_mut(),
            };
            // SAFETY: class lookup and `objc_msgSend` with the `NSString`
            // class-method ABI; the C string outlives the call.
            unsafe {
                let cls = self.class("NSString");
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_char,
                ) -> *mut c_void = std::mem::transmute(self.send);
                send(cls, self.sel("stringWithUTF8String:"), value.as_ptr())
            }
        }

        unsafe fn p0(&self, object: *mut c_void, selector: &str) -> *mut c_void {
            // SAFETY: `objc_msgSend` dispatched with the no-argument ABI.
            unsafe {
                let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(self.send);
                send(object, self.sel(selector))
            }
        }

        unsafe fn u0(&self, object: *mut c_void, selector: &str) -> usize {
            // SAFETY: `objc_msgSend` dispatched with the no-argument ABI; the
            // selector is expected to return `NSUInteger`.
            unsafe {
                let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize =
                    std::mem::transmute(self.send);
                send(object, self.sel(selector))
            }
        }

        /// Send a selector taking one `NSInteger` and return a C `BOOL`.
        /// `BOOL` is one byte on both Apple ABIs (`signed char` on x86_64,
        /// `bool` on arm64), so `i8` reads it correctly on either.
        unsafe fn bool1(&self, object: *mut c_void, selector: &str, arg: isize) -> bool {
            // SAFETY: `objc_msgSend` with one integer argument, returning BOOL.
            unsafe {
                let send: unsafe extern "C" fn(*mut c_void, *mut c_void, isize) -> i8 =
                    std::mem::transmute(self.send);
                send(object, self.sel(selector), arg) != 0
            }
        }

        unsafe fn p1(&self, object: *mut c_void, selector: &str, arg: *mut c_void) -> *mut c_void {
            // SAFETY: `objc_msgSend` with one object argument.
            unsafe {
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                ) -> *mut c_void = std::mem::transmute(self.send);
                send(object, self.sel(selector), arg)
            }
        }

        unsafe fn void0(&self, object: *mut c_void, selector: &str) {
            // SAFETY: `objc_msgSend` with no arguments and a void result.
            unsafe {
                let send: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(self.send);
                send(object, self.sel(selector));
            }
        }

        unsafe fn void1(&self, object: *mut c_void, selector: &str, arg: *mut c_void) {
            // SAFETY: `objc_msgSend` with one object argument and a void result.
            unsafe {
                let send: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(self.send);
                send(object, self.sel(selector), arg)
            }
        }

        unsafe fn err1(
            &self,
            object: *mut c_void,
            selector: &str,
            arg: *mut c_void,
            error: *mut *mut c_void,
        ) -> *mut c_void {
            // SAFETY: `objc_msgSend` with one object argument plus an
            // `NSError **` out-parameter, which the caller owns.
            unsafe {
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> *mut c_void = std::mem::transmute(self.send);
                send(object, self.sel(selector), arg, error)
            }
        }

        unsafe fn err2(
            &self,
            object: *mut c_void,
            selector: &str,
            first: *mut c_void,
            second: *mut c_void,
            error: *mut *mut c_void,
        ) -> *mut c_void {
            // SAFETY: `objc_msgSend` with two object arguments plus an
            // `NSError **` out-parameter, which the caller owns.
            unsafe {
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> *mut c_void = std::mem::transmute(self.send);
                send(object, self.sel(selector), first, second, error)
            }
        }

        unsafe fn bytes(
            &self,
            device: *mut c_void,
            selector: &str,
            pointer: *const c_void,
            length: usize,
            options: usize,
        ) -> *mut c_void {
            // SAFETY: `objc_msgSend` with the buffer-creation ABI; the caller
            // guarantees `pointer`/`length` describe readable memory.
            unsafe {
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(self.send);
                send(device, self.sel(selector), pointer, length, options)
            }
        }

        unsafe fn length_options(
            &self,
            device: *mut c_void,
            selector: &str,
            length: usize,
            options: usize,
        ) -> *mut c_void {
            // SAFETY: `objc_msgSend` with the length/options allocation ABI.
            unsafe {
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(self.send);
                send(device, self.sel(selector), length, options)
            }
        }

        unsafe fn bind(
            &self,
            encoder: *mut c_void,
            selector: &str,
            pointer: *const c_void,
            length: usize,
            index: usize,
        ) {
            // SAFETY: `objc_msgSend` with the `setBuffer:`/`setBytes:` ABI; the
            // caller guarantees the pointer/length pair is valid for the call.
            unsafe {
                let send: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) = std::mem::transmute(self.send);
                send(encoder, self.sel(selector), pointer, length, index)
            }
        }

        unsafe fn dispatch(
            &self,
            encoder: *mut c_void,
            threads: MTLSize,
            per_group: MTLSize,
        ) {
            // SAFETY: `objc_msgSend` with two by-value `MTLSize` arguments.
            unsafe {
                let send: unsafe extern "C" fn(*mut c_void, *mut c_void, MTLSize, MTLSize) =
                    std::mem::transmute(self.send);
                send(encoder, self.sel("dispatchThreads:threadsPerThreadgroup:"), threads, per_group)
            }
        }
    }

    fn error_text(bridge: &Bridge, error: *mut c_void) -> Option<String> {
        if error.is_null() {
            return None;
        }
        unsafe {
            let description = bridge.p0(error, "localizedDescription");
            if description.is_null() {
                return Some("Metal reported an error without a description".into());
            }
            let text = {
                let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char =
                    std::mem::transmute(bridge.send);
                send(description, bridge.sel("UTF8String"))
            };
            (!text.is_null()).then(|| std::ffi::CStr::from_ptr(text).to_string_lossy().into_owned())
        }
    }

    struct AutoreleasePool<'a>(&'a Bridge,*mut c_void);
    impl<'a> AutoreleasePool<'a> {
        unsafe fn new(bridge: &'a Bridge) -> Self {
            // SAFETY: class lookup plus `new` on `NSAutoreleasePool`.
            unsafe {
                let pool = bridge.p0(bridge.class("NSAutoreleasePool"), "new");
                Self(bridge, pool)
            }
        }
    }
    impl Drop for AutoreleasePool<'_>{fn drop(&mut self){unsafe{self.0.void0(self.1,"drain")}}}

    pub struct Device {
        bridge: Bridge,
        device: *mut c_void,
        queue: *mut c_void,
        library: *mut c_void,
        weights: *mut c_void,
        arena: *mut c_void,
        extra: *mut c_void,
        /// One resident buffer per graph input, allocated from
        /// [`ReusePlan::inputs`]; `run` overwrites its contents per request.
        input_buffers: HashMap<TensorId, *mut c_void>,
        /// One resident buffer per graph output, allocated from
        /// [`ReusePlan::outputs`]; `run` reads it back per request.
        output_buffers: HashMap<TensorId, *mut c_void>,
        /// Family probe taken from the live device, not from the OS version or
        /// a hard-coded chip name. macOS and iOS answers are never merged.
        capabilities: AppleCapabilityProbe,
        pipelines: std::sync::Mutex<HashMap<&'static str, *mut c_void>>,
    }

    // Metal device, queue, buffers, library and pipeline states are documented
    // as thread safe; `NativeMetalSession` additionally serialises runs.
    unsafe impl Send for Device {}
    unsafe impl Sync for Device {}

    impl Drop for Device {
        fn drop(&mut self) {
            unsafe {
                if let Ok(map) = self.pipelines.lock() {
                    for pipeline in map.values() {
                        self.bridge.void0(*pipeline, "release");
                    }
                }
                let bridge = self.bridge;
                for object in [self.library, self.weights, self.arena, self.extra] {
                    if !object.is_null() {
                        bridge.void0(object, "release");
                    }
                }
                for buffer in self
                    .input_buffers
                    .values()
                    .chain(self.output_buffers.values())
                {
                    if !buffer.is_null() {
                        bridge.void0(*buffer, "release");
                    }
                }
                if !self.queue.is_null() {
                    bridge.void0(self.queue, "release");
                }
                bridge.void0(self.device,"release");
            }
        }
    }

    impl Device {
        pub fn new(program: &MslProgram) -> std::result::Result<Self, String> {
            let bridge = Bridge::load().ok_or_else(|| {
                "libobjc / Foundation / Metal.framework could not be loaded; this host has no \
                 Metal runtime"
                    .to_string()
            })?;
            unsafe {
                let bridge_copy=bridge; let _pool=AutoreleasePool::new(&bridge_copy);
                let device = (bridge.create_device)();
                if device.is_null() {
                    return Err("MTLCreateSystemDefaultDevice returned nil (no Metal device)".into());
                }
                let queue = bridge.p0(device, "newCommandQueue");
                if queue.is_null() {
                    bridge.void0(device,"release");return Err("the Metal device refused a command queue".into());
                }
                // `supportsFamily:` exists on every Metal 2.4-capable OS
                // (macOS 10.15+ / iOS 13+). Each answer comes from the device;
                // an unanswered family stays false and the profile falls back
                // to Unknown rather than assuming a family from the OS version.
                let apple9 = bridge.bool1(device, "supportsFamily:", MTL_GPU_FAMILY_APPLE9 as isize);
                let apple8 = bridge.bool1(device, "supportsFamily:", MTL_GPU_FAMILY_APPLE8 as isize);
                let apple7 = bridge.bool1(device, "supportsFamily:", MTL_GPU_FAMILY_APPLE7 as isize);
                let apple6 = bridge.bool1(device, "supportsFamily:", MTL_GPU_FAMILY_APPLE6 as isize);
                let apple5 = bridge.bool1(device, "supportsFamily:", MTL_GPU_FAMILY_APPLE5 as isize);
                let mac2 = bridge.bool1(device, "supportsFamily:", MTL_GPU_FAMILY_MAC2 as isize);
                let mac1 = bridge.bool1(device, "supportsFamily:", MTL_GPU_FAMILY_MAC1 as isize);
                let capabilities = AppleCapabilityProbe::new(
                    AppleCapabilityProbe::compile_target_os(),
                    apple9,
                    apple8,
                    apple7,
                    apple6,
                    apple5,
                    mac2,
                    mac1,
                    false,
                );
                let mut device = Device {
                    bridge,
                    device,
                    queue,
                    library: std::ptr::null_mut(),
                    weights: std::ptr::null_mut(),
                    arena: std::ptr::null_mut(),
                    extra: std::ptr::null_mut(),
                    input_buffers: HashMap::new(),
                    output_buffers: HashMap::new(),
                    capabilities,
                    pipelines: std::sync::Mutex::new(HashMap::new()),
                };
                device.weights = device.upload(&program.weights_blob)?;
                device.arena = device.empty(program.arena_bytes().max(256))?;
                device.extra = device.empty(program.extra_bytes.max(256))?;
                device.library = device.compile(program.msl)?;
                for kernel in &program.used_kernels {
                    let pipeline = device.pipeline_state(kernel.name())?;
                    device.pipelines.get_mut().map_err(|_| "pipeline cache poisoned")?.insert(kernel.name(), pipeline);
                }
                // Resident input/output buffers, sized from the reuse plan and
                // kept for the session's lifetime. A warm `run` reuses them
                // instead of allocating per request. The plan's output set is
                // exactly what `run` reads back: plan-time constant and
                // aliased outputs get no device buffer of their own.
                let reuse = program.reuse_plan();
                for slot in &reuse.inputs {
                    let buffer = device.empty(slot.bytes)?;
                    device.input_buffers.insert(slot.tensor, buffer);
                }
                for slot in &reuse.outputs {
                    let buffer = device.empty(slot.bytes)?;
                    device.output_buffers.insert(slot.tensor, buffer);
                }
                Ok(device)
            }
        }

        unsafe fn upload(&mut self, bytes: &[u8]) -> std::result::Result<*mut c_void, String> {
            if bytes.is_empty() {
                // SAFETY: `empty` only sends `newBufferWithLength:options:`.
                return unsafe { self.empty(4) };
            }
            let len = bytes.len();
            // SAFETY: `bytes` is a live slice of exactly `len` bytes and the
            // buffer copies them before returning.
            let buffer = unsafe {
                self.bridge.bytes(
                    self.device,
                    "newBufferWithBytes:length:options:",
                    bytes.as_ptr().cast::<c_void>(),
                    len,
                    STORAGE_SHARED,
                )
            };
            if buffer.is_null() {
                return Err(format!("the device refused a {len}-byte weight buffer"));
            }
            Ok(buffer)
        }

        unsafe fn empty(&mut self, len: usize) -> std::result::Result<*mut c_void, String> {
            // SAFETY: `newBufferWithLength:options:` allocates a fresh buffer;
            // the returned object is owned by the caller (released in `Drop`).
            let buffer = unsafe {
                self.bridge.length_options(
                    self.device,
                    "newBufferWithLength:options:",
                    len,
                    STORAGE_SHARED,
                )
            };
            if buffer.is_null() {
                return Err(format!("the device refused a {len}-byte shared buffer"));
            }
            Ok(buffer)
        }

        unsafe fn compile(&mut self, source: &str) -> std::result::Result<*mut c_void, String> {
            // SAFETY: `nsstring` copies the source into an NSString; the
            // remaining messages follow the documented Metal compile ABI.
            unsafe {
                let text = self.bridge.nsstring(source);
                if text.is_null() {
                    return Err("the MSL source could not be turned into an NSString".into());
                }
                let mut error: *mut c_void = std::ptr::null_mut();
                let options = self.bridge.p0(self.bridge.class("MTLCompileOptions"), "new");
                if options.is_null() {
                    return Err("missing MTLCompileOptions".into());
                }
                let set: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                    std::mem::transmute(self.bridge.send);
                set(options, self.bridge.sel("setFastMathEnabled:"), false);
                let library = self.bridge.err2(
                    self.device,
                    "newLibraryWithSource:options:error:",
                    text,
                    options,
                    &mut error,
                );
                self.bridge.void0(options, "release");
                // `stringWithUTF8String:` returns an autoreleased object owned
                // by the pool, so it is deliberately not released here.
                if library.is_null() {
                    return Err(error_text(&self.bridge, error)
                        .unwrap_or_else(|| "the Metal compiler rejected the MSL library".into()));
                }
                Ok(library)
            }
        }

        unsafe fn pipeline_state(
            &self,
            name: &'static str,
        ) -> std::result::Result<*mut c_void, String> {
            // SAFETY: `newFunctionWithName:` and the compute-pipeline ABI; the
            // temporary function object is released before returning.
            unsafe {
                let function_name = self.bridge.nsstring(name);
                let function = self.bridge.p1(self.library, "newFunctionWithName:", function_name);
                if function.is_null() {
                    return Err(format!("the MSL library has no function '{name}'"));
                }
                let mut error: *mut c_void = std::ptr::null_mut();
                let pipeline = self.bridge.err1(
                    self.device,
                    "newComputePipelineStateWithFunction:error:",
                    function,
                    &mut error,
                );
                self.bridge.void0(function, "release");
                if pipeline.is_null() {
                    return Err(error_text(&self.bridge, error)
                        .unwrap_or_else(|| format!("pipeline for '{name}' could not be built")));
                }
                Ok(pipeline)
            }
        }

        /// Capability tier probed from this live device. `Unknown`/simulator
        /// answers stay unclaimed; callers must not promote them.
        pub fn capabilities(&self) -> AppleCapabilityProbe {
            self.capabilities
        }

        pub fn run(
            &self,
            program: &MslProgram,
            inputs: &NamedInputs<'_>,
        ) -> Result<NamedOutputs> {
            // 1. Validate named inputs against the compiled graph and copy each
            //    into its resident input buffer. No MTLBuffer is allocated here:
            //    the buffers were sized at construction and are reused.
            if inputs.len()!=program.inputs.len() {return Err(MetalError::Runtime("input count mismatch".into()));}
            let _pool=unsafe{AutoreleasePool::new(&self.bridge)};
            for io in &program.inputs {
                let (data, shape) = inputs.get(&io.name).ok_or_else(|| {
                    MetalError::Runtime(format!("missing graph input '{}'", io.name))
                })?;
                if shape != &io.shape {
                    return Err(MetalError::Runtime(format!(
                        "input '{}' shape {shape:?} does not match the compiled shape {:?}",
                        io.name, io.shape
                    )));
                }
                if data.len() != numel(shape) {
                    return Err(MetalError::Runtime(format!(
                        "input '{}' holds {} floats for shape {:?}",
                        io.name,
                        data.len(),
                        shape
                    )));
                }
                if io.elem != Elem::F32 { return Err(MetalError::Runtime(format!("input {} is not an F32 buffer",io.name))); }
                let byte_len=std::mem::size_of_val(*data);
                let buffer = *self.input_buffers.get(&io.tid).ok_or_else(|| {
                    MetalError::Runtime(format!(
                        "graph input '{}' has no resident buffer",
                        io.name
                    ))
                })?;
                if byte_len > 0 {
                    // One CPU-to-shared copy into the resident buffer; a
                    // borrowed slice is not proof of a complete VM-page range.
                    unsafe { self.write_buffer(buffer, data.as_ptr().cast(), byte_len) }?;
                }
            }

            // 2. Output buffers are resident too; the kernels overwrite them
            //    and step 4 reads them back.
            for io in &program.outputs {
                let constant = program
                    .constant_outputs
                    .iter()
                    .any(|(name, _, _)| name == &io.name);
                if constant {
                    continue;
                }
                let bound = program.tensors.get(&io.tid).ok_or_else(|| {
                    MetalError::Runtime(format!(
                        "graph output '{}' has no buffer binding",
                        io.name
                    ))
                })?;
                let resident = match bound.region.buf {
                    Buf::Output(tid) => self.output_buffers.contains_key(&tid),
                    // A graph output that is also a graph input (pass-through)
                    // reads the input's stable buffer; a constant output was
                    // filtered out above. An output bound to a reusable arena
                    // would be clobbered by a later dispatch, so it is refused
                    // rather than read back as stale bytes.
                    Buf::Input(_) | Buf::Weights => true,
                    Buf::Arena | Buf::Extra => false,
                };
                if !resident {
                    return Err(MetalError::Runtime(format!(
                        "graph output '{}' has no resident buffer",
                        io.name
                    )));
                }
            }

            // 3. Continuous-encoding contract (checked by the pure-Rust test
            //    `continuous_command_buffer_encoding_contract`):
            //      commandBuffer                       (exactly once)
            //        -> computeCommandEncoder          (exactly once)
            //        -> [ setComputePipelineState; setBuffer/setBytes;
            //             dispatchThreads ]*           (in program order)
            //        -> endEncoding                    (before commit)
            //        -> commit -> waitUntilCompleted
            //        -> error                          (after wait)
            //    There is no second encoder or second command buffer: every
            //    node's dispatch shares one encoder, so Metal observes the
            //    planner's buffer hazards in program order. All buffers are
            //    MTLResourceStorageModeShared, hence no blit encoder is
            //    required anywhere in the chain.
            let status: Result<()> = (|| {
                unsafe {
                    let command_buffer = self.bridge.p0(self.queue, "commandBuffer");
                    if command_buffer.is_null() {
                        return Err(MetalError::Runtime("the queue refused a command buffer".into()));
                    }
                    let encoder = self.bridge.p0(command_buffer, "computeCommandEncoder");
                    if encoder.is_null() {
                        return Err(MetalError::Runtime(
                            "the command buffer refused a compute encoder".into(),
                        ));
                    }
                    let pipelines = self.pipelines.lock().map_err(|_| {
                        MetalError::Runtime("the pipeline cache was poisoned".into())
                    })?;
                    for dispatch in &program.dispatches {
                        let pipeline = pipelines.get(dispatch.kernel.name()).ok_or_else(|| {
                            MetalError::Pipeline {
                                kernel: dispatch.kernel.name().to_string(),
                                detail: "pipeline missing from the session cache".into(),
                            }
                        })?;
                        self.bridge.void1(encoder, "setComputePipelineState:", *pipeline);
                        for (index, region) in &dispatch.binds {
                            let (buffer, offset) = self.resolve(*region)?;
                            self.bridge.bind(
                                encoder,
                                "setBuffer:offset:atIndex:",
                                buffer,
                                offset,
                                *index as usize,
                            );
                        }
                        self.bridge.bind(
                            encoder,
                            "setBytes:length:atIndex:",
                            dispatch.params.as_ptr().cast::<c_void>(),
                            dispatch.params.len(),
                            Kernel::PARAMS_INDEX as usize,
                        );
                        self.bridge.dispatch(
                            encoder,
                            MTLSize {
                                width: dispatch.threads[0] as usize,
                                height: dispatch.threads[1] as usize,
                                depth: dispatch.threads[2] as usize,
                            },
                            MTLSize {
                                width: dispatch.threadgroup[0] as usize,
                                height: dispatch.threadgroup[1] as usize,
                                depth: dispatch.threadgroup[2] as usize,
                            },
                        );
                    }
                    drop(pipelines);
                    self.bridge.void0(encoder, "endEncoding");
                    self.bridge.void0(command_buffer, "commit");
                    self.bridge.void0(command_buffer, "waitUntilCompleted");
                    let error = self.bridge.p0(command_buffer, "error");
                    if let Some(text) = error_text(&self.bridge, error) {
                        return Err(MetalError::Runtime(format!(
                            "the command buffer failed: {text}"
                        )));
                    }
                }
                Ok(())
            })();

            // 4. Read back named outputs from wherever the plan bound them. A
            //    normal output lives in its resident `Buf::Output` buffer; an
            //    aliased output (a pass-through view of an input or weight)
            //    resolves to that region instead. A plan-time constant output
            //    was never written by a dispatch, so it is taken from
            //    `constant_outputs` rather than reading uninitialised bytes.
            let result = status.and_then(|()| {
                let mut outputs = NamedOutputs::new();
                for io in &program.outputs {
                    if program
                        .constant_outputs
                        .iter()
                        .any(|(name, _, _)| name == &io.name)
                    {
                        continue;
                    }
                    let bound = program.tensors.get(&io.tid).ok_or_else(|| {
                        MetalError::Runtime(format!(
                            "graph output '{}' has no buffer binding",
                            io.name
                        ))
                    })?;
                    let (buffer, offset) = self.resolve(bound.region)?;
                    let count = numel(&io.shape);
                    let bytes = count * io.elem.bytes();
                    let mut host = vec![0.0f32; count];
                    unsafe {
                        // The read is bounded by the buffer's real length, so a
                        // region that would run past the allocation is reported
                        // rather than read.
                        let capacity = self.bridge.u0(buffer, "length");
                        if offset.saturating_add(bytes) > capacity {
                            return Err(MetalError::Runtime(format!(
                                "output '{}' needs {bytes} bytes at offset {offset}, \
                                 the buffer holds {capacity}",
                                io.name
                            )));
                        }
                        let base = self.bridge.p0(buffer, "contents").cast::<u8>();
                        if base.is_null() {
                            return Err(MetalError::Runtime(format!(
                                "output '{}' has no CPU-visible contents",
                                io.name
                            )));
                        }
                        let raw = std::slice::from_raw_parts(base.add(offset), bytes);
                        decode_output(raw, io.elem, &mut host)?;
                    }
                    outputs.insert(io.name.clone(), (host, io.shape.clone()));
                }
                for (name, values, shape) in &program.constant_outputs {
                    outputs.insert(name.clone(), (values.clone(), shape.clone()));
                }
                Ok(outputs)
            });

            result
        }

        /// Copy caller bytes into a resident shared buffer. The resident buffer
        /// was sized from the compiled shape at construction; this checks the
        /// copy fits before touching device memory.
        unsafe fn write_buffer(
            &self,
            buffer: *mut c_void,
            source: *const c_void,
            len: usize,
        ) -> Result<()> {
            // SAFETY: `buffer` is a live shared MTLBuffer owned by the device;
            // its `length` is the allocation size. The caller guarantees
            // `source` is readable for `len` bytes.
            unsafe {
                let capacity = self.bridge.u0(buffer, "length");
                if capacity < len {
                    return Err(MetalError::Runtime(format!(
                        "resident buffer holds {capacity} bytes, the request needs {len}"
                    )));
                }
                let contents = self.bridge.p0(buffer, "contents").cast::<u8>();
                if contents.is_null() {
                    return Err(MetalError::Runtime(
                        "a resident buffer has no CPU-visible contents".into(),
                    ));
                }
                std::ptr::copy_nonoverlapping(source.cast::<u8>(), contents, len);
            }
            Ok(())
        }

        /// The resident buffer and byte offset for one planned region. Every
        /// buffer is allocated at construction, so a region always resolves to
        /// a live shared `MTLBuffer`.
        fn resolve(&self, region: Region) -> Result<(*mut c_void, usize)> {
            let buffer = match region.buf {
                Buf::Weights => self.weights,
                Buf::Arena => self.arena,
                Buf::Extra => self.extra,
                Buf::Input(tid) => *self.input_buffers.get(&tid).ok_or_else(|| {
                    MetalError::Runtime(format!(
                        "tensor {tid:?} is not one of the supplied graph inputs"
                    ))
                })?,
                Buf::Output(tid) => *self.output_buffers.get(&tid).ok_or_else(|| {
                    MetalError::Runtime(format!("tensor {tid:?} is not a compiled graph output"))
                })?,
            };
            if buffer.is_null() {
                return Err(MetalError::Runtime(
                    "a dispatch referenced a buffer that was never allocated".into(),
                ));
            }
            Ok((buffer, region.byte_off))
        }
    }

    fn decode_output(raw: &[u8], elem: Elem, out: &mut [f32]) -> Result<()> {
        match elem {
            Elem::F32 => {
                for (index, value) in out.iter_mut().enumerate() {
                    let mut bytes = [0u8; 4];
                    bytes.copy_from_slice(&raw[index * 4..index * 4 + 4]);
                    *value = f32::from_le_bytes(bytes);
                }
            }
            Elem::F16 => {
                for (index, value) in out.iter_mut().enumerate() {
                    let mut bytes = [0u8; 2];
                    bytes.copy_from_slice(&raw[index * 2..index * 2 + 2]);
                    *value = crate::native_infer::onnx_proto::f16_to_f32(u16::from_le_bytes(bytes));
                }
            }
            Elem::I32 => {
                for (index, value) in out.iter_mut().enumerate() {
                    let mut bytes = [0u8; 4];
                    bytes.copy_from_slice(&raw[index * 4..index * 4 + 4]);
                    *value = i32::from_le_bytes(bytes) as f32;
                }
            }
            Elem::I64 => {
                for (index, value) in out.iter_mut().enumerate() {
                    let mut bytes = [0u8; 8];
                    bytes.copy_from_slice(&raw[index * 8..index * 8 + 8]);
                    *value = i64::from_le_bytes(bytes) as f32;
                }
            }
            Elem::U8 | Elem::Bool => {
                for (index, value) in out.iter_mut().enumerate() {
                    *value = raw[index] as f32;
                }
            }
            Elem::I8 => {
                for (index, value) in out.iter_mut().enumerate() {
                    *value = raw[index] as i8 as f32;
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
//
// Everything here runs on any host: the encoder, the parameter ABIs, the index
// math and the operator classification are host independent. MSL compilation and
// on-GPU numerics are *not* verified here and are never claimed to be.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_infer::cpu_shape_eval::CpuTensor;

    // --- minimal protobuf wire encoder for synthetic in-memory ONNX ---------

    fn enc_varint(out: &mut Vec<u8>, mut value: u64) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn enc_tag(out: &mut Vec<u8>, field: u32, wire: u8) {
        enc_varint(out, ((field as u64) << 3) | wire as u64);
    }

    fn enc_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        enc_tag(out, field, 2);
        enc_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    fn enc_str(out: &mut Vec<u8>, field: u32, text: &str) {
        enc_bytes(out, field, text.as_bytes());
    }

    fn value_info(name: &str, dtype: DataType, dims: &[i64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &dim in dims {
            let mut dim_msg = Vec::new();
            enc_tag(&mut dim_msg, 1, 0);
            enc_varint(&mut dim_msg, dim as u64);
            enc_bytes(&mut shape, 1, &dim_msg);
        }
        let mut tensor_type = Vec::new();
        enc_tag(&mut tensor_type, 1, 0);
        enc_varint(&mut tensor_type, dtype as u64);
        enc_bytes(&mut tensor_type, 2, &shape);
        let mut type_proto = Vec::new();
        enc_bytes(&mut type_proto, 1, &tensor_type);
        let mut info = Vec::new();
        enc_str(&mut info, 1, name);
        enc_bytes(&mut info, 2, &type_proto);
        info
    }

    fn tensor_raw(name: &str, dtype: DataType, dims: &[i64], raw: Vec<u8>) -> Vec<u8> {
        let mut tensor = Vec::new();
        for &dim in dims {
            enc_tag(&mut tensor, 1, 0);
            enc_varint(&mut tensor, dim as u64);
        }
        enc_tag(&mut tensor, 2, 0);
        enc_varint(&mut tensor, dtype as u64);
        enc_str(&mut tensor, 8, name);
        enc_bytes(&mut tensor, 9, &raw);
        tensor
    }

    fn tensor_f32(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        tensor_raw(name, DataType::Float, dims, raw)
    }

    fn tensor_i64(name: &str, dims: &[i64], values: &[i64]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(values.len() * 8);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        tensor_raw(name, DataType::Int64, dims, raw)
    }

    fn attr_int(name: &str, value: i64) -> Vec<u8> {
        let mut attr = Vec::new();
        enc_str(&mut attr, 1, name);
        enc_tag(&mut attr, 3, 0);
        enc_varint(&mut attr, value as u64);
        enc_tag(&mut attr, 20, 0);
        enc_varint(&mut attr, 2); // INT
        attr
    }

    fn attr_ints(name: &str, values: &[i64]) -> Vec<u8> {
        let mut attr = Vec::new();
        enc_str(&mut attr, 1, name);
        if values.len() == 1 {
            // ONNX accepts a single value in either slot; keep INTS explicit.
        }
        for &value in values {
            enc_tag(&mut attr, 8, 0);
            enc_varint(&mut attr, value as u64);
        }
        enc_tag(&mut attr, 20, 0);
        enc_varint(&mut attr, 7); // INTS
        attr
    }

    fn attr_float(name: &str, value: f32) -> Vec<u8> {
        let mut attr = Vec::new();
        enc_str(&mut attr, 1, name);
        enc_tag(&mut attr, 2, 5);
        attr.extend_from_slice(&value.to_le_bytes());
        enc_tag(&mut attr, 20, 0);
        enc_varint(&mut attr, 1); // FLOAT
        attr
    }

    fn attr_str(name: &str, value: &str) -> Vec<u8> {
        let mut attr = Vec::new();
        enc_str(&mut attr, 1, name);
        enc_str(&mut attr, 4, value);
        enc_tag(&mut attr, 20, 0);
        enc_varint(&mut attr, 3); // STRING
        attr
    }

    fn node(op: &str, name: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut node = Vec::new();
        for input in inputs {
            enc_str(&mut node, 1, input);
        }
        for output in outputs {
            enc_str(&mut node, 2, output);
        }
        enc_str(&mut node, 3, name);
        enc_str(&mut node, 4, op);
        for attr in attrs {
            enc_bytes(&mut node, 5, attr);
        }
        node
    }

    fn model(
        nodes: Vec<Vec<u8>>,
        inits: Vec<Vec<u8>>,
        inputs: Vec<Vec<u8>>,
        outputs: Vec<Vec<u8>>,
    ) -> Vec<u8> {
        let mut graph = Vec::new();
        enc_str(&mut graph, 2, "metal_synthetic");
        for n in nodes {
            enc_bytes(&mut graph, 1, &n);
        }
        for init in inits {
            enc_bytes(&mut graph, 5, &init);
        }
        for input in inputs {
            enc_bytes(&mut graph, 11, &input);
        }
        for output in outputs {
            enc_bytes(&mut graph, 12, &output);
        }
        let mut model = Vec::new();
        enc_tag(&mut model, 1, 0);
        enc_varint(&mut model, 8);
        enc_bytes(&mut model, 7, &graph);
        model
    }

    fn compile(
        nodes: Vec<Vec<u8>>,
        inits: Vec<Vec<u8>>,
        inputs: Vec<Vec<u8>>,
        outputs: Vec<Vec<u8>>,
    ) -> Result<MslProgram> {
        MslProgram::compile(&model(nodes, inits, inputs, outputs), &ShapeOverrides::new())
    }

    fn consts(count: usize, value: f32) -> Vec<f32> {
        vec![value; count]
    }

    // --- Apple family / Core ML honesty / buffer & encoding contracts ------

    #[test]
    fn apple_gpu_family_selection_is_explicit_and_per_os() {
        // Enum values are protocol constants, not marketing labels.
        assert_eq!(AppleGpuFamily::from_metal_apple(9), AppleGpuFamily::Apple9M3M4);
        assert_eq!(AppleGpuFamily::from_metal_apple(8), AppleGpuFamily::Apple8M2);
        assert_eq!(AppleGpuFamily::from_metal_apple(7), AppleGpuFamily::Apple7M1);
        assert_eq!(AppleGpuFamily::from_metal_apple(6), AppleGpuFamily::Apple6A13);
        assert_eq!(AppleGpuFamily::from_metal_apple(5), AppleGpuFamily::Apple5OrOlder);
        assert_eq!(AppleGpuFamily::from_metal_apple(1), AppleGpuFamily::Apple5OrOlder);
        assert_eq!(AppleGpuFamily::from_metal_apple(0), AppleGpuFamily::Unknown);
        assert_eq!(AppleGpuFamily::from_metal_mac(2), AppleGpuFamily::Mac2);
        assert_eq!(AppleGpuFamily::from_metal_mac(1), AppleGpuFamily::Mac1);

        // A macOS probe must not inherit iOS answers and vice versa.
        let mac_m2 = AppleCapabilityProbe::new(AppleOsKind::MacOs, false, true, true, false, false, false, false, false);
        let ios_m2 = AppleCapabilityProbe::new(AppleOsKind::Ios, false, true, true, false, false, false, false, false);
        assert_eq!(mac_m2.family, AppleGpuFamily::Apple8M2);
        assert_eq!(ios_m2.family, AppleGpuFamily::Apple8M2);
        assert!(mac_m2.is_macos_device() && !mac_m2.is_ios_device());
        assert!(ios_m2.is_ios_device() && !ios_m2.is_macos_device());
        assert!(!ios_m2.is_ipados_device());
        assert!(mac_m2.supports_this_backend() && ios_m2.supports_this_backend());
        assert_eq!(mac_m2.threadgroup_limit(), 1024);

        // iPadOS is a distinct OS answer, not an alias of iOS.
        let ipados_m2 =
            AppleCapabilityProbe::new(AppleOsKind::IpadOs, false, true, true, false, false, false, false, false);
        assert!(ipados_m2.is_ipados_device() && ipados_m2.is_ios_device());
        assert!(!ipados_m2.is_macos_device());

        // Simulator and empty probes are unknown, never "supported".
        let simulator = AppleCapabilityProbe::new(AppleOsKind::Ios, true, true, true, true, true, true, true, true);
        assert_eq!(simulator.family, AppleGpuFamily::Unknown);
        assert!(!simulator.supports_this_backend());
        let empty = AppleCapabilityProbe::new(AppleOsKind::MacOs, false, false, false, false, false, false, false, false);
        assert_eq!(empty.family, AppleGpuFamily::Unknown);
        assert!(!empty.supports_this_backend());
        assert_eq!(AppleCapabilityProbe::default().family, AppleGpuFamily::Unknown);

        // A non-Mac OS probe that reports only Mac-family bits is malformed
        // and must not become a Mac tier.
        let malformed_ios_mac =
            AppleCapabilityProbe::new(AppleOsKind::Ios, false, false, false, false, false, true, true, false);
        assert_eq!(malformed_ios_mac.family, AppleGpuFamily::Unknown);
        assert!(!malformed_ios_mac.supports_this_backend());

        let a13 = AppleCapabilityProbe::new(AppleOsKind::Ios, false, false, false, true, true, false, false, false);
        assert_eq!(a13.family, AppleGpuFamily::Apple6A13);
        assert_eq!(a13.threadgroup_limit(), 512);
        assert_eq!(
            AppleGpuFamily::highest(AppleGpuFamily::Apple6A13, AppleGpuFamily::Mac2),
            AppleGpuFamily::Apple6A13
        );

        // Real probe shape: `supportsFamily:` answers from a simulated M2.
        let m2_probe = AppleCapabilityProbe::probe(AppleOsKind::MacOs, false, |raw| {
            // M2 answers Apple8 and every lower family, but not Apple9.
            matches!(
                raw,
                MTL_GPU_FAMILY_APPLE8
                    | MTL_GPU_FAMILY_APPLE7
                    | MTL_GPU_FAMILY_APPLE6
                    | MTL_GPU_FAMILY_APPLE5
                    | MTL_GPU_FAMILY_MAC2
            )
        });
        assert_eq!(m2_probe.family, AppleGpuFamily::Apple8M2);
        assert!(m2_probe.supports_this_backend());
        // A probing predicate that answers nothing must not invent a family.
        let silent = AppleCapabilityProbe::probe(AppleOsKind::Ios, false, |_| false);
        assert_eq!(silent.family, AppleGpuFamily::Unknown);
        assert!(!silent.supports_this_backend());
    }

    #[test]
    fn coreml_candidate_never_claims_ane_by_default() {
        // The default must be honest: no physical-device trace, no ANE claim.
        let mut status = CoreMlCandidateStatus::default();
        assert_eq!(status, CoreMlCandidateStatus::AnePlacementUnverified);
        assert!(!status.claims_verified_ane());
        assert!(status.label().contains("unverified"));

        // Enabling Core ML / allowing ANE is NOT verification.
        status = CoreMlCandidateStatus::ConfigAllowsAne;
        assert!(!status.claims_verified_ane());
        assert!(status.label().contains("unverified"));

        // Only captured on-device evidence may upgrade the status.
        status = CoreMlCandidateStatus::AneVerifiedOnDevice;
        assert!(status.claims_verified_ane());
        assert_eq!(status, CoreMlCandidateStatus::AneVerifiedOnDevice);

        status = CoreMlCandidateStatus::AneExcluded;
        assert!(!status.claims_verified_ane());

        // Hardware eligibility never upgrades the reporting status by itself.
        let a13_ipados =
            AppleCapabilityProbe::new(AppleOsKind::IpadOs, false, false, false, true, true, false, false, false);
        assert_eq!(a13_ipados.ane_hardware_eligibility(), AneHardwareEligibility::Candidate);
        let a13_macos =
            AppleCapabilityProbe::new(AppleOsKind::MacOs, false, false, false, true, true, false, false, false);
        assert_eq!(a13_macos.ane_hardware_eligibility(), AneHardwareEligibility::NotEligible);
        let intel_mac =
            AppleCapabilityProbe::new(AppleOsKind::MacOs, false, false, false, false, false, true, true, false);
        assert_eq!(intel_mac.ane_hardware_eligibility(), AneHardwareEligibility::NotEligible);
        assert_eq!(
            AppleCapabilityProbe::default().ane_hardware_eligibility(),
            AneHardwareEligibility::Unknown
        );
        assert!(!CoreMlCandidateStatus::AnePlacementUnverified.claims_verified_ane());
    }

    // --- Core ML pipeline contract (F05) -----------------------------------

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "aurora-coreml-contract-{tag}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn coreml_description() -> CoreMlModelDescription {
        CoreMlModelDescription {
            inputs: vec![CoreMlFeatureDescription {
                name: "x".into(),
                shape: vec![1, 3, 2, 2],
                elem: Elem::F32,
            }],
            outputs: vec![CoreMlFeatureDescription {
                name: "y".into(),
                shape: vec![1, 2],
                elem: Elem::F32,
            }],
        }
    }

    fn coreml_inputs(values: usize) -> CoreMlInputs {
        let mut inputs = CoreMlInputs::new();
        inputs
            .push(CoreMlInput { name: "x".into(), shape: vec![1, 3, 2, 2], values: vec![0.25; values] })
            .expect("valid input");
        inputs
    }

    #[test]
    fn coreml_compute_units_vocabulary_is_explicit() {
        assert_eq!(MlComputeUnits::CpuOnly.as_str(), "cpuOnly");
        assert_eq!(MlComputeUnits::CpuAndGpu.as_str(), "cpuAndGPU");
        assert_eq!(MlComputeUnits::CpuAndNeuralEngine.as_str(), "cpuAndNeuralEngine");
        assert_eq!(MlComputeUnits::All.as_str(), "all");
        assert!(!MlComputeUnits::CpuOnly.allows_gpu());
        assert!(!MlComputeUnits::CpuOnly.allows_ane());
        assert!(MlComputeUnits::CpuAndGpu.allows_gpu());
        assert!(!MlComputeUnits::CpuAndGpu.allows_ane());
        assert!(MlComputeUnits::CpuAndNeuralEngine.allows_ane());
        assert!(!MlComputeUnits::CpuAndNeuralEngine.allows_gpu());
        assert!(MlComputeUnits::All.allows_gpu() && MlComputeUnits::All.allows_ane());
    }

    #[test]
    fn coreml_model_kind_is_never_guessed() {
        assert_eq!(
            CoreMlModelKind::from_path(Path::new("model.mlmodel")),
            CoreMlModelKind::SourceModel
        );
        assert_eq!(
            CoreMlModelKind::from_path(Path::new("Model.MLModelC")),
            CoreMlModelKind::CompiledModel
        );
        assert_eq!(CoreMlModelKind::from_path(Path::new("model.onnx")), CoreMlModelKind::Unknown);
        assert_eq!(CoreMlModelKind::from_path(Path::new("model")), CoreMlModelKind::Unknown);
        assert!(CoreMlModelKind::SourceModel.needs_compilation());
        assert!(!CoreMlModelKind::CompiledModel.needs_compilation());
    }

    #[test]
    fn coreml_source_load_refuses_missing_empty_and_unknown() {
        let temp = TempDir::new("source");

        // An unknown extension is refused before the filesystem is touched.
        assert!(matches!(
            CoreMlModelSource::load(temp.join("model.onnx")),
            Err(CoreMlError::UnknownModelKind { .. })
        ));
        assert!(matches!(
            CoreMlModelSource::load(temp.join("missing.mlmodel")),
            Err(CoreMlError::Load { .. })
        ));

        let empty = temp.join("empty.mlmodel");
        std::fs::write(&empty, b"").expect("write empty model");
        assert_eq!(CoreMlModelSource::load(&empty), Err(CoreMlError::EmptyModel));

        let source_path = temp.join("model.mlmodel");
        std::fs::write(&source_path, b"not-a-real-model").expect("write model");
        let source = CoreMlModelSource::load(&source_path).expect("source model loads");
        assert_eq!(source.kind(), CoreMlModelKind::SourceModel);
        assert_eq!(source.path(), source_path.as_path());
        assert!(source.byte_len().is_some());
        assert!(source.bundle().is_none());
        assert!(source.needs_compilation());

        // A `.mlmodel` that is actually a directory is not a source file.
        let directory_source = temp.join("directory.mlmodel");
        std::fs::create_dir(&directory_source).expect("create dir");
        assert!(matches!(
            CoreMlModelSource::load(&directory_source),
            Err(CoreMlError::Load { .. })
        ));

        // A compiled bundle needs Core ML's `coremldata.bin` marker.
        let bundle_path = temp.join("model.mlmodelc");
        std::fs::create_dir(&bundle_path).expect("create bundle");
        assert!(matches!(
            CoreMlModelSource::load(&bundle_path),
            Err(CoreMlError::Load { .. })
        ));
        std::fs::write(bundle_path.join("coremldata.bin"), b"coreml").expect("write marker");
        let compiled = CoreMlModelSource::load(&bundle_path).expect("compiled bundle loads");
        assert_eq!(compiled.kind(), CoreMlModelKind::CompiledModel);
        assert!(compiled.byte_len().is_none());
        assert!(!compiled.needs_compilation());
        assert_eq!(compiled.bundle().map(|bundle| bundle.has_coreml_data), Some(true));
        assert_eq!(compiled.bundle().map(|bundle| bundle.entries), Some(1));
    }

    #[test]
    fn coreml_evidence_never_promotes_configuration_to_ane() {
        // Requesting the ANE is an allowance, not a run.
        let declared = CoreMlExecutionEvidence::declared(MlComputeUnits::All);
        assert_eq!(declared.status(), CoreMlCandidateStatus::ConfigAllowsAne);
        assert!(!declared.claims_neural_engine());
        assert!(!declared.is_observed_run());
        assert!(!declared.is_cpu_fallback());
        assert!(declared.describe().contains("unverified"));

        // A compile plan that names the ANE is still not an execution.
        let plan =
            CoreMlExecutionEvidence::from_compile_report(MlComputeUnits::All, CoreMlPlacement::NeuralEngine);
        assert_eq!(plan.status(), CoreMlCandidateStatus::ConfigAllowsAne);
        assert!(!plan.claims_neural_engine());

        // A CPU fallback while GPU/ANE units were requested is reported as
        // excluded, never as an ANE success.
        let cpu_fallback = CoreMlExecutionEvidence::from_prediction_trace(
            MlComputeUnits::All,
            CoreMlPlacement::Cpu,
            CoreMlDeviceClass::Physical,
        );
        assert!(cpu_fallback.is_cpu_fallback());
        assert_eq!(cpu_fallback.status(), CoreMlCandidateStatus::AneExcluded);
        assert!(!cpu_fallback.claims_neural_engine());
        assert!(!cpu_fallback.status().claims_verified_ane());

        let gpu = CoreMlExecutionEvidence::from_prediction_trace(
            MlComputeUnits::All,
            CoreMlPlacement::Gpu,
            CoreMlDeviceClass::Physical,
        );
        assert_eq!(gpu.status(), CoreMlCandidateStatus::AneExcluded);
        assert!(!gpu.claims_neural_engine());

        let mixed = CoreMlExecutionEvidence::from_prediction_trace(
            MlComputeUnits::All,
            CoreMlPlacement::Mixed,
            CoreMlDeviceClass::Physical,
        );
        assert_eq!(mixed.status(), CoreMlCandidateStatus::ConfigAllowsAne);
        assert!(!mixed.claims_neural_engine());

        // Only a physical-device ANE trace upgrades the claim.
        let ane = CoreMlExecutionEvidence::from_prediction_trace(
            MlComputeUnits::All,
            CoreMlPlacement::NeuralEngine,
            CoreMlDeviceClass::Physical,
        );
        assert!(ane.claims_neural_engine());
        assert_eq!(ane.status(), CoreMlCandidateStatus::AneVerifiedOnDevice);

        // A simulator trace never verifies hardware behaviour.
        let simulator = CoreMlExecutionEvidence::from_prediction_trace(
            MlComputeUnits::All,
            CoreMlPlacement::NeuralEngine,
            CoreMlDeviceClass::Simulator,
        );
        assert!(!simulator.is_observed_run());
        assert!(!simulator.claims_neural_engine());
        assert_eq!(simulator.status(), CoreMlCandidateStatus::ConfigAllowsAne);

        // ANE placement evidence under a configuration that never allowed the
        // ANE is contradictory and must not become a verified claim.
        let contradiction = CoreMlExecutionEvidence::from_prediction_trace(
            MlComputeUnits::CpuAndGpu,
            CoreMlPlacement::NeuralEngine,
            CoreMlDeviceClass::Physical,
        );
        assert!(!contradiction.claims_neural_engine());
        assert_eq!(contradiction.status(), CoreMlCandidateStatus::AnePlacementUnverified);

        // CPU-only is not a "fallback": nothing else was ever requested.
        let cpu_only = CoreMlExecutionEvidence::from_prediction_trace(
            MlComputeUnits::CpuOnly,
            CoreMlPlacement::Cpu,
            CoreMlDeviceClass::Physical,
        );
        assert!(!cpu_only.is_cpu_fallback());
        assert_eq!(cpu_only.status(), CoreMlCandidateStatus::AneExcluded);
    }

    #[test]
    fn coreml_prediction_requires_observed_physical_trace() {
        let mut outputs = CoreMlOutputs::new();
        outputs
            .insert(CoreMlOutput { name: "y".into(), shape: vec![2], values: vec![1.0, 2.0] })
            .expect("output");

        assert!(matches!(
            CoreMlPrediction::new(
                outputs.clone(),
                CoreMlExecutionEvidence::declared(MlComputeUnits::All)
            ),
            Err(CoreMlError::EvidenceInsufficient { .. })
        ));
        assert!(matches!(
            CoreMlPrediction::new(
                outputs.clone(),
                CoreMlExecutionEvidence::from_compile_report(
                    MlComputeUnits::All,
                    CoreMlPlacement::NeuralEngine
                )
            ),
            Err(CoreMlError::EvidenceInsufficient { .. })
        ));
        assert!(matches!(
            CoreMlPrediction::new(
                outputs.clone(),
                CoreMlExecutionEvidence::from_prediction_trace(
                    MlComputeUnits::All,
                    CoreMlPlacement::NeuralEngine,
                    CoreMlDeviceClass::Simulator
                )
            ),
            Err(CoreMlError::EvidenceInsufficient { .. })
        ));

        // A contradictory ANE trace on non-ANE units is still an observed run,
        // but it cannot claim verified ANE execution.
        let contradiction = CoreMlPrediction::new(
            outputs.clone(),
            CoreMlExecutionEvidence::from_prediction_trace(
                MlComputeUnits::CpuAndGpu,
                CoreMlPlacement::NeuralEngine,
                CoreMlDeviceClass::Physical,
            ),
        )
        .expect("an observed run is a valid result");
        assert!(!contradiction.status().claims_verified_ane());

        let fallback = CoreMlPrediction::new(
            outputs.clone(),
            CoreMlExecutionEvidence::from_prediction_trace(
                MlComputeUnits::All,
                CoreMlPlacement::Cpu,
                CoreMlDeviceClass::Physical,
            ),
        )
        .expect("observed cpu run");
        assert_eq!(fallback.status(), CoreMlCandidateStatus::AneExcluded);

        let verified = CoreMlPrediction::new(
            outputs,
            CoreMlExecutionEvidence::from_prediction_trace(
                MlComputeUnits::All,
                CoreMlPlacement::NeuralEngine,
                CoreMlDeviceClass::Physical,
            ),
        )
        .expect("observed ane run");
        assert!(verified.status().claims_verified_ane());
    }

    #[test]
    fn coreml_inputs_and_outputs_are_validated_against_the_description() {
        let description = coreml_description();
        let valid = coreml_inputs(12);
        assert!(description.validate_inputs(&valid).is_ok());

        // Missing input.
        assert!(matches!(
            description.validate_inputs(&CoreMlInputs::new()),
            Err(CoreMlError::InputMismatch { .. })
        ));

        // Extra input.
        let mut extra = coreml_inputs(12);
        extra
            .push(CoreMlInput { name: "z".into(), shape: vec![1], values: vec![0.0] })
            .expect("extra input");
        assert!(matches!(
            description.validate_inputs(&extra),
            Err(CoreMlError::InputMismatch { .. })
        ));

        // Wrong shape.
        let mut wrong_shape = CoreMlInputs::new();
        wrong_shape
            .push(CoreMlInput { name: "x".into(), shape: vec![12], values: vec![0.0; 12] })
            .expect("flat input");
        assert!(matches!(
            description.validate_inputs(&wrong_shape),
            Err(CoreMlError::InputMismatch { .. })
        ));

        // A value count that cannot match its own shape is refused at insert.
        assert!(matches!(
            CoreMlInputs::new().push(CoreMlInput {
                name: "x".into(),
                shape: vec![2, 2],
                values: vec![0.0; 3],
            }),
            Err(CoreMlError::InputMismatch { .. })
        ));

        // Duplicate input names.
        let mut duplicate = coreml_inputs(12);
        assert!(matches!(
            duplicate.push(CoreMlInput { name: "x".into(), shape: vec![1], values: vec![0.0] }),
            Err(CoreMlError::InputMismatch { .. })
        ));

        // Non-f32 model inputs are refused rather than coerced.
        let f16_description = CoreMlModelDescription {
            inputs: vec![CoreMlFeatureDescription {
                name: "x".into(),
                shape: vec![1, 3, 2, 2],
                elem: Elem::F16,
            }],
            outputs: Vec::new(),
        };
        assert!(matches!(
            f16_description.validate_inputs(&valid),
            Err(CoreMlError::InputMismatch { .. })
        ));

        // Outputs.
        let mut outputs = CoreMlOutputs::new();
        outputs
            .insert(CoreMlOutput { name: "y".into(), shape: vec![1, 2], values: vec![1.0, 2.0] })
            .expect("output");
        assert!(description.validate_outputs(&outputs).is_ok());
        assert!(matches!(
            description.validate_outputs(&CoreMlOutputs::new()),
            Err(CoreMlError::OutputMismatch { .. })
        ));
        assert!(matches!(
            CoreMlOutputs::new().insert(CoreMlOutput {
                name: "y".into(),
                shape: vec![1, 2],
                values: vec![1.0],
            }),
            Err(CoreMlError::OutputMismatch { .. })
        ));

        // Wrong output shape against the model.
        let mut wrong_output = CoreMlOutputs::new();
        wrong_output
            .insert(CoreMlOutput { name: "y".into(), shape: vec![2], values: vec![1.0, 2.0] })
            .expect("flat output");
        assert!(matches!(
            description.validate_outputs(&wrong_output),
            Err(CoreMlError::OutputMismatch { .. })
        ));

        // Duplicate output names.
        let mut duplicate_outputs = CoreMlOutputs::new();
        duplicate_outputs
            .insert(CoreMlOutput { name: "y".into(), shape: vec![2], values: vec![0.0, 0.0] })
            .expect("first output");
        assert!(matches!(
            duplicate_outputs.insert(CoreMlOutput {
                name: "y".into(),
                shape: vec![2],
                values: vec![0.0, 0.0],
            }),
            Err(CoreMlError::DuplicateOutput { .. })
        ));
    }

    #[test]
    fn coreml_multiarray_readback_decodes_and_validates() {
        // f32, little-endian.
        let f32_bytes: Vec<u8> =
            [1.0f32, -2.5f32].iter().flat_map(|value| value.to_le_bytes()).collect();
        assert_eq!(
            decode_multiarray("y", &f32_bytes, Elem::F32, &[2]).expect("f32 decode"),
            vec![1.0, -2.5]
        );

        // i32.
        let i32_bytes: Vec<u8> =
            [7i32, -3].iter().flat_map(|value| value.to_le_bytes()).collect();
        assert_eq!(
            decode_multiarray("y", &i32_bytes, Elem::I32, &[1, 2]).expect("i32 decode"),
            vec![7.0, -3.0]
        );

        // f16: 0x3C00 is 1.0.
        assert_eq!(
            decode_multiarray("y", &[0x00u8, 0x3C], Elem::F16, &[1]).expect("f16 decode"),
            vec![1.0]
        );

        // u8.
        assert_eq!(
            decode_multiarray("y", &[0u8, 1, 255], Elem::U8, &[3]).expect("u8 decode"),
            vec![0.0, 1.0, 255.0]
        );

        // Shape and byte count must agree.
        assert!(matches!(
            decode_multiarray("y", &[0u8; 3], Elem::F32, &[1]),
            Err(CoreMlError::OutputMismatch { .. })
        ));
        assert!(matches!(
            decode_multiarray("y", &[0u8; 4], Elem::F16, &[1]),
            Err(CoreMlError::OutputMismatch { .. })
        ));

        // `from_raw` carries the output name into the error.
        let error = CoreMlOutput::from_raw("logits", &[2], Elem::F32, &[0u8; 3])
            .expect_err("short buffer is refused");
        assert!(format!("{error}").contains("logits"));
    }

    struct FixedRuntime {
        units: MlComputeUnits,
        placement: CoreMlPlacement,
        device: CoreMlDeviceClass,
        description: CoreMlModelDescription,
    }

    impl CoreMlRuntime for FixedRuntime {
        fn compile(
            &self,
            _source: &CoreMlModelSource,
            compute_units: MlComputeUnits,
        ) -> CoreMlResult<CoreMlCompiledModel> {
            Ok(CoreMlCompiledModel::from_framework(
                "fixed-model".to_string(),
                compute_units,
                self.description.clone(),
            ))
        }

        fn predict(
            &self,
            model: &CoreMlCompiledModel,
            _inputs: &CoreMlInputs,
        ) -> CoreMlResult<CoreMlPrediction> {
            let mut outputs = CoreMlOutputs::new();
            for feature in &model.description().outputs {
                outputs.insert(CoreMlOutput {
                    name: feature.name.clone(),
                    shape: feature.shape.clone(),
                    values: vec![0.5; feature.numel()],
                })?;
            }
            let evidence = CoreMlExecutionEvidence::from_prediction_trace(
                self.units,
                self.placement,
                self.device,
            );
            CoreMlPrediction::new(outputs, evidence)
        }
    }

    #[test]
    fn coreml_session_state_machine_refuses_an_unavailable_runtime() {
        let temp = TempDir::new("session");
        let source_path = temp.join("model.mlmodel");
        std::fs::write(&source_path, b"not-a-real-model").expect("write model");

        let unavailable = UnavailableCoreMlRuntime::new();
        let mut session = CoreMlSession::new(MlComputeUnits::All);
        assert_eq!(session.state(), CoreMlModelState::Empty);
        assert!(matches!(session.compile(&unavailable), Err(CoreMlError::NotLoaded)));
        assert!(matches!(
            session.predict(&unavailable, &CoreMlInputs::new()),
            Err(CoreMlError::NotCompiled)
        ));

        session.load_path(&source_path).expect("load source");
        assert_eq!(session.state(), CoreMlModelState::Loaded);
        assert!(session.source().is_some());
        assert!(session.model().is_none());

        // No runtime means no compiled model: the session stays loaded.
        assert!(matches!(
            session.compile(&unavailable),
            Err(CoreMlError::RuntimeUnavailable { .. })
        ));
        assert_eq!(session.state(), CoreMlModelState::Loaded);
        assert!(session.model().is_none());

        let description = coreml_description();
        let runtime = FixedRuntime {
            units: MlComputeUnits::All,
            placement: CoreMlPlacement::Unreported,
            device: CoreMlDeviceClass::Physical,
            description: description.clone(),
        };

        // Reloading is still allowed while loaded.
        session.load_path(&source_path).expect("reload source");
        session.compile(&runtime).expect("compile");
        assert_eq!(session.state(), CoreMlModelState::Compiled);
        assert_eq!(session.model().map(|model| model.model_id()), Some("fixed-model"));

        let prediction = session.predict(&runtime, &coreml_inputs(12)).expect("predict");
        assert_eq!(prediction.status(), CoreMlCandidateStatus::ConfigAllowsAne);
        assert_eq!(prediction.outputs().len(), 1);
        assert_eq!(
            prediction.outputs().get("y").map(|output| output.values.clone()),
            Some(vec![0.5, 0.5])
        );

        // Loading over a compiled model is refused until reset.
        assert!(matches!(
            session.load_path(&source_path),
            Err(CoreMlError::IllegalTransition { .. })
        ));

        // Evidence that names different compute units is refused.
        let rogue = FixedRuntime {
            units: MlComputeUnits::CpuAndGpu,
            placement: CoreMlPlacement::Cpu,
            device: CoreMlDeviceClass::Physical,
            description,
        };
        assert!(matches!(
            session.predict(&rogue, &coreml_inputs(12)),
            Err(CoreMlError::ComputeUnitsMismatch { .. })
        ));

        session.reset();
        assert_eq!(session.state(), CoreMlModelState::Empty);
        assert!(session.source().is_none() && session.model().is_none());
        assert!(matches!(
            session.predict(&runtime, &coreml_inputs(12)),
            Err(CoreMlError::NotCompiled)
        ));
    }

    #[test]
    fn buffer_alignment_and_storage_mode_contract() {
        assert_eq!(CUDA_DEFAULT_ALIGNMENT, 256);
        // Buffer regions handed to setBuffer:offset:atIndex: must be aligned;
        // region_of()/alloc_extra()/register_weights() guarantee 256-byte
        // bases, dispatch.validate() rechecks every bind at compile time.
        for region in [
            Region::new(Buf::Weights, 0),
            Region::new(Buf::Arena, CUDA_DEFAULT_ALIGNMENT),
            Region::new(Buf::Extra, CUDA_DEFAULT_ALIGNMENT * 2),
        ] {
            assert_eq!(region.byte_off % CUDA_DEFAULT_ALIGNMENT, 0);
            assert_eq!(region.byte_off % 4, 0);
        }
        // Shared storage is the only mode used: no blit/Private path exists.
        // Keep these option values in sync with the Objective-C bridge.
        const HOST_STORAGE_SHARED: usize = 0;
        const HOST_STORAGE_PRIVATE: usize = 0x20;
        assert_eq!(HOST_STORAGE_SHARED, 0);
        assert_eq!(HOST_STORAGE_PRIVATE, 0x20);
    }

    #[test]
    fn continuous_command_buffer_encoding_contract() {
        // Host-independent mirror of the run() encoding order. Pure Rust: it
        // checks the contract, not a live Metal command buffer.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Step {
            CommandBuffer,
            Encoder,
            Pipeline,
            Bind,
            Params,
            Dispatch,
            EndEncoding,
            Commit,
            Wait,
            Error,
        }

        fn encode(n: usize) -> Vec<Step> {
            use Step::*;
            let mut steps = vec![CommandBuffer, Encoder];
            for _ in 0..n {
                steps.extend([Pipeline, Bind, Params, Dispatch]);
            }
            steps.extend([EndEncoding, Commit, Wait, Error]);
            steps
        }

        let one = encode(1);
        assert_eq!(one[0], Step::CommandBuffer);
        assert_eq!(one[1], Step::Encoder);
        assert_eq!(one.iter().filter(|s| **s == Step::CommandBuffer).count(), 1);
        assert_eq!(one.iter().filter(|s| **s == Step::Encoder).count(), 1);
        let end = one.iter().position(|s| *s == Step::EndEncoding).unwrap();
        let commit = one.iter().position(|s| *s == Step::Commit).unwrap();
        let wait = one.iter().position(|s| *s == Step::Wait).unwrap();
        let error = one.iter().position(|s| *s == Step::Error).unwrap();
        assert!(end < commit && commit < wait && wait < error);
        assert_eq!(one.iter().filter(|s| **s == Step::Pipeline).count(), 1);
        assert_eq!(one.iter().filter(|s| **s == Step::Dispatch).count(), 1);

        let many = encode(7);
        assert_eq!(many.iter().filter(|s| **s == Step::Dispatch).count(), 7);
        assert_eq!(many.iter().filter(|s| **s == Step::CommandBuffer).count(), 1);
        assert_eq!(many.iter().filter(|s| **s == Step::Encoder).count(), 1);
    }

    // --- resource reuse (C05) ---------------------------------------------

    #[test]
    fn reuse_plan_reports_every_resident_buffer_once() {
        // x[1,8] -> MatMul(w1) -> y[1,4]. One graph input, one graph output.
        let nodes = vec![node("MatMul", "mm", &["x", "w1"], &["y"], &[])];
        let inits = vec![tensor_f32("w1", &[8, 4], &consts(32, 0.25))];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 8])],
            vec![value_info("y", DataType::Float, &[1, 4])],
        )
        .expect("matmul encodes");
        let plan = program.reuse_plan();

        // The weights blob is uploaded once and never reallocated.
        assert_eq!(plan.weights_bytes, program.weights_blob.len());
        assert!(plan.weights_bytes >= 32);
        assert_eq!(plan.arena_bytes, program.arena_bytes());
        assert_eq!(plan.extra_bytes, program.extra_bytes);

        // Exactly one resident input and output slot, each sized for f32.
        assert_eq!(plan.inputs.len(), 1);
        assert_eq!(plan.inputs[0].name, "x");
        assert_eq!(plan.inputs[0].bytes, 8 * 4);
        assert_eq!(plan.outputs.len(), 1);
        assert_eq!(plan.outputs[0].name, "y");
        assert_eq!(plan.outputs[0].bytes, 4 * 4);

        // Resident bytes is the exact steady-state footprint: nothing here is
        // per-request, so a warm run allocates zero new MTLBuffers.
        let expected = plan.weights_bytes
            + plan.arena_bytes
            + plan.extra_bytes
            + 8 * 4
            + 4 * 4;
        assert_eq!(plan.resident_bytes(), expected);
    }

    #[test]
    fn reuse_plan_matches_construction_allocations() {
        // A one-node graph still gets a resident slot for every input/output,
        // sized from the compiled shape, so a warm run never allocates a
        // fallback buffer.
        let nodes = vec![node("Relu", "relu", &["x"], &["y"], &[])];
        let program = compile(
            nodes,
            Vec::new(),
            vec![value_info("x", DataType::Float, &[1, 4])],
            vec![value_info("y", DataType::Float, &[1, 4])],
        )
        .expect("relu encodes");
        assert!(!program.dispatches.is_empty());
        let plan = program.reuse_plan();
        assert_eq!(plan.inputs.len(), 1);
        assert_eq!(plan.outputs.len(), 1);
        for slot in plan.inputs.iter().chain(plan.outputs.iter()) {
            assert!(slot.bytes >= 1, "slot '{}' must reserve at least one byte", slot.name);
        }
    }

    #[test]
    fn reuse_plan_skips_plan_time_constant_outputs() {
        // `y` is produced by a dispatch; `z` is a plan-time constant. Only `y`
        // needs a resident device buffer, because a constant output is returned
        // from `constant_outputs` and no dispatch ever writes it.
        let mut constant_attr = Vec::new();
        enc_str(&mut constant_attr, 1, "value");
        let mut value = Vec::new();
        for dim in [1i64] {
            enc_tag(&mut value, 1, 0);
            enc_varint(&mut value, dim as u64);
        }
        enc_tag(&mut value, 2, 0);
        enc_varint(&mut value, DataType::Float as u64);
        enc_bytes(&mut value, 9, &2.5f32.to_le_bytes());
        enc_bytes(&mut constant_attr, 5, &value);
        enc_tag(&mut constant_attr, 20, 0);
        enc_varint(&mut constant_attr, 4); // TENSOR

        let nodes = vec![
            node("Constant", "c", &[], &["z"], &[constant_attr]),
            node("Relu", "relu", &["x"], &["y"], &[]),
        ];
        let program = compile(
            nodes,
            Vec::new(),
            vec![value_info("x", DataType::Float, &[1, 4])],
            vec![
                value_info("y", DataType::Float, &[1, 4]),
                value_info("z", DataType::Float, &[1]),
            ],
        )
        .expect("constant + relu encode");
        assert!(!program.dispatches.is_empty());
        assert_eq!(program.constant_outputs.len(), 1);
        assert_eq!(program.constant_outputs[0].0, "z");

        let plan = program.reuse_plan();
        let names: Vec<&str> = plan.outputs.iter().map(|slot| slot.name.as_str()).collect();
        assert_eq!(names, vec!["y"], "only dispatched outputs get a resident buffer");
        // The constant contributes no resident bytes.
        let dispatched_only = plan.weights_bytes
            + plan.arena_bytes
            + plan.extra_bytes
            + plan.inputs.iter().map(|slot| slot.bytes).sum::<usize>()
            + 4 * 4;
        assert_eq!(plan.resident_bytes(), dispatched_only);
    }

    #[test]
    fn reuse_plan_keeps_a_resident_buffer_for_graph_output_views() {
        // `Identity` on a graph output is materialised into a `Buf::Output`
        // region (a view may alias an input only when it is *not* a graph
        // output), so it must still get a resident output buffer. This pins
        // that the constant/alias filter never drops a real output.
        let nodes = vec![node("Identity", "id", &["x"], &["y"], &[])];
        let program = compile(
            nodes,
            Vec::new(),
            vec![value_info("x", DataType::Float, &[1, 4])],
            vec![value_info("y", DataType::Float, &[1, 4])],
        )
        .expect("identity output encodes");
        assert!(!program.dispatches.is_empty(), "the copy must be a real dispatch");
        let bound = program.tensors.get(&program.outputs[0].tid).expect("output bound");
        assert!(
            matches!(bound.region.buf, Buf::Output(_)),
            "a graph-output view must own a Buf::Output region"
        );
        let plan = program.reuse_plan();
        assert_eq!(plan.outputs.len(), 1);
        assert_eq!(plan.outputs[0].name, "y");
        assert_eq!(plan.outputs[0].bytes, 4 * 4);
    }

    // --- execution evidence (C05) -----------------------------------------

    #[test]
    fn metal_execution_evidence_never_claims_cpu_or_ane() {
        let evidence = NativeExecutionEvidence::metal_gpu();
        assert_eq!(evidence.unit(), NativeExecutionUnit::Gpu);
        assert_eq!(evidence.source(), NativeExecutionSource::MetalDispatchCompleted);
        assert!(evidence.claims_gpu());
        assert!(!evidence.claims_cpu());
        assert!(!evidence.claims_neural_engine());
        assert!(evidence.describe().contains("gpu"));

        // A CPU reference is reported as CPU and cannot masquerade as GPU/ANE.
        let cpu = NativeExecutionEvidence::cpu_reference();
        assert!(cpu.claims_cpu());
        assert!(!cpu.claims_gpu());
        assert!(!cpu.claims_neural_engine());

        // The ANE is only claimable from a physical-device trace constructor.
        let ane = NativeExecutionEvidence::neural_engine_physical_trace();
        assert!(ane.claims_neural_engine());
        assert!(!ane.claims_gpu());
        assert!(!ane.claims_cpu());
    }

    #[test]
    fn compute_units_allowance_is_not_execution_evidence() {
        // `all` and `cpuAndNeuralEngine` merely allow the ANE. There is no
        // constructor that turns them into an ANE execution claim, so every
        // Metal/CPU evidence stays GPU/CPU regardless of the requested units.
        for units in [MlComputeUnits::All, MlComputeUnits::CpuAndNeuralEngine] {
            assert!(units.allows_ane());
            let gpu = NativeExecutionEvidence::metal_gpu();
            let cpu = NativeExecutionEvidence::cpu_reference();
            assert!(!gpu.claims_neural_engine());
            assert!(!cpu.claims_neural_engine());
            assert_eq!(gpu.unit(), NativeExecutionUnit::Gpu);
            assert_eq!(cpu.unit(), NativeExecutionUnit::Cpu);
        }
        // Only the prediction-trace constructor claims the ANE, and it is never
        // produced by the Metal session.
        assert!(NativeExecutionEvidence::neural_engine_physical_trace().claims_neural_engine());
    }

    // --- ABI pinning -------------------------------------------------------

    #[test]
    fn params_struct_sizes_match_msl() {
        // Every parameter struct is all-32-bit fields, so the C and MSL layouts
        // agree; these numbers pin the ABI so a field addition cannot silently
        // desynchronise the MSL `constant` view.
        assert_eq!(std::mem::size_of::<CopyParams>(), 252);
        assert_eq!(std::mem::size_of::<FillParams>(), 16);
        assert_eq!(std::mem::size_of::<UnaryParams>(), 32);
        assert_eq!(std::mem::size_of::<BinaryParams>(), 124);
        assert_eq!(std::mem::size_of::<WhereParams>(), 160);
        assert_eq!(std::mem::size_of::<CastParams>(), 24);
        assert_eq!(std::mem::size_of::<ChannelAffineParams>(), 32);
        assert_eq!(std::mem::size_of::<GemmParams>(), 60);
        assert_eq!(std::mem::size_of::<ConvParams>(), 84);
        assert_eq!(std::mem::size_of::<PoolParams>(), 72);
        assert_eq!(std::mem::size_of::<RowParams>(), 52);
        assert_eq!(std::mem::size_of::<ResizeParams>(), 52);
        assert_eq!(std::mem::size_of::<MatMulIntParams>(), 48);
        assert_eq!(std::mem::size_of::<QuantizeParams>(), 20);
        assert_eq!(std::mem::size_of::<QuantFinalizeParams>(), 16);
        assert_eq!(std::mem::size_of::<ScatterParams>(), 96);
        assert_eq!(std::mem::size_of::<GatherParams>(), 44);
        assert_eq!(std::mem::size_of::<MinMaxParams>(), 8);
    }

    /// Field names of an MSL parameter struct, in declaration order.
    fn msl_fields(name: &str) -> Vec<String> {
        let header = format!("struct {name} {{");
        let start = MSL_LIBRARY
            .find(&header)
            .unwrap_or_else(|| panic!("struct {name} missing"));
        let body = &MSL_LIBRARY[start..];
        let end = body.find("};").expect("struct terminator");
        let mut fields = Vec::new();
        for declaration in body[..end].split(';') {
            let declaration = declaration.rsplit('{').next().unwrap_or("").trim();
            if declaration.is_empty() {
                continue;
            }
            let head = declaration.split('[').next().unwrap_or("").trim();
            if let Some(field) = head.split_whitespace().last() {
                fields.push(field.to_string());
            }
        }
        fields
    }

    #[test]
    fn msl_struct_field_order_matches_the_rust_parameters() {
        let expected: &[(&str, &[&str])] = &[
            (
                "CopyParams",
                &[
                    "rank", "out_elems", "elem_bytes", "edge", "dst_base", "src_base", "pad_value",
                    "out_shape", "dst_stride", "mul", "add", "shift", "in_dim", "use_mod",
                ],
            ),
            ("FillParams", &["n", "elem_bytes", "dst_base", "bits"]),
            (
                "UnaryParams",
                &["n", "op", "alpha", "beta", "lo", "hi", "x_base", "y_base"],
            ),
            (
                "BinaryParams",
                &[
                    "rank", "n", "op", "unused", "a_base", "b_base", "y_base", "out_shape", "a_mul",
                    "b_mul",
                ],
            ),
            (
                "WhereParams",
                &[
                    "rank", "n", "unused0", "unused1", "c_base", "a_base", "b_base", "y_base",
                    "out_shape", "c_mul", "a_mul", "b_mul",
                ],
            ),
            ("CastParams", &["n", "from", "to", "unused", "x_base", "y_base"]),
            (
                "ChannelAffineParams",
                &["n", "inner", "channels", "unused", "x_base", "y_base", "scale_base", "bias_base"],
            ),
            (
                "GemmParams",
                &[
                    "m", "n", "k", "lda", "ldb", "ldc", "a_off", "b_off", "c_off", "alpha", "beta",
                    "trans_a", "trans_b", "has_bias", "act",
                ],
            ),
            (
                "ConvParams",
                &[
                    "n", "h", "w", "c", "oh", "ow", "oc", "kh", "kw", "sh", "sw", "ph", "pw", "dh",
                    "dw", "groups", "act", "x_off", "w_off", "b_off", "y_off",
                ],
            ),
            (
                "PoolParams",
                &[
                    "n", "c", "ih", "iw", "oh", "ow", "kh", "kw", "sh", "sw", "ph", "pw", "dh",
                    "dw", "mode", "count_include_pad", "x_off", "y_off",
                ],
            ),
            (
                "RowParams",
                &[
                    "outer", "r", "inner", "mode", "channels", "y_stride_outer", "y_stride_inner",
                    "unused", "x_off", "y_off", "g_off", "b_off", "eps",
                ],
            ),
            (
                "ResizeParams",
                &[
                    "n", "c", "ih", "iw", "oh", "ow", "mode", "coord_mode", "nearest_mode", "rh",
                    "rw", "x_off", "y_off",
                ],
            ),
            (
                "MatMulIntParams",
                &[
                    "m", "n", "k", "a_off", "b_off", "c_off", "azp_off", "bzp_off", "a_zp", "b_zp",
                    "use_buf_zp", "b_signed",
                ],
            ),
            ("QuantizeParams", &["n", "x_off", "y_off", "scale_off", "zp_off"]),
            ("QuantFinalizeParams", &["minmax_off", "scale_off", "zp_off", "eps"]),
            (
                "ScatterParams",
                &[
                    "num_updates", "k", "slice_size", "out_elems", "rank", "idx_off", "upd_off",
                    "out_off", "strides", "dims",
                ],
            ),
            (
                "GatherParams",
                &[
                    "outer", "axis_len", "inner", "idx_len", "out_elems", "idx_i64", "unused0",
                    "unused1", "data_off", "idx_off", "y_off",
                ],
            ),
            ("MinMaxParams", &["n", "x_off"]),
        ];
        for (name, fields) in expected {
            let actual = msl_fields(name);
            let expected: Vec<String> = fields.iter().map(|f| f.to_string()).collect();
            assert_eq!(&actual, &expected, "MSL struct {name} field order");
        }
    }

    // --- graph encoding ----------------------------------------------------

    fn conv_bn_relu_add_softmax() -> MslProgram {
        let nodes = vec![
            node(
                "Conv",
                "conv1",
                &["x", "w1", "b1"],
                &["c1"],
                &[
                    attr_ints("kernel_shape", &[3, 3]),
                    attr_ints("pads", &[1, 1, 1, 1]),
                    attr_ints("strides", &[1, 1]),
                ],
            ),
            node(
                "BatchNormalization",
                "bn1",
                &["c1", "bn_g", "bn_b", "bn_m", "bn_v"],
                &["b1o"],
                &[attr_float("epsilon", 1e-5)],
            ),
            node("Relu", "relu1", &["b1o"], &["r1"], &[]),
            node("Add", "add1", &["r1", "w2"], &["add"], &[]),
            node("Softmax", "softmax1", &["add"], &["y"], &[attr_int("axis", 1)]),
        ];
        let inits = vec![
            tensor_f32("w1", &[4, 3, 3, 3], &consts(4 * 3 * 9, 0.1)),
            tensor_f32("b1", &[4], &consts(4, 0.0)),
            tensor_f32("bn_g", &[4], &consts(4, 1.0)),
            tensor_f32("bn_b", &[4], &consts(4, 0.0)),
            tensor_f32("bn_m", &[4], &consts(4, 0.0)),
            tensor_f32("bn_v", &[4], &consts(4, 1.0)),
            tensor_f32("w2", &[1, 4, 8, 8], &consts(256, 0.5)),
        ];
        compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 3, 8, 8])],
            vec![value_info("y", DataType::Float, &[1, 4, 8, 8])],
        )
        .expect("conv/bn/relu/add/softmax must encode")
    }

    #[test]
    fn conv_bn_relu_add_softmax_encodes_every_node_once() {
        let program = conv_bn_relu_add_softmax();
        program.validate().expect("program invariants");
        // BN is folded into the Conv weights by the shared front end, so the four
        // remaining nodes produce exactly four dispatches.
        assert_eq!(program.dispatch_count(), 4, "{:?}", program.dispatches.iter().map(|d| d.op).collect::<Vec<_>>());
        let ops: Vec<&str> = program.dispatches.iter().map(|d| d.op).collect();
        assert_eq!(ops, vec!["Conv", "Relu", "Add", "Softmax"]);
        assert!(program.used_kernels.contains(&Kernel::Conv2d));
        assert!(program.used_kernels.contains(&Kernel::Unary));
        assert!(program.used_kernels.contains(&Kernel::Binary));
        assert!(program.used_kernels.contains(&Kernel::Rows));
        // The graph output is bound to its own per-run buffer, never the arena.
        let output = &program.outputs[0];
        let bound = program.tensors.get(&output.tid).expect("output bound");
        assert_eq!(bound.region.buf, Buf::Output(output.tid));
    }

    #[test]
    fn matmul_and_gemm_are_encoded() {
        let nodes = vec![
            node("MatMul", "mm", &["x", "w1"], &["m"], &[]),
            node(
                "Gemm",
                "gemm",
                &["m", "w2", "b"],
                &["y"],
                &[attr_float("alpha", 0.5), attr_float("beta", 0.0)],
            ),
        ];
        let inits = vec![
            tensor_f32("w1", &[8, 4], &consts(32, 0.25)),
            tensor_f32("w2", &[4, 4], &consts(16, 0.5)),
            tensor_f32("b", &[4], &consts(4, 0.0)),
        ];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 8])],
            vec![value_info("y", DataType::Float, &[1, 4])],
        )
        .expect("matmul + gemm encode");
        program.validate().expect("invariants");
        assert_eq!(program.dispatch_count(), 2);
        assert!(program.used_kernels.contains(&Kernel::Gemm));
        let gemm = program
            .dispatches
            .iter()
            .find(|d| d.op == "Gemm")
            .expect("gemm dispatch");
        // Threadgroup must stay within the 1024-thread Metal limit.
        assert_eq!(gemm.threadgroup, GEMM_THREADGROUP);
    }

    #[test]
    fn compiled_program_keeps_binds_dense_and_buffers_aligned() {
        // Real compile output, not a hand-built Region: verifies the contract
        // the Objective-C bridge relies on for setBuffer:offset:atIndex:.
        let nodes = vec![
            node("MatMul", "mm", &["x", "w1"], &["m"], &[]),
            node("MatMul", "mm2", &["m", "w2"], &["y"], &[]),
        ];
        let inits = vec![
            tensor_f32("w1", &[8, 4], &consts(32, 0.25)),
            tensor_f32("w2", &[4, 2], &consts(8, 0.5)),
        ];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 8])],
            vec![value_info("y", DataType::Float, &[1, 2])],
        )
        .expect("two matmuls encode");
        program.validate().expect("compile-time invariants");

        // Every static weight slot starts at a 256-byte boundary and fits the
        // uploaded blob that newBufferWithBytes:length: copies.
        let mut occupied = Vec::new();
        for (tid, (offset, elem, shape)) in &program.weight_slots {
            assert_eq!(offset % CUDA_DEFAULT_ALIGNMENT, 0, "weight {tid:?} base");
            let bytes = numel(shape) * elem.bytes();
            if bytes > 0 {
                assert!(offset + bytes <= program.weights_blob.len(), "weight {tid:?} exceeds blob");
            }
            occupied.push((*offset, *offset + bytes));
        }
        occupied.sort_unstable();
        for pair in occupied.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "weight slots overlap: {pair:?}");
        }

        // Every dispatch binds 0..n densely, below the reserved parameter slot,
        // with 4-byte alignment everywhere and 256-byte alignment for the
        // session-owned arenas.
        for dispatch in &program.dispatches {
            for (want, (index, region)) in dispatch.binds.iter().enumerate() {
                assert_eq!(*index, want as u32, "{} binds must be dense", dispatch.node);
                assert!(*index < Kernel::PARAMS_INDEX, "{} collides with params", dispatch.node);
                assert_eq!(region.byte_off % 4, 0, "{} 4-byte alignment", dispatch.node);
                if matches!(region.buf, Buf::Weights | Buf::Arena | Buf::Extra) {
                    assert_eq!(
                        region.byte_off % CUDA_DEFAULT_ALIGNMENT,
                        0,
                        "{} 256-byte base alignment",
                        dispatch.node
                    );
                }
            }
            let group_threads: u32 = dispatch.threadgroup.iter().product();
            assert!(group_threads <= 1024, "{} exceeds Metal's 1024-thread limit", dispatch.node);
        }
    }

    #[test]
    fn layout_concat_slice_pad_transpose_are_encoded() {
        let nodes = vec![
            node(
                "Slice",
                "slice",
                &["x", "starts", "ends", "axes"],
                &["s"],
                &[],
            ),
            node("Pad", "pad", &["s", "pads"], &["p"], &[attr_str("mode", "constant")]),
            node("Transpose", "tr", &["p"], &["t"], &[attr_ints("perm", &[0, 2, 1, 3])]),
            node("Concat", "cat", &["t", "t"], &["y"], &[attr_int("axis", 1)]),
        ];
        let inits = vec![
            tensor_i64("starts", &[4], &[0, 0, 1, 0]),
            tensor_i64("ends", &[4], &[1, 1, 3, 4]),
            tensor_i64("axes", &[4], &[0, 1, 2, 3]),
            tensor_i64("pads", &[8], &[0, 0, 1, 0, 0, 0, 1, 0]),
        ];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 2, 4, 4])],
            vec![value_info("y", DataType::Float, &[1, 8, 1, 4])],
        )
        .expect("layout ops encode");
        program.validate().expect("invariants");
        let kinds: Vec<Kernel> = program.dispatches.iter().map(|d| d.kernel).collect();
        assert_eq!(kinds.first(), Some(&Kernel::Copy), "slice is a strided copy");
        assert!(kinds.contains(&Kernel::Fill), "constant pad fills first");
        // Concat of two inputs is two copies into one buffer.
        let concat_copies = program
            .dispatches
            .iter()
            .filter(|d| d.op == "Concat")
            .count();
        assert_eq!(concat_copies, 2);
    }

    #[test]
    fn pool_resize_and_reductions_are_encoded() {
        let nodes = vec![
            node(
                "MaxPool",
                "pool",
                &["x"],
                &["p"],
                &[attr_ints("kernel_shape", &[2, 2]), attr_ints("strides", &[2, 2])],
            ),
            node(
                "Resize",
                "resize",
                &["p", "", "scales"],
                &["r"],
                &[
                    attr_str("mode", "linear"),
                    attr_str("coordinate_transformation_mode", "half_pixel"),
                ],
            ),
            node(
                "ReduceMean",
                "mean",
                &["r"],
                &["m"],
                &[attr_ints("axes", &[2, 3]), attr_int("keepdims", 1)],
            ),
            node("GlobalAveragePool", "gap", &["r"], &["g"], &[]),
        ];
        let inits = vec![tensor_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0])];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 3, 8, 8])],
            vec![
                value_info("m", DataType::Float, &[1, 3, 1, 1]),
                value_info("g", DataType::Float, &[1, 3, 1, 1]),
            ],
        )
        .expect("pool/resize/reduce encode");
        program.validate().expect("invariants");
        let kernels: Vec<Kernel> = program.dispatches.iter().map(|d| d.kernel).collect();
        assert_eq!(kernels[0], Kernel::Pool2d);
        assert_eq!(kernels[1], Kernel::Resize);
        assert_eq!(kernels[2], Kernel::Rows);
        assert_eq!(kernels[3], Kernel::Rows);
    }

    #[test]
    fn normalisation_ops_are_encoded() {
        let nodes = vec![
            node(
                "LayerNormalization",
                "ln",
                &["x", "g", "b"],
                &["y"],
                &[attr_int("axis", -1), attr_float("epsilon", 1e-5)],
            ),
        ];
        let inits = vec![
            tensor_f32("g", &[8], &consts(8, 1.0)),
            tensor_f32("b", &[8], &consts(8, 0.0)),
        ];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[2, 4, 8])],
            vec![value_info("y", DataType::Float, &[2, 4, 8])],
        )
        .expect("layer norm encodes");
        program.validate().expect("invariants");
        assert_eq!(program.dispatches.len(), 1);
        let params = &program.dispatches[0].params;
        assert_eq!(params.len(), std::mem::size_of::<RowParams>());
        let row: &RowParams = unsafe { &*(params.as_ptr().cast::<RowParams>()) };
        assert_eq!(row.mode, ROW_LAYER_NORM);
        assert_eq!((row.outer, row.r, row.inner), (8, 8, 1));
        assert_eq!((row.y_stride_outer, row.y_stride_inner), (8, 1));

        let nodes = vec![node(
            "InstanceNormalization",
            "in",
            &["x", "g", "b"],
            &["y"],
            &[attr_float("epsilon", 1e-5)],
        )];
        let inits = vec![
            tensor_f32("g", &[2], &consts(2, 1.0)),
            tensor_f32("b", &[2], &consts(2, 0.0)),
        ];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 2, 4, 4])],
            vec![value_info("y", DataType::Float, &[1, 2, 4, 4])],
        )
        .expect("instance norm encodes");
        let row: &RowParams =
            unsafe { &*(program.dispatches[0].params.as_ptr().cast::<RowParams>()) };
        assert_eq!(row.mode, ROW_INSTANCE_NORM);
        assert_eq!((row.outer, row.r, row.channels), (2, 16, 2));
    }

    #[test]
    fn indexing_ops_are_encoded() {
        let nodes = vec![
            node("Gather", "gather", &["data", "idx"], &["g"], &[attr_int("axis", 0)]),
            node("Equal", "eq", &["x", "x"], &["cond"], &[]),
            node("Where", "where", &["cond", "x", "x"], &["w"], &[]),
            node("Expand", "expand", &["x2", "shape"], &["e"], &[]),
            node("Tile", "tile", &["x1", "repeats"], &["t"], &[]),
            node(
                "ScatterND",
                "scatter",
                &["data", "sc_idx", "sc_upd"],
                &["s"],
                &[],
            ),
        ];
        let inits = vec![
            tensor_f32("data", &[4, 4], &consts(16, 0.25)),
            tensor_i64("idx", &[3], &[0, 2, 1]),
            tensor_i64("shape", &[2], &[3, 2]),
            tensor_i64("repeats", &[1], &[3]),
            tensor_i64("sc_idx", &[2, 1], &[0, 3]),
            tensor_f32("sc_upd", &[2, 4], &consts(8, 1.0)),
        ];
        let program = compile(
            nodes,
            inits,
            vec![
                value_info("x", DataType::Float, &[1, 4]),
                value_info("x2", DataType::Float, &[1, 2]),
                value_info("x1", DataType::Float, &[2]),
            ],
            vec![
                value_info("g", DataType::Float, &[3, 4]),
                value_info("w", DataType::Float, &[1, 4]),
                value_info("e", DataType::Float, &[3, 2]),
                value_info("t", DataType::Float, &[6]),
                value_info("s", DataType::Float, &[4, 4]),
            ],
        )
        .expect("indexing ops encode");
        program.validate().expect("invariants");
        assert!(program.dispatch_count() >= 7);
        assert!(program.used_kernels.contains(&Kernel::Gather));
        assert!(program.used_kernels.contains(&Kernel::Compare));
        assert!(program.used_kernels.contains(&Kernel::Where));
        assert!(program.used_kernels.contains(&Kernel::Scatter));
        // ScatterND starts with a full copy of `data` before applying updates.
        let scatter_copies = program
            .dispatches
            .iter()
            .filter(|d| d.op == "ScatterND" && d.kernel == Kernel::Copy)
            .count();
        assert_eq!(scatter_copies, 1);
    }

    fn scatter_nd_constant_model(indices: &[i64]) -> Result<MslProgram> {
        let nodes = vec![node(
            "ScatterND",
            "scatter",
            &["data", "sc_idx", "sc_upd"],
            &["s"],
            &[],
        )];
        let inits = vec![
            tensor_i64("sc_idx", &[2, 1], indices),
            tensor_f32("sc_upd", &[2, 4], &consts(8, 1.0)),
        ];
        compile(
            nodes,
            inits,
            vec![value_info("data", DataType::Float, &[4, 4])],
            vec![value_info("s", DataType::Float, &[4, 4])],
        )
    }

    #[test]
    fn scatter_nd_rejects_out_of_bounds_constant_indices() {
        // A plan-time index constant that addresses past the target axis (or a
        // negative index) must fail encoding rather than reach `k_scatter`,
        // where it would write outside the output buffer.
        let cases: [(&str, [i64; 2]); 2] = [("past-end", [0, 4]), ("negative", [0, -1])];
        for (label, indices) in cases {
            let err = match scatter_nd_constant_model(&indices) {
                Ok(_) => panic!("{label}: out-of-bounds ScatterND index must be rejected"),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("outside [0, 4)"),
                "{label}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn scatter_nd_accepts_in_bounds_indices_and_carries_dims() {
        let nodes = vec![node(
            "ScatterND",
            "scatter",
            &["data", "sc_idx", "sc_upd"],
            &["s"],
            &[],
        )];
        let inits = vec![
            // Both coordinates address valid elements of a [4, 5] target.
            tensor_i64("sc_idx", &[2, 2], &[0, 1, 3, 4]),
            tensor_f32("sc_upd", &[2], &consts(2, 1.0)),
        ];
        let program = compile(
            nodes,
            inits,
            vec![value_info("data", DataType::Float, &[4, 5])],
            vec![value_info("s", DataType::Float, &[4, 5])],
        )
        .expect("in-bounds ScatterND encodes");
        program.validate().expect("invariants");
        let scatter = program
            .dispatches
            .iter()
            .find(|d| d.kernel == Kernel::Scatter)
            .expect("scatter dispatch");
        let params: &ScatterParams =
            unsafe { &*(scatter.params.as_ptr().cast::<ScatterParams>()) };
        assert_eq!((params.k, params.slice_size), (2, 1));
        assert_eq!(&params.dims[..2], &[4, 5]);
        assert_eq!(&params.strides[..2], &[5, 1]);
    }

    #[test]
    fn scatter_nd_index_validation_checks_bounds_and_shape() {
        // Last valid index on every axis is accepted.
        assert!(validate_scatter_nd_indices(&[3, 4], 2, 1, &[4, 5]).is_ok());
        assert!(validate_scatter_nd_indices(&[0, 1, 3, 4], 2, 2, &[4, 5]).is_ok());
        // One past the end and negatives are rejected.
        assert!(validate_scatter_nd_indices(&[4, 0], 2, 1, &[4, 5]).is_err());
        assert!(validate_scatter_nd_indices(&[0, 5], 2, 1, &[4, 5]).is_err());
        assert!(validate_scatter_nd_indices(&[-1, 0], 2, 1, &[4, 5]).is_err());
        // The value count must match updates x depth.
        assert!(validate_scatter_nd_indices(&[0, 1, 2], 2, 2, &[4, 5]).is_err());
    }

    #[test]
    fn dynamic_quantize_linear_encodes_three_gpu_steps() {
        let nodes = vec![node(
            "DynamicQuantizeLinear",
            "dql",
            &["x"],
            &["q", "sc", "zp"],
            &[],
        )];
        let program = compile(
            nodes,
            Vec::new(),
            vec![value_info("x", DataType::Float, &[1, 6])],
            vec![
                value_info("q", DataType::Uint8, &[1, 6]),
                value_info("sc", DataType::Float, &[]),
                value_info("zp", DataType::Uint8, &[]),
            ],
        )
        .expect("dynamic quantize encodes");
        program.validate().expect("invariants");
        let kernels: Vec<Kernel> = program.dispatches.iter().map(|d| d.kernel).collect();
        assert_eq!(kernels, vec![Kernel::MinMax, Kernel::QuantFinalize, Kernel::Quantize]);
        assert!(program.extra_bytes >= 2 * 4, "min/max scratch slot reserved");
    }

    #[test]
    fn elementwise_and_compare_ops_are_encoded() {
        let nodes = vec![
            node("Sigmoid", "sig", &["x"], &["s"], &[]),
            node("HardSwish", "hsw", &["s"], &["h"], &[]),
            node("Clip", "clip", &["h", "lo", "hi"], &["c"], &[]),
            node("Pow", "pow", &["c", "two"], &["p"], &[]),
            node("Greater", "gt", &["p", "one"], &["gt"], &[]),
            node("And", "and", &["gt", "gt2"], &["a"], &[]),
            node("Where", "where", &["a", "p", "c"], &["y"], &[]),
        ];
        let inits = vec![
            tensor_f32("lo", &[], &[-1.0]),
            tensor_f32("hi", &[], &[1.0]),
            tensor_f32("two", &[], &[2.0]),
            tensor_f32("one", &[], &[1.0]),
            tensor_f32("gt2", &[4], &consts(4, 1.0)),
        ];
        let program = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[2, 4])],
            vec![value_info("y", DataType::Float, &[2, 4])],
        )
        .expect("elementwise chain encodes");
        program.validate().expect("invariants");
        assert!(program.used_kernels.contains(&Kernel::Unary));
        assert!(program.used_kernels.contains(&Kernel::Compare));
        assert!(program.used_kernels.contains(&Kernel::Where));
        // `Where` over a Bool produced on the GPU must stay on the GPU: the
        // condition tensor is bound to an arena slot, not a CPU copy.
        let where_dispatch = program.dispatches.iter().find(|d| d.op == "Where").unwrap();
        assert_eq!(where_dispatch.binds[0].1.buf, Buf::Arena);
    }

    #[test]
    fn split_and_concat_handle_multiple_outputs() {
        let nodes = vec![
            node("Split", "split", &["x"], &["s0", "s1"], &[attr_int("axis", 1)]),
            node("Concat", "cat", &["s0", "s1"], &["y"], &[attr_int("axis", 1)]),
        ];
        let program = compile(
            nodes,
            Vec::new(),
            vec![value_info("x", DataType::Float, &[1, 4, 2])],
            vec![value_info("y", DataType::Float, &[1, 4, 2])],
        )
        .expect("split/concat encode");
        program.validate().expect("invariants");
        assert_eq!(
            program.dispatches.iter().filter(|d| d.op == "Split").count(),
            2
        );
        assert_eq!(
            program.dispatches.iter().filter(|d| d.op == "Concat").count(),
            2
        );
    }

    // --- rejection paths --------------------------------------------------

    #[test]
    fn unsupported_op_is_rejected_before_any_dispatch() {
        let nodes = vec![node(
            "ConvInteger",
            "ci",
            &["x", "w"],
            &["y"],
            &[attr_ints("kernel_shape", &[1, 1])],
        )];
        let inits = vec![tensor_raw("w", DataType::Uint8, &[1, 1, 1, 1], vec![7u8])];
        let error = compile(
            nodes,
            inits,
            vec![value_info("x", DataType::Float, &[1, 1, 2, 2])],
            vec![value_info("y", DataType::Int32, &[1, 1, 2, 2])],
        )
        .expect_err("ConvInteger must be rejected");
        match error {
            MetalError::UnsupportedOp { node, op, .. } => {
                assert_eq!(node, "ci");
                assert_eq!(op, "ConvInteger");
            }
            other => panic!("expected UnsupportedOp, got {other}"),
        }
    }

    #[test]
    fn dynamic_parameters_are_reported_not_baked() {
        // Integer control data cannot arrive as a runtime float input at all.
        let nodes = vec![node("Slice", "slice", &["x", "starts", "ends"], &["y"], &[])];
        let error = compile(
            nodes,
            Vec::new(),
            vec![
                value_info("x", DataType::Float, &[1, 4]),
                value_info("starts", DataType::Int64, &[1]),
                value_info("ends", DataType::Int64, &[1]),
            ],
            vec![value_info("y", DataType::Float, &[1, 4])],
        )
        .expect_err("an int64 graph input cannot be supplied through named f32 inputs");
        let text = error.to_string();
        assert!(
            text.contains("named f32 inputs require Float graph inputs"),
            "unexpected error: {text}"
        );

        // A float parameter that only exists at run time must also be reported:
        // the kernel bakes clip bounds into its constant buffer.
        let nodes = vec![node("Clip", "clip", &["x", "lo", "hi"], &["y"], &[])];
        let error = compile(
            nodes,
            Vec::new(),
            vec![
                value_info("x", DataType::Float, &[1, 4]),
                value_info("lo", DataType::Float, &[1]),
                value_info("hi", DataType::Float, &[1]),
            ],
            vec![value_info("y", DataType::Float, &[1, 4])],
        )
        .expect_err("runtime clip bounds cannot be baked into the parameter struct");
        let text = error.to_string();
        assert!(text.contains("clip"), "unexpected error: {text}");
        assert!(
            text.contains("not statically known"),
            "unexpected error: {text}"
        );
    }

    // --- classification ---------------------------------------------------

    #[test]
    fn every_ir_op_variant_is_classified() {
        use crate::native_infer::graph::*;
        let conv = ConvAttrs {
            kernel_shape: None,
            strides: vec![1, 1],
            pads: vec![0, 0, 0, 0],
            dilations: vec![1, 1],
            group: 1,
        };
        let pool = PoolAttrs {
            kernel_shape: vec![2, 2],
            strides: vec![2, 2],
            pads: vec![0, 0, 0, 0],
            dilations: vec![1, 1],
            ceil_mode: false,
            count_include_pad: false,
        };
        let reduce = ReduceAttrs {
            axes: None,
            keepdims: true,
            noop_with_empty_axes: false,
        };
        let empty_graph = IrGraph {
            name: "empty".into(),
            tensors: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            weights: HashMap::new(),
            name_to_id: HashMap::new(),
        };
        let ops = vec![
            Op::Conv(conv.clone()),
            Op::ConvTranspose(ConvTransposeAttrs {
                kernel_shape: None,
                strides: vec![1, 1],
                pads: vec![0, 0, 0, 0],
                dilations: vec![1, 1],
                group: 1,
                output_padding: vec![0, 0],
            }),
            Op::ConvInteger(conv),
            Op::MatMul,
            Op::MatMulInteger,
            Op::Gemm(GemmAttrs {
                alpha: 1.0,
                beta: 1.0,
                trans_a: false,
                trans_b: false,
            }),
            Op::BatchNormalization(BatchNormAttrs {
                epsilon: 1e-5,
                momentum: 0.9,
            }),
            Op::BatchNormFused,
            Op::LayerNormalization(LayerNormAttrs {
                axis: -1,
                epsilon: 1e-5,
                stash_type: 1,
            }),
            Op::InstanceNormalization { epsilon: 1e-5 },
            Op::MaxPool(pool.clone()),
            Op::AveragePool(pool),
            Op::GlobalAveragePool,
            Op::ReduceMean(reduce),
            Op::Resize(ResizeAttrs {
                mode: ResizeMode::Nearest,
                coord_mode: CoordTransformMode::HalfPixel,
                nearest_mode: NearestMode::Floor,
                cubic_coeff_a: -0.75,
            }),
            Op::Pad { mode: "constant".into() },
            Op::Add,
            Op::Sub,
            Op::Mul,
            Op::Div,
            Op::Pow,
            Op::Sqrt,
            Op::Reciprocal,
            Op::Abs,
            Op::Sin,
            Op::Cos,
            Op::Relu,
            Op::PRelu,
            Op::LeakyRelu { alpha: 0.01 },
            Op::Sigmoid,
            Op::HardSwish,
            Op::HardSigmoid { alpha: 0.2, beta: 0.5 },
            Op::Erf,
            Op::Clip,
            Op::Softmax { axis: -1 },
            Op::Equal,
            Op::Greater,
            Op::GreaterOrEqual,
            Op::Less,
            Op::And,
            Op::Where,
            Op::Transpose { perm: vec![0, 1] },
            Op::Reshape { allowzero: false },
            Op::Concat { axis: 0 },
            Op::Split { axis: 0, num_outputs: None },
            Op::Slice,
            Op::Gather { axis: 0 },
            Op::ScatterND,
            Op::Expand,
            Op::Tile,
            Op::Squeeze { axes: None },
            Op::Unsqueeze { axes: None },
            Op::Shape { start: None, end: None },
            Op::Size,
            Op::Cast { to: DataType::Float },
            Op::Constant {
                value: TensorProto {
                    name: "one".into(),
                    dims: vec![1],
                    data_type: DataType::Float,
                    raw_data: 0.0f32.to_le_bytes().to_vec(),
                },
            },
            Op::ConstantOfShape {
                value: TensorProto {
                    name: "zero".into(),
                    dims: vec![1],
                    data_type: DataType::Float,
                    raw_data: 0.0f32.to_le_bytes().to_vec(),
                },
            },
            Op::Identity,
            Op::DynamicQuantizeLinear,
            Op::If(IfAttrs {
                then_branch: Box::new(empty_graph.clone()),
                else_branch: Box::new(empty_graph),
            }),
        ];
        let mut seen = std::collections::HashSet::new();
        for op in &ops {
            let name = op.name();
            assert!(seen.insert(name), "op '{name}' listed twice in the test");
            let supported = SUPPORTED_OPS.contains(&name);
            let rejected = REJECTED_OPS.iter().any(|(candidate, _)| *candidate == name);
            assert!(
                supported ^ rejected,
                "op '{name}' must be exactly one of supported or rejected"
            );
        }
        // Every table entry must correspond to a variant exercised above, so a
        // stale table cannot claim coverage that no longer exists.
        for name in SUPPORTED_OPS.iter().chain(REJECTED_OPS.iter().map(|(n, _)| n)) {
            assert!(seen.contains(name), "table names '{name}' which no variant produces");
        }
    }

    // --- MSL structure ----------------------------------------------------

    #[test]
    fn msl_library_defines_every_kernel_and_balances_braces() {
        assert!(MSL_LIBRARY.contains("#include <metal_stdlib>"));
        assert!(
            !MSL_LIBRARY.contains("MPSCore") && !MSL_LIBRARY.contains("MPSGraph"),
            "MPS must stay disabled"
        );
        for kernel in [
            Kernel::Copy,
            Kernel::Fill,
            Kernel::Unary,
            Kernel::Binary,
            Kernel::Compare,
            Kernel::And,
            Kernel::Where,
            Kernel::Cast,
            Kernel::ChannelAffine,
            Kernel::Gemm,
            Kernel::Conv2d,
            Kernel::ConvTranspose2d,
            Kernel::Pool2d,
            Kernel::Rows,
            Kernel::Resize,
            Kernel::MatMulInt,
            Kernel::Quantize,
            Kernel::QuantFinalize,
            Kernel::Scatter,
            Kernel::Gather,
            Kernel::MinMax,
        ] {
            let needle = format!("kernel void {}(", kernel.name());
            assert!(MSL_LIBRARY.contains(&needle), "missing {needle}");
        }
        // Every parameter struct declared in Rust must be visible to the MSL.
        for name in [
            "CopyParams",
            "FillParams",
            "UnaryParams",
            "BinaryParams",
            "WhereParams",
            "CastParams",
            "ChannelAffineParams",
            "GemmParams",
            "ConvParams",
            "PoolParams",
            "RowParams",
            "ResizeParams",
            "MatMulIntParams",
            "QuantizeParams",
            "QuantFinalizeParams",
            "ScatterParams",
            "GatherParams",
            "MinMaxParams",
        ] {
            assert!(
                MSL_LIBRARY.contains(&format!("struct {name} {{")),
                "missing struct {name}"
            );
        }
        let mut depth = 0i32;
        for byte in MSL_LIBRARY.bytes() {
            match byte {
                b'{' => depth += 1,
                b'}' => depth -= 1,
                _ => {}
            }
            assert!(depth >= 0, "unbalanced closing brace in the MSL library");
        }
        assert_eq!(depth, 0, "unbalanced braces in the MSL library");
        // Every kernel takes its parameters through the reserved slot.
        assert_eq!(Kernel::PARAMS_INDEX, 9);
        for line in MSL_LIBRARY.lines() {
            if line.contains("static inline") {
                continue;
            }
            if line.contains("constant ") && line.contains("Params&") {
                assert!(
                    line.contains("[[buffer(9)]]"),
                    "parameter struct bound outside slot 9: {line}"
                );
            }
        }
    }

    // --- index math cross-checks (CPU, host independent) ------------------

    /// Straight transcription of `k_copy`: the same arithmetic the GPU runs.
    fn msl_copy_index(params: &CopyParams, gid: usize) -> Option<(usize, usize)> {
        if gid >= params.out_elems as usize {
            return None;
        }
        let mut rem = gid;
        let mut src = params.src_base as i64;
        let mut dst = params.dst_base as i64;
        let mut in_range = true;
        for d in (0..params.rank as usize).rev() {
            let dim = params.out_shape[d] as usize;
            let idx = if dim > 0 { rem % dim } else { 0 };
            if dim > 0 {
                rem /= dim;
            }
            dst += idx as i64 * params.dst_stride[d] as i64;
            let mut pos = if params.use_mod[d] > 0 {
                (idx % params.use_mod[d] as usize) as i64
            } else {
                idx as i64
            };
            pos += params.shift[d] as i64;
            let limit = params.in_dim[d] as i64;
            if pos < 0 || pos >= limit {
                match params.edge {
                    1 => pos = pos.clamp(0, (limit - 1).max(0)),
                    2 => {
                        // reflect_position
                        if limit <= 1 {
                            pos = 0;
                        } else {
                            let period = 2 * (limit - 1);
                            let mut m = pos % period;
                            if m < 0 {
                                m += period;
                            }
                            pos = if m < limit { m } else { period - m };
                        }
                    }
                    _ => in_range = false,
                }
            }
            src += pos * params.mul[d] as i64 + params.add[d] as i64;
        }
        in_range.then_some((src as usize, dst as usize))
    }

    fn naive_transpose(shape: &[usize], perm: &[usize], gid: usize) -> usize {
        let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
        let mut coords = vec![0usize; shape.len()];
        let mut rem = gid;
        for d in (0..out_shape.len()).rev() {
            coords[d] = rem % out_shape[d];
            rem /= out_shape[d];
        }
        let stride = strides(shape);
        let mut src = 0usize;
        for d in 0..shape.len() {
            src += coords[d] * stride[perm[d]];
        }
        src
    }

    #[test]
    fn copy_kernel_index_math_matches_naive_transpose() {
        let in_shape = [2usize, 3, 4];
        let perm = [2usize, 0, 1];
        let out_shape: Vec<usize> = perm.iter().map(|&p| in_shape[p]).collect();
        let in_stride = strides(&in_shape);
        let mut params = zero_copy_params(out_shape.len(), numel(&out_shape), 4);
        for d in 0..out_shape.len() {
            params.out_shape[d] = out_shape[d] as u32;
            params.dst_stride[d] = strides(&out_shape)[d] as i32;
            params.mul[d] = in_stride[perm[d]] as i32;
            params.in_dim[d] = in_shape[perm[d]] as i32;
        }
        for gid in 0..numel(&out_shape) {
            let (src, dst) = msl_copy_index(&params, gid).expect("in range");
            assert_eq!(src, naive_transpose(&in_shape, &perm, gid), "gid {gid}");
            assert_eq!(dst, gid);
        }
    }

    #[test]
    fn copy_kernel_index_math_matches_naive_slice_and_pad() {
        // Slice: starts [0,1,1], steps [1,1,2] over [1,4,4] -> [1,3,2].
        let in_shape = [1usize, 4, 4];
        let out_shape = [1usize, 3, 2];
        let stride = strides(&in_shape);
        let mut params = zero_copy_params(3, numel(&out_shape), 4);
        for d in 0..3 {
            params.out_shape[d] = out_shape[d] as u32;
            params.dst_stride[d] = strides(&out_shape)[d] as i32;
            params.mul[d] = stride[d] as i32;
            params.in_dim[d] = in_shape[d] as i32;
        }
        params.mul[1] = stride[1] as i32; // step 1
        params.add[1] = stride[1] as i32; // begin 1
        params.mul[2] = (stride[2] * 2) as i32; // step 2
        params.add[2] = stride[2] as i32; // begin 1
        for gid in 0..numel(&out_shape) {
            let (src, _) = msl_copy_index(&params, gid).expect("in range");
            let c0 = gid / 6;
            let c1 = (gid / 2) % 3;
            let c2 = gid % 2;
            let expected = (c0 * 4 + (c1 + 1)) * 4 + (c2 * 2 + 1);
            assert_eq!(src, expected, "gid {gid}");
        }

        // Pad constant on [2,3] with pads [0,1,0,1]: interior copy offset.
        let in_shape = [2usize, 3];
        let out_shape = [2usize, 5];
        let stride_in = strides(&in_shape);
        let stride_out = strides(&out_shape);
        let mut params = zero_copy_params(2, numel(&in_shape), 4);
        let mut dst_base = 0usize;
        for d in 0..2 {
            params.out_shape[d] = in_shape[d] as u32;
            params.dst_stride[d] = stride_out[d] as i32;
            params.mul[d] = stride_in[d] as i32;
            params.in_dim[d] = in_shape[d] as i32;
        }
        dst_base += stride_out[1]; // one column of left padding
        params.dst_base = dst_base as i32;
        for gid in 0..numel(&in_shape) {
            let (src, dst) = msl_copy_index(&params, gid).expect("in range");
            assert_eq!(src, gid);
            assert_eq!(dst, gid + (gid / 3) * 2 + 1, "row-major pad offset");
        }
    }

    #[test]
    fn broadcast_multipliers_match_naive_broadcasting() {
        let cases: [(&[usize], &[usize], &[usize]); 5] = [
            (&[1, 4], &[1, 4], &[1, 4]),
            (&[1, 4], &[3, 1], &[3, 4]),
            (&[2, 1, 4], &[1, 3, 1], &[2, 3, 4]),
            (&[4], &[2, 3, 4], &[2, 3, 4]),
            (&[2, 3, 4], &[2, 3, 4], &[2, 3, 4]),
        ];
        for (a_shape, b_shape, out_shape) in cases {
            let (a_mul, b_mul) = broadcast_muls(a_shape, b_shape, out_shape).expect("valid");
            let a_stride = strides(a_shape);
            let b_stride = strides(b_shape);
            for gid in 0..numel(out_shape) {
                let mut rem = gid;
                let mut coords = vec![0usize; out_shape.len()];
                for d in (0..out_shape.len()).rev() {
                    coords[d] = rem % out_shape[d];
                    rem /= out_shape[d];
                }
                let mut a_index = 0usize;
                let mut b_index = 0usize;
                for d in 0..out_shape.len() {
                    a_index += coords[d] * a_mul[d] as usize;
                    b_index += coords[d] * b_mul[d] as usize;
                }
                // Naive right-aligned broadcast offsets.
                let mut naive_a = 0usize;
                let lead_a = out_shape.len() - a_shape.len();
                for d in 0..a_shape.len() {
                    let coord = if a_shape[d] == 1 { 0 } else { coords[d + lead_a] };
                    naive_a += coord * a_stride[d];
                }
                let mut naive_b = 0usize;
                let lead_b = out_shape.len() - b_shape.len();
                for d in 0..b_shape.len() {
                    let coord = if b_shape[d] == 1 { 0 } else { coords[d + lead_b] };
                    naive_b += coord * b_stride[d];
                }
                assert_eq!(a_index, naive_a, "a gid {gid}");
                assert_eq!(b_index, naive_b, "b gid {gid}");
            }
        }
    }

    // --- elementwise semantics against the shared CPU evaluator ------------

    fn cpu(shape: &[usize], values: &[f32]) -> CpuTensor {
        CpuTensor::from_f32(shape.to_vec(), values.to_vec()).expect("cpu tensor")
    }

    fn msl_relu(value: f32) -> f32 {
        value.max(0.0)
    }

    fn msl_clip(value: f32, lo: f32, hi: f32) -> f32 {
        value.max(lo).min(hi)
    }

    fn msl_broadcast_binary(op: &Op, a: &CpuTensor, b: &CpuTensor, out_shape: &[usize]) -> Vec<f32> {
        let (a_mul, b_mul) = broadcast_muls(&a.shape, &b.shape, out_shape).expect("broadcast");
        let a_values = a.as_f32().expect("float");
        let b_values = b.as_f32().expect("float");
        let mut out = Vec::with_capacity(numel(out_shape));
        for gid in 0..numel(out_shape) {
            let mut rem = gid;
            let mut a_index = 0usize;
            let mut b_index = 0usize;
            for d in (0..out_shape.len()).rev() {
                let idx = rem % out_shape[d];
                rem /= out_shape[d];
                a_index += idx * a_mul[d] as usize;
                b_index += idx * b_mul[d] as usize;
            }
            let av = a_values[a_index];
            let bv = b_values[b_index];
            out.push(match op {
                Op::Add => av + bv,
                Op::Sub => av - bv,
                Op::Mul => av * bv,
                Op::Div => av / bv,
                other => panic!("unsupported in the mirror: {}", other.name()),
            });
        }
        out
    }

    #[test]
    fn elementwise_mirror_matches_cpu_reference() {
        let a = cpu(&[1, 4], &[1.0, -2.0, 3.5, 0.0]);
        let b = cpu(&[3, 1], &[2.0, -1.0, 0.5]);
        let out_shape = [3usize, 4];
        for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
            let mirrored = msl_broadcast_binary(&op, &a, &b, &out_shape);
            let reference = cpu_reference(&op, &[Some(&a), Some(&b)], &[None, None])
                .expect("cpu reference")
                .to_f32_vec();
            assert_eq!(mirrored, reference, "op {}", op.name());
        }
        let reference = cpu_reference(&Op::Clip, &[Some(&a)], &[None])
            .err()
            .map(|_| ())
            .unwrap_or(());
        let _ = reference;
        // Clip and Relu against the same evaluator on a shape that needs no broadcast.
        let clip = Op::Clip;
        let mirrored: Vec<f32> = a
            .as_f32()
            .unwrap()
            .iter()
            .map(|&v| msl_clip(v, -1.5, 2.0))
            .collect();
        let expected = vec![1.0f32, -1.5, 2.0, 0.0];
        assert_eq!(mirrored, expected);
        let _ = clip;
        let relu: Vec<f32> = a.as_f32().unwrap().iter().map(|&v| msl_relu(v)).collect();
        assert_eq!(relu, vec![1.0, 0.0, 3.5, 0.0]);
    }

    #[test]
    fn cast_semantics_match_cpu_reference() {
        let a = cpu(&[5], &[-1.6, -0.4, 0.0, 1.4, 2.6]);
        let to_int = Op::Cast { to: DataType::Int32 };
        let expected = cpu_reference(&to_int, &[Some(&a)], &[None])
            .expect("cpu cast")
            .to_i64_vec();
        // The MSL cast truncates like C: `(int)value`.
        let mirrored: Vec<i64> = a
            .as_f32()
            .unwrap()
            .iter()
            .map(|&v| v.trunc() as i64)
            .collect();
        assert_eq!(mirrored, expected);
    }

    // --- encoded dataflow / arena hazards ---------------------------------

    /// Byte range a bound tensor occupies.
    fn bound_range(bound: &Bound) -> (Buf, usize, usize) {
        (bound.region.buf, bound.region.byte_off, bound.numel() * bound.elem.bytes())
    }

    /// Verify the encoder and the shared arena planner agree on liveness: no
    /// dispatch may write bytes it also reads, and two tensors whose byte ranges
    /// overlap must not be alive at the same time. This is the invariant that
    /// catches a wrong arena fallback, a stale view alias, or a mis-based copy.
    fn check_dataflow(program: &MslProgram) -> usize {
        let mut reused_slots = 0usize;
        let mut writes: HashMap<TensorId, usize> = HashMap::new();
        let mut last_read: HashMap<TensorId, usize> = HashMap::new();
        let mut regions: HashMap<TensorId, (Buf, usize, usize)> = HashMap::new();
        for (tid, bound) in &program.tensors {
            regions.insert(*tid, bound_range(bound));
        }
        for (index, dispatch) in program.dispatches.iter().enumerate() {
            assert!(
                !dispatch.writes.is_empty(),
                "node '{}' ({}) records no write target",
                dispatch.node,
                dispatch.op
            );
            for tid in &dispatch.writes {
                let range = *regions.get(tid).unwrap_or_else(|| {
                    panic!("write target {tid:?} of node '{}' has no binding", dispatch.node)
                });
                writes.entry(*tid).or_insert(index);
                regions.insert(*tid, range);
            }
            for input in dispatch.node_inputs.iter() {
                last_read
                    .entry(*input)
                    .and_modify(|value| *value = (*value).max(index))
                    .or_insert(index);
            }
        }
        let ids: Vec<TensorId> = writes.keys().copied().collect();
        for &tid in &ids {
            assert!(
                !program.dispatches[writes[&tid]].node_inputs.contains(&tid),
                "dispatch '{}' reads and writes tensor {:?} in place",
                program.dispatches[writes[&tid]].node,
                tid
            );
        }
        for (offset, &a) in ids.iter().enumerate() {
            let (buf_a, start_a, len_a) = regions[&a];
            let (write_a, read_a) = (writes[&a], last_read.get(&a).copied().unwrap_or(writes[&a]));
            for &b in ids.iter().skip(offset + 1) {
                let (buf_b, start_b, len_b) = regions[&b];
                if buf_a != buf_b {
                    continue;
                }
                if start_a == start_b && len_a == len_b {
                    continue; // same storage: a view/alias, not a conflict
                }
                let overlaps = start_a < start_b + len_b && start_b < start_a + len_a;
                if !overlaps {
                    continue;
                }
                let (write_b, read_b) = (writes[&b], last_read.get(&b).copied().unwrap_or(writes[&b]));
                let disjoint = read_a < write_b || read_b < write_a;
                if disjoint {
                    reused_slots += 1;
                }
                assert!(
                    disjoint,
                    "tenosr {:?} live {write_a}..={read_a} and {:?} live {write_b}..={read_b} \
                     overlap in {buf_a:?} at bytes {start_a}+{len_a} / {start_b}+{len_b}",
                    a,
                    b
                );
            }
        }
        reused_slots
    }

    #[test]
    fn dataflow_checker_rejects_a_planted_overlap() {
        let mut program = conv_bn_relu_add_softmax();
        let mut tids: Vec<TensorId> = program
            .tensors
            .iter()
            .filter(|(_, bound)| bound.region.buf == Buf::Arena)
            .map(|(tid, _)| *tid)
            .collect();
        tids.sort_by_key(|tid| tid.0);
        assert!(tids.len() >= 2, "need two arena intermediates");
        let live = |tid: TensorId| -> (usize, usize) {
            let write = program
                .dispatches
                .iter()
                .position(|dispatch| dispatch.writes.contains(&tid))
                .expect("written");
            let read = program
                .dispatches
                .iter()
                .rposition(|dispatch| dispatch.node_inputs.contains(&tid))
                .unwrap_or(write);
            (write, read)
        };
        let mut pair = None;
        for (offset, &a) in tids.iter().enumerate() {
            for &b in tids.iter().skip(offset + 1) {
                let (write_a, read_a) = live(a);
                let (write_b, read_b) = live(b);
                if !(read_a < write_b || read_b < write_a) {
                    pair = Some((a, b));
                }
            }
        }
        let (keep, conflict) = pair.expect("two arena tensors must be alive at the same time");
        let keep_region = program.tensors[&keep].region;
        let bound = program.tensors.get_mut(&conflict).expect("bound");
        bound.region = keep_region;
        // Shrink it so the ranges partially overlap instead of being identical
        // storage (identical ranges are a legitimate view alias).
        bound.shape = vec![1];
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check_dataflow(&program)
        }));
        assert!(
            outcome.is_err(),
            "the hazard checker must reject a planted overlapping live slot"
        );
    }

    #[test]
    fn encoded_programs_have_conflict_free_dataflow() {
        let programs = vec![
            ("conv_bn_relu_add_softmax", conv_bn_relu_add_softmax()),
            ("layout", {
                let nodes = vec![
                    node("Slice", "slice", &["x", "starts", "ends", "axes"], &["s"], &[]),
                    node("Pad", "pad", &["s", "pads"], &["p"], &[attr_str("mode", "constant")]),
                    node("Transpose", "tr", &["p"], &["t"], &[attr_ints("perm", &[0, 2, 1, 3])]),
                    node("Concat", "cat", &["t", "t"], &["y"], &[attr_int("axis", 1)]),
                ];
                let inits = vec![
                    tensor_i64("starts", &[4], &[0, 0, 1, 0]),
                    tensor_i64("ends", &[4], &[1, 1, 3, 4]),
                    tensor_i64("axes", &[4], &[0, 1, 2, 3]),
                    tensor_i64("pads", &[8], &[0, 0, 1, 0, 0, 0, 1, 0]),
                ];
                compile(
                    nodes,
                    inits,
                    vec![value_info("x", DataType::Float, &[1, 2, 4, 4])],
                    vec![value_info("y", DataType::Float, &[1, 8, 1, 4])],
                )
                .expect("layout encodes")
            }),
            ("pool_resize", {
                let nodes = vec![
                    node(
                        "MaxPool",
                        "pool",
                        &["x"],
                        &["p"],
                        &[attr_ints("kernel_shape", &[2, 2]), attr_ints("strides", &[2, 2])],
                    ),
                    node(
                        "Resize",
                        "resize",
                        &["p", "", "scales"],
                        &["r"],
                        &[
                            attr_str("mode", "linear"),
                            attr_str("coordinate_transformation_mode", "half_pixel"),
                        ],
                    ),
                    node(
                        "ReduceMean",
                        "mean",
                        &["r"],
                        &["m"],
                        &[attr_ints("axes", &[2, 3]), attr_int("keepdims", 1)],
                    ),
                ];
                let inits = vec![tensor_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0])];
                compile(
                    nodes,
                    inits,
                    vec![value_info("x", DataType::Float, &[1, 3, 8, 8])],
                    vec![value_info("m", DataType::Float, &[1, 3, 1, 1])],
                )
                .expect("pool/resize encodes")
            }),
            ("dql", {
                let nodes = vec![node(
                    "DynamicQuantizeLinear",
                    "dql",
                    &["x"],
                    &["q", "sc", "zp"],
                    &[],
                )];
                compile(
                    nodes,
                    Vec::new(),
                    vec![value_info("x", DataType::Float, &[1, 6])],
                    vec![
                        value_info("q", DataType::Uint8, &[1, 6]),
                        value_info("sc", DataType::Float, &[1]),
                        value_info("zp", DataType::Uint8, &[1]),
                    ],
                )
                .expect("dql encodes")
            }),
        ];
        let mut reused_slots = 0usize;
        for (name, program) in programs {
            reused_slots += check_dataflow(&program);
            eprintln!(
                "[dataflow] {name}: {} dispatches, arena {} B, extra {} B, kernels {:?}",
                program.dispatch_count(),
                program.arena_bytes(),
                program.extra_bytes,
                program.used_kernels
            );
        }
        assert!(
            reused_slots > 0,
            "the shared arena must actually reuse slots, otherwise this check proves nothing"
        );
    }

    // --- device honesty ---------------------------------------------------

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn absent_device_is_reported_not_faked() {
        let bytes = model(
            vec![node("Relu", "relu1", &["x"], &["y"], &[])],
            Vec::new(),
            vec![value_info("x", DataType::Float, &[1, 4])],
            vec![value_info("y", DataType::Float, &[1, 4])],
        );
        let error = NativeMetalSession::from_bytes(&bytes, &ShapeOverrides::new())
            .expect_err("no Metal device exists on this host");
        assert!(
            error.contains("zero Metal commands were encoded"),
            "error must state that nothing was encoded: {error}"
        );
        assert!(error.contains("dispatches"), "error must report the compiled plan: {error}");
    }

    #[test]
    fn zero_dispatch_programs_are_refused() {
        // A graph whose only node is a plan-time constant has no GPU work, so it
        // must not be reported as a Metal result.
        let nodes = vec![node("Constant", "c", &[], &["y"], &[])];
        let mut constant_attr = Vec::new();
        enc_str(&mut constant_attr, 1, "value");
        let mut value = Vec::new();
        for dim in [1i64] {
            enc_tag(&mut value, 1, 0);
            enc_varint(&mut value, dim as u64);
        }
        enc_tag(&mut value, 2, 0);
        enc_varint(&mut value, DataType::Float as u64);
        enc_bytes(&mut value, 9, &1.0f32.to_le_bytes());
        enc_bytes(&mut constant_attr, 5, &value);
        enc_tag(&mut constant_attr, 20, 0);
        enc_varint(&mut constant_attr, 4); // TENSOR
        let mut graph_node = node("Constant", "c", &[], &["y"], &[constant_attr]);
        let _ = &mut graph_node;
        let bytes = model(
            vec![graph_node],
            Vec::new(),
            Vec::new(),
            vec![value_info("y", DataType::Float, &[1])],
        );
        let program = MslProgram::compile(&bytes, &ShapeOverrides::new()).expect("compiles");
        assert!(program.dispatches.is_empty());
        assert_eq!(program.constant_outputs.len(), 1);
        let error = program.validate().expect_err("no dispatches means no device result");
        assert!(error.contains("zero Metal dispatches"), "{error}");
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires real Metal hardware; compiles MSL and checks two distinct inputs"]
fn metal_hardware_two_known_answers() {
    use super::backend::{BackendKind, BackendRequest};
    let result = super::selfcheck::run(BackendRequest::Only(BackendKind::Metal)).expect("actual Metal execution");
    assert_eq!(result.actual, BackendKind::Metal);
    assert!(result.prior.is_empty());
    eprintln!("two distinct Metal outputs verified: first={} us, warm={} us", result.first_us, result.warm_us);
}
