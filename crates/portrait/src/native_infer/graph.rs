//! Strongly-typed IR graph, static topology validation, and shape inference.
//!
//! Covers all 59 distinct ONNX operators discovered in the Aurora Studio model
//! inventory (58 main-graph ops + `Abs` inside `If` subgraphs).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use crate::native_infer::onnx_proto::{
    DataType, DimSpec, GraphProto, ModelProto, NodeProto, TensorProto,
};

/// Dense index identifying a tensor in [`IrGraph::tensors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TensorId(pub usize);

/// Dense index identifying a node in [`IrGraph::nodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    DuplicateTensorName(String),
    UnknownTensor(String),
    TopologicalViolation { node: String, input: String },
    UnsupportedOp { op_type: String, node: String },
    MissingAttribute { op_type: String, attr: &'static str },
    InvalidAttribute { op_type: String, detail: String },
    ShapeInferenceFailed { node: String, detail: String },
    /// A caller-supplied runtime shape does not describe a graph input.
    InvalidInputShape { input: String, detail: String },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTensorName(n) => write!(f, "duplicate SSA tensor name: {n}"),
            Self::UnknownTensor(n) => write!(f, "unknown tensor referenced in graph: {n}"),
            Self::TopologicalViolation { node, input } => {
                write!(f, "topological violation at node '{node}': input '{input}' not yet defined")
            }
            Self::UnsupportedOp { op_type, node } => {
                write!(f, "unsupported ONNX op '{op_type}' at node '{node}'")
            }
            Self::MissingAttribute { op_type, attr } => {
                write!(f, "missing required attribute '{attr}' for op '{op_type}'")
            }
            Self::InvalidAttribute { op_type, detail } => {
                write!(f, "invalid attribute for op '{op_type}': {detail}")
            }
            Self::ShapeInferenceFailed { node, detail } => {
                write!(f, "shape inference failed at node '{node}': {detail}")
            }
            Self::InvalidInputShape { input, detail } => {
                write!(f, "invalid runtime shape for input '{input}': {detail}")
            }
        }
    }
}

impl std::error::Error for GraphError {}

// ---------------------------------------------------------------------------
// Strongly-typed operator attributes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvAttrs {
    pub kernel_shape: Option<Vec<usize>>,
    pub strides: Vec<usize>,
    pub pads: Vec<usize>,
    pub dilations: Vec<usize>,
    pub group: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvTransposeAttrs {
    pub kernel_shape: Option<Vec<usize>>,
    pub strides: Vec<usize>,
    pub pads: Vec<usize>,
    pub dilations: Vec<usize>,
    pub group: usize,
    pub output_padding: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolAttrs {
    pub kernel_shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub pads: Vec<usize>,
    pub dilations: Vec<usize>,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeMode {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordTransformMode {
    HalfPixel,
    Asymmetric,
    AlignCorners,
    TfHalfPixelForNn,
    PytorchHalfPixel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NearestMode {
    Floor,
    RoundPreferFloor,
    RoundPreferCeil,
    Ceil,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResizeAttrs {
    pub mode: ResizeMode,
    pub coord_mode: CoordTransformMode,
    pub nearest_mode: NearestMode,
    pub cubic_coeff_a: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BatchNormAttrs {
    pub epsilon: f32,
    pub momentum: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerNormAttrs {
    pub axis: i64,
    pub epsilon: f32,
    pub stash_type: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GemmAttrs {
    pub alpha: f32,
    pub beta: f32,
    pub trans_a: bool,
    pub trans_b: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReduceAttrs {
    pub axes: Option<Vec<i64>>,
    pub keepdims: bool,
    pub noop_with_empty_axes: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IfAttrs {
    pub then_branch: Box<IrGraph>,
    pub else_branch: Box<IrGraph>,
}

/// Complete strongly-typed operator set covering all 59 audited ONNX ops
/// plus internal fused ops produced by optimization passes.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    // Convolution & Matrix Multiplication
    Conv(ConvAttrs),
    ConvTranspose(ConvTransposeAttrs),
    ConvInteger(ConvAttrs),
    MatMul,
    MatMulInteger,
    Gemm(GemmAttrs),

    // Normalization
    BatchNormalization(BatchNormAttrs),
    /// Standalone BN after static pre-fusion into `(scale_eff, bias_eff)`.
    BatchNormFused,
    LayerNormalization(LayerNormAttrs),
    InstanceNormalization { epsilon: f32 },

    // Pooling & Reduction
    MaxPool(PoolAttrs),
    AveragePool(PoolAttrs),
    GlobalAveragePool,
    ReduceMean(ReduceAttrs),
    ReduceSum(ReduceAttrs),
    ReduceMax(ReduceAttrs),

    // Spatial / Resize / Pad
    Resize(ResizeAttrs),
    Pad { mode: String },

    // Elementwise Arithmetic & Math
    Add,
    Sub,
    Mul,
    Div,
    Mod { fmod: bool },
    Pow,
    Sqrt,
    Reciprocal,
    Abs,
    Sin,
    Cos,

    // Activations
    Relu,
    PRelu,
    LeakyRelu { alpha: f32 },
    Sigmoid,
    HardSwish,
    HardSigmoid { alpha: f32, beta: f32 },
    Erf,
    /// Exact-erf `0.5 * x * (1 + erf(x / sqrt 2))`, produced by
    /// [`crate::native_infer::fuse`] from the expanded ONNX decomposition.
    /// Executed as `UnaryOp::Gelu` (kernel id 3) in `infer_elem_norm.cu`.
    Gelu,
    /// `x * sigmoid(x)`, produced by [`crate::native_infer::fuse`] from
    /// `Sigmoid` + `Mul`. Executed as `UnaryOp::SiLU` (kernel id 2).
    SiLU,
    Clip,
    Softmax { axis: i64 },

    // Comparisons & Logic
    Equal,
    Greater,
    GreaterOrEqual,
    Less,
    And,
    Where,

    // Shape, Layout & Indexing
    Transpose { perm: Vec<usize> },
    Reshape { allowzero: bool },
    Concat { axis: i64 },
    Split { axis: i64, num_outputs: Option<usize> },
    Slice,
    Gather { axis: i64 },
    ScatterND,
    Expand,
    Tile,
    Squeeze { axes: Option<Vec<i64>> },
    Unsqueeze { axes: Option<Vec<i64>> },
    Shape { start: Option<i64>, end: Option<i64> },
    Size,
    Cast { to: DataType },

    // Constants, Quantization & Control Flow
    Constant { value: TensorProto },
    ConstantOfShape { value: TensorProto },
    Identity,
    DynamicQuantizeLinear,
    If(IfAttrs),
}

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Conv(_) => "Conv",
            Self::ConvTranspose(_) => "ConvTranspose",
            Self::ConvInteger(_) => "ConvInteger",
            Self::MatMul => "MatMul",
            Self::MatMulInteger => "MatMulInteger",
            Self::Gemm(_) => "Gemm",
            Self::BatchNormalization(_) => "BatchNormalization",
            Self::BatchNormFused => "BatchNormFused",
            Self::LayerNormalization(_) => "LayerNormalization",
            Self::InstanceNormalization { .. } => "InstanceNormalization",
            Self::MaxPool(_) => "MaxPool",
            Self::AveragePool(_) => "AveragePool",
            Self::GlobalAveragePool => "GlobalAveragePool",
            Self::ReduceMean(_) => "ReduceMean",
            Self::ReduceSum(_) => "ReduceSum",
            Self::ReduceMax(_) => "ReduceMax",
            Self::Resize(_) => "Resize",
            Self::Pad { .. } => "Pad",
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Mul => "Mul",
            Self::Div => "Div",
            Self::Mod { .. } => "Mod",
            Self::Pow => "Pow",
            Self::Sqrt => "Sqrt",
            Self::Reciprocal => "Reciprocal",
            Self::Abs => "Abs",
            Self::Sin => "Sin",
            Self::Cos => "Cos",
            Self::Relu => "Relu",
            Self::PRelu => "PRelu",
            Self::LeakyRelu { .. } => "LeakyRelu",
            Self::Sigmoid => "Sigmoid",
            Self::HardSwish => "HardSwish",
            Self::HardSigmoid { .. } => "HardSigmoid",
            Self::Gelu => "Gelu",
            Self::SiLU => "SiLU",
            Self::Erf => "Erf",
            Self::Clip => "Clip",
            Self::Softmax { .. } => "Softmax",
            Self::Equal => "Equal",
            Self::Greater => "Greater",
            Self::GreaterOrEqual => "GreaterOrEqual",
            Self::Less => "Less",
            Self::And => "And",
            Self::Where => "Where",
            Self::Transpose { .. } => "Transpose",
            Self::Reshape { .. } => "Reshape",
            Self::Concat { .. } => "Concat",
            Self::Split { .. } => "Split",
            Self::Slice => "Slice",
            Self::Gather { .. } => "Gather",
            Self::ScatterND => "ScatterND",
            Self::Expand => "Expand",
            Self::Tile => "Tile",
            Self::Squeeze { .. } => "Squeeze",
            Self::Unsqueeze { .. } => "Unsqueeze",
            Self::Shape { .. } => "Shape",
            Self::Size => "Size",
            Self::Cast { .. } => "Cast",
            Self::Constant { .. } => "Constant",
            Self::ConstantOfShape { .. } => "ConstantOfShape",
            Self::Identity => "Identity",
            Self::DynamicQuantizeLinear => "DynamicQuantizeLinear",
            Self::If(_) => "If",
        }
    }

    /// `true` for the operators the CPU shape/parameter evaluator is allowed to
    /// run.
    ///
    /// This is the *op-level* capability, not a proof that a particular node is
    /// metadata: whether a node may be evaluated on the CPU is decided per node
    /// by [`IrGraph::execution_partition`], because `Add` on two size vectors is
    /// shape metadata while `Add` on two activation tensors is real tensor math.
    /// [`crate::native_infer::cpu_shape_eval::is_cpu_shape_op`] delegates here so
    /// there is exactly one list.
    pub fn is_shape_metadata_op(&self) -> bool {
        matches!(
            self,
            Op::Shape { .. }
                | Op::Size
                | Op::Constant { .. }
                | Op::ConstantOfShape { .. }
                | Op::Gather { .. }
                | Op::Slice
                | Op::Concat { .. }
                | Op::Unsqueeze { .. }
                | Op::Squeeze { .. }
                | Op::Reshape { .. }
                | Op::Expand
                | Op::Tile
                | Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Div
                | Op::Mod { .. }
                | Op::Equal
                | Op::Less
                | Op::Greater
                | Op::GreaterOrEqual
                | Op::And
                | Op::Where
                | Op::Cast { .. }
                | Op::Identity
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub id: TensorId,
    pub name: String,
    pub dtype: DataType,
    /// `None` means unknown/dynamic dimension; `Some(v)` means statically known.
    pub shape: Option<Vec<Option<usize>>>,
    pub is_weight: bool,
    pub is_graph_input: bool,
    pub is_graph_output: bool,
}

impl TensorInfo {
    /// Returns concrete shape if all dimensions are statically known.
    pub fn static_shape(&self) -> Option<Vec<usize>> {
        let dims = self.shape.as_ref()?;
        dims.iter().copied().collect()
    }

    /// Total byte size if both `dtype` and all dimensions are statically known.
    pub fn static_byte_size(&self) -> Option<usize> {
        let elem_bytes = self.dtype.byte_size()?;
        let shape = self.static_shape()?;
        let elems = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
        elems.checked_mul(elem_bytes)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IrNode {
    pub id: NodeId,
    pub name: String,
    pub op: Op,
    /// `None` represents an omitted optional ONNX input (`""`).
    pub inputs: Vec<Option<TensorId>>,
    pub outputs: Vec<Option<TensorId>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IrGraph {
    pub name: String,
    pub tensors: Vec<TensorInfo>,
    pub nodes: Vec<IrNode>,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub weights: HashMap<TensorId, TensorProto>,
    pub name_to_id: HashMap<String, TensorId>,
}

// ---------------------------------------------------------------------------
// Execution partition: shape metadata vs. real tensor math
// ---------------------------------------------------------------------------

/// What the CPU is allowed to compute for one node.
///
/// The distinction is load-bearing, not cosmetic. Evaluating `Shape -> Gather ->
/// Concat` on the host yields *shape metadata*: integers that describe the
/// tensor, never tensor elements. Evaluating `Conv` or `Relu` on the host yields
/// actual model activations, and doing that would be a CPU fallback masquerading
/// as GPU inference. [`IrGraph::execution_partition`] therefore marks every node
/// it can evaluate on the host as [`Self::ShapeMetadataOnly`] and everything else
/// as [`Self::Device`], and the session refuses to treat a metadata node's output
/// as a device tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodePartition {
    /// Pure shape/parameter metadata, evaluated on the CPU
    /// ([`crate::native_infer::cpu_shape_eval::CpuShapeEvaluator`]). No model
    /// tensor elements are computed here; results are integer/boolean shape
    /// values or copies of constants.
    ShapeMetadataOnly,
    /// Real tensor math. Must run on the GPU (CUDA) — never silently on the CPU.
    Device,
}

impl NodePartition {
    pub fn is_shape_metadata(self) -> bool {
        self == Self::ShapeMetadataOnly
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ShapeMetadataOnly => "ShapeMetadataOnly",
            Self::Device => "Device",
        }
    }
}

/// Result of [`IrGraph::execution_partition`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPartition {
    /// One entry per node in `IrGraph::nodes`, in node order.
    pub nodes: Vec<NodePartition>,
    /// Every size/shape value in the graph: the outputs of metadata nodes plus
    /// the integer-like and scalar initializers that seed them. A tensor here
    /// carries no model pixels.
    pub metadata_tensors: HashSet<TensorId>,
    /// Device-op nodes whose output shape is still dynamic. These are the nodes
    /// that force a per-run allocation, and the ones a strict
    /// [`crate::native_infer::arena::replan_for_runtime_shapes`] refuses.
    pub dynamic_device_nodes: Vec<NodeId>,
}

impl ExecutionPartition {
    pub fn metadata_node_count(&self) -> usize {
        self.nodes.iter().filter(|p| p.is_shape_metadata()).count()
    }

    pub fn device_node_count(&self) -> usize {
        self.nodes.len() - self.metadata_node_count()
    }

    pub fn is_metadata_tensor(&self, id: TensorId) -> bool {
        self.metadata_tensors.contains(&id)
    }
}

// ---------------------------------------------------------------------------
// Dynamic-shape operator coverage (C06)
// ---------------------------------------------------------------------------

/// How a dynamic-shape model's operator is expected to be executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpCoverage {
    /// Real tensor math on the GPU. Required for every activation op of a
    /// dynamic-shape model such as `subjectMasking.onnx`.
    Device,
    /// Shape-only work the CPU may do, but only on nodes the execution partition
    /// proves are metadata.
    ShapeMetadata,
    /// Not executed at all (`Constant` / `Identity` are folded away).
    Folded,
}

/// One entry of a [`DynamicShapeContract`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpRequirement {
    pub op: &'static str,
    pub coverage: OpCoverage,
}

/// An explicit, checkable statement of which operators a dynamic-shape model is
/// allowed to contain, and how each one is executed.
///
/// A dynamic-shape model has no static arena plan at load time, so a missing
/// kernel cannot be caught by "the arena has no slot for it". This contract is
/// the check: [`Self::check`] walks the graph and fails with the exact op and
/// node names that have no declared coverage. It never guesses — an op that is
/// absent from the requirement list is a failure, not an implicit CPU fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicShapeContract {
    pub model: String,
    pub requirements: Vec<OpRequirement>,
}

/// One node that the contract rejects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverageViolation {
    pub node: NodeId,
    pub node_name: String,
    pub op: String,
    pub reason: String,
}

impl DynamicShapeContract {
    pub fn new(model: impl Into<String>, requirements: Vec<OpRequirement>) -> Self {
        Self {
            model: model.into(),
            requirements,
        }
    }

    pub fn requirement(&self, op_name: &str) -> Option<OpCoverage> {
        self.requirements
            .iter()
            .find(|r| r.op == op_name)
            .map(|r| r.coverage)
    }

    /// Check `graph` against this contract.
    ///
    /// A `Device` op must be a real device op and must not be scheduled as
    /// metadata; a `ShapeMetadata` op must be reachable only through the
    /// metadata partition; a `Folded` op must not be present at all. Every op
    /// with no requirement is reported as a violation.
    pub fn check(&self, graph: &IrGraph) -> Vec<CoverageViolation> {
        let partition = graph.execution_partition();
        let mut violations = Vec::new();
        for (idx, node) in graph.nodes.iter().enumerate() {
            let op_name = node.op.name();
            let node_partition = partition.nodes[idx];
            match self.requirement(op_name) {
                None => violations.push(CoverageViolation {
                    node: node.id,
                    node_name: node.name.clone(),
                    op: op_name.to_owned(),
                    reason: format!(
                        "'{op_name}' has no declared coverage in the {} contract",
                        self.model
                    ),
                }),
                Some(OpCoverage::Device) => {
                    if node_partition.is_shape_metadata() {
                        violations.push(CoverageViolation {
                            node: node.id,
                            node_name: node.name.clone(),
                            op: op_name.to_owned(),
                            reason: format!(
                                "'{op_name}' is declared Device but the partition scheduled it as ShapeMetadataOnly"
                            ),
                        });
                    }
                }
                Some(OpCoverage::ShapeMetadata) => {
                    if !node_partition.is_shape_metadata() {
                        violations.push(CoverageViolation {
                            node: node.id,
                            node_name: node.name.clone(),
                            op: op_name.to_owned(),
                            reason: format!(
                                "'{op_name}' is declared ShapeMetadata but the node operates on real tensor data"
                            ),
                        });
                    }
                }
                Some(OpCoverage::Folded) => violations.push(CoverageViolation {
                    node: node.id,
                    node_name: node.name.clone(),
                    op: op_name.to_owned(),
                    reason: format!("'{op_name}' is declared Folded but is still present"),
                }),
            }
        }
        violations
    }

    /// [`Self::check`] as a hard gate.
    pub fn enforce(&self, graph: &IrGraph) -> Result<(), GraphError> {
        let violations = self.check(graph);
        if violations.is_empty() {
            return Ok(());
        }
        let first = &violations[0];
        Err(GraphError::ShapeInferenceFailed {
            node: first.node_name.clone(),
            detail: format!(
                "{} dynamic-shape coverage violation(s); first: {} ({})",
                violations.len(),
                first.reason,
                first.op
            ),
        })
    }

    /// The contract every shipped dynamic-shape model is held to.
    ///
    /// `subjectMasking.onnx` is the reference dynamic-shape model: a
    /// feature-pyramid segmentation net whose `Resize` targets are built from
    /// `Shape -> Gather -> Concat` chains, so its intermediate shapes depend on
    /// the input resolution. Everything that computes pixels must be a GPU op;
    /// only the size arithmetic may be evaluated on the host.
    pub fn subject_masking() -> Self {
        use OpCoverage::{Device, ShapeMetadata};
        Self::new(
            "subjectMasking.onnx",
            vec![
                // --- real tensor math (GPU) ---
                OpRequirement { op: "Conv", coverage: Device },
                OpRequirement { op: "ConvTranspose", coverage: Device },
                OpRequirement { op: "MatMul", coverage: Device },
                OpRequirement { op: "Gemm", coverage: Device },
                OpRequirement { op: "BatchNormalization", coverage: Device },
                OpRequirement { op: "BatchNormFused", coverage: Device },
                OpRequirement { op: "InstanceNormalization", coverage: Device },
                OpRequirement { op: "MaxPool", coverage: Device },
                OpRequirement { op: "AveragePool", coverage: Device },
                OpRequirement { op: "GlobalAveragePool", coverage: Device },
                OpRequirement { op: "ReduceMean", coverage: Device },
                OpRequirement { op: "ReduceSum", coverage: Device },
                OpRequirement { op: "ReduceMax", coverage: Device },
                OpRequirement { op: "Resize", coverage: Device },
                OpRequirement { op: "Pad", coverage: Device },
                OpRequirement { op: "Pow", coverage: Device },
                OpRequirement { op: "Sqrt", coverage: Device },
                OpRequirement { op: "Reciprocal", coverage: Device },
                OpRequirement { op: "Abs", coverage: Device },
                OpRequirement { op: "Sin", coverage: Device },
                OpRequirement { op: "Cos", coverage: Device },
                OpRequirement { op: "Relu", coverage: Device },
                OpRequirement { op: "PRelu", coverage: Device },
                OpRequirement { op: "LeakyRelu", coverage: Device },
                OpRequirement { op: "Sigmoid", coverage: Device },
                OpRequirement { op: "HardSwish", coverage: Device },
                OpRequirement { op: "HardSigmoid", coverage: Device },
                OpRequirement { op: "Erf", coverage: Device },
                OpRequirement { op: "Gelu", coverage: Device },
                OpRequirement { op: "SiLU", coverage: Device },
                OpRequirement { op: "Clip", coverage: Device },
                OpRequirement { op: "Softmax", coverage: Device },
                OpRequirement { op: "Transpose", coverage: Device },
                OpRequirement { op: "Split", coverage: Device },
                OpRequirement { op: "ScatterND", coverage: Device },
                OpRequirement { op: "DynamicQuantizeLinear", coverage: Device },
                // --- shape metadata (CPU, metadata nodes only) ---
                OpRequirement { op: "Shape", coverage: ShapeMetadata },
                OpRequirement { op: "Size", coverage: ShapeMetadata },
                OpRequirement { op: "Constant", coverage: ShapeMetadata },
                OpRequirement { op: "ConstantOfShape", coverage: ShapeMetadata },
                OpRequirement { op: "Gather", coverage: ShapeMetadata },
                OpRequirement { op: "Slice", coverage: ShapeMetadata },
                OpRequirement { op: "Concat", coverage: ShapeMetadata },
                OpRequirement { op: "Unsqueeze", coverage: ShapeMetadata },
                OpRequirement { op: "Squeeze", coverage: ShapeMetadata },
                OpRequirement { op: "Reshape", coverage: ShapeMetadata },
                OpRequirement { op: "Expand", coverage: ShapeMetadata },
                OpRequirement { op: "Tile", coverage: ShapeMetadata },
                OpRequirement { op: "Add", coverage: ShapeMetadata },
                OpRequirement { op: "Sub", coverage: ShapeMetadata },
                OpRequirement { op: "Mul", coverage: ShapeMetadata },
                OpRequirement { op: "Div", coverage: ShapeMetadata },
                OpRequirement { op: "Mod", coverage: ShapeMetadata },
                OpRequirement { op: "Equal", coverage: ShapeMetadata },
                OpRequirement { op: "Less", coverage: ShapeMetadata },
                OpRequirement { op: "Greater", coverage: ShapeMetadata },
                OpRequirement { op: "GreaterOrEqual", coverage: ShapeMetadata },
                OpRequirement { op: "And", coverage: ShapeMetadata },
                OpRequirement { op: "Where", coverage: ShapeMetadata },
                OpRequirement { op: "Cast", coverage: ShapeMetadata },
                OpRequirement { op: "Identity", coverage: ShapeMetadata },
                // --- control flow: branch bodies are validated separately ---
                OpRequirement { op: "If", coverage: Device },
            ],
        )
    }

    /// Same coverage list, applied to any dynamic-shape model that has no
    /// model-specific contract yet. Explicitly *not* a silent pass: callers
    /// still get every violation for ops outside the list.
    pub fn generic_dynamic(model: impl Into<String>) -> Self {
        let mut contract = Self::subject_masking();
        contract.model = model.into();
        contract
    }
}

impl IrGraph {
    pub fn from_model_proto(model: &ModelProto) -> Result<Self, GraphError> {
        Self::from_graph_proto(&model.graph, None)
    }

    fn from_graph_proto(
        gp: &GraphProto,
        outer_scope: Option<&HashMap<String, TensorInfo>>,
    ) -> Result<Self, GraphError> {
        let mut graph = Self {
            name: gp.name.clone(),
            tensors: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            weights: HashMap::new(),
            name_to_id: HashMap::new(),
        };

        // 1. Register initializers (weights).
        let mut init_names = HashSet::new();
        for init in &gp.initializers {
            init_names.insert(init.name.clone());
            let shape = Some(
                init.dims
                    .iter()
                    .map(|&d| if d >= 0 { Some(d as usize) } else { None })
                    .collect(),
            );
            let id = graph.register_tensor(
                init.name.clone(),
                init.data_type,
                shape,
                true,
                false,
                false,
            );
            graph.weights.insert(id, init.clone());
        }

        // 2. Register graph inputs (excluding initializers listed in graph.inputs).
        for inp in &gp.inputs {
            if init_names.contains(&inp.name) {
                continue;
            }
            let shape = dims_from_spec(&inp.dims);
            let id = graph.register_tensor(
                inp.name.clone(),
                inp.data_type,
                shape,
                false,
                true,
                false,
            );
            graph.inputs.push(id);
        }

        // 3. Build nodes in proto order.
        for (idx, np) in gp.nodes.iter().enumerate() {
            let mut input_ids = Vec::with_capacity(np.inputs.len());
            for inp_name in &np.inputs {
                if inp_name.is_empty() {
                    input_ids.push(None);
                } else if let Some(&id) = graph.name_to_id.get(inp_name) {
                    input_ids.push(Some(id));
                } else if let Some(outer) = outer_scope.and_then(|s| s.get(inp_name)) {
                    // Subgraph capturing a tensor from outer graph scope.
                    let id = graph.register_tensor(
                        outer.name.clone(),
                        outer.dtype,
                        outer.shape.clone(),
                        outer.is_weight,
                        true,
                        false,
                    );
                    input_ids.push(Some(id));
                } else {
                    // Forward reference or implicit tensor; topology validator catches cycles.
                    let id = graph.register_tensor(
                        inp_name.clone(),
                        DataType::Undefined,
                        None,
                        false,
                        false,
                        false,
                    );
                    input_ids.push(Some(id));
                }
            }

            let op = parse_op(np, &graph)?;

            let mut output_ids = Vec::with_capacity(np.outputs.len());
            for out_name in &np.outputs {
                if out_name.is_empty() {
                    output_ids.push(None);
                } else {
                    let id = if let Some(&existing) = graph.name_to_id.get(out_name) {
                        existing
                    } else {
                        graph.register_tensor(
                            out_name.clone(),
                            DataType::Undefined,
                            None,
                            false,
                            false,
                            false,
                        )
                    };
                    output_ids.push(Some(id));
                }
            }

            // If this is a Constant node, also cache its payload in `weights` so
            // shape inference & folding can read it uniformly.
            if let Op::Constant { value } = &op {
                if let Some(Some(out_id)) = output_ids.first() {
                    let info = &mut graph.tensors[out_id.0];
                    info.dtype = value.data_type;
                    info.shape = Some(
                        value
                            .dims
                            .iter()
                            .map(|&d| if d >= 0 { Some(d as usize) } else { None })
                            .collect(),
                    );
                    info.is_weight = true;
                    graph.weights.insert(*out_id, value.clone());
                }
            }

            graph.nodes.push(IrNode {
                id: NodeId(idx),
                name: if np.name.is_empty() {
                    format!("{}_{}", np.op_type, idx)
                } else {
                    np.name.clone()
                },
                op,
                inputs: input_ids,
                outputs: output_ids,
            });
        }

        // 4. Mark graph outputs.
        for out in &gp.outputs {
            let id = if let Some(&existing) = graph.name_to_id.get(&out.name) {
                let info = &mut graph.tensors[existing.0];
                info.is_graph_output = true;
                if info.dtype == DataType::Undefined {
                    info.dtype = out.data_type;
                }
                if info.shape.is_none() {
                    info.shape = dims_from_spec(&out.dims);
                }
                existing
            } else {
                graph.register_tensor(
                    out.name.clone(),
                    out.data_type,
                    dims_from_spec(&out.dims),
                    false,
                    false,
                    true,
                )
            };
            graph.outputs.push(id);
        }

        Ok(graph)
    }

    pub fn register_tensor(
        &mut self,
        name: String,
        dtype: DataType,
        shape: Option<Vec<Option<usize>>>,
        is_weight: bool,
        is_graph_input: bool,
        is_graph_output: bool,
    ) -> TensorId {
        if let Some(&id) = self.name_to_id.get(&name) {
            return id;
        }
        let id = TensorId(self.tensors.len());
        self.name_to_id.insert(name.clone(), id);
        self.tensors.push(TensorInfo {
            id,
            name,
            dtype,
            shape,
            is_weight,
            is_graph_input,
            is_graph_output,
        });
        id
    }

    /// Add a new synthetic weight tensor (e.g. folded bias) with a unique name.
    pub fn add_weight(&mut self, mut tensor: TensorProto) -> TensorId {
        while self.name_to_id.contains_key(&tensor.name) {
            tensor.name.push_str("_folded");
        }
        let shape = Some(
            tensor
                .dims
                .iter()
                .map(|&d| if d >= 0 { Some(d as usize) } else { None })
                .collect(),
        );
        let id = self.register_tensor(
            tensor.name.clone(),
            tensor.data_type,
            shape,
            true,
            false,
            false,
        );
        self.weights.insert(id, tensor);
        id
    }

    /// Validate SSA topological order: every node input must be defined either
    /// as a graph input, initializer, or an output of an earlier node.
    pub fn validate_topology(&self) -> Result<(), GraphError> {
        let mut defined: HashSet<TensorId> = HashSet::new();
        for &id in &self.inputs {
            defined.insert(id);
        }
        for &id in self.weights.keys() {
            defined.insert(id);
        }

        for node in &self.nodes {
            for inp in node.inputs.iter().flatten() {
                if !defined.contains(inp) {
                    return Err(GraphError::TopologicalViolation {
                        node: node.name.clone(),
                        input: self.tensors[inp.0].name.clone(),
                    });
                }
            }
            for out in node.outputs.iter().flatten() {
                defined.insert(*out);
            }
        }

        for &out_id in &self.outputs {
            if !defined.contains(&out_id) {
                return Err(GraphError::UnknownTensor(
                    self.tensors[out_id.0].name.clone(),
                ));
            }
        }
        Ok(())
    }

    /// Classify every node as CPU shape metadata or real device tensor math.
    ///
    /// A node is [`NodePartition::ShapeMetadataOnly`] only when its op is in the
    /// metadata op set ([`Op::is_shape_metadata_op`]) **and** every input it
    /// reads is a metadata value: a size/axis tensor produced by an earlier
    /// metadata node, or an integer-like (or scalar) initializer. Nothing that
    /// carries model pixels may reach a metadata node.
    ///
    /// Three ops carry their own rule on top of that:
    ///
    /// - `Shape` / `Size` may read an activation, because their contract is to
    ///   read its shape and never its elements;
    /// - `Constant` is metadata when it is integer-like or scalar, and device
    ///   when it is a float tensor;
    /// - `ConstantOfShape` is metadata only for integer fills (masks, indices);
    ///   a float fill is an activation;
    /// - `Cast` is metadata only when its source dtype is integer/bool, so
    ///   `Cast(Float -> Int64)` on a feature map stays device math.
    ///
    /// The result is a fixed point over the graph in node order (the IR is
    /// topologically ordered), so a chain of `Shape -> Gather -> Concat ->
    /// Reshape` is metadata throughout, while `Add(activation, bias)` is Device.
    /// A `Reshape` whose *target* is metadata but whose *data* is an activation
    /// is Device: the target only says how to lay the pixels out, it does not
    /// make the node a shape computation.
    pub fn execution_partition(&self) -> ExecutionPartition {
        // Integer/bool initializers are size values (`[3, 64]`, an axis list, a
        // `0` fill); float initializers are math operands (a bias, `sqrt(2)`).
        // Only the former may feed a metadata node.
        let is_integer_like = |dt: DataType| {
            matches!(
                dt,
                DataType::Int64 | DataType::Int32 | DataType::Bool | DataType::Uint8
            )
        };
        // A scalar operand is a coefficient (`Mul(size, 2.0)`, `Div(size, 2.0)`),
        // not a tensor of pixels: it can join a size computation. The *other*
        // operand still has to be metadata, so `Mul(activation, 2.0)` stays
        // Device.
        let is_metadata_operand =
            |tp: &TensorProto| is_integer_like(tp.data_type) || tp.elem_count() <= 1;
        // Size-valued initializers start the set: they are metadata the model
        // already states.
        let mut metadata_tensors: HashSet<TensorId> = HashSet::new();
        for (&id, tp) in &self.weights {
            if is_metadata_operand(tp) {
                metadata_tensors.insert(id);
            }
        }

        let mut nodes = Vec::with_capacity(self.nodes.len());
        let mut dynamic_device_nodes = Vec::new();

        // `Cast` of a device activation is device math (`Cast(Float -> Int64)` on
        // landmarks is a real kernel), so it needs its own rule: metadata only
        // when its *source dtype* is an integer/bool tensor.
        let cast_of_integer_source = |node: &IrNode| {
            let Some(Some(src)) = node.inputs.first() else {
                return false;
            };
            match self.tensors.get(src.0) {
                Some(info) => is_integer_like(info.dtype),
                // An unknown tensor cannot be proven to be a size value.
                None => false,
            }
        };

        for node in &self.nodes {
            let inputs_are_metadata = node
                .inputs
                .iter()
                .flatten()
                .all(|id| metadata_tensors.contains(id));
            let metadata = match &node.op {
                // The only ops allowed to look at an activation: they read its
                // shape, never its elements.
                Op::Shape { .. } | Op::Size => true,
                // A constant is a size value only when it is scalar or integer.
                Op::Constant { value } => is_metadata_operand(value),
                // `ConstantOfShape` fills a tensor: integer fills are masks and
                // indices, float fills are activations.
                Op::ConstantOfShape { value } => is_integer_like(value.data_type),
                Op::Cast { .. } => inputs_are_metadata && cast_of_integer_source(node),
                op => op.is_shape_metadata_op() && inputs_are_metadata,
            };

            let partition = if metadata {
                NodePartition::ShapeMetadataOnly
            } else {
                NodePartition::Device
            };
            nodes.push(partition);

            for out in node.outputs.iter().flatten() {
                if metadata {
                    metadata_tensors.insert(*out);
                } else {
                    metadata_tensors.remove(out);
                }
            }

            if partition == NodePartition::Device
                && node.outputs.iter().flatten().any(|id| {
                    self.tensors
                        .get(id.0)
                        .map_or(true, |info| info.static_shape().is_none())
                })
            {
                dynamic_device_nodes.push(node.id);
            }
        }

        // A tensor produced by metadata and consumed by a device node is still a
        // metadata value (a size), so it stays in the set. A graph output is
        // never metadata.
        for &id in &self.outputs {
            metadata_tensors.remove(&id);
        }

        ExecutionPartition {
            nodes,
            metadata_tensors,
            dynamic_device_nodes,
        }
    }

    /// Static shape and dtype propagation across the graph.
    ///
    /// `input_overrides` lets callers supply concrete dimensions for dynamic
    /// inputs (e.g. `batch_size = 1` or `H = 640, W = 640`).
    /// Returns the number of tensors with fully resolved static shapes.
    pub fn infer_shapes(
        &mut self,
        input_overrides: &HashMap<String, Vec<usize>>,
    ) -> Result<usize, GraphError> {
        self.infer_shapes_with_constants(input_overrides, &HashMap::new())
    }

    /// Bind concrete runtime shapes to the graph inputs for this pass.
    ///
    /// Unlike [`Self::infer_shapes`], which accepts a `name -> dims` map for any
    /// tensor and silently ignores unknown names, this validates that every
    /// entry names a real graph input and that the rank matches the declared
    /// one. It is what a dynamic-shape re-plan is driven by: the caller states
    /// the input shapes of *this* inference and the planner recomputes the plan.
    pub fn apply_runtime_input_shapes(
        &mut self,
        runtime_shapes: &HashMap<String, Vec<usize>>,
    ) -> Result<(), GraphError> {
        for (name, dims) in runtime_shapes {
            let Some(&id) = self.name_to_id.get(name) else {
                return Err(GraphError::InvalidInputShape {
                    input: name.clone(),
                    detail: "no such tensor in the graph".into(),
                });
            };
            let info = &self.tensors[id.0];
            if !info.is_graph_input {
                return Err(GraphError::InvalidInputShape {
                    input: name.clone(),
                    detail: "tensor is not a graph input".into(),
                });
            }
            if let Some(declared) = &info.shape
                && declared.len() != dims.len()
            {
                return Err(GraphError::InvalidInputShape {
                    input: name.clone(),
                    detail: format!("rank {} does not match declared rank {}", dims.len(), declared.len()),
                });
            }
            if dims.contains(&0) {
                return Err(GraphError::InvalidInputShape {
                    input: name.clone(),
                    detail: format!("zero-sized dimension in {dims:?}"),
                });
            }
            self.tensors[id.0].shape = Some(dims.iter().map(|&d| Some(d)).collect());
        }
        Ok(())
    }

    /// Forget every shape that [`Self::infer_shapes`] derived.
    ///
    /// Re-planning a dynamic model for a new input resolution must start from a
    /// clean slate: otherwise the dimensions resolved for the previous
    /// resolution look like declarations and are kept. This IR records no
    /// `value_info`, so the only shapes it can vouch for are initializer dims
    /// and graph inputs (which the caller re-binds anyway). Every other tensor,
    /// including the graph outputs, is cleared and re-derived — a stale output
    /// shape would size the download buffer wrongly.
    pub fn reset_inferred_shapes(&mut self) {
        let mut weight_shapes: HashMap<TensorId, Vec<Option<usize>>> = HashMap::new();
        for (&id, tp) in &self.weights {
            weight_shapes.insert(
                id,
                tp.dims
                    .iter()
                    .map(|&d| if d >= 0 { Some(d as usize) } else { None })
                    .collect(),
            );
        }
        for info in &mut self.tensors {
            if let Some(dims) = weight_shapes.get(&info.id) {
                info.shape = Some(dims.clone());
            } else if info.is_graph_input {
                // Kept so `apply_runtime_input_shapes` can still check the rank
                // of the binding; every bound input is then overwritten.
            } else {
                info.shape = None;
            }
        }
    }

    /// Inferred shapes of every graph input, `name -> dims`.
    pub fn input_shapes(&self) -> HashMap<String, Vec<usize>> {
        let mut out = HashMap::new();
        for &id in &self.inputs {
            let info = &self.tensors[id.0];
            if let Some(shape) = info.static_shape() {
                out.insert(info.name.clone(), shape);
            }
        }
        out
    }

    /// `true` when at least one device-op output has no static shape.
    pub fn has_dynamic_device_shapes(&self) -> bool {
        !self.execution_partition().dynamic_device_nodes.is_empty()
    }

    /// The distinct operators this graph uses, with how many nodes each has.
    ///
    /// This is the raw material of the C06 coverage list: run it on a shipped
    /// dynamic-shape model (`subjectMasking.onnx`) and compare the result with
    /// [`DynamicShapeContract::subject_masking`]. An op that appears here but
    /// not in the contract is exactly what `enforce` will reject.
    pub fn op_inventory(&self) -> BTreeMap<&'static str, usize> {
        let mut inventory: BTreeMap<&'static str, usize> = BTreeMap::new();
        for node in &self.nodes {
            *inventory.entry(node.op.name()).or_insert(0) += 1;
        }
        inventory
    }

    /// [`Self::infer_shapes`] with a caller-supplied integer constant seed.
    ///
    /// The per-op rules only fold a size operand that they can see as a literal:
    /// `Shape -> Slice -> Concat -> Where -> Reshape` chains therefore leave the
    /// consumer dynamic even when every value in the chain is known. A caller
    /// that has already evaluated those chains on the CPU ([`CpuShapeEvaluator`])
    /// passes the results here, and the ordinary rules then resolve the consumer
    /// exactly as they would for a literal.
    ///
    /// [`CpuShapeEvaluator`]: super::cpu_shape_eval::CpuShapeEvaluator
    pub fn infer_shapes_with_constants(
        &mut self,
        input_overrides: &HashMap<String, Vec<usize>>,
        constant_seed: &HashMap<TensorId, Vec<i64>>,
    ) -> Result<usize, GraphError> {
        // Apply user-specified input overrides.
        for (name, dims) in input_overrides {
            if let Some(&id) = self.name_to_id.get(name) {
                self.tensors[id.0].shape = Some(dims.iter().map(|&d| Some(d)).collect());
            }
        }

        // Small integer constant cache for shape-calculation subgraphs
        // (`Shape`, `Gather`, `Unsqueeze`, `Squeeze`, `Concat`, `Constant`).
        let mut const_i64: HashMap<TensorId, Vec<i64>> = HashMap::new();
        for (&id, tp) in &self.weights {
            if matches!(tp.data_type, DataType::Int64 | DataType::Int32) && tp.elem_count() <= 64 {
                if let Ok(vals) = tp.to_i64_vec() {
                    const_i64.insert(id, vals);
                }
            }
        }
        for (id, values) in constant_seed {
            const_i64.entry(*id).or_insert_with(|| values.clone());
        }

        for node_idx in 0..self.nodes.len() {
            let node = self.nodes[node_idx].clone();
            let in_shapes: Vec<Option<Vec<usize>>> = node
                .inputs
                .iter()
                .map(|opt| opt.and_then(|id| self.tensors[id.0].static_shape()))
                .collect();
            let in_dtypes: Vec<DataType> = node
                .inputs
                .iter()
                .map(|opt| {
                    opt.map(|id| self.tensors[id.0].dtype)
                        .unwrap_or(DataType::Undefined)
                })
                .collect();

            let primary_dtype = in_dtypes.first().copied().unwrap_or(DataType::Float);
            let out0_id = node.outputs.first().copied().flatten();

            match &node.op {
                Op::Constant { value } => {
                    if let Some(oid) = out0_id {
                        let dims: Vec<usize> = value.dims.iter().map(|&d| d.max(0) as usize).collect();
                        self.set_static_tensor(oid, value.data_type, dims);
                        if matches!(value.data_type, DataType::Int64 | DataType::Int32)
                            && value.elem_count() <= 64
                        {
                            if let Ok(v) = value.to_i64_vec() {
                                const_i64.insert(oid, v);
                            }
                        }
                    }
                }

                // Unary shape-preserving ops
                Op::Relu
                | Op::PRelu
                | Op::LeakyRelu { .. }
                | Op::Sigmoid
                | Op::HardSwish
                | Op::HardSigmoid { .. }
                | Op::Gelu
                | Op::SiLU
                | Op::Erf
                | Op::Clip
                | Op::Sqrt
                | Op::Reciprocal
                | Op::Abs
                | Op::Sin
                | Op::Cos
                | Op::Softmax { .. }
                | Op::Identity
                | Op::BatchNormalization(_)
                | Op::BatchNormFused
                | Op::InstanceNormalization { .. } => {
                    if let (Some(oid), Some(s)) = (out0_id, in_shapes.first().and_then(|x| x.as_ref())) {
                        self.set_static_tensor(oid, primary_dtype, s.clone());
                        if matches!(node.op, Op::Identity) {
                            if let Some(Some(in0)) = node.inputs.first() {
                                if let Some(v) = const_i64.get(in0).cloned() {
                                    const_i64.insert(oid, v);
                                }
                            }
                        }
                    }
                }

                Op::LayerNormalization(_) => {
                    if let (Some(oid), Some(s)) = (out0_id, in_shapes.first().and_then(|x| x.as_ref())) {
                        self.set_static_tensor(oid, primary_dtype, s.clone());
                    }
                }

                Op::Cast { to } => {
                    if let (Some(oid), Some(s)) = (out0_id, in_shapes.first().and_then(|x| x.as_ref())) {
                        self.set_static_tensor(oid, *to, s.clone());
                    }
                }

                // Binary broadcast ops
                Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Mod { .. } | Op::Pow => {
                    if let (Some(oid), Some(a), Some(b)) = (
                        out0_id,
                        in_shapes.first().and_then(|x| x.as_ref()),
                        in_shapes.get(1).and_then(|x| x.as_ref()),
                    ) {
                        if let Some(out_s) = broadcast_shape(a, b) {
                            self.set_static_tensor(oid, primary_dtype, out_s);
                        }
                    }
                }

                // Comparison / logic ops -> Bool
                Op::Equal | Op::Greater | Op::GreaterOrEqual | Op::Less | Op::And => {
                    if let (Some(oid), Some(a), Some(b)) = (
                        out0_id,
                        in_shapes.first().and_then(|x| x.as_ref()),
                        in_shapes.get(1).and_then(|x| x.as_ref()),
                    ) {
                        if let Some(out_s) = broadcast_shape(a, b) {
                            self.set_static_tensor(oid, DataType::Bool, out_s);
                        }
                    }
                }

                Op::Where => {
                    if let (Some(oid), Some(c), Some(x), Some(y)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        in_shapes.get(1).and_then(|s| s.as_ref()),
                        in_shapes.get(2).and_then(|s| s.as_ref()),
                    ) {
                        if let Some(xy) = broadcast_shape(x, y) {
                            if let Some(out_s) = broadcast_shape(c, &xy) {
                                let dt = in_dtypes.get(1).copied().unwrap_or(DataType::Float);
                                self.set_static_tensor(oid, dt, out_s);
                            }
                        }
                    }
                }

                Op::Conv(attrs) | Op::ConvInteger(attrs) => {
                    if let (Some(oid), Some(x), Some(w)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        in_shapes.get(1).and_then(|s| s.as_ref()),
                    ) {
                        if x.len() == 4 && w.len() == 4 {
                            let n = x[0];
                            let c_out = w[0];
                            let kh = attrs.kernel_shape.as_ref().map(|k| k[0]).unwrap_or(w[2]);
                            let kw = attrs.kernel_shape.as_ref().map(|k| k[1]).unwrap_or(w[3]);
                            let sh = *attrs.strides.first().unwrap_or(&1);
                            let sw = *attrs.strides.get(1).unwrap_or(&1);
                            let dh = *attrs.dilations.first().unwrap_or(&1);
                            let dw = *attrs.dilations.get(1).unwrap_or(&1);
                            let pt = *attrs.pads.first().unwrap_or(&0);
                            let pl = *attrs.pads.get(1).unwrap_or(&0);
                            let pb = *attrs.pads.get(2).unwrap_or(&pt);
                            let pr = *attrs.pads.get(3).unwrap_or(&pl);
                            let eff_kh = dh * (kh - 1) + 1;
                            let eff_kw = dw * (kw - 1) + 1;
                            if x[2] + pt + pb >= eff_kh && x[3] + pl + pr >= eff_kw {
                                let oh = (x[2] + pt + pb - eff_kh) / sh + 1;
                                let ow = (x[3] + pl + pr - eff_kw) / sw + 1;
                                let dt = if matches!(node.op, Op::ConvInteger(_)) {
                                    DataType::Int32
                                } else {
                                    primary_dtype
                                };
                                self.set_static_tensor(oid, dt, vec![n, c_out, oh, ow]);
                            }
                        }
                    }
                }

                Op::ConvTranspose(attrs) => {
                    if let (Some(oid), Some(x), Some(w)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        in_shapes.get(1).and_then(|s| s.as_ref()),
                    ) {
                        if x.len() == 4 && w.len() == 4 {
                            let n = x[0];
                            let c_out = w[1] * attrs.group;
                            let kh = attrs.kernel_shape.as_ref().map(|k| k[0]).unwrap_or(w[2]);
                            let kw = attrs.kernel_shape.as_ref().map(|k| k[1]).unwrap_or(w[3]);
                            let sh = *attrs.strides.first().unwrap_or(&1);
                            let sw = *attrs.strides.get(1).unwrap_or(&1);
                            let dh = *attrs.dilations.first().unwrap_or(&1);
                            let dw = *attrs.dilations.get(1).unwrap_or(&1);
                            let pt = *attrs.pads.first().unwrap_or(&0);
                            let pl = *attrs.pads.get(1).unwrap_or(&0);
                            let pb = *attrs.pads.get(2).unwrap_or(&pt);
                            let pr = *attrs.pads.get(3).unwrap_or(&pl);
                            let oph = *attrs.output_padding.first().unwrap_or(&0);
                            let opw = *attrs.output_padding.get(1).unwrap_or(&0);
                            let oh = sh * (x[2] - 1) + oph + dh * (kh - 1) + 1 - pt - pb;
                            let ow = sw * (x[3] - 1) + opw + dw * (kw - 1) + 1 - pl - pr;
                            self.set_static_tensor(oid, primary_dtype, vec![n, c_out, oh, ow]);
                        }
                    }
                }

                Op::MaxPool(attrs) | Op::AveragePool(attrs) => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        if x.len() == 4 && attrs.kernel_shape.len() == 2 {
                            let kh = attrs.kernel_shape[0];
                            let kw = attrs.kernel_shape[1];
                            let sh = *attrs.strides.first().unwrap_or(&1);
                            let sw = *attrs.strides.get(1).unwrap_or(&1);
                            let dh = *attrs.dilations.first().unwrap_or(&1);
                            let dw = *attrs.dilations.get(1).unwrap_or(&1);
                            let pt = *attrs.pads.first().unwrap_or(&0);
                            let pl = *attrs.pads.get(1).unwrap_or(&0);
                            let pb = *attrs.pads.get(2).unwrap_or(&pt);
                            let pr = *attrs.pads.get(3).unwrap_or(&pl);
                            let eff_kh = dh * (kh - 1) + 1;
                            let eff_kw = dw * (kw - 1) + 1;
                            let num_h = (x[2] + pt + pb).saturating_sub(eff_kh);
                            let num_w = (x[3] + pl + pr).saturating_sub(eff_kw);
                            let oh = if attrs.ceil_mode {
                                num_h.div_ceil(sh) + 1
                            } else {
                                num_h / sh + 1
                            };
                            let ow = if attrs.ceil_mode {
                                num_w.div_ceil(sw) + 1
                            } else {
                                num_w / sw + 1
                            };
                            self.set_static_tensor(oid, primary_dtype, vec![x[0], x[1], oh, ow]);
                        }
                    }
                }

                Op::GlobalAveragePool => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        if x.len() >= 2 {
                            let mut out = vec![1usize; x.len()];
                            out[0] = x[0];
                            out[1] = x[1];
                            self.set_static_tensor(oid, primary_dtype, out);
                        }
                    }
                }

                Op::ReduceMean(attrs) | Op::ReduceSum(attrs) | Op::ReduceMax(attrs) => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        let axes_opt = attrs.axes.clone().or_else(|| {
                            match node.inputs.get(1).and_then(|input| *input) {
                                Some(id) => const_i64.get(&id).cloned(),
                                None => Some(Vec::new()),
                            }
                        });
                        if let Some(axes) = axes_opt {
                            let rank = x.len() as i64;
                            let reduce_all = axes.is_empty() && !attrs.noop_with_empty_axes;
                            let axis_set: HashSet<usize> = axes
                                .iter()
                                .map(|&axis| if axis < 0 { axis + rank } else { axis })
                                .map(|axis| axis as usize)
                                .collect();
                            if axis_set.iter().any(|&axis| axis >= x.len()) {
                                continue;
                            }
                            let mut out = Vec::new();
                            for (i, &d) in x.iter().enumerate() {
                                if reduce_all || axis_set.contains(&i) {
                                    if attrs.keepdims {
                                        out.push(1);
                                    }
                                } else {
                                    out.push(d);
                                }
                            }
                            self.set_static_tensor(oid, primary_dtype, out);
                        }
                    }
                }

                Op::MatMul | Op::MatMulInteger => {
                    if let (Some(oid), Some(a), Some(b)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        in_shapes.get(1).and_then(|s| s.as_ref()),
                    ) {
                        if a.len() >= 2 && b.len() >= 2 {
                            let a_batch = &a[..a.len() - 2];
                            let b_batch = &b[..b.len() - 2];
                            if let Some(mut out) = broadcast_shape(a_batch, b_batch) {
                                out.push(a[a.len() - 2]);
                                out.push(b[b.len() - 1]);
                                let dt = if matches!(node.op, Op::MatMulInteger) {
                                    DataType::Int32
                                } else {
                                    primary_dtype
                                };
                                self.set_static_tensor(oid, dt, out);
                            }
                        }
                    }
                }

                Op::Gemm(attrs) => {
                    if let (Some(oid), Some(a), Some(b)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        in_shapes.get(1).and_then(|s| s.as_ref()),
                    ) {
                        if a.len() == 2 && b.len() == 2 {
                            let m = if attrs.trans_a { a[1] } else { a[0] };
                            let n = if attrs.trans_b { b[0] } else { b[1] };
                            self.set_static_tensor(oid, primary_dtype, vec![m, n]);
                        }
                    }
                }

                Op::Transpose { perm } => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        if perm.len() == x.len() && perm.iter().all(|&p| p < x.len()) {
                            let out: Vec<usize> = perm.iter().map(|&p| x[p]).collect();
                            self.set_static_tensor(oid, primary_dtype, out);
                        }
                    }
                }

                Op::Reshape { allowzero } => {
                    if let (Some(oid), Some(x), Some(shape_id)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        node.inputs.get(1).copied().flatten(),
                    ) {
                        if let Some(target) = const_i64.get(&shape_id) {
                            if let Some(out) = resolve_reshape(x, target, *allowzero) {
                                self.set_static_tensor(oid, primary_dtype, out);
                            }
                        }
                    }
                }

                Op::Concat { axis } => {
                    let valid_shapes: Option<Vec<&Vec<usize>>> =
                        in_shapes.iter().map(|s| s.as_ref()).collect();
                    if let (Some(oid), Some(shapes)) = (out0_id, valid_shapes) {
                        if let Some(first) = shapes.first() {
                            let rank = first.len() as i64;
                            let ax = if *axis < 0 { *axis + rank } else { *axis } as usize;
                            if ax < first.len() && shapes.iter().all(|s| s.len() == first.len()) {
                                let mut out = (*first).clone();
                                out[ax] = shapes.iter().map(|s| s[ax]).sum();
                                self.set_static_tensor(oid, primary_dtype, out);

                                // Propagate small 1D i64 constant concat (shape builders).
                                if first.len() == 1 && ax == 0 {
                                    let mut merged = Vec::new();
                                    let mut all_const = true;
                                    for inp in &node.inputs {
                                        if let Some(v) = inp.and_then(|id| const_i64.get(&id)) {
                                            merged.extend_from_slice(v);
                                        } else {
                                            all_const = false;
                                            break;
                                        }
                                    }
                                    if all_const {
                                        const_i64.insert(oid, merged);
                                    }
                                }
                            }
                        }
                    }
                }

                Op::Split { axis, .. } => {
                    if let Some(x) = in_shapes.first().and_then(|s| s.as_ref()) {
                        let rank = x.len() as i64;
                        let ax = if *axis < 0 { *axis + rank } else { *axis } as usize;
                        if ax < x.len() && !node.outputs.is_empty() {
                            let splits: Option<Vec<usize>> = node
                                .inputs
                                .get(1)
                                .copied()
                                .flatten()
                                .and_then(|id| const_i64.get(&id))
                                .map(|v| v.iter().map(|&n| n.max(0) as usize).collect());
                            let n_out = node.outputs.len();
                            for (i, opt_oid) in node.outputs.iter().enumerate() {
                                if let Some(oid) = *opt_oid {
                                    let mut out = x.clone();
                                    if let Some(ref sp) = splits {
                                        if i < sp.len() {
                                            out[ax] = sp[i];
                                            self.set_static_tensor(oid, primary_dtype, out);
                                        }
                                    } else if x[ax] % n_out == 0 {
                                        out[ax] = x[ax] / n_out;
                                        self.set_static_tensor(oid, primary_dtype, out);
                                    }
                                }
                            }
                        }
                    }
                }

                Op::Shape { start, end } => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        let rank = x.len() as i64;
                        let s = start.unwrap_or(0);
                        let e = end.unwrap_or(rank);
                        let s = (if s < 0 { s + rank } else { s }).clamp(0, rank) as usize;
                        let e = (if e < 0 { e + rank } else { e }).clamp(0, rank) as usize;
                        let slice: Vec<i64> = if s <= e {
                            x[s..e].iter().map(|&d| d as i64).collect()
                        } else {
                            Vec::new()
                        };
                        self.set_static_tensor(oid, DataType::Int64, vec![slice.len()]);
                        const_i64.insert(oid, slice);
                    }
                }

                Op::Size => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        let total: i64 = x.iter().fold(1i64, |a, &d| a.saturating_mul(d as i64));
                        self.set_static_tensor(oid, DataType::Int64, vec![]);
                        const_i64.insert(oid, vec![total]);
                    }
                }

                Op::Unsqueeze { axes } => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        let ax_list = axes.clone().or_else(|| {
                            node.inputs.get(1).copied().flatten().and_then(|id| const_i64.get(&id).cloned())
                        });
                        if let Some(ax_list) = ax_list {
                            let out_rank = x.len() + ax_list.len();
                            let mut norm: Vec<usize> = ax_list
                                .iter()
                                .map(|&a| {
                                    if a < 0 {
                                        (a + out_rank as i64) as usize
                                    } else {
                                        a as usize
                                    }
                                })
                                .collect();
                            norm.sort_unstable();
                            let mut out = x.clone();
                            for a in norm {
                                if a <= out.len() {
                                    out.insert(a, 1);
                                }
                            }
                            self.set_static_tensor(oid, primary_dtype, out);
                            if let Some(Some(in0)) = node.inputs.first() {
                                if let Some(v) = const_i64.get(in0).cloned() {
                                    const_i64.insert(oid, v);
                                }
                            }
                        }
                    }
                }

                Op::Squeeze { axes } => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        let ax_list = axes.clone().or_else(|| {
                            node.inputs.get(1).copied().flatten().and_then(|id| const_i64.get(&id).cloned())
                        });
                        let out: Vec<usize> = if let Some(ax_list) = ax_list {
                            let rank = x.len() as i64;
                            let rm: HashSet<usize> = ax_list
                                .iter()
                                .map(|&a| if a < 0 { (a + rank) as usize } else { a as usize })
                                .collect();
                            x.iter()
                                .enumerate()
                                .filter_map(|(i, &d)| (!rm.contains(&i)).then_some(d))
                                .collect()
                        } else {
                            x.iter().copied().filter(|&d| d != 1).collect()
                        };
                        self.set_static_tensor(oid, primary_dtype, out);
                        if let Some(Some(in0)) = node.inputs.first() {
                            if let Some(v) = const_i64.get(in0).cloned() {
                                const_i64.insert(oid, v);
                            }
                        }
                    }
                }

                Op::Gather { axis } => {
                    if let (Some(oid), Some(data_s), Some(idx_s)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        in_shapes.get(1).and_then(|s| s.as_ref()),
                    ) {
                        let rank = data_s.len() as i64;
                        let ax = if *axis < 0 { *axis + rank } else { *axis } as usize;
                        if ax < data_s.len() {
                            let mut out = Vec::with_capacity(data_s.len() - 1 + idx_s.len());
                            out.extend_from_slice(&data_s[..ax]);
                            out.extend_from_slice(idx_s);
                            out.extend_from_slice(&data_s[ax + 1..]);
                            self.set_static_tensor(oid, primary_dtype, out);

                            // Constant fold 1D i64 Gather (shape indexing).
                            if data_s.len() == 1 && ax == 0 {
                                if let (Some(Some(d_id)), Some(Some(i_id))) =
                                    (node.inputs.first(), node.inputs.get(1))
                                {
                                    if let (Some(d_vals), Some(i_vals)) =
                                        (const_i64.get(d_id), const_i64.get(i_id))
                                    {
                                        let len = d_vals.len() as i64;
                                        let gathered: Option<Vec<i64>> = i_vals
                                            .iter()
                                            .map(|&idx| {
                                                let j = if idx < 0 { idx + len } else { idx };
                                                d_vals.get(j as usize).copied()
                                            })
                                            .collect();
                                        if let Some(g) = gathered {
                                            const_i64.insert(oid, g);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                Op::Resize(_) => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        // Input 3 = sizes, input 2 = scales
                        if let Some(sizes) = node
                            .inputs
                            .get(3)
                            .copied()
                            .flatten()
                            .and_then(|id| const_i64.get(&id))
                        {
                            if sizes.len() == x.len() {
                                let out: Vec<usize> = sizes.iter().map(|&v| v.max(0) as usize).collect();
                                self.set_static_tensor(oid, primary_dtype, out);
                            }
                        } else if let Some(scales_tp) = node
                            .inputs
                            .get(2)
                            .copied()
                            .flatten()
                            .and_then(|id| self.weights.get(&id))
                        {
                            if let Ok(scales) = scales_tp.to_f32_vec() {
                                if scales.len() == x.len() {
                                    let out: Vec<usize> = x
                                        .iter()
                                        .zip(scales.iter())
                                        .map(|(&d, &sc)| ((d as f32) * sc).floor().max(1.0) as usize)
                                        .collect();
                                    self.set_static_tensor(oid, primary_dtype, out);
                                }
                            }
                        }
                    }
                }

                Op::Pad { .. } => {
                    if let (Some(oid), Some(x), Some(pads_id)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        node.inputs.get(1).copied().flatten(),
                    ) {
                        if let Some(pads) = const_i64.get(&pads_id) {
                            if pads.len() == x.len() * 2 {
                                let rank = x.len();
                                let out: Vec<usize> = (0..rank)
                                    .map(|i| (x[i] as i64 + pads[i] + pads[i + rank]).max(0) as usize)
                                    .collect();
                                self.set_static_tensor(oid, primary_dtype, out);
                            }
                        }
                    }
                }

                Op::Expand => {
                    if let (Some(oid), Some(x), Some(sh_id)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        node.inputs.get(1).copied().flatten(),
                    ) {
                        if let Some(target) = const_i64.get(&sh_id) {
                            let t_usize: Vec<usize> =
                                target.iter().map(|&v| v.max(1) as usize).collect();
                            if let Some(out) = broadcast_shape(x, &t_usize) {
                                self.set_static_tensor(oid, primary_dtype, out);
                            }
                        }
                    }
                }

                Op::Tile => {
                    if let (Some(oid), Some(x), Some(rep_id)) = (
                        out0_id,
                        in_shapes.first().and_then(|s| s.as_ref()),
                        node.inputs.get(1).copied().flatten(),
                    ) {
                        if let Some(reps) = const_i64.get(&rep_id) {
                            if reps.len() == x.len() {
                                let out: Vec<usize> = x
                                    .iter()
                                    .zip(reps.iter())
                                    .map(|(&d, &r)| d.saturating_mul(r.max(0) as usize))
                                    .collect();
                                self.set_static_tensor(oid, primary_dtype, out);
                            }
                        }
                    }
                }

                Op::ConstantOfShape { value } => {
                    if let (Some(oid), Some(sh_id)) = (out0_id, node.inputs.first().copied().flatten()) {
                        if let Some(dims) = const_i64.get(&sh_id) {
                            let out: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
                            self.set_static_tensor(oid, value.data_type, out);
                        }
                    }
                }

                Op::ScatterND => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        self.set_static_tensor(oid, primary_dtype, x.clone());
                    }
                }

                Op::DynamicQuantizeLinear => {
                    if let Some(x) = in_shapes.first().and_then(|s| s.as_ref()) {
                        if let Some(Some(y_id)) = node.outputs.first() {
                            self.set_static_tensor(*y_id, DataType::Uint8, x.clone());
                        }
                        if let Some(Some(sc_id)) = node.outputs.get(1) {
                            self.set_static_tensor(*sc_id, DataType::Float, vec![]);
                        }
                        if let Some(Some(zp_id)) = node.outputs.get(2) {
                            self.set_static_tensor(*zp_id, DataType::Uint8, vec![]);
                        }
                    }
                }

                Op::Slice => {
                    if let (Some(oid), Some(x)) = (out0_id, in_shapes.first().and_then(|s| s.as_ref())) {
                        let starts = node.inputs.get(1).copied().flatten().and_then(|id| const_i64.get(&id));
                        let ends = node.inputs.get(2).copied().flatten().and_then(|id| const_i64.get(&id));
                        if let (Some(starts), Some(ends)) = (starts, ends) {
                            let axes: Vec<i64> = node
                                .inputs
                                .get(3)
                                .copied()
                                .flatten()
                                .and_then(|id| const_i64.get(&id).cloned())
                                .unwrap_or_else(|| (0..starts.len() as i64).collect());
                            let steps: Vec<i64> = node
                                .inputs
                                .get(4)
                                .copied()
                                .flatten()
                                .and_then(|id| const_i64.get(&id).cloned())
                                .unwrap_or_else(|| vec![1; starts.len()]);
                            let mut out = x.clone();
                            let rank = x.len() as i64;
                            for i in 0..starts.len().min(ends.len()).min(axes.len()).min(steps.len()) {
                                let ax = if axes[i] < 0 { axes[i] + rank } else { axes[i] } as usize;
                                let step = steps[i];
                                if ax < out.len() && step != 0 {
                                    let dim = x[ax] as i64;
                                    let st = clamp_slice_idx(starts[i], dim, step > 0);
                                    let en = clamp_slice_idx(ends[i], dim, step > 0);
                                    let len = if step > 0 {
                                        if en <= st { 0 } else { (en - st + step - 1) / step }
                                    } else if st <= en {
                                        0
                                    } else {
                                        (st - en + (-step) - 1) / (-step)
                                    };
                                    out[ax] = len.max(0) as usize;
                                }
                            }
                            self.set_static_tensor(oid, primary_dtype, out);
                        }
                    }
                }

                Op::If(_) => {
                    // Output shape of `If` depends on branch; keep declared output info if present.
                }
            }
        }

        let resolved = self
            .tensors
            .iter()
            .filter(|t| t.static_shape().is_some())
            .count();
        Ok(resolved)
    }

    fn set_static_tensor(&mut self, id: TensorId, dtype: DataType, dims: Vec<usize>) {
        let info = &mut self.tensors[id.0];
        if dtype != DataType::Undefined {
            info.dtype = dtype;
        }
        info.shape = Some(dims.into_iter().map(Some).collect());
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn dims_from_spec(specs: &[DimSpec]) -> Option<Vec<Option<usize>>> {
    if specs.is_empty() {
        return None;
    }
    Some(
        specs
            .iter()
            .map(|d| match d {
                DimSpec::Value(v) if *v >= 0 => Some(*v as usize),
                _ => None,
            })
            .collect(),
    )
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() { 1 } else { a[i - (rank - a.len())] };
        let db = if i < rank - b.len() { 1 } else { b[i - (rank - b.len())] };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return None;
        }
    }
    Some(out)
}

fn resolve_reshape(input: &[usize], target: &[i64], allowzero: bool) -> Option<Vec<usize>> {
    let total: usize = input.iter().product();
    let mut out = vec![0usize; target.len()];
    let mut infer_idx: Option<usize> = None;
    let mut known_prod: usize = 1;

    for (i, &d) in target.iter().enumerate() {
        if d == -1 {
            if infer_idx.is_some() {
                return None;
            }
            infer_idx = Some(i);
        } else if d == 0 && !allowzero {
            let copied = *input.get(i)?;
            out[i] = copied;
            known_prod = known_prod.checked_mul(copied)?;
        } else if d >= 0 {
            let v = d as usize;
            out[i] = v;
            known_prod = known_prod.checked_mul(v)?;
        } else {
            return None;
        }
    }

    if let Some(idx) = infer_idx {
        if known_prod == 0 || total % known_prod != 0 {
            return None;
        }
        out[idx] = total / known_prod;
    }
    Some(out)
}

fn clamp_slice_idx(idx: i64, dim: i64, positive_step: bool) -> i64 {
    let v = if idx < 0 { idx + dim } else { idx };
    if positive_step {
        v.clamp(0, dim)
    } else {
        v.clamp(-1, dim - 1)
    }
}

fn ints_to_usize(v: &[i64]) -> Vec<usize> {
    v.iter().map(|&x| x.max(0) as usize).collect()
}

fn parse_conv_attrs(np: &NodeProto) -> ConvAttrs {
    ConvAttrs {
        kernel_shape: np.attr_ints("kernel_shape").map(ints_to_usize),
        strides: np
            .attr_ints("strides")
            .map(ints_to_usize)
            .unwrap_or_else(|| vec![1, 1]),
        pads: np
            .attr_ints("pads")
            .map(ints_to_usize)
            .unwrap_or_else(|| vec![0, 0, 0, 0]),
        dilations: np
            .attr_ints("dilations")
            .map(ints_to_usize)
            .unwrap_or_else(|| vec![1, 1]),
        group: np.attr_int("group").unwrap_or(1).max(1) as usize,
    }
}

fn parse_op(np: &NodeProto, parent: &IrGraph) -> Result<Op, GraphError> {
    match np.op_type.as_str() {
        "Conv" => Ok(Op::Conv(parse_conv_attrs(np))),
        "ConvInteger" => Ok(Op::ConvInteger(parse_conv_attrs(np))),
        "ConvTranspose" => Ok(Op::ConvTranspose(ConvTransposeAttrs {
            kernel_shape: np.attr_ints("kernel_shape").map(ints_to_usize),
            strides: np
                .attr_ints("strides")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![1, 1]),
            pads: np
                .attr_ints("pads")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![0, 0, 0, 0]),
            dilations: np
                .attr_ints("dilations")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![1, 1]),
            group: np.attr_int("group").unwrap_or(1).max(1) as usize,
            output_padding: np
                .attr_ints("output_padding")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![0, 0]),
        })),
        "MatMul" => Ok(Op::MatMul),
        "MatMulInteger" => Ok(Op::MatMulInteger),
        "Gemm" => Ok(Op::Gemm(GemmAttrs {
            alpha: np.attr_float("alpha").unwrap_or(1.0),
            beta: np.attr_float("beta").unwrap_or(1.0),
            trans_a: np.attr_int("transA").unwrap_or(0) != 0,
            trans_b: np.attr_int("transB").unwrap_or(0) != 0,
        })),
        "BatchNormalization" => Ok(Op::BatchNormalization(BatchNormAttrs {
            epsilon: np.attr_float("epsilon").unwrap_or(1e-5),
            momentum: np.attr_float("momentum").unwrap_or(0.9),
        })),
        "LayerNormalization" => Ok(Op::LayerNormalization(LayerNormAttrs {
            axis: np.attr_int("axis").unwrap_or(-1),
            epsilon: np.attr_float("epsilon").unwrap_or(1e-5),
            stash_type: np.attr_int("stash_type").unwrap_or(1),
        })),
        "InstanceNormalization" => Ok(Op::InstanceNormalization {
            epsilon: np.attr_float("epsilon").unwrap_or(1e-5),
        }),
        "MaxPool" => Ok(Op::MaxPool(PoolAttrs {
            kernel_shape: np
                .attr_ints("kernel_shape")
                .map(ints_to_usize)
                .ok_or(GraphError::MissingAttribute {
                    op_type: "MaxPool".into(),
                    attr: "kernel_shape",
                })?,
            strides: np
                .attr_ints("strides")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![1, 1]),
            pads: np
                .attr_ints("pads")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![0, 0, 0, 0]),
            dilations: np
                .attr_ints("dilations")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![1, 1]),
            ceil_mode: np.attr_int("ceil_mode").unwrap_or(0) != 0,
            count_include_pad: false,
        })),
        "AveragePool" => Ok(Op::AveragePool(PoolAttrs {
            kernel_shape: np
                .attr_ints("kernel_shape")
                .map(ints_to_usize)
                .ok_or(GraphError::MissingAttribute {
                    op_type: "AveragePool".into(),
                    attr: "kernel_shape",
                })?,
            strides: np
                .attr_ints("strides")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![1, 1]),
            pads: np
                .attr_ints("pads")
                .map(ints_to_usize)
                .unwrap_or_else(|| vec![0, 0, 0, 0]),
            dilations: vec![1, 1],
            ceil_mode: np.attr_int("ceil_mode").unwrap_or(0) != 0,
            count_include_pad: np.attr_int("count_include_pad").unwrap_or(0) != 0,
        })),
        "GlobalAveragePool" => Ok(Op::GlobalAveragePool),
        "ReduceMean" => Ok(Op::ReduceMean(ReduceAttrs {
            axes: np.attr_ints("axes").map(|s| s.to_vec()),
            keepdims: np.attr_int("keepdims").unwrap_or(1) != 0,
            noop_with_empty_axes: np.attr_int("noop_with_empty_axes").unwrap_or(0) != 0,
        })),
        "ReduceSum" => Ok(Op::ReduceSum(ReduceAttrs {
            axes: np.attr_ints("axes").map(|s| s.to_vec()),
            keepdims: np.attr_int("keepdims").unwrap_or(1) != 0,
            noop_with_empty_axes: np.attr_int("noop_with_empty_axes").unwrap_or(0) != 0,
        })),
        "ReduceMax" => Ok(Op::ReduceMax(ReduceAttrs {
            axes: np.attr_ints("axes").map(|s| s.to_vec()),
            keepdims: np.attr_int("keepdims").unwrap_or(1) != 0,
            noop_with_empty_axes: np.attr_int("noop_with_empty_axes").unwrap_or(0) != 0,
        })),
        "Resize" => {
            let mode = match np.attr_string("mode").unwrap_or("nearest") {
                "linear" => ResizeMode::Linear,
                "cubic" => ResizeMode::Cubic,
                _ => ResizeMode::Nearest,
            };
            let coord_mode = match np
                .attr_string("coordinate_transformation_mode")
                .unwrap_or("half_pixel")
            {
                "asymmetric" => CoordTransformMode::Asymmetric,
                "align_corners" => CoordTransformMode::AlignCorners,
                "tf_half_pixel_for_nn" => CoordTransformMode::TfHalfPixelForNn,
                "pytorch_half_pixel" => CoordTransformMode::PytorchHalfPixel,
                _ => CoordTransformMode::HalfPixel,
            };
            let nearest_mode = match np
                .attr_string("nearest_mode")
                .unwrap_or("round_prefer_floor")
            {
                "floor" => NearestMode::Floor,
                "round_prefer_ceil" => NearestMode::RoundPreferCeil,
                "ceil" => NearestMode::Ceil,
                _ => NearestMode::RoundPreferFloor,
            };
            Ok(Op::Resize(ResizeAttrs {
                mode,
                coord_mode,
                nearest_mode,
                cubic_coeff_a: np.attr_float("cubic_coeff_a").unwrap_or(-0.75),
            }))
        }
        "Pad" => Ok(Op::Pad {
            mode: np.attr_string("mode").unwrap_or("constant").to_owned(),
        }),
        "Add" => Ok(Op::Add),
        "Sub" => Ok(Op::Sub),
        "Mul" => Ok(Op::Mul),
        "Div" => Ok(Op::Div),
        "Mod" => Ok(Op::Mod {
            fmod: np.attr_int("fmod").unwrap_or(0) != 0,
        }),
        "Pow" => Ok(Op::Pow),
        "Sqrt" => Ok(Op::Sqrt),
        "Reciprocal" => Ok(Op::Reciprocal),
        "Abs" => Ok(Op::Abs),
        "Sin" => Ok(Op::Sin),
        "Cos" => Ok(Op::Cos),
        "Relu" => Ok(Op::Relu),
        "PRelu" => Ok(Op::PRelu),
        "LeakyRelu" => Ok(Op::LeakyRelu {
            alpha: np.attr_float("alpha").unwrap_or(0.01),
        }),
        "Sigmoid" => Ok(Op::Sigmoid),
        "HardSwish" => Ok(Op::HardSwish),
        "HardSigmoid" => Ok(Op::HardSigmoid {
            alpha: np.attr_float("alpha").unwrap_or(0.2),
            beta: np.attr_float("beta").unwrap_or(0.5),
        }),
        "Erf" => Ok(Op::Erf),
        "Clip" => Ok(Op::Clip),
        "Softmax" => Ok(Op::Softmax {
            axis: np.attr_int("axis").unwrap_or(-1),
        }),
        "Equal" => Ok(Op::Equal),
        "Greater" => Ok(Op::Greater),
        "GreaterOrEqual" => Ok(Op::GreaterOrEqual),
        "Less" => Ok(Op::Less),
        "And" => Ok(Op::And),
        "Where" => Ok(Op::Where),
        "Transpose" => Ok(Op::Transpose {
            perm: np
                .attr_ints("perm")
                .map(ints_to_usize)
                .unwrap_or_default(),
        }),
        "Reshape" => Ok(Op::Reshape {
            allowzero: np.attr_int("allowzero").unwrap_or(0) != 0,
        }),
        "Concat" => Ok(Op::Concat {
            axis: np.attr_int("axis").ok_or(GraphError::MissingAttribute {
                op_type: "Concat".into(),
                attr: "axis",
            })?,
        }),
        "Split" => Ok(Op::Split {
            axis: np.attr_int("axis").unwrap_or(0),
            num_outputs: np.attr_int("num_outputs").map(|v| v.max(0) as usize),
        }),
        "Slice" => Ok(Op::Slice),
        "Gather" => Ok(Op::Gather {
            axis: np.attr_int("axis").unwrap_or(0),
        }),
        "ScatterND" => Ok(Op::ScatterND),
        "Expand" => Ok(Op::Expand),
        "Tile" => Ok(Op::Tile),
        "Squeeze" => Ok(Op::Squeeze {
            axes: np.attr_ints("axes").map(|s| s.to_vec()),
        }),
        "Unsqueeze" => Ok(Op::Unsqueeze {
            axes: np.attr_ints("axes").map(|s| s.to_vec()),
        }),
        "Shape" => Ok(Op::Shape {
            start: np.attr_int("start"),
            end: np.attr_int("end"),
        }),
        "Size" => Ok(Op::Size),
        "Cast" => {
            let to = np.attr_int("to").ok_or(GraphError::MissingAttribute {
                op_type: "Cast".into(),
                attr: "to",
            })?;
            let dt = DataType::from_u32(to as u32).map_err(|e| GraphError::InvalidAttribute {
                op_type: "Cast".into(),
                detail: e.to_string(),
            })?;
            Ok(Op::Cast { to: dt })
        }
        "Constant" => {
            let value = np
                .attr_tensor("value")
                .cloned()
                .ok_or(GraphError::MissingAttribute {
                    op_type: "Constant".into(),
                    attr: "value",
                })?;
            Ok(Op::Constant { value })
        }
        "ConstantOfShape" => {
            let value = np
                .attr_tensor("value")
                .cloned()
                .unwrap_or_else(|| TensorProto::from_f32("const_of_shape_zero", vec![1], &[0.0]));
            Ok(Op::ConstantOfShape { value })
        }
        "Identity" => Ok(Op::Identity),
        "DynamicQuantizeLinear" => Ok(Op::DynamicQuantizeLinear),
        "If" => {
            let outer_map: HashMap<String, TensorInfo> = parent
                .tensors
                .iter()
                .map(|t| (t.name.clone(), t.clone()))
                .collect();
            let then_gp = np
                .attr_graph("then_branch")
                .ok_or(GraphError::MissingAttribute {
                    op_type: "If".into(),
                    attr: "then_branch",
                })?;
            let else_gp = np
                .attr_graph("else_branch")
                .ok_or(GraphError::MissingAttribute {
                    op_type: "If".into(),
                    attr: "else_branch",
                })?;
            Ok(Op::If(IfAttrs {
                then_branch: Box::new(IrGraph::from_graph_proto(then_gp, Some(&outer_map))?),
                else_branch: Box::new(IrGraph::from_graph_proto(else_gp, Some(&outer_map))?),
            }))
        }
        other => Err(GraphError::UnsupportedOp {
            op_type: other.to_owned(),
            node: np.name.clone(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_graph(name: &str) -> IrGraph {
        IrGraph {
            name: name.into(),
            tensors: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            weights: HashMap::new(),
            name_to_id: HashMap::new(),
        }
    }

    /// `x[1,3,H,W] -> Conv(3->4,1x1) -> Relu -> y`, H/W dynamic.
    fn conv_graph() -> IrGraph {
        let mut g = empty_graph("conv");
        let inp = g.register_tensor(
            "x".into(),
            DataType::Float,
            Some(vec![Some(1), Some(3), None, None]),
            false,
            true,
            false,
        );
        g.inputs.push(inp);
        let w = g.register_tensor(
            "w".into(),
            DataType::Float,
            Some(vec![Some(4), Some(3), Some(1), Some(1)]),
            true,
            false,
            false,
        );
        g.weights.insert(
            w,
            TensorProto::from_f32("w", vec![4, 3, 1, 1], &vec![0.25; 12]),
        );
        let c0 = g.register_tensor("c0".into(), DataType::Float, None, false, false, false);
        let y = g.register_tensor("y".into(), DataType::Float, None, false, false, true);
        g.outputs.push(y);
        g.nodes.push(IrNode {
            id: NodeId(0),
            name: "conv".into(),
            op: Op::Conv(ConvAttrs {
                kernel_shape: Some(vec![1, 1]),
                strides: vec![1, 1],
                pads: vec![0, 0, 0, 0],
                dilations: vec![1, 1],
                group: 1,
            }),
            inputs: vec![Some(inp), Some(w)],
            outputs: vec![Some(c0)],
        });
        g.nodes.push(IrNode {
            id: NodeId(1),
            name: "relu".into(),
            op: Op::Relu,
            inputs: vec![Some(c0)],
            outputs: vec![Some(y)],
        });
        g
    }

    #[test]
    fn execution_partition_separates_pixels_from_sizes() {
        let mut g = conv_graph();
        // Add a size chain: Shape(c0) -> Gather(0) -> Unsqueeze(0).
        let shape_t = g.register_tensor("c0_shape".into(), DataType::Int64, None, false, false, false);
        let idx = g.register_tensor("idx".into(), DataType::Int64, Some(vec![Some(0)]), true, false, false);
        g.weights.insert(idx, TensorProto::from_i64("idx", vec![1], &[0]));
        let s0 = g.register_tensor("s0".into(), DataType::Int64, None, false, false, false);
        let s1 = g.register_tensor("s1".into(), DataType::Int64, None, false, false, false);
        g.nodes.push(IrNode { id: NodeId(2), name: "shape".into(), op: Op::Shape { start: None, end: None }, inputs: vec![Some(g.name_to_id["c0"])], outputs: vec![Some(shape_t)] });
        g.nodes.push(IrNode { id: NodeId(3), name: "gather".into(), op: Op::Gather { axis: 0 }, inputs: vec![Some(shape_t), Some(idx)], outputs: vec![Some(s0)] });
        g.nodes.push(IrNode { id: NodeId(4), name: "unsq".into(), op: Op::Unsqueeze { axes: Some(vec![0]) }, inputs: vec![Some(s0)], outputs: vec![Some(s1)] });

        let partition = g.execution_partition();
        assert_eq!(partition.nodes.len(), 5);
        assert_eq!(partition.nodes[0], NodePartition::Device, "Conv is real math");
        assert_eq!(partition.nodes[1], NodePartition::Device, "Relu is real math");
        assert_eq!(partition.nodes[2], NodePartition::ShapeMetadataOnly, "Shape reads metadata only");
        assert_eq!(partition.nodes[3], NodePartition::ShapeMetadataOnly);
        assert_eq!(partition.nodes[4], NodePartition::ShapeMetadataOnly);
        assert!(partition.is_metadata_tensor(shape_t));
        assert!(partition.is_metadata_tensor(s1));
        assert!(!partition.is_metadata_tensor(g.name_to_id["c0"]));
        assert_eq!(partition.metadata_node_count(), 3);
        assert_eq!(partition.device_node_count(), 2);
        // Both device nodes are dynamic before any resolution.
        assert_eq!(partition.dynamic_device_nodes, vec![NodeId(0), NodeId(1)]);
    }

    #[test]
    fn graph_inputs_and_outputs_are_never_metadata_tensors() {
        let mut g = empty_graph("io_meta");
        let inp = g.register_tensor("x".into(), DataType::Int64, Some(vec![Some(4)]), false, true, false);
        g.inputs.push(inp);
        let out = g.register_tensor("y".into(), DataType::Int64, None, false, false, true);
        g.outputs.push(out);
        g.nodes.push(IrNode { id: NodeId(0), name: "id".into(), op: Op::Identity, inputs: vec![Some(inp)], outputs: vec![Some(out)] });
        let partition = g.execution_partition();
        // Even an Int64 graph input is data the caller binds, not a size the
        // planner may compute; and an `Identity` over it is not metadata.
        assert!(!partition.is_metadata_tensor(inp));
        assert!(!partition.is_metadata_tensor(out));
        assert_eq!(partition.nodes[0], NodePartition::Device);
    }

    #[test]
    fn apply_runtime_input_shapes_validates_names_rank_and_zero_dims() {
        let mut g = conv_graph();
        let ok = HashMap::from([("x".to_string(), vec![1, 3, 40, 40])]);
        g.apply_runtime_input_shapes(&ok).expect("valid binding");
        assert_eq!(
            g.tensors[g.name_to_id["x"].0].static_shape(),
            Some(vec![1, 3, 40, 40])
        );

        let mut g = conv_graph();
        let unknown = HashMap::from([("nope".to_string(), vec![1, 3, 40, 40])]);
        assert!(matches!(
            g.apply_runtime_input_shapes(&unknown),
            Err(GraphError::InvalidInputShape { .. })
        ));

        let mut g = conv_graph();
        let not_input = HashMap::from([("y".to_string(), vec![1, 4, 40, 40])]);
        assert!(matches!(
            g.apply_runtime_input_shapes(&not_input),
            Err(GraphError::InvalidInputShape { .. })
        ));

        let mut g = conv_graph();
        let wrong_rank = HashMap::from([("x".to_string(), vec![1, 3, 40])]);
        assert!(matches!(
            g.apply_runtime_input_shapes(&wrong_rank),
            Err(GraphError::InvalidInputShape { .. })
        ));

        let mut g = conv_graph();
        let zero = HashMap::from([("x".to_string(), vec![1, 3, 0, 40])]);
        assert!(matches!(
            g.apply_runtime_input_shapes(&zero),
            Err(GraphError::InvalidInputShape { .. })
        ));
    }

    #[test]
    fn reset_inferred_shapes_keeps_declarations_only() {
        let mut g = conv_graph();
        let ok = HashMap::from([("x".to_string(), vec![1, 3, 40, 40])]);
        g.apply_runtime_input_shapes(&ok).unwrap();
        g.infer_shapes(&HashMap::new()).unwrap();
        assert_eq!(
            g.tensors[g.name_to_id["y"].0].static_shape(),
            Some(vec![1, 4, 40, 40])
        );

        g.reset_inferred_shapes();
        // Intermediates and inferred graph outputs go back to unknown, so a
        // re-plan cannot inherit the previous resolution's shape.
        assert!(g.tensors[g.name_to_id["c0"].0].static_shape().is_none());
        assert!(g.tensors[g.name_to_id["y"].0].static_shape().is_none());
        // Weights keep their declared dims, and the bound input keeps its shape
        // so the next binding can still be rank-checked.
        assert_eq!(
            g.tensors[g.name_to_id["w"].0].static_shape(),
            Some(vec![4, 3, 1, 1])
        );
        assert_eq!(
            g.tensors[g.name_to_id["x"].0].static_shape(),
            Some(vec![1, 3, 40, 40])
        );
    }

    #[test]
    fn input_shapes_reports_only_resolved_inputs() {
        let mut g = conv_graph();
        assert!(g.input_shapes().is_empty(), "H/W are still dynamic");
        let ok = HashMap::from([("x".to_string(), vec![1, 3, 40, 40])]);
        g.apply_runtime_input_shapes(&ok).unwrap();
        assert_eq!(g.input_shapes().get("x"), Some(&vec![1, 3, 40, 40]));
    }

    #[test]
    fn has_dynamic_device_shapes_tracks_the_activation_shapes() {
        let mut g = conv_graph();
        assert!(g.has_dynamic_device_shapes());
        let ok = HashMap::from([("x".to_string(), vec![1, 3, 40, 40])]);
        g.apply_runtime_input_shapes(&ok).unwrap();
        g.infer_shapes(&HashMap::new()).unwrap();
        assert!(!g.has_dynamic_device_shapes());
    }

    #[test]
    fn subject_masking_contract_accepts_a_dynamic_fpn_and_rejects_unknown_ops() {
        let mut g = conv_graph();
        // A `Resize` driven by a shape chain, as in the real FPN.
        let shape_t = g.register_tensor("y_shape".into(), DataType::Int64, None, false, false, false);
        let sizes = g.register_tensor("sizes".into(), DataType::Int64, None, false, false, false);
        let up = g.register_tensor("up".into(), DataType::Float, None, false, false, true);
        g.outputs.push(up);
        g.nodes.push(IrNode { id: NodeId(2), name: "shape".into(), op: Op::Shape { start: None, end: None }, inputs: vec![Some(g.name_to_id["y"])], outputs: vec![Some(shape_t)] });
        g.nodes.push(IrNode { id: NodeId(3), name: "cast".into(), op: Op::Cast { to: DataType::Float }, inputs: vec![Some(shape_t)], outputs: vec![Some(sizes)] });
        g.nodes.push(IrNode {
            id: NodeId(4),
            name: "resize".into(),
            op: Op::Resize(ResizeAttrs {
                mode: ResizeMode::Nearest,
                coord_mode: CoordTransformMode::HalfPixel,
                nearest_mode: NearestMode::RoundPreferFloor,
                cubic_coeff_a: -0.75,
            }),
            inputs: vec![Some(g.name_to_id["y"]), None, None, Some(sizes)],
            outputs: vec![Some(up)],
        });

        let contract = DynamicShapeContract::subject_masking();
        let violations = contract.check(&g);
        assert!(
            violations.is_empty(),
            "a Shape -> Cast -> Resize FPN must satisfy the contract: {violations:?}"
        );
        contract.enforce(&g).expect("contract holds");
    }

    #[test]
    fn a_declared_device_op_is_accepted_on_pixels() {
        // DynamicQuantizeLinear is declared Device and runs on an activation.
        let mut g = empty_graph("dql");
        let x = g.register_tensor("x".into(), DataType::Float, Some(vec![Some(2), Some(4)]), false, true, false);
        g.inputs.push(x);
        let y = g.register_tensor("y".into(), DataType::Uint8, None, false, false, false);
        let sc = g.register_tensor("sc".into(), DataType::Float, None, false, false, false);
        let zp = g.register_tensor("zp".into(), DataType::Uint8, None, false, false, false);
        g.nodes.push(IrNode { id: NodeId(0), name: "dql".into(), op: Op::DynamicQuantizeLinear, inputs: vec![Some(x)], outputs: vec![Some(y), Some(sc), Some(zp)] });
        g.outputs.push(y);
        let contract = DynamicShapeContract::subject_masking();
        assert!(contract.check(&g).is_empty(), "{:?}", contract.check(&g));
    }

    #[test]
    fn contract_reports_an_undeclared_op_by_name() {
        // Use an op the contract really does not list.
        let contract = DynamicShapeContract::subject_masking();
        let mut g2 = empty_graph("undeclared");
        let x = g2.register_tensor("x".into(), DataType::Float, Some(vec![Some(2), Some(4)]), false, true, false);
        g2.inputs.push(x);
        let y = g2.register_tensor("y".into(), DataType::Float, None, false, false, true);
        g2.outputs.push(y);
        g2.nodes.push(IrNode { id: NodeId(0), name: "matmul_integer".into(), op: Op::MatMulInteger, inputs: vec![Some(x), Some(x)], outputs: vec![Some(y)] });

        let violations = contract.check(&g2);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].op, "MatMulInteger");
        assert_eq!(violations[0].node_name, "matmul_integer");
        assert!(violations[0].reason.contains("no declared coverage"));
        let err = contract.enforce(&g2).expect_err("undeclared op must fail");
        assert!(format!("{err}").contains("MatMulInteger"));
    }

    #[test]
    fn contract_rejects_a_device_op_scheduled_as_metadata() {
        // A contract that calls `Add` Device must fail on a size `Add`.
        let mut g = empty_graph("add_size");
        let a = g.register_tensor("a".into(), DataType::Int64, Some(vec![Some(2)]), true, false, false);
        g.weights.insert(a, TensorProto::from_i64("a", vec![2], &[1, 2]));
        let b = g.register_tensor("b".into(), DataType::Int64, Some(vec![Some(2)]), true, false, false);
        g.weights.insert(b, TensorProto::from_i64("b", vec![2], &[3, 4]));
        let y = g.register_tensor("y".into(), DataType::Int64, None, false, false, true);
        g.outputs.push(y);
        g.nodes.push(IrNode { id: NodeId(0), name: "add".into(), op: Op::Add, inputs: vec![Some(a), Some(b)], outputs: vec![Some(y)] });

        let mut contract = DynamicShapeContract::subject_masking();
        for r in &mut contract.requirements {
            if r.op == "Add" {
                r.coverage = OpCoverage::Device;
            }
        }
        let violations = contract.check(&g);
        assert_eq!(violations.len(), 1);
        assert!(violations[0].reason.contains("declared Device"));
    }

    #[test]
    fn contract_rejects_a_shape_metadata_op_that_runs_on_pixels() {
        // A contract that calls `Add` ShapeMetadata must fail on `Add(x, x)`.
        let mut g = empty_graph("add_pixels");
        let x = g.register_tensor("x".into(), DataType::Float, Some(vec![Some(1), Some(3)]), false, true, false);
        g.inputs.push(x);
        let y = g.register_tensor("y".into(), DataType::Float, None, false, false, true);
        g.outputs.push(y);
        g.nodes.push(IrNode { id: NodeId(0), name: "add".into(), op: Op::Add, inputs: vec![Some(x), Some(x)], outputs: vec![Some(y)] });

        let contract = DynamicShapeContract::subject_masking();
        let violations = contract.check(&g);
        assert_eq!(violations.len(), 1);
        assert!(violations[0].reason.contains("operates on real tensor data"));
    }

    #[test]
    fn contract_rejects_a_folded_op_that_is_still_present() {
        let mut g = empty_graph("identity");
        let x = g.register_tensor("x".into(), DataType::Float, Some(vec![Some(1)]), false, true, false);
        g.inputs.push(x);
        let y = g.register_tensor("y".into(), DataType::Float, None, false, false, true);
        g.outputs.push(y);
        g.nodes.push(IrNode { id: NodeId(0), name: "id".into(), op: Op::Identity, inputs: vec![Some(x)], outputs: vec![Some(y)] });

        let mut contract = DynamicShapeContract::subject_masking();
        for r in &mut contract.requirements {
            if r.op == "Identity" {
                r.coverage = OpCoverage::Folded;
            }
        }
        let violations = contract.check(&g);
        assert_eq!(violations.len(), 1);
        assert!(violations[0].reason.contains("still present"));
    }

    #[test]
    fn op_inventory_lists_every_distinct_operator() {
        let g = conv_graph();
        let inventory = g.op_inventory();
        assert_eq!(inventory.get("Conv"), Some(&1));
        assert_eq!(inventory.get("Relu"), Some(&1));
        assert_eq!(inventory.len(), 2);
    }

    #[test]
    fn op_metadata_set_matches_the_cpu_evaluator() {
        use crate::native_infer::cpu_shape_eval::is_cpu_shape_op;
        for op in [
            Op::Shape { start: None, end: None },
            Op::Size,
            Op::Gather { axis: 0 },
            Op::Slice,
            Op::Concat { axis: 0 },
            Op::Reshape { allowzero: false },
            Op::Add,
            Op::Cast { to: DataType::Float },
            Op::Where,
        ] {
            assert!(op.is_shape_metadata_op(), "{} must be metadata-capable", op.name());
            assert!(is_cpu_shape_op(&op));
        }
        for op in [Op::Conv(ConvAttrs { kernel_shape: None, strides: vec![1, 1], pads: vec![0, 0, 0, 0], dilations: vec![1, 1], group: 1 }), Op::Relu, Op::Softmax { axis: -1 }] {
            assert!(!op.is_shape_metadata_op(), "{} must never run on the CPU", op.name());
            assert!(!is_cpu_shape_op(&op));
        }
    }
}
