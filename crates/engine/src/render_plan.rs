//! Compiled render graph: the execution view of a saved node graph.
//!
//! [`layers::NodeGraph`] is the editable topology the user builds and saves in
//! `AdjustmentSet::nodes`. This module compiles it into a [`RenderPlan`]: which
//! nodes the output depends on, in what deterministic order they run, which
//! nodes a document change dirties, and which cache identity a node result
//! carries. It never mutates the saved document and never touches pixels.
//!
//! # Saved topology versus execution
//!
//! The document is the source of truth. A plan is derived and may be thrown
//! away at any time; compiling the same graph twice is required to produce the
//! same plan. The plan deliberately does **not** repair the document: callers
//! that want row/node repair use [`layers::NodeGraph::repaired`] or
//! [`RenderPlan::compile_document`], which applies the same repair the render
//! and export paths use.
//!
//! [`RenderPlan::compile`] delegates evaluation order, layer pruning and the
//! dangling-link/mixer-gap warnings to [`layers::NodeGraph::plan`] rather than
//! keeping a second graph walk. It adds only the typed dependency map/kinds
//! and two reports `plan()` does not make: a serial node with no input, and
//! detached non-layer nodes in `pruned`.
//!
//! # Semantics
//!
//! * `order` contains every node the output reaches (including the
//!   [`NodeGraph::INPUT`] and [`NodeGraph::OUTPUT`] markers, which are part of
//!   the evaluation contract). Every node follows everything that feeds it.
//!   Input indices decide the tie-break for mixer branches, matching the
//!   existing renderer: a higher input number is stacked on top, so it is
//!   evaluated later.
//! * `pruned` contains the nodes the renderer would not execute — detached
//!   branches, orphan mixers, detached cycles. Pruning is reported, never
//!   silent. Layer pruning matches [`layers::NodeGraph::plan`] exactly; this
//!   module only adds detached non-layer nodes to the report. A `Layer` the
//!   output reaches but the input marker does not is listed in `pruned` even
//!   though it appears in `order`, because the renderer skips it. The `INPUT`
//!   and `OUTPUT` markers are structural and are never listed as pruned.
//! * A cycle the output depends on is [`GraphError::Cycle`], naming the loop
//!   members. A detached cycle is pruned: it cannot change a rendered frame.
//! * A missing input is a [`GraphWarning`], not a refusal. A serial node with
//!   no input and a mixer with a gap both still compile; the renderer decides
//!   what that means. Dangling links are dropped and reported.
//!
//! # Dirty propagation
//!
//! [`dirty_nodes`] compares only the parameter subset each node consumes:
//!
//! * `Input` consumes the background/global adjustments (everything in
//!   [`AdjustmentSet`] except `layers`, `nodes` and the ephemeral producer
//!   inputs). A global edit therefore dirties the input and every consumer of
//!   it.
//! * A `Layer` node consumes its matching [`Layer`] row: kind, enabled state,
//!   opacity, mask, local adjustments and cover arrows. Editing another row —
//!   or renaming this one — does not dirty it.
//! * Mixers consume no parameters of their own. They are dirtied only through
//!   their inputs.
//!
//! Crop/rotation/keystone (`geometry`) and lens remapping (`lens`) are
//! *global-geometry*: they change the pixel grid every node samples, so a
//! change sets [`DirtySet::global`] and invalidates **every** node in the plan,
//! not only the locally edited subgraph. Likewise a topology change (node ids /
//! kinds / links; node positions are layout only) invalidates the whole plan.
//! The caller must compile the `next` plan before asking for a dirty set.
//!
//! The parameter fingerprint used for dirty comparison is the same byte
//! encoding used by [`RenderPlan::cache_key`], so "consumed subset" cannot mean
//! two different things in two places. Fields marked `#[serde(skip)]` on
//! adjustments (for example a hydrated LCC grid or lens distortion curve) are
//! runtime inputs, not document edits; they belong in the caller's revision or
//! source identity, not in this comparison.
//!
//! # Cache identity
//!
//! [`NodeCacheKey`] is a stable FNV-1a hash of: a version tag, the source
//! identity, the node id, the caller's node revision/fingerprint, the node's
//! parameter subset (serialized with `serde_json`, whose struct field order is
//! fixed), the ROI, the color space, the precision, the algorithm version, and
//! a backend-equivalence tag. Backends with different equivalence tags never
//! share keys; two backends explicitly declared equivalent (same
//! [`BackendTag::equivalence`]) do.
//!
//! # Limits
//!
//! * Node positions are layout, not pixels, and never dirty a node or change a
//!   key.
//! * Mask `Copy { from_layer }` is a *data* dependency that is not expressed as
//!   a [`NodeLink`]. It is out of scope here: editing the source layer dirties
//!   the source node, not the copying node. Callers that start using copy masks
//!   as render inputs need an explicit edge or an additional seed.
//! * The plan is a pure compile. Execution scheduling, GPU/CPU dispatch and
//!   pixel work stay in the renderer.
//!
//! # Fine-grained stages
//!
//! [`dirty_nodes`] answers "which nodes of the user's graph re-run" and is
//! deliberately conservative: a geometry or topology change invalidates every
//! node. [`dirty_stages`] is the stage-level companion the per-stage caches
//! use. It models the imaging pipeline as [`ComputeStage`]s (RAW decode →
//! demosaic → base colour → tone → local → portrait → denoise → sharpen →
//! output) with [`ComputeStage::FaceAnalysis`] as a branch off the demosaiced
//! frame. Comparing only the parameters each stage consumes gives the exact
//! minimal downstream-closed [`StageMask`]: an exposure edit leaves the RAW
//! decode and the face analysis valid, and a whitening (`pc:*`) edit leaves
//! the face analysis valid too.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::{
    AdjustmentSet, BaseCharacteristics, BlackWhite, Clarity, ColorBalance,
    ColorBalanceGains, ColorEditor, CoverPatch, Curves, Dehaze, Exposure, FilmGrain,
    Geometry, GraphError, GraphWarning, HighDynamicRange, Layer, LayerKind, LensCorrection,
    Levels, LocalAdjustments, Mask, Moire, NodeGraph, NodeKind, NodeLink, NoiseReduction,
    RetouchFace, Sharpening, Spot, Vignetting, WhiteBalance,
};

/// A node id in the saved graph.
pub type NodeId = u64;

// ───────────────────────────── plan ─────────────────────────────

/// The compiled execution view of one [`NodeGraph`].
///
/// See the module docs for the exact ordering, pruning and warning rules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderPlan {
    /// Every node the output depends on, in evaluation order: a node always
    /// follows everything that feeds it. Includes [`NodeGraph::INPUT`] and
    /// [`NodeGraph::OUTPUT`] when the graph declares them.
    pub order: Vec<NodeId>,
    /// Real nodes the output does not reach, sorted by id. Reported, not
    /// silently dropped.
    pub pruned: Vec<NodeId>,
    /// Structural details that still compile. Duplicates are not emitted.
    pub warnings: Vec<GraphWarning>,
    /// Direct dependencies of each node in `order`, in input order.
    inputs: BTreeMap<NodeId, Vec<NodeId>>,
    /// Node kind, for every node the graph declares.
    kinds: BTreeMap<NodeId, NodeKind>,
}

impl RenderPlan {
    /// Compiles `graph` exactly as saved. Does not repair missing rows/nodes
    /// and does not read any layer data.
    ///
    /// Ordering, layer pruning and the dangling/mixer warnings are delegated
    /// to [`NodeGraph::plan`], the one implementation of graph reachability
    /// and evaluation order. This module only derives the typed dependency map
    /// and kinds that dirty tracking and cache keys need, and adds two reports
    /// `plan()` does not make:
    ///
    /// * a serial [`NodeKind::Layer`] on the output path with no input is a
    ///   [`GraphWarning::MissingInput`] (the renderer's `plan()` only checks
    ///   mixer gaps);
    /// * a detached node that is not a `Layer` (a mixer, for example) is added
    ///   to [`Self::pruned`], because `plan().pruned` lists only layer rows.
    ///
    /// Consequently `Self::order` is byte-for-byte `plan().order`, and every
    /// id in `plan().pruned` is in `Self::pruned`. As in `plan()`, a `Layer`
    /// the output reaches but the input marker does not is still listed as
    /// pruned: the renderer skips it, so the execution view reports that.
    pub fn compile(graph: &NodeGraph) -> Result<Self, GraphError> {
        let base = graph.plan()?;

        let mut kinds: BTreeMap<NodeId, NodeKind> = BTreeMap::new();
        for node in &graph.nodes {
            // A duplicate id is malformed; the first declaration wins so the
            // plan stays deterministic instead of depending on scan order.
            kinds.entry(node.id).or_insert(node.kind);
        }

        // Same validity rule as `plan()`: an edge with an endpoint the graph
        // does not contain is dropped. Sort by (to, input, from) so the
        // dependency map never depends on stored edge order; when two edges
        // claim the same input, the smaller source id wins (stable, though
        // arbitrary).
        let ids: BTreeSet<NodeId> = graph.nodes.iter().map(|node| node.id).collect();
        let mut links: Vec<NodeLink> = graph
            .links
            .iter()
            .copied()
            .filter(|link| ids.contains(&link.from) && ids.contains(&link.to))
            .collect();
        links.sort_by_key(|link| (link.to, link.input, link.from));
        links.dedup_by_key(|link| (link.to, link.input));

        let mut direct: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        for link in &links {
            direct.entry(link.to).or_default().push(link.from);
        }

        let mut warnings = base.warnings.clone();
        for id in &base.order {
            if kinds.get(id) == Some(&NodeKind::Layer)
                && direct.get(id).is_none_or(Vec::is_empty)
            {
                warnings.push(GraphWarning::MissingInput { node: *id, input: 0 });
            }
        }

        let mut pruned = base.pruned.clone();
        for node in &graph.nodes {
            if node.id == NodeGraph::INPUT || node.id == NodeGraph::OUTPUT {
                continue;
            }
            if !base.order.contains(&node.id) && !pruned.contains(&node.id) {
                pruned.push(node.id);
            }
        }
        pruned.sort_unstable();
        pruned.dedup();

        let inputs = base
            .order
            .iter()
            .map(|id| (*id, direct.get(id).cloned().unwrap_or_default()))
            .collect();

        Ok(Self { order: base.order, pruned, warnings, inputs, kinds })
    }

    /// Compiles a saved document: repairs the stored graph against its layer
    /// rows exactly as the render/export path does, then compiles it. Reports
    /// layer rows without nodes and nodes without rows as warnings.
    ///
    /// A document with no stored graph is the legacy serial chain over
    /// `document.layers`, the same shape [`crate::layered`] renders.
    pub fn compile_document(document: &AdjustmentSet) -> Result<Self, GraphError> {
        let graph = document.nodes.clone().unwrap_or_default().repaired(&document.layers);
        let mut plan = Self::compile(&graph)?;
        if let Some(stored) = &document.nodes {
            for node in &stored.nodes {
                if node.kind == NodeKind::Layer
                    && !document.layers.iter().any(|row| row.id == node.id)
                {
                    plan.warnings.push(GraphWarning::LayerWithoutRow { id: node.id });
                }
            }
            for row in &document.layers {
                if stored.node(row.id).is_none() {
                    plan.warnings.push(GraphWarning::RowWithoutNode { id: row.id });
                }
            }
        }
        Ok(plan)
    }

    /// Direct dependencies of `node`, in input order. Empty for the input
    /// marker, pruned nodes and unknown ids.
    pub fn dependencies(&self, node: NodeId) -> &[NodeId] {
        self.inputs.get(&node).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Every node that directly consumes `node`, in evaluation order.
    pub fn consumers(&self, node: NodeId) -> Vec<NodeId> {
        self.order
            .iter()
            .copied()
            .filter(|id| self.inputs.get(id).is_some_and(|inputs| inputs.contains(&node)))
            .collect()
    }

    /// Whether the output depends on `node` in this plan.
    pub fn contains(&self, node: NodeId) -> bool {
        self.order.contains(&node)
    }

    /// The kind recorded for `node`, if the graph declares it.
    pub fn kind(&self, node: NodeId) -> Option<NodeKind> {
        self.kinds.get(&node).copied()
    }

    /// The cache key for one node result under `ctx`.
    ///
    /// `revision` is the caller's node revision/fingerprint: a document
    /// revision, a dependency-chain hash, or a fingerprint of runtime inputs
    /// that are not stored on the document. The node's persisted parameter
    /// subset is added here, so two documents that differ only in this node's
    /// parameters produce different keys.
    ///
    /// Returns `None` when the node is not in the plan, a `Layer` node has no
    /// row, or the parameter encoding fails (which should not happen for these
    /// types). Never panics on a missing row.
    pub fn cache_key(
        &self,
        document: &AdjustmentSet,
        node: NodeId,
        revision: u64,
        ctx: &CacheContext<'_>,
    ) -> Option<NodeCacheKey> {
        if !self.kinds.contains_key(&node) {
            return None;
        }
        let params = node_params(document, node, self.kind(node)?)?;
        Some(NodeCacheKey { node, revision, hash: ctx.hash(node, revision, &params) })
    }

    /// The recursive fingerprint of `node`'s output: this node's parameter
    /// subset plus, transitively, everything that feeds it. Pass it as
    /// [`Self::cache_key`]'s `revision` to get an *incremental* node key.
    ///
    /// Because the fingerprint is recursive only over the node's own inputs, an
    /// edit to a sibling branch leaves this node's revision — and therefore its
    /// cache key — untouched, while every node downstream of the edited branch
    /// gets a new one. That is the key a per-node result cache must use to
    /// re-run exactly the changed subgraph.
    ///
    /// Uses the same repaired graph and the same parameter encoding as the
    /// dirty comparison (`layer_params`), so a revision change is exactly a
    /// recompute need. Returns `None` when `node` is not on the render path.
    pub fn node_revision(&self, document: &AdjustmentSet, node: NodeId) -> Option<u64> {
        if !self.contains(node) {
            return None;
        }
        let graph = document
            .nodes
            .clone()
            .unwrap_or_default()
            .repaired(&document.layers);
        Some(graph.fingerprints(&document.layers).get(&node).copied().unwrap_or(0))
    }

    /// Records every node in the plan as executed. The sentinels
    /// [`NodeGraph::INPUT`] and [`NodeGraph::OUTPUT`] are recorded too, because
    /// they are part of `order`; tests that count pixel work should filter to
    /// `Layer` ids.
    pub fn record_all(&self, recorder: &mut ExecutionRecorder) {
        for id in &self.order {
            recorder.record(*id);
        }
    }

    /// Records the nodes a render would re-execute for `dirty`: the dirty
    /// closure in evaluation order. This is the scheduling hook that lets a
    /// test prove reuse without rendering.
    ///
    /// [`DirtySet::global`] records the whole plan. Otherwise only
    /// [`DirtySet::nodes`] are recorded; a dirty set is already the
    /// downstream-closed set produced by [`dirty_nodes`].
    pub fn record_runs(&self, dirty: &DirtySet, recorder: &mut ExecutionRecorder) {
        if dirty.global {
            self.record_all(recorder);
            return;
        }
        for id in &self.order {
            if dirty.contains(*id) {
                recorder.record(*id);
            }
        }
    }
}

// ───────────────────────────── dirty sets ─────────────────────────────

/// Nodes that must re-run for a document change, in evaluation order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirtySet {
    /// Dirty nodes, downstream-closed, in evaluation order.
    pub nodes: Vec<NodeId>,
    /// A global-geometry or topology change invalidated the whole plan, not a
    /// local subgraph. `nodes` already contains every node in that case; this
    /// flag is for diagnostics and for [`RenderPlan::record_runs`].
    pub global: bool,
}

impl DirtySet {
    /// Every node in `plan` is dirty (first render, structural change).
    pub fn all(plan: &RenderPlan) -> Self {
        Self { nodes: plan.order.clone(), global: true }
    }

    pub fn contains(&self, node: NodeId) -> bool {
        self.nodes.contains(&node)
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// The nodes a change from `previous` to `next` dirties under `plan`.
///
/// `plan` must be the plan compiled for `next`. Only each node's consumed
/// parameter subset is compared; a sibling's edit leaves it untouched. The
/// result is downstream-closed: every consumer of a dirty node is dirty. A
/// global-geometry (crop/rotation/keystone/lens) or topology change dirties
/// every node in the plan and sets [`DirtySet::global`].
pub fn dirty_nodes(
    previous: &AdjustmentSet,
    next: &AdjustmentSet,
    plan: &RenderPlan,
) -> DirtySet {
    // A changed sampling grid or wiring invalidates every cached result, even
    // nodes whose own parameters did not move. Node positions are layout and
    // deliberately excluded.
    if global_geometry_changed(previous, next) || topology_changed(previous, next) {
        return DirtySet::all(plan);
    }

    let mut seeds: BTreeSet<NodeId> = BTreeSet::new();

    // The input marker carries every background/global adjustment.
    if global_params_changed(previous, next) {
        seeds.insert(NodeGraph::INPUT);
    }

    for id in &plan.order {
        if *id == NodeGraph::INPUT || *id == NodeGraph::OUTPUT {
            continue;
        }
        if plan.kind(*id) != Some(NodeKind::Layer) {
            // Mixers have no parameters of their own; they dirty through
            // their inputs.
            continue;
        }
        let before = previous.layers.iter().find(|row| row.id == *id);
        let after = next.layers.iter().find(|row| row.id == *id);
        if layer_params(before) != layer_params(after) {
            seeds.insert(*id);
        }
    }

    // Close over consumers. `plan.consumers` is in evaluation order, and the
    // final filter preserves plan order, so scheduling stays deterministic.
    let mut dirty: BTreeSet<NodeId> = BTreeSet::new();
    let mut queue: Vec<NodeId> = seeds.iter().copied().collect();
    while let Some(id) = queue.pop() {
        if !dirty.insert(id) {
            continue;
        }
        queue.extend(plan.consumers(id));
    }

    DirtySet {
        nodes: plan.order.iter().copied().filter(|id| dirty.contains(id)).collect(),
        global: false,
    }
}

/// The consumed subset of a document, serialized. `None` means "no document",
/// used for comparisons against missing rows.
fn global_params(document: &AdjustmentSet) -> Option<Vec<u8>> {
    #[derive(Serialize)]
    struct GlobalParams<'a> {
        base: &'a BaseCharacteristics,
        white_balance: &'a WhiteBalance,
        exposure: &'a Exposure,
        hdr: &'a HighDynamicRange,
        levels: &'a Levels,
        curves: &'a Curves,
        clarity: &'a Clarity,
        dehaze: &'a Dehaze,
        vignetting: &'a Vignetting,
        color_balance: &'a ColorBalance,
        color_balance_gains: &'a Option<ColorBalanceGains>,
        color_editor: &'a ColorEditor,
        black_white: &'a BlackWhite,
        sharpening: &'a Sharpening,
        noise_reduction: &'a NoiseReduction,
        film_grain: &'a FilmGrain,
        moire: &'a Moire,
        lens: &'a LensCorrection,
        geometry: &'a Geometry,
        spots: &'a [Spot],
        retouch: &'a [RetouchFace],
        style: &'a Option<String>,
        extra: &'a BTreeMap<String, f32>,
    }
    let params = GlobalParams {
        base: &document.base,
        white_balance: &document.white_balance,
        exposure: &document.exposure,
        hdr: &document.hdr,
        levels: &document.levels,
        curves: &document.curves,
        clarity: &document.clarity,
        dehaze: &document.dehaze,
        vignetting: &document.vignetting,
        color_balance: &document.color_balance,
        color_balance_gains: &document.color_balance_gains,
        color_editor: &document.color_editor,
        black_white: &document.black_white,
        sharpening: &document.sharpening,
        noise_reduction: &document.noise_reduction,
        film_grain: &document.film_grain,
        moire: &document.moire,
        lens: &document.lens,
        geometry: &document.geometry,
        spots: &document.spots,
        retouch: &document.retouch,
        style: &document.style,
        extra: &document.extra,
    };
    serde_json::to_vec(&params).ok()
}

/// The consumed subset of one layer row, serialized. `None` means no row.
///
/// Name, `mask_uuid`, `style` metadata and `select_point` are deliberately
/// absent: they are identity/interface data, not pixels.
///
/// This is the single encoding of "what a layer node consumes". The dirty
/// comparison and [`RenderPlan::cache_key`] use it here, and the node/branch
/// fingerprints in [`crate::layers`] hash these exact bytes, so "changed"
/// cannot mean two different things on the render, preview and dirty paths.
pub(crate) fn layer_params(layer: Option<&Layer>) -> Option<Vec<u8>> {
    #[derive(Serialize)]
    struct LayerParams<'a> {
        kind: LayerKind,
        enabled: bool,
        opacity: f32,
        mask: &'a Mask,
        adjustments: &'a LocalAdjustments,
        cover: &'a [CoverPatch],
    }
    let layer = layer?;
    let params = LayerParams {
        kind: layer.kind,
        enabled: layer.enabled,
        opacity: layer.opacity,
        mask: &layer.mask,
        adjustments: &layer.adjustments,
        cover: &layer.cover,
    };
    serde_json::to_vec(&params).ok()
}

/// The parameter subset a node consumes. The same encoding feeds dirty
/// comparison and cache identity.
fn node_params(document: &AdjustmentSet, node: NodeId, kind: NodeKind) -> Option<Vec<u8>> {
    match kind {
        NodeKind::Input => global_params(document),
        NodeKind::Layer => layer_params(document.layers.iter().find(|row| row.id == node)),
        // Mixers and the output carry no parameters of their own. Their result
        // depends on their inputs, which the caller folds into `revision`.
        NodeKind::Parallel | NodeKind::LayerMixer | NodeKind::Output => {
            Some(Vec::new())
        }
    }
}

fn global_params_changed(previous: &AdjustmentSet, next: &AdjustmentSet) -> bool {
    let before = global_params(previous);
    let after = global_params(next);
    // A serialization failure is treated as a change: over-invalidating is
    // safe, under-invalidating would show stale pixels.
    match (before, after) {
        (Some(before), Some(after)) => before != after,
        _ => true,
    }
}

/// Crop, rotation, orientation, keystone and lens remapping move the sampling
/// grid for every node, so they are not local edits.
fn global_geometry_changed(previous: &AdjustmentSet, next: &AdjustmentSet) -> bool {
    let before = serde_json::to_vec(&(&previous.geometry, &previous.lens)).ok();
    let after = serde_json::to_vec(&(&next.geometry, &next.lens)).ok();
    match (before, after) {
        (Some(before), Some(after)) => before != after,
        _ => true,
    }
}

/// Node ids/kinds and links, ignoring `pos` (layout only) and the stored order
/// of links (semantically irrelevant). `None` is distinct from an empty graph:
/// adding or removing the stored topology is structural.
fn topology_changed(previous: &AdjustmentSet, next: &AdjustmentSet) -> bool {
    // `NodeKind` derives `Eq`/`Hash` but not `Ord`, and it is outside this
    // module's edit scope; a stable tag keeps the signature ordered.
    type Signature = (BTreeSet<(NodeId, u8)>, BTreeSet<(NodeId, NodeId, u32)>);
    fn kind_tag(kind: NodeKind) -> u8 {
        match kind {
            NodeKind::Input => 0,
            NodeKind::Output => 1,
            NodeKind::Layer => 2,
            NodeKind::Parallel => 3,
            NodeKind::LayerMixer => 4,
        }
    }
    fn signature(graph: Option<&NodeGraph>) -> Option<Signature> {
        graph.map(|graph| {
            (
                graph
                    .nodes
                    .iter()
                    .map(|node| (node.id, kind_tag(node.kind)))
                    .collect(),
                graph.links.iter().map(|link| (link.from, link.to, link.input)).collect(),
            )
        })
    }
    signature(previous.nodes.as_ref()) != signature(next.nodes.as_ref())
}

// ───────────────────────── fine-grained stage graph ─────────────────────────

/// One stage of the imaging pipeline whose output can be cached separately.
///
/// The pipeline is the one the renderer runs: RAW decode, demosaic, base
/// colour, tone, local pixel work, portrait, noise reduction, sharpening and
/// the final output. [`Self::FaceAnalysis`] is the one deliberate branch: the
/// base portrait inference (face detection, landmarks, segmentation and depth)
/// reads the decoded frame, **not** the toned or locally edited one. It is an
/// explicit node in the graph so that a colour or whitening slider cannot name
/// it as dirty — see [`dirty_stages`].
///
/// `ALL` is ordered so every stage appears after its direct dependencies, which
/// is what lets [`StageMask::for_stage`] propagate a change downstream in one
/// forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ComputeStage {
    /// The decoded RAW bytes. No document slider reaches this stage; only the
    /// source identity or a topology change does.
    RawDecode = 0,
    /// Demosaic and the optical (lens/moiré) corrections applied to it.
    Demosaic = 1,
    /// Input profile, film curve and white balance.
    BaseColor = 2,
    /// Exposure, HDR, levels, curves, colour balance/editor, black & white.
    Tone = 3,
    /// Spots, reflection removal, local adjustment layers and masks.
    Local = 4,
    /// Base face/body analysis: detection, landmarks, segmentation and depth.
    /// Reads the demosaiced frame only, so grading and local work leave it
    /// valid.
    FaceAnalysis = 5,
    /// The portrait composite: retouch, portrait contract parameters (`pc:*`)
    /// and every effect that consumes [`Self::FaceAnalysis`].
    Portrait = 6,
    /// Noise reduction.
    Denoise = 7,
    /// Sharpening.
    Sharpen = 8,
    /// Final composite, film grain and output encoding.
    Output = 9,
}

impl ComputeStage {
    /// Number of stages. Fits in the `u16` [`StageMask`].
    pub const COUNT: usize = 10;

    /// Every stage, dependencies before dependents.
    pub const ALL: [Self; 10] = [
        Self::RawDecode,
        Self::Demosaic,
        Self::BaseColor,
        Self::Tone,
        Self::Local,
        Self::FaceAnalysis,
        Self::Portrait,
        Self::Denoise,
        Self::Sharpen,
        Self::Output,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::RawDecode => "raw_decode",
            Self::Demosaic => "demosaic",
            Self::BaseColor => "base_color",
            Self::Tone => "tone",
            Self::Local => "local",
            Self::FaceAnalysis => "face_analysis",
            Self::Portrait => "portrait",
            Self::Denoise => "denoise",
            Self::Sharpen => "sharpen",
            Self::Output => "output",
        }
    }

    /// The stages this stage reads directly. Every entry has a lower
    /// [`Self::index`] than `self`; the `stage_graph_is_topological` test pins
    /// that invariant, and [`StageMask::for_stage`] relies on it.
    pub const fn direct_dependencies(self) -> &'static [Self] {
        match self {
            Self::RawDecode => &[],
            Self::Demosaic => &[Self::RawDecode],
            Self::BaseColor => &[Self::Demosaic],
            Self::Tone => &[Self::BaseColor],
            Self::Local => &[Self::Tone],
            // Analysis reads the decoded, geometry-aligned frame. It must not
            // depend on BaseColor/Tone/Local, or a white-balance or whitening
            // slider would throw away the face detection result.
            Self::FaceAnalysis => &[Self::Demosaic],
            Self::Portrait => &[Self::Local, Self::FaceAnalysis],
            Self::Denoise => &[Self::Portrait],
            Self::Sharpen => &[Self::Denoise],
            Self::Output => &[Self::Sharpen],
        }
    }
}

/// The set of [`ComputeStage`]s a document change invalidates.
///
/// A change always names its own stage plus every stage that transitively
/// depends on it, never an upstream stage. So an exposure edit invalidates
/// [`ComputeStage::Tone`] downward but leaves [`ComputeStage::RawDecode`],
/// [`ComputeStage::Demosaic`] and [`ComputeStage::FaceAnalysis`] valid, and a
/// whitening (`pc:*`) edit invalidates [`ComputeStage::Portrait`] downward but
/// leaves the face analysis valid.
///
/// This is the stage-level companion to [`DirtySet`]: [`dirty_nodes`] stays
/// deliberately conservative for the user's node graph (a geometry change
/// invalidates every node), while this mask is what per-stage caches should
/// consult. Over-invalidating costs work; under-invalidating would show stale
/// pixels, so changes whose reach cannot be proven are mapped conservatively.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StageMask(u16);

impl StageMask {
    /// Nothing changed.
    pub const NONE: Self = Self(0);

    /// Every stage, including the RAW decode and the face analysis.
    pub const ALL: Self = Self((1u16 << ComputeStage::COUNT) - 1);

    pub const fn bit(stage: ComputeStage) -> Self {
        Self(1u16 << stage.index())
    }

    pub const fn bits(self) -> u16 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, stage: ComputeStage) -> bool {
        self.0 & Self::bit(stage).0 != 0
    }

    /// The union of two masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// `self` plus `stage` and every stage downstream of it.
    pub fn with_stage(self, stage: ComputeStage) -> Self {
        self.union(Self::for_stage(stage))
    }

    /// `stage` and every stage that transitively depends on it.
    ///
    /// One forward pass over [`ComputeStage::ALL`] suffices because a
    /// dependency always has a lower index than its dependents: by the time a
    /// dirty stage is visited, every stage that made it dirty has already
    /// contributed its own dependents.
    pub fn for_stage(stage: ComputeStage) -> Self {
        let mut mask = Self::bit(stage);
        for candidate in ComputeStage::ALL {
            if !mask.contains(candidate) {
                continue;
            }
            for dependent in ComputeStage::ALL {
                if dependent.direct_dependencies().contains(&candidate) {
                    mask = mask.union(Self::bit(dependent));
                }
            }
        }
        mask
    }

    /// The invalidated stages, in pipeline order.
    pub fn stages(self) -> impl Iterator<Item = ComputeStage> {
        ComputeStage::ALL
            .into_iter()
            .filter(move |stage| self.contains(*stage))
    }

    /// The cached RAW decode is stale. True only for a source/topology change.
    pub const fn invalidates_raw_decode(self) -> bool {
        self.contains(ComputeStage::RawDecode)
    }

    /// The demosaiced/optically corrected frame is stale.
    pub const fn invalidates_demosaic(self) -> bool {
        self.contains(ComputeStage::Demosaic)
    }

    /// The base face analysis must run again.
    pub const fn invalidates_face_analysis(self) -> bool {
        self.contains(ComputeStage::FaceAnalysis)
    }

    /// The final output must be produced again.
    pub const fn invalidates_output(self) -> bool {
        self.contains(ComputeStage::Output)
    }
}

/// The pipeline stage that consumes one `extra` key.
///
/// Portrait contract parameters carry the `pc:` prefix used by the registry
/// (`pc:90005` is whitening, `pc:30026` the local mouth ROI gate, and so on).
/// Every other `extra` key is a local repair parameter
/// (`BlemishRemovalAmount`), which belongs to the local pixel stage.
pub fn stage_for_extra_key(key: &str) -> ComputeStage {
    if key.starts_with("pc:") {
        ComputeStage::Portrait
    } else {
        ComputeStage::Local
    }
}

/// The exact minimal set of pipeline stages a `previous -> next` document
/// change invalidates.
///
/// Only the parameters each stage actually consumes are compared, so a slider
/// edit names the smallest downstream-closed set:
///
/// * exposure/HDR/levels/curves/colour → [`ComputeStage::Tone`] onward;
/// * white balance/base profile → [`ComputeStage::BaseColor`] onward;
/// * whitening and the other `pc:*` portrait parameters, and retouch faces →
///   [`ComputeStage::Portrait`] onward, **without** the face analysis;
/// * spots, reflection removal and layer rows → [`ComputeStage::Local`] onward;
/// * noise reduction → [`ComputeStage::Denoise`] onward;
/// * sharpening → [`ComputeStage::Sharpen`] onward;
/// * film grain → [`ComputeStage::Output`] only;
/// * moiré → [`ComputeStage::Denoise`] onward;
/// * lens distortion/CA → [`ComputeStage::Demosaic`] onward (RAW decode stays);
/// * crop/rotation/keystone → the sampling stages onward, plus the face
///   analysis only when the display orientation (quarter turns, mirror) or the
///   flip changes what the analysis sees;
/// * a topology change → every stage.
///
/// Fields marked `#[serde(skip)]` on the document (a hydrated LCC grid, the
/// lens distortion curve, `engine_version`) are runtime/display inputs, not
/// document edits, and are excluded exactly as [`dirty_nodes`] excludes them.
/// `extensions` are foreign keys the engines ignore, so changing one dirties
/// nothing.
pub fn dirty_stages(previous: &AdjustmentSet, next: &AdjustmentSet) -> StageMask {
    // A rewire changes where every stage applies; the decoded bytes are the
    // only thing a topology edit cannot alter, but the stage caches are keyed
    // on the compiled topology too, so the conservative answer is everything.
    if topology_changed(previous, next) {
        return StageMask::ALL;
    }

    let mut mask = StageMask::NONE;

    // Base characteristics: `engine_version` is a human-readable build tag no
    // render path reads, so it is not a pixel dependency.
    if previous.base.icc_profile != next.base.icc_profile
        || previous.base.curve != next.base.curve
        || previous.base.processing_method != next.base.processing_method
        || previous.base.film_curve != next.base.film_curve
        || previous.white_balance != next.white_balance
    {
        mask = mask.with_stage(ComputeStage::BaseColor);
    }

    if previous.exposure != next.exposure
        || previous.hdr != next.hdr
        || previous.levels != next.levels
        || previous.curves != next.curves
        || previous.clarity != next.clarity
        || previous.dehaze != next.dehaze
        || previous.vignetting != next.vignetting
        || previous.color_balance != next.color_balance
        || previous.color_balance_gains != next.color_balance_gains
        || previous.color_editor != next.color_editor
        || previous.black_white != next.black_white
    {
        mask = mask.with_stage(ComputeStage::Tone);
    }

    if previous.spots != next.spots
        || previous.dereflect != next.dereflect
        || layers_changed(previous, next)
    {
        mask = mask.with_stage(ComputeStage::Local);
    }

    // Retouch faces is a portrait composite operation over stored masks; it
    // consumes the analysis but does not change the analysed pixels. This
    // matches `preview_cache`'s grouping of retouch with the portrait params.
    if previous.retouch != next.retouch {
        mask = mask.with_stage(ComputeStage::Portrait);
    }

    // `extra` is a map, so compare key by key: a changed `pc:*` key is a
    // portrait composite edit, every other key is local repair.
    for (key, value) in &next.extra {
        if previous.extra.get(key) != Some(value) {
            mask = mask.with_stage(stage_for_extra_key(key));
        }
    }
    for key in previous.extra.keys() {
        if !next.extra.contains_key(key) {
            mask = mask.with_stage(stage_for_extra_key(key));
        }
    }

    if previous.noise_reduction != next.noise_reduction {
        mask = mask.with_stage(ComputeStage::Denoise);
    }
    if previous.sharpening != next.sharpening {
        mask = mask.with_stage(ComputeStage::Sharpen);
    }
    if previous.film_grain != next.film_grain {
        mask = mask.with_stage(ComputeStage::Output);
    }
    if previous.moire != next.moire {
        // Moiré removal is a detail-stage filter over the toned frame; it does
        // not touch the decoded source the analysis reads.
        mask = mask.with_stage(ComputeStage::Denoise);
    }
    if previous.lens != next.lens {
        // Lens distortion/CA resamples the demosaiced frame (and the rendered
        // stage frame the analysis fallback reads), so it starts at demosaic
        // and conservatively re-runs the analysis. The RAW decode is unaffected.
        mask = mask.with_stage(ComputeStage::Demosaic);
    }

    // The engine owns what a named style contains, so a style selector change
    // cannot be proven to touch only one stage. Keep the RAW decode, invalidate
    // every processing stage (including the face analysis).
    if previous.style != next.style {
        mask = mask.with_stage(ComputeStage::Demosaic);
    }

    let (sampling, orientation) = geometry_change(&previous.geometry, &next.geometry);
    if sampling || orientation {
        // Crop, rotation, keystone, canvas, quarter turns and mirroring change
        // which source pixel feeds every post-demosaic stage.
        mask = mask.with_stage(ComputeStage::BaseColor);
    }
    if orientation {
        // Quarter turns and mirroring change what the analysis sees; the
        // decoded pixels are still the same bytes.
        mask = mask.with_stage(ComputeStage::FaceAnalysis);
    }

    mask
}

/// Whether any layer row's consumed subset changed.
///
/// Reuses [`layer_params`], the one encoding of "what a layer node consumes",
/// so a rename or a `select_point` edit is not a pixel change — exactly the
/// rule [`dirty_nodes`] applies per node. Row order and row identity are part
/// of the topology (`topology_changed` handles those), so here only the
/// per-row content matters, keyed by id.
fn layers_changed(previous: &AdjustmentSet, next: &AdjustmentSet) -> bool {
    if previous.layers.len() != next.layers.len() {
        return true;
    }
    previous.layers.iter().any(|row| {
        let other = next.layers.iter().find(|candidate| candidate.id == row.id);
        layer_params(Some(row)) != layer_params(other)
    })
}

/// The two independent parts of a [`Geometry`] edit: the sampling transform
/// and the display orientation. `distortion`/`optical_center` are rehydrated
/// lens calibration (`#[serde(skip)]`), not document edits, and are ignored.
fn geometry_change(previous: &Geometry, next: &Geometry) -> (bool, bool) {
    let sampling = previous.rotation != next.rotation
        || previous.crop != next.crop
        || previous.canvas != next.canvas
        || previous.aspect != next.aspect
        || previous.portrait != next.portrait
        || previous.keystone != next.keystone
        || previous.crop_outside_image != next.crop_outside_image;
    let orientation = previous.orientation != next.orientation
        || previous.flip_horizontal != next.flip_horizontal
        || previous.flip_vertical != next.flip_vertical;
    (sampling, orientation)
}

// ───────────────────────────── cache identity ─────────────────────────────

/// A backend's key identity.
///
/// Two backends share cache entries only when their [`equivalence`] tags match.
/// The `name` is diagnostic and is not hashed: a CPU emulator and native CPU
/// can be declared equivalent by giving them the same tag.
///
/// [`equivalence`]: BackendTag::equivalence
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackendTag {
    pub name: &'static str,
    pub equivalence: u16,
}

impl BackendTag {
    pub const CPU: Self = Self::new("cpu", 0);
    pub const CUDA: Self = Self::new("cuda", 1);
    pub const METAL: Self = Self::new("metal", 2);
    pub const DIRECTML: Self = Self::new("directml", 3);

    pub const fn new(name: &'static str, equivalence: u16) -> Self {
        Self { name, equivalence }
    }

    /// Whether results from `self` and `other` may share cache entries.
    pub const fn equivalent(self, other: Self) -> bool {
        self.equivalence == other.equivalence
    }
}

/// The color space a node result is cached in.
///
/// This is the render/cache output encoding, not the frame color space in
/// [`crate::contracts::ColorSpace`] (which also models camera-native and ICC
/// spaces). They are deliberately separate until the renderer migrates onto
/// the public contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheColorSpace {
    LinearRgb,
    Srgb,
    DisplayP3,
    AdobeRgb,
}

impl CacheColorSpace {
    const fn tag(self) -> u8 {
        match self {
            Self::LinearRgb => 0,
            Self::Srgb => 1,
            Self::DisplayP3 => 2,
            Self::AdobeRgb => 3,
        }
    }
}

/// The numeric precision a node result is cached in.
///
/// This is storage precision (u8/u16/f32), not the compute precision in
/// [`crate::contracts::Precision`] (f32/f16/mixed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CachePrecision {
    U8,
    U16,
    F32,
}

impl CachePrecision {
    const fn tag(self) -> u8 {
        match self {
            Self::U8 => 0,
            Self::U16 => 1,
            Self::F32 => 2,
        }
    }
}

/// Per-image context shared by every node key.
///
/// `source_identity` is the source's identity bytes (path + content/time
/// fingerprint, whatever the caller uses to prove it is the same pixels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheContext<'a> {
    pub source_identity: &'a [u8],
    /// Region of interest in pixels `[x, y, width, height]`.
    pub roi: [u32; 4],
    pub color_space: CacheColorSpace,
    pub precision: CachePrecision,
    /// Bump when a node's algorithm changes without a document edit.
    pub algorithm_version: u32,
    pub backend: BackendTag,
}

impl CacheContext<'_> {
    fn hash(&self, node: NodeId, revision: u64, params: &[u8]) -> u64 {
        let mut hash = Fnv::new();
        hash.bytes(b"aurora-render-plan-node-cache-v1");
        hash.bytes(self.source_identity);
        hash.u64(node);
        hash.u64(revision);
        hash.bytes(params);
        for value in self.roi {
            hash.u32(value);
        }
        hash.u8(self.color_space.tag());
        hash.u8(self.precision.tag());
        hash.u32(self.algorithm_version);
        hash.u16(self.backend.equivalence);
        hash.finish()
    }
}

/// Stable cache identity for one node result.
///
/// Equality is structural (`node`, `revision`, `hash`); the hash is FNV-1a
/// over a fixed byte encoding, so the same inputs give the same key across
/// runs and process restarts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeCacheKey {
    pub node: NodeId,
    pub revision: u64,
    pub hash: u64,
}

/// Local FNV-1a 64. Length-prefixing byte strings keeps fields unambiguous.
struct Fnv(u64);

impl Fnv {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.u64(bytes.len() as u64);
        self.write(bytes);
    }

    fn u8(&mut self, value: u8) {
        self.write(&[value]);
    }

    fn u16(&mut self, value: u16) {
        self.write(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.write(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

// ───────────────────────────── execution counter ─────────────────────────────

/// A tiny record of which nodes ran, for proving reuse without pixels.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExecutionRecorder {
    runs: Vec<NodeId>,
}

impl ExecutionRecorder {
    /// Records one execution, in order. Repeated runs are kept.
    pub fn record(&mut self, node: NodeId) {
        self.runs.push(node);
    }

    /// Every recorded run, in execution order.
    pub fn recorded(&self) -> &[NodeId] {
        &self.runs
    }

    /// How many times `node` ran.
    pub fn count(&self, node: NodeId) -> usize {
        self.runs.iter().filter(|id| **id == node).count()
    }

    pub fn ran(&self, node: NodeId) -> bool {
        self.runs.contains(&node)
    }

    pub fn clear(&mut self) {
        self.runs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const I: NodeId = NodeGraph::INPUT;
    const O: NodeId = NodeGraph::OUTPUT;

    fn graph(links: &[(NodeId, NodeId, u32)], layers: &[NodeId], mixers: &[NodeId]) -> NodeGraph {
        let mut nodes = vec![
            crate::GraphNode { id: I, kind: NodeKind::Input, pos: [0.0; 2] },
            crate::GraphNode { id: O, kind: NodeKind::Output, pos: [0.0; 2] },
        ];
        nodes.extend(
            layers
                .iter()
                .map(|id| crate::GraphNode { id: *id, kind: NodeKind::Layer, pos: [0.0; 2] }),
        );
        nodes.extend(mixers.iter().map(|id| crate::GraphNode {
            id: *id,
            kind: NodeKind::Parallel,
            pos: [0.0; 2],
        }));
        NodeGraph {
            nodes,
            links: links
                .iter()
                .map(|&(from, to, input)| NodeLink { from, to, input })
                .collect(),
        }
    }

    fn document(layers: &[NodeId], graph: NodeGraph) -> AdjustmentSet {
        AdjustmentSet {
            layers: layers
                .iter()
                .map(|id| Layer { id: *id, ..Default::default() })
                .collect(),
            nodes: Some(graph),
            ..Default::default()
        }
    }

    fn index(plan: &RenderPlan, id: NodeId) -> usize {
        plan.order.iter().position(|node| *node == id).unwrap()
    }

    #[test]
    fn linear_graph_compiles_in_evaluation_order() {
        let plan =
            RenderPlan::compile(&graph(&[(I, 1, 0), (1, 2, 0), (2, O, 0)], &[1, 2], &[]))
                .unwrap();
        assert_eq!(plan.order, vec![I, 1, 2, O]);
        assert_eq!(plan.pruned, Vec::<NodeId>::new());
        assert!(plan.warnings.is_empty());
        // The same graph, declared in a different edge order, compiles the same.
        let reordered =
            RenderPlan::compile(&graph(&[(2, O, 0), (I, 1, 0), (1, 2, 0)], &[1, 2], &[]))
                .unwrap();
        assert_eq!(plan, reordered);
    }

    #[test]
    fn compile_delegates_ordering_and_layer_pruning_to_node_graph_plan() {
        // One graph with a branch, a mixer, a detached layer and a dangling
        // link. The execution view must not disagree with the single plan().
        let g = graph(
            &[
                (I, 1, 0),
                (1, 2, 0),
                (1, 3, 0),
                (2, 10, 0),
                (3, 10, 1),
                (10, O, 0),
                (1, 4, 0),
                (1, 77, 0),
            ],
            &[1, 2, 3, 4],
            &[10],
        );
        let base = g.plan().unwrap();
        let plan = RenderPlan::compile(&g).unwrap();
        assert_eq!(plan.order, base.order);
        // Every layer plan() prunes is reported here too; this graph has no
        // detached non-layer node, so the sets coincide.
        assert_eq!(plan.pruned, base.pruned);
        for warning in &base.warnings {
            assert!(plan.warnings.contains(warning), "missing {warning:?}");
        }
    }

    #[test]
    fn branch_and_mixer_put_both_branches_before_the_mixer_and_report_the_detached_branch() {
        let plan = RenderPlan::compile(&graph(
            &[
                (I, 1, 0),
                (1, 2, 0),
                (1, 3, 0),
                (2, 10, 0),
                (3, 10, 1),
                (10, O, 0),
                // Detached: hangs off 1 but never reaches the output.
                (1, 4, 0),
            ],
            &[1, 2, 3, 4],
            &[10],
        ))
        .unwrap();

        assert!(index(&plan, 1) < index(&plan, 2));
        assert!(index(&plan, 2) < index(&plan, 10));
        assert!(index(&plan, 3) < index(&plan, 10));
        assert!(index(&plan, 10) < index(&plan, O));
        // Mixer input order is the tie-break: input 0 (layer 2) runs before
        // input 1 (layer 3), matching the renderer's stacking.
        assert!(index(&plan, 2) < index(&plan, 3));
        assert_eq!(plan.pruned, vec![4]);
        assert!(!plan.contains(4));
    }

    #[test]
    fn a_cycle_on_the_output_path_is_an_error_naming_the_loop_members() {
        let error = RenderPlan::compile(&graph(
            &[(I, 1, 0), (1, 2, 0), (2, 1, 1), (2, O, 0)],
            &[1, 2],
            &[],
        ))
        .unwrap_err();
        match error {
            GraphError::Cycle { mut nodes } => {
                nodes.sort_unstable();
                assert_eq!(nodes, vec![1, 2]);
            }
        }
    }

    #[test]
    fn a_detached_cycle_only_prunes() {
        let plan = RenderPlan::compile(&graph(
            &[(I, 1, 0), (1, O, 0), (2, 3, 0), (3, 2, 0)],
            &[1, 2, 3],
            &[],
        ))
        .unwrap();
        assert_eq!(plan.order, vec![I, 1, O]);
        assert_eq!(plan.pruned, vec![2, 3]);
    }

    #[test]
    fn a_missing_mixer_input_is_a_warning_not_a_refusal() {
        let plan = RenderPlan::compile(&graph(
            &[(I, 1, 0), (1, 2, 0), (2, 10, 1), (10, O, 0)],
            &[1, 2],
            &[10],
        ))
        .unwrap();
        assert!(plan.warnings.contains(&GraphWarning::MissingInput { node: 10, input: 0 }));
        assert_eq!(plan.order, vec![I, 1, 2, 10, O]);
    }

    #[test]
    fn a_serial_node_without_an_input_is_a_warning_and_still_compiles() {
        let plan =
            RenderPlan::compile(&graph(&[(I, 1, 0), (1, O, 0), (2, O, 1)], &[1, 2], &[]))
                .unwrap();
        assert!(plan.contains(2));
        assert!(plan.warnings.contains(&GraphWarning::MissingInput { node: 2, input: 0 }));
    }

    #[test]
    fn a_dangling_link_is_reported_and_dropped() {
        let plan = RenderPlan::compile(&graph(
            &[(I, 1, 0), (1, O, 0), (1, 77, 0)],
            &[1],
            &[],
        ))
        .unwrap();
        assert!(plan.warnings.contains(&GraphWarning::DanglingLink {
            link: NodeLink { from: 1, to: 77, input: 0 },
        }));
        assert_eq!(plan.order, vec![I, 1, O]);
    }

    fn branch_document() -> AdjustmentSet {
        document(
            &[1, 2, 3],
            graph(
                &[
                    (I, 1, 0),
                    (1, 2, 0),
                    (1, 3, 0),
                    (2, 10, 0),
                    (3, 10, 1),
                    (10, O, 0),
                ],
                &[1, 2, 3],
                &[10],
            ),
        )
    }

    #[test]
    fn changing_one_node_dirties_it_and_its_consumers_but_not_its_siblings() {
        let before = branch_document();
        let plan = RenderPlan::compile_document(&before).unwrap();
        let mut after = before.clone();
        after.layers[1].adjustments.exposure.exposure = 1.5;

        let dirty = dirty_nodes(&before, &after, &plan);
        assert!(!dirty.global);
        assert!(!dirty.contains(I));
        assert!(!dirty.contains(1));
        assert!(!dirty.contains(3), "sibling branch must stay reusable");
        assert!(dirty.contains(2));
        assert!(dirty.contains(10), "the mixer consumes the edited branch");
        assert!(dirty.contains(O));
        // The dirty set is in evaluation order.
        assert_eq!(dirty.nodes, vec![2, 10, O]);
    }

    #[test]
    fn a_name_or_layout_change_does_not_dirty_anything() {
        let before = branch_document();
        let plan = RenderPlan::compile_document(&before).unwrap();
        let mut after = before.clone();
        after.layers[1].name = "Renamed".into();
        after.nodes.as_mut().unwrap().nodes[2].pos = [999.0, 999.0];

        assert!(dirty_nodes(&before, &after, &plan).is_empty());
        let mut global = after.clone();
        global.white_balance.kelvin = 4000.0;
        let dirty = dirty_nodes(&before, &global, &plan);
        assert!(dirty.contains(I));
        assert!(dirty.contains(2) && dirty.contains(1) && dirty.contains(3));
    }

    #[test]
    fn a_global_geometry_change_invalidates_every_node() {
        let before = branch_document();
        let plan = RenderPlan::compile_document(&before).unwrap();
        let mut after = before.clone();
        after.geometry.rotation = 2.0;

        let dirty = dirty_nodes(&before, &after, &plan);
        assert!(dirty.global);
        assert_eq!(dirty.nodes, plan.order);
    }

    fn context() -> CacheContext<'static> {
        CacheContext {
            source_identity: b"image-42-content-hash",
            roi: [0, 0, 1920, 1080],
            color_space: CacheColorSpace::LinearRgb,
            precision: CachePrecision::F32,
            algorithm_version: 3,
            backend: BackendTag::CPU,
        }
    }

    #[test]
    fn cache_keys_are_deterministic_and_sensitive_to_backend_and_roi() {
        let document = branch_document();
        let plan = RenderPlan::compile_document(&document).unwrap();
        let ctx = context();

        let first = plan.cache_key(&document, 2, 7, &ctx).unwrap();
        let again = plan.cache_key(&document, 2, 7, &ctx).unwrap();
        assert_eq!(first, again);

        let mut other_backend = ctx;
        other_backend.backend = BackendTag::CUDA;
        let cuda = plan.cache_key(&document, 2, 7, &other_backend).unwrap();
        assert_ne!(first, cuda);

        let mut other_roi = ctx;
        other_roi.roi = [0, 0, 960, 540];
        assert_ne!(first, plan.cache_key(&document, 2, 7, &other_roi).unwrap());

        // Explicitly equivalent backends share a key.
        let same_class = BackendTag::new("cpu-emulated", BackendTag::CPU.equivalence);
        let mut equivalent = ctx;
        equivalent.backend = same_class;
        assert_eq!(first, plan.cache_key(&document, 2, 7, &equivalent).unwrap());

        // Same document but a changed parameter subset is a different key.
        let mut edited = document.clone();
        edited.layers[1].adjustments.exposure.exposure = 1.5;
        assert_ne!(first, plan.cache_key(&edited, 2, 7, &ctx).unwrap());
        // A sibling edit does not change this node's key.
        let mut sibling = document.clone();
        sibling.layers[2].adjustments.exposure.exposure = -1.0;
        assert_eq!(first, plan.cache_key(&sibling, 2, 7, &ctx).unwrap());
    }

    #[test]
    fn execution_counter_proves_only_the_dirty_subgraph_reruns() {
        let before = document(
            &[1, 2, 3],
            graph(&[(I, 1, 0), (1, 2, 0), (2, 3, 0), (3, O, 0)], &[1, 2, 3], &[]),
        );
        let plan = RenderPlan::compile_document(&before).unwrap();

        // First render: every reachable node runs once.
        let mut recorder = ExecutionRecorder::default();
        plan.record_all(&mut recorder);
        assert_eq!(recorder.recorded(), plan.order.as_slice());
        for id in &plan.order {
            assert_eq!(recorder.count(*id), 1);
        }

        // Edit layer 2: it, its consumer 3, and the output re-run; 1 and the
        // input stay cached.
        let mut after = before.clone();
        after.layers[1].adjustments.exposure.exposure = 0.75;
        let dirty = dirty_nodes(&before, &after, &plan);
        recorder.clear();
        plan.record_runs(&dirty, &mut recorder);
        assert_eq!(recorder.recorded(), &[2, 3, O]);
        assert!(!recorder.ran(1));
        assert!(!recorder.ran(I));
    }

    #[test]
    fn document_without_a_graph_compiles_the_legacy_serial_chain() {
        let document = AdjustmentSet {
            layers: [1, 2, 3]
                .iter()
                .map(|id| Layer { id: *id, ..Default::default() })
                .collect(),
            ..Default::default()
        };
        let plan = RenderPlan::compile_document(&document).unwrap();
        assert_eq!(plan.order, vec![I, 1, 2, 3, O]);
        assert!(plan.warnings.is_empty());
    }

    // ─────────────────── fine-grained stage graph (D01) ───────────────────

    fn stage_list(previous: &AdjustmentSet, next: &AdjustmentSet) -> Vec<ComputeStage> {
        dirty_stages(previous, next).stages().collect()
    }

    fn edited(mutate: impl FnOnce(&mut AdjustmentSet)) -> AdjustmentSet {
        let mut document = AdjustmentSet::default();
        mutate(&mut document);
        document
    }

    #[test]
    fn stage_graph_is_topological_and_downstream_closure_is_exact() {
        for stage in ComputeStage::ALL {
            for dependency in stage.direct_dependencies() {
                assert!(
                    dependency.index() < stage.index(),
                    "{} depends on later stage {}",
                    stage.label(),
                    dependency.label()
                );
            }
        }
        assert_eq!(
            StageMask::for_stage(ComputeStage::Tone).stages().collect::<Vec<_>>(),
            vec![
                ComputeStage::Tone,
                ComputeStage::Local,
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ],
            "a tone edit reruns the serial tail and not the face analysis"
        );
        assert_eq!(
            StageMask::for_stage(ComputeStage::FaceAnalysis)
                .stages()
                .collect::<Vec<_>>(),
            vec![
                ComputeStage::FaceAnalysis,
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ],
            "analysis only feeds the portrait composite"
        );
        assert_eq!(
            StageMask::for_stage(ComputeStage::Output)
                .stages()
                .collect::<Vec<_>>(),
            vec![ComputeStage::Output]
        );
        assert!(!StageMask::for_stage(ComputeStage::Demosaic).invalidates_raw_decode());
        assert!(StageMask::for_stage(ComputeStage::RawDecode).invalidates_output());
    }

    #[test]
    fn no_change_invalidates_no_stage() {
        let document = AdjustmentSet::default();
        assert!(dirty_stages(&document, &document).is_empty());
    }

    #[test]
    fn exposure_change_keeps_raw_decode_demosaic_and_face_analysis_valid() {
        let before = AdjustmentSet::default();
        let after = edited(|document| document.exposure.exposure = 1.25);

        let mask = dirty_stages(&before, &after);
        assert!(!mask.invalidates_raw_decode(), "RAW decode must stay cached");
        assert!(!mask.invalidates_demosaic(), "demosaic must stay cached");
        assert!(
            !mask.invalidates_face_analysis(),
            "a tone slider must not throw away face detection"
        );
        assert_eq!(
            stage_list(&before, &after),
            vec![
                ComputeStage::Tone,
                ComputeStage::Local,
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ]
        );
    }

    #[test]
    fn white_balance_starts_at_base_color_and_leaves_face_analysis_valid() {
        let before = AdjustmentSet::default();
        let after = edited(|document| document.white_balance.kelvin = 4200.0);

        assert_eq!(
            stage_list(&before, &after),
            vec![
                ComputeStage::BaseColor,
                ComputeStage::Tone,
                ComputeStage::Local,
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ]
        );
        assert!(!dirty_stages(&before, &after).invalidates_raw_decode());
        assert!(!dirty_stages(&before, &after).invalidates_face_analysis());
    }

    #[test]
    fn whitening_invalidates_portrait_but_not_the_face_analysis() {
        // `pc:90005` is whitening; it consumes the analysis result, it does not
        // change the analysed pixels.
        let before = AdjustmentSet::default();
        let after = edited(|document| {
            document.extra.insert("pc:90005".into(), 0.8);
        });

        let mask = dirty_stages(&before, &after);
        assert!(!mask.invalidates_raw_decode());
        assert!(!mask.invalidates_demosaic());
        assert!(
            !mask.invalidates_face_analysis(),
            "whitening must not re-run face detection/landmarks/segmentation"
        );
        assert_eq!(
            stage_list(&before, &after),
            vec![
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ]
        );
    }

    #[test]
    fn removing_a_portrait_key_has_the_same_precision_as_adding_one() {
        let before = edited(|document| {
            document.extra.insert("pc:30210".into(), 2.0);
        });
        let after = AdjustmentSet::default();
        assert_eq!(
            stage_list(&before, &after),
            vec![
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ]
        );
    }

    #[test]
    fn non_portrait_extra_keys_seed_the_local_stage() {
        let before = AdjustmentSet::default();
        let after = edited(|document| {
            document.extra.insert("BlemishRemovalAmount".into(), 40.0);
        });
        let mask = dirty_stages(&before, &after);
        assert_eq!(stage_for_extra_key("BlemishRemovalAmount"), ComputeStage::Local);
        // A local seed propagates through the serial tail, so the portrait
        // composite re-runs, but the base analysis does not.
        assert_eq!(
            stage_list(&before, &after),
            vec![
                ComputeStage::Local,
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ]
        );
        assert!(!mask.invalidates_face_analysis());
        assert_eq!(stage_for_extra_key("pc:90005"), ComputeStage::Portrait);
    }

    #[test]
    fn noise_reduction_sharpening_and_grain_start_exactly_where_they_are_consumed() {
        let before = AdjustmentSet::default();

        let noise = edited(|document| document.noise_reduction.luminance = 30.0);
        assert_eq!(
            stage_list(&before, &noise),
            vec![
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ]
        );

        let sharpen = edited(|document| document.sharpening.amount = 120.0);
        assert_eq!(
            stage_list(&before, &sharpen),
            vec![ComputeStage::Sharpen, ComputeStage::Output]
        );

        let grain = edited(|document| document.film_grain.impact = 25.0);
        assert_eq!(stage_list(&before, &grain), vec![ComputeStage::Output]);
    }

    #[test]
    fn layer_edits_start_at_local_and_retouch_starts_at_portrait() {
        let before = AdjustmentSet::default();

        let layer = edited(|document| {
            document.layers.push(Layer { id: 7, ..Default::default() });
        });
        assert_eq!(
            stage_list(&before, &layer),
            vec![
                ComputeStage::Local,
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ]
        );

        let retouch = edited(|document| {
            document.retouch.push(RetouchFace { impact: 80.0, ..Default::default() });
        });
        assert_eq!(
            stage_list(&before, &retouch),
            vec![
                ComputeStage::Portrait,
                ComputeStage::Denoise,
                ComputeStage::Sharpen,
                ComputeStage::Output,
            ],
            "retouch consumes the analysis and does not re-run it"
        );
        assert!(!dirty_stages(&before, &retouch).invalidates_face_analysis());
    }

    #[test]
    fn renaming_a_layer_is_not_a_pixel_change_but_its_mask_is() {
        let before = AdjustmentSet {
            layers: vec![Layer { id: 3, ..Default::default() }],
            ..Default::default()
        };
        let renamed = {
            let mut next = before.clone();
            next.layers[0].name = "Renamed".into();
            next
        };
        assert!(
            dirty_stages(&before, &renamed).is_empty(),
            "a layer name is identity, not pixels"
        );

        let masked = {
            let mut next = before.clone();
            next.layers[0].adjustments.exposure.exposure = 0.5;
            next
        };
        assert!(dirty_stages(&before, &masked).contains(ComputeStage::Local));
        assert!(!dirty_stages(&before, &masked).invalidates_face_analysis());
    }

    #[test]
    fn moire_and_lens_keep_the_raw_decode_and_lens_reruns_analysis() {
        let before = AdjustmentSet::default();
        let moire = edited(|document| document.moire.amount = 20.0);
        let mask = dirty_stages(&before, &moire);
        assert!(mask.contains(ComputeStage::Denoise));
        assert!(!mask.contains(ComputeStage::Demosaic));
        assert!(!mask.invalidates_raw_decode());
        // Moiré is applied after the analysis branch, so the analysis is not
        // re-run: it only feeds the portrait composite downstream of it.
        assert!(!mask.invalidates_face_analysis());

        let lens = edited(|document| document.lens.distortion = 50.0);
        let lens_mask = dirty_stages(&before, &lens);
        assert!(lens_mask.invalidates_demosaic());
        assert!(!lens_mask.invalidates_raw_decode());
        assert!(lens_mask.invalidates_face_analysis());
    }

    #[test]
    fn orientation_change_reruns_face_analysis_but_rotation_does_not() {
        let before = AdjustmentSet::default();

        // A display quarter-turn / mirror changes what the analysis sees.
        let mirrored = edited(|document| document.geometry.flip_horizontal = true);
        let mask = dirty_stages(&before, &mirrored);
        assert!(mask.invalidates_face_analysis());
        assert!(!mask.invalidates_raw_decode());
        assert!(
            mask.contains(ComputeStage::BaseColor),
            "the display frame changed for every post-demosaic stage"
        );
        assert!(
            !mask.contains(ComputeStage::Demosaic),
            "re-orienting does not re-demosaic the source"
        );

        // A fine rotation/crop is a sampling change on the same oriented frame;
        // the full-frame face analysis stays valid.
        let rotated = edited(|document| document.geometry.rotation = 2.0);
        let mask = dirty_stages(&before, &rotated);
        assert!(mask.contains(ComputeStage::BaseColor));
        assert!(!mask.invalidates_face_analysis());
        assert!(!mask.invalidates_raw_decode());
    }

    #[test]
    fn topology_change_invalidates_every_stage() {
        let before = AdjustmentSet::default();
        let after = document(
            &[1],
            graph(&[(I, 1, 0), (1, O, 0)], &[1], &[]),
        );
        assert_eq!(dirty_stages(&before, &after), StageMask::ALL);
    }

    #[test]
    fn engine_version_and_foreign_extensions_are_not_pixel_dependencies() {
        let before = AdjustmentSet::default();
        let versioned = edited(|document| document.base.engine_version = "Portrait 2".into());
        assert!(dirty_stages(&before, &versioned).is_empty());

        let extended = edited(|document| {
            document
                .extensions
                .insert("vendor-note".into(), serde_json::json!("ignored"));
        });
        assert!(dirty_stages(&before, &extended).is_empty());
    }
}
