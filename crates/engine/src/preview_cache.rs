//! Frame cache for interactive previews.
//!
//! The pipeline is deterministic, so the same image, resolved parameters,
//! region and output size always produce the same bytes. A slider drag that
//! lands on a value already rendered (or a repaint of an unchanged frame) can
//! reuse the pixels instead of running the pipeline again.
//!
//! # Invalidation dependency mask (I04)
//!
//! The frame cache is deliberately all-or-nothing: any input change misses.
//! Stage and tile caches above the decoder need a finer answer, so
//! [`PipelineStage`] names the pipeline stages with their own cache lifetime
//! and [`InvalMask`] is the bit set of stages a change invalidates.
//! [`PreviewKey::inval_mask_between`] maps two requests onto that mask, always
//! naming the changed stage *and* everything downstream of it. Editing a
//! colour/tone slider therefore invalidates develop, detail, local, portrait
//! composite and the tile, but leaves the source and the RAW decode intact,
//! and leaves face/skin inference intact as well: the decode is not downstream
//! of any parameter stage.
//!
//! A mask can only ever over-invalidate (a needless cache miss costs work).
//! It can never make the frame cache serve a stale frame, because
//! [`PreviewCache::get`] still requires exact [`PreviewKey`] equality.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;

use serde::Serialize;

use crate::{
    AdjustmentSet, CoverPatch, Histogram, ImageId, Layer, LayerKind, LocalAdjustments, Mask,
    NodeGraph, NodeKind, NodeLink, NormRect, RgbaImage, TechnicalProcessingMethod, ToneCurvePreset,
    WhiteBalanceMode,
};

/// Bumped by the RAW cache when the bytes behind a source path change. Every
/// cache drops its frames on the next access, so a rendered frame from the
/// replaced file can never be served again.
static SOURCE_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn invalidate_source_identity() {
    SOURCE_EPOCH.fetch_add(1, Ordering::Relaxed);
}

/// Serialises tests that inspect a cache with tests (in other modules) that
/// replace a source file and therefore bump [`SOURCE_EPOCH`].
#[cfg(test)]
pub(crate) fn test_source_epoch_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn source_epoch() -> u64 {
    SOURCE_EPOCH.load(Ordering::Relaxed)
}

/// Keeps every frame the viewer is likely to bounce between (drag back and
/// forth, before/after, resize).
pub(crate) const CAPACITY: usize = 8;
/// Eight 8192 px finals would be ~1.4 GB, so the cache also has a byte budget.
const MAX_BYTES: usize = 256 << 20;

/// Bump this whenever a change to decoding or rendering alters output pixels.
/// Cached frames outlive rebuilds, so without a bump an upgraded engine would
/// keep serving frames produced by the old algorithm.
const RENDER_VERSION: u32 = 10;

/// Everything that changes the rendered bytes. `generation` is deliberately
/// absent: a redraw of the same content must hit.
///
/// This key is **document-only**. Producer/runtime inputs are not fields of
/// `AdjustmentSet` (they live in `crate::document::RuntimeInputs`), so they are
/// not covered here. When a render path starts threading runtime inputs into
/// previews, it MUST add them to this key (for example a
/// `RuntimeInputs::fingerprint` field) in the same change; otherwise a frame
/// rendered with different masks could be served from cache. No production path
/// attaches producer inputs today, so the current omission is not a regression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PreviewKey {
    build: u64,
    source_snapshot: Option<u64>,
    portrait_snapshot: Option<u64>,
    image: ImageId,
    params: ParamsFingerprint,
    long_side: u32,
    region: [u32; 4],
    bypass: bool,
    mask_overlay: Option<u64>,
    fast: bool,
}

impl PreviewKey {
    /// Separate frames made from different in-memory source resolutions.
    pub(crate) fn with_source(mut self, snapshot: u64) -> Self {
        self.source_snapshot = Some(snapshot);
        self
    }

    pub(crate) fn with_portrait_source(mut self, snapshot: Option<u64>) -> Self {
        self.portrait_snapshot = snapshot;
        self
    }

    /// True when two requests differ at most in their layer rows and node
    /// topology. The caller must still run [`NodeGraph::dirty_between`]: this
    /// only rules out every other input, including spots and all develop /
    /// detail / portrait parameters.
    pub(crate) fn graph_reusable_with(&self, other: &Self) -> bool {
        self.build == other.build
            && self.source_snapshot == other.source_snapshot
            && self.portrait_snapshot == other.portrait_snapshot
            && self.image == other.image
            && self.long_side == other.long_side
            && self.region == other.region
            && self.bypass == other.bypass
            && self.mask_overlay == other.mask_overlay
            && self.fast == other.fast
            && self.params.same_except_graph(&other.params)
    }

    /// The pipeline stages whose cached output these two requests disagree on,
    /// including every stage downstream of a changed one.
    ///
    /// This is the per-stage half of the frame key: [`PreviewKey`] equality is
    /// still all-or-nothing, but a stage cache can ask "does my input actually
    /// differ?" instead of re-serialising the whole [`AdjustmentSet`]. In
    /// particular a develop change (a single colour/tone slider) does not name
    /// [`PipelineStage::RawDecode`] or [`PipelineStage::PortraitInference`], so
    /// the decoded source and the face/skin inference results stay valid.
    ///
    /// Over-invalidating is allowed (a cache miss only costs work);
    /// under-invalidating is not. The non-parameter inputs are therefore
    /// mapped conservatively: a different image or engine build clears every
    /// stage, a different in-memory source snapshot clears the decode, and a
    /// different portrait source snapshot clears the inference.
    #[allow(dead_code)] // the render path that calls this is not wired yet; tests pin it
    pub(crate) fn inval_mask_between(&self, other: &Self) -> InvalMask {
        if self.build != other.build || self.image != other.image {
            return InvalMask::ALL;
        }
        let mut mask = InvalMask::NONE;
        if self.source_snapshot != other.source_snapshot {
            mask = mask.with_stage(PipelineStage::Source);
        }
        if self.portrait_snapshot != other.portrait_snapshot {
            mask = mask.with_stage(PipelineStage::PortraitInference);
        }
        // Region, output size, mask overlay and draft mode only change what is
        // rendered from the same source, never the decode itself.
        if self.region != other.region
            || self.long_side != other.long_side
            || self.mask_overlay != other.mask_overlay
            || self.fast != other.fast
        {
            mask = mask.with_stage(PipelineStage::Tile);
        }
        if self.bypass != other.bypass {
            // Bypass skips the adjustment chain, so every stage after the RAW
            // decode is recomputed (`InvalMask::after_decode`). The stage graph
            // places portrait inference downstream of geometry, so the
            // conservative mask recomputes it too: over-invalidating costs
            // work, a stale mask would be wrong.
            mask = mask.with_stage(PipelineStage::Characterization);
        }
        let params = &self.params;
        let previous = &other.params;
        if params.characterization != previous.characterization {
            mask = mask.with_stage(PipelineStage::Characterization);
        }
        if params.geometry != previous.geometry {
            mask = mask.with_stage(PipelineStage::Geometry);
        }
        if params.develop != previous.develop {
            mask = mask.with_stage(PipelineStage::Develop);
        }
        if params.detail != previous.detail {
            mask = mask.with_stage(PipelineStage::Detail);
        }
        if params.local != previous.local {
            mask = mask.with_stage(PipelineStage::Local);
        }
        if params.portrait != previous.portrait {
            mask = mask.with_stage(PipelineStage::PortraitComposite);
        }
        mask
    }
}

/// The last preview of one image, for reusing its pixels after an edit that
/// only touched pruned branches.
///
/// `request` is the logical request the frame answers; `frame` is the cache key
/// that actually holds its pixels. They differ only after a graph-dirty reuse:
/// the pixels keep the earlier key, so no alias entry (and no double-counted
/// byte budget) is needed.
#[derive(Clone, Default)]
pub(crate) struct GraphGate {
    request: Option<PreviewKey>,
    frame: Option<PreviewKey>,
    graph: NodeGraph,
    rows: Vec<Layer>,
}

impl GraphGate {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The cache key of a frame that is byte-identical to what `key` would
    /// render, or `None` when the render must run.
    ///
    /// Both graphs must already be [`NodeGraph::repaired`] against their rows;
    /// repair is what turns a row without a node into a real render node, so a
    /// raw row edit cannot hide from `dirty_between`.
    pub(crate) fn reuse(
        &self,
        key: &PreviewKey,
        graph: &NodeGraph,
        rows: &[Layer],
    ) -> Option<PreviewKey> {
        let request = self.request.as_ref()?;
        let frame = self.frame.as_ref()?;
        if !key.graph_reusable_with(request) {
            return None;
        }
        // A refused graph (cycle through the output) renders background only;
        // never carry a frame across one. The dirty API must not guess an order.
        if graph.plan().is_err() || self.graph.plan().is_err() {
            return None;
        }
        if !graph.dirty_between(&self.graph, rows, &self.rows).is_empty() {
            return None;
        }
        Some(*frame)
    }

    /// Remember what produced the frame now on screen. `request` is the
    /// logical request, `frame` the cache key holding its pixels.
    pub(crate) fn record(
        &mut self,
        request: PreviewKey,
        frame: PreviewKey,
        graph: NodeGraph,
        rows: Vec<Layer>,
    ) {
        self.request = Some(request);
        self.frame = Some(frame);
        self.graph = graph;
        self.rows = rows;
    }
}

/// One cached frame. The pixel buffer is shared, so a hit costs an `Arc` clone.
#[derive(Clone)]
pub(crate) struct CachedFrame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Arc<Vec<u8>>,
    pub(crate) histogram: Histogram,
}

impl CachedFrame {
    pub(crate) fn into_image(self) -> RgbaImage {
        RgbaImage::from_shared(self.width, self.height, self.pixels)
    }
}

/// LRU of rendered frames, most recently used last.
pub(crate) struct PreviewCache {
    entries: Vec<(PreviewKey, CachedFrame)>,
    capacity: usize,
    max_bytes: usize,
    bytes: usize,
    /// [`SOURCE_EPOCH`] at the last access; a newer epoch clears the cache.
    source_epoch: u64,
}

impl Default for PreviewCache {
    fn default() -> Self {
        Self::new(CAPACITY)
    }
}

impl PreviewCache {
    pub(crate) fn new(capacity: usize) -> Self {
        Self::with_budget(capacity, MAX_BYTES)
    }

    fn with_budget(capacity: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            capacity,
            max_bytes,
            bytes: 0,
            source_epoch: SOURCE_EPOCH.load(Ordering::Relaxed),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Drops every frame when a source file's bytes changed since the last
    /// access. Cheap to call on every hit.
    fn sync_source_epoch(&mut self) {
        let epoch = SOURCE_EPOCH.load(Ordering::Relaxed);
        if epoch != self.source_epoch {
            self.source_epoch = epoch;
            self.entries.clear();
            self.bytes = 0;
        }
    }

    pub(crate) fn get(&mut self, key: PreviewKey) -> Option<CachedFrame> {
        self.sync_source_epoch();
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        let (key, frame) = self.entries.remove(pos);
        self.entries.push((key, frame.clone()));
        Some(frame)
    }

    pub(crate) fn insert(&mut self, key: PreviewKey, frame: CachedFrame) {
        self.sync_source_epoch();
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.bytes -= self.entries.remove(pos).1.pixels.len();
        }
        self.bytes += frame.pixels.len();
        self.entries.push((key, frame));
        while self.entries.len() > self.capacity || (self.bytes > self.max_bytes && self.entries.len() > 1) {
            self.bytes -= self.entries.remove(0).1.pixels.len();
        }
    }

    /// Drops every frame, for when the engine build behind a long-lived
    /// instance changes.
    #[allow(dead_code)] // callers live outside this crate-internal module
    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

/// Key for one preview request. `max_size` must already be the effective
/// output size (Draft clamps it), so a resize that keeps the output size hits.
pub(crate) fn key(
    image: ImageId,
    adj: &AdjustmentSet,
    region: NormRect,
    max_size: u32,
    bypass: bool,
    mask_overlay: Option<u64>,
    fast: bool,
) -> PreviewKey {
    PreviewKey {
        build: build_fingerprint(),
        source_snapshot: None,
        portrait_snapshot: None,
        image,
        params: ParamsFingerprint::of(adj),
        long_side: max_size,
        region: [region.x.to_bits(), region.y.to_bits(), region.width.to_bits(), region.height.to_bits()],
        bypass,
        mask_overlay,
        fast,
    }
}

/// Process-independent identity of everything [`key`] hashes, as text, for the
/// on-disk preview cache. It is built from the same fingerprints, the output
/// size, the region, the bypass flag and the engine build/algorithm version
/// ([`RENDER_VERSION`] plus the package/build id), so a different engine build
/// never matches.
///
/// `None` when the request cannot be named stably (a mask overlay hash is a
/// process-local value). The digest still does NOT cover producer/runtime
/// inputs, AI mask caches, or whether the GPU or CPU numeric path rendered the
/// frame, so the disk cache must only serve such a frame as a placeholder that
/// the real render always replaces.
pub(crate) fn persistent_digest(
    adj: &AdjustmentSet,
    region: NormRect,
    max_size: u32,
    bypass: bool,
    mask_overlay: Option<u64>,
    fast: bool,
) -> Option<String> {
    if mask_overlay.is_some() {
        return None;
    }
    let p = ParamsFingerprint::of(adj);
    Some(format!(
        "pv2-{:016x}-{:016x}-{:016x}-{:016x}-{:016x}-{:016x}-{:016x}-{max_size}-{:x}.{:x}.{:x}.{:x}-{}{}",
        build_fingerprint(),
        p.characterization,
        p.geometry,
        p.develop,
        p.detail,
        p.local,
        p.portrait,
        region.x.to_bits(),
        region.y.to_bits(),
        region.width.to_bits(),
        region.height.to_bits(),
        u8::from(bypass),
        u8::from(fast),
    ))
}

/// Semantic groups of the parameter fingerprint.
///
/// [`PreviewKey`] compares all six groups, so a change in any of them still
/// misses the whole frame. The split exists so a future stage cache can depend
/// on one group plus its upstream groups instead of re-serialising the whole
/// [`AdjustmentSet`]. A single group is not a frame key: stages run in the
/// order characterization → geometry → develop → detail → local → portrait, so
/// a stage cache must include every group at or before its own stage.
///
/// This covers the persistent document only. Per-job producer inputs are no
/// longer part of `AdjustmentSet`, so a caller that lets runtime inputs affect
/// output must mix `crate::document::RuntimeInputs::fingerprint` into the cache
/// key itself.
///
/// The groups are disjoint and every field of [`AdjustmentSet`] belongs to
/// exactly one of them: the typed top-level fields, the flattened
/// `extensions` map of preserved unknown keys, and nested `#[serde(skip)]`
/// pixel inputs that are hashed by hand. `preview_cache::tests` enforces that
/// against the serialized schema and against a fully populated set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ParamsFingerprint {
    /// Input profile, film curve, tone-curve preset and style selector.
    characterization: u64,
    /// Crop, orientation, keystone and lens geometry/resampling.
    geometry: u64,
    /// White balance, tone, colour and vignetting point/near-point chain.
    develop: u64,
    /// Sharpening, noise reduction and moire.
    detail: u64,
    /// Spots, reflection removal, layers, masks and node topology.
    local: u64,
    /// The non-graph half of [`Self::local`]: spots and reflection removal
    /// (`dereflect`, applied after dust detection and before retouch). Two
    /// requests that agree here and on every group above differ at most in
    /// their layer rows and node topology, which [`NodeGraph::dirty_between`]
    /// then adjudicates.
    local_rest: u64,
    /// The layer-row and node-topology half of [`Self::local`]. Kept separate
    /// so the preview can ask "did only the graph move?" without treating a
    /// pruned edit as a frame miss.
    local_graph: u64,
    /// Retouch faces and portrait contract parameters (`extra`).
    portrait: u64,
}

impl ParamsFingerprint {
    fn of(adj: &AdjustmentSet) -> Self {
        let local_rest = local_rest_fingerprint(adj);
        let local_graph = local_graph_fingerprint(adj);
        Self {
            characterization: characterization_fingerprint(adj),
            geometry: geometry_fingerprint(adj),
            develop: develop_fingerprint(adj),
            detail: detail_fingerprint(adj),
            local: local_fingerprint_of(local_rest, local_graph),
            local_rest,
            local_graph,
            portrait: portrait_fingerprint(adj),
        }
    }
    /// Every group except the layer rows and node topology agrees. A true
    /// result means `NodeGraph::dirty_between` alone decides whether the two
    /// requests render differently; it must never be used to skip that check.
    pub(crate) fn same_except_graph(&self, other: &Self) -> bool {
        self.characterization == other.characterization
            && self.geometry == other.geometry
            && self.develop == other.develop
            && self.detail == other.detail
            && self.portrait == other.portrait
            && self.local_rest == other.local_rest
    }
}

/// One stage of the preview pipeline whose output has its own cache lifetime.
///
/// [`Self::ALL`] is ordered so that every stage appears after all of its
/// dependencies; [`Self::direct_dependencies`] is the single table of edges and
/// [`InvalMask::for_stage`] relies on that ordering to propagate a change
/// downstream in one pass. The preview frame cache does not consult any of
/// this: [`PreviewKey`] equality still decides a frame hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
#[allow(dead_code)] // consumed by the stage/tile caches; tests pin the graph
pub(crate) enum PipelineStage {
    /// The bytes behind the source path (content identity + decode route).
    Source = 0,
    /// The RAW demosaic / linear decode that [`crate::raw_cache`] persists.
    /// Never downstream of a parameter stage, so no adjustment edit can
    /// invalidate a decoded frame.
    RawDecode = 1,
    /// Input profile, film curve, tone-curve preset and style selector.
    Characterization = 2,
    /// Crop, orientation, keystone and lens geometry/resampling.
    Geometry = 3,
    /// White balance, tone, colour and vignetting point/near-point chain.
    Develop = 4,
    /// Sharpening, noise reduction and moire.
    Detail = 5,
    /// Face/skin/AI-mask inference results. Its cache key is the decoded,
    /// geometry-aligned frame, so it is deliberately *not* downstream of
    /// [`Self::Develop`], [`Self::Detail`], [`Self::Local`] or
    /// [`Self::PortraitComposite`]: a colour, sharpening or layer slider must
    /// not throw the inference away. It is downstream of [`Self::Geometry`]
    /// (and therefore of [`Self::Characterization`]), which is the
    /// conservative choice: a needless inference miss costs work, a stale
    /// mask does not.
    PortraitInference = 6,
    /// Spots, reflection removal, layers, masks and node topology.
    Local = 7,
    /// Retouch faces and portrait contract parameters (`extra`).
    PortraitComposite = 8,
    /// The rendered output tile handed to the display.
    Tile = 9,
}

#[allow(dead_code)] // consumed by the stage/tile caches; tests pin the graph
impl PipelineStage {
    /// Every stage, dependencies before dependents.
    pub(crate) const ALL: [Self; 10] = [
        Self::Source,
        Self::RawDecode,
        Self::Characterization,
        Self::Geometry,
        Self::Develop,
        Self::Detail,
        Self::PortraitInference,
        Self::Local,
        Self::PortraitComposite,
        Self::Tile,
    ];

    pub(crate) const COUNT: usize = Self::ALL.len();

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::RawDecode => "raw_decode",
            Self::Characterization => "characterization",
            Self::Geometry => "geometry",
            Self::Develop => "develop",
            Self::Detail => "detail",
            Self::PortraitInference => "portrait_inference",
            Self::Local => "local",
            Self::PortraitComposite => "portrait_composite",
            Self::Tile => "tile",
        }
    }

    /// The stages this stage reads directly. Every entry has a lower
    /// [`Self::index`] than `self`; `tests::stage_graph_is_topological` pins
    /// that, and it is what lets [`InvalMask::for_stage`] run one forward pass.
    pub(crate) fn direct_dependencies(self) -> &'static [Self] {
        match self {
            Self::Source => &[],
            Self::RawDecode => &[Self::Source],
            Self::Characterization => &[Self::RawDecode],
            Self::Geometry => &[Self::RawDecode, Self::Characterization],
            Self::Develop => &[Self::Geometry],
            Self::Detail => &[Self::Develop],
            Self::PortraitInference => &[Self::RawDecode, Self::Geometry],
            Self::Local => &[Self::Detail],
            Self::PortraitComposite => &[Self::Local, Self::PortraitInference],
            Self::Tile => &[Self::PortraitComposite],
        }
    }
}

/// Bit set of [`PipelineStage`]s invalidated by a change.
///
/// A stage cache uses this instead of comparing whole [`AdjustmentSet`]s: it
/// only needs the bits at or above its own stage. A change always names its
/// own stage plus everything downstream, never an upstream stage, which is why
/// dragging a colour slider leaves the RAW decode (and the portrait inference
/// keyed on the decoded frame) intact.
///
/// The mask is *advisory metadata*: [`PreviewCache`] still keys whole frames on
/// [`PreviewKey`] equality, so a mask can never make the frame cache return a
/// stale frame. It exists for the stage/tile caches that sit above the decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[allow(dead_code)] // consumed by the stage/tile caches; tests pin the mask
pub(crate) struct InvalMask(u16);

#[allow(dead_code)] // consumed by the stage/tile caches; tests pin the mask
impl InvalMask {
    /// Nothing changed.
    pub(crate) const NONE: Self = Self(0);
    /// Every stage, including the source bytes and the RAW decode.
    pub(crate) const ALL: Self = Self((1u16 << PipelineStage::COUNT) - 1);

    pub(crate) const fn bit(stage: PipelineStage) -> Self {
        Self(1u16 << stage.index())
    }

    pub(crate) const fn bits(self) -> u16 {
        self.0
    }

    pub(crate) const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(crate) const fn contains(self, stage: PipelineStage) -> bool {
        self.0 & Self::bit(stage).0 != 0
    }

    /// `self` plus `stage` and every stage downstream of it.
    pub(crate) fn with_stage(self, stage: PipelineStage) -> Self {
        Self(self.0 | Self::for_stage(stage).0)
    }

    /// `stage` and every stage that transitively reads it.
    ///
    /// One forward pass over [`PipelineStage::ALL`] suffices because
    /// dependencies always have a lower index than their dependents.
    pub(crate) fn for_stage(stage: PipelineStage) -> Self {
        let mut mask = Self::bit(stage);
        for candidate in PipelineStage::ALL {
            if mask.contains(candidate) {
                for dependent in PipelineStage::ALL {
                    if dependent.direct_dependencies().contains(&candidate) {
                        mask.0 |= Self::bit(dependent).0;
                    }
                }
            }
        }
        mask
    }

    /// Every stage after the RAW decode: a change that leaves the source bytes
    /// and the decode untouched but may alter any processing stage.
    pub(crate) fn after_decode() -> Self {
        Self::ALL
            .without(PipelineStage::Source)
            .without(PipelineStage::RawDecode)
    }

    pub(crate) const fn without(self, stage: PipelineStage) -> Self {
        Self(self.0 & !Self::bit(stage).0)
    }

    /// The cached RAW decode is stale.
    pub(crate) const fn invalidates_raw_decode(self) -> bool {
        self.contains(PipelineStage::RawDecode)
    }

    /// The bytes behind the source path changed.
    pub(crate) const fn invalidates_source(self) -> bool {
        self.contains(PipelineStage::Source)
    }

    /// Face/skin/AI-mask inference results are stale.
    pub(crate) const fn invalidates_portrait_inference(self) -> bool {
        self.contains(PipelineStage::PortraitInference)
    }

    /// The rendered output tile is stale.
    pub(crate) const fn invalidates_tile(self) -> bool {
        self.contains(PipelineStage::Tile)
    }

    /// The invalidated stages, in pipeline order.
    pub(crate) fn stages(self) -> impl Iterator<Item = PipelineStage> {
        PipelineStage::ALL
            .into_iter()
            .filter(move |stage| self.contains(*stage))
    }
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

// ── Tile / preview cache wiring (P78-D04) ─────────────────────────────
//
// `crate::tile_scheduler::TileScheduler` already owns priority, version
// cancellation, consolidation and halo splitting, but nothing keyed a *cached*
// tile. This module is that missing half: a bounded LRU of stitched tiles keyed
// by everything that decides their pixels, the visible/prefetch split that keeps
// 1:1 zoom on real local pixels, and the conversion from an [`InvalMask`] into
// the set of cache layers a change invalidates.
//
// The key deliberately has no colour/tone parameter: a develop slider re-runs
// the composite but reuses every sampled source tile, exactly like the in-process
// `TileCache` in `mock::process`. Geometry, region, output size and the source
// snapshot *are* in the key, so a crop, a resize or a replaced source file can
// never serve a tile sampled from another frame.
pub(crate) mod tile_cache {
    #![allow(dead_code)] // consumed by the render path in a later wiring step
    use std::collections::HashMap;

    use super::InvalMask;

    /// Bytes one source sample occupies: three linear f32 channels.
    pub(crate) const SOURCE_SAMPLE_BYTES: usize = 3 * std::mem::size_of::<f32>();

    /// Everything that decides the pixels of a sampled source tile.
    ///
    /// `geometry`/`source`/`region`/`out`/`level`/`cubic`/`halo` mirror
    /// `mock::process::SourceSampleKey`; `render_version` folds
    /// [`super::RENDER_VERSION`] so a rebuilt engine never reuses a tile.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct TileCacheKey {
        render_version: u32,
        source: u64,
        geometry: u64,
        region: [u32; 4],
        out_width: u32,
        out_height: u32,
        level: u32,
        cubic: bool,
        halo: u32,
    }

    impl TileCacheKey {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn new(
            source: u64,
            geometry: u64,
            region: [f32; 4],
            out_width: u32,
            out_height: u32,
            level: u32,
            cubic: bool,
            halo: u32,
        ) -> Self {
            Self {
                render_version: super::RENDER_VERSION,
                source,
                geometry,
                region: [
                    region[0].to_bits(),
                    region[1].to_bits(),
                    region[2].to_bits(),
                    region[3].to_bits(),
                ],
                out_width,
                out_height,
                level,
                cubic,
                halo,
            }
        }

        pub(crate) fn region(&self) -> [f32; 4] {
            self.region.map(f32::from_bits)
        }

        /// Whether two keys share every sampling input that is not the render
        /// version. A caller uses this to prove a rendered tile may be reused
        /// across an engine rebuild (the sampling grid did not move), while the
        /// render version still decides whether the *renderer* changed.
        pub(crate) fn same_sampling_as(&self, other: &Self) -> bool {
            self.source == other.source
                && self.geometry == other.geometry
                && self.region == other.region
                && self.out_width == other.out_width
                && self.out_height == other.out_height
                && self.level == other.level
                && self.cubic == other.cubic
                && self.halo == other.halo
        }

        /// The same sampling inputs stamped with a different render version.
        #[cfg(test)]
        pub(crate) fn with_render_version(self, render_version: u32) -> Self {
            Self { render_version, ..self }
        }

        #[cfg(test)]
        pub(crate) fn render_version(&self) -> u32 {
            self.render_version
        }
    }

    /// One cached sampled tile, in row-major source samples.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct CachedTile {
        pub(crate) x: u32,
        pub(crate) y: u32,
        pub(crate) width: u32,
        pub(crate) height: u32,
        /// `width * height * SOURCE_SAMPLE_BYTES` bytes, three f32 per sample.
        pub(crate) samples: Vec<f32>,
    }

    impl CachedTile {
        pub(crate) fn new(x: u32, y: u32, width: u32, height: u32, samples: Vec<f32>) -> Option<Self> {
            let expected = (width as usize)
                .checked_mul(height as usize)?
                .checked_mul(3)?;
            (samples.len() == expected).then_some(Self { x, y, width, height, samples })
        }

        pub(crate) fn bytes(&self) -> usize {
            self.samples.len() * std::mem::size_of::<f32>()
        }
    }

    /// A visible-region request resolved to tiles.
    ///
    /// `visible` is rendered at `VisibleFast`/`VisibleBest`; `prefetch` is the
    /// ring of tiles just outside the viewport, rendered at `Prefetch` and
    /// dropped first under memory pressure. Both are expressed as tile indices so
    /// the caller can hand them straight to
    /// [`crate::tile_scheduler::TileScheduler::submit`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct TilePrefetchPlan {
        pub(crate) tile_size: u32,
        pub(crate) halo_px: u32,
        pub(crate) visible: Vec<(u32, u32)>,
        pub(crate) prefetch: Vec<(u32, u32)>,
    }

    /// Split `out_width × out_height` into tiles of `tile_size` and mark the
    /// ones intersecting `visible` (output-space pixel rect) as visible, the
    /// ones within `prefetch_ring` tiles of that rect as prefetch.
    ///
    /// `prefetch_ring == 0` produces no prefetch tiles, which is the right
    /// choice at 1:1 zoom: a tile outside the viewport is off-screen and any
    /// speculative work is dropped the moment the user pans.
    pub(crate) fn plan_visible_tiles(
        out_width: u32,
        out_height: u32,
        tile_size: u32,
        halo_px: u32,
        visible: [u32; 4],
        prefetch_ring: u32,
    ) -> TilePrefetchPlan {
        let mut plan = TilePrefetchPlan {
            tile_size,
            halo_px,
            visible: Vec::new(),
            prefetch: Vec::new(),
        };
        if out_width == 0 || out_height == 0 || tile_size == 0 {
            return plan;
        }
        let columns = out_width.div_ceil(tile_size);
        let rows = out_height.div_ceil(tile_size);
        let [vx, vy, vw, vh] = visible;
        let visible_right = vx.saturating_add(vw);
        let visible_bottom = vy.saturating_add(vh);
        // No intersection at all: nothing is visible, so no tile is prefetched.
        let intersects = vw != 0 && vh != 0 && vx < out_width && vy < out_height;
        if !intersects {
            return plan;
        }
        // Tile-index bounds of the visible rect, and of the prefetch ring around
        // it, clamped to the tile grid.
        let vis_x0 = vx / tile_size;
        let vis_y0 = vy / tile_size;
        let vis_x1 = visible_right.div_ceil(tile_size).saturating_sub(1).min(columns - 1);
        let vis_y1 = visible_bottom.div_ceil(tile_size).saturating_sub(1).min(rows - 1);
        let ring_x0 = vis_x0.saturating_sub(prefetch_ring);
        let ring_y0 = vis_y0.saturating_sub(prefetch_ring);
        let ring_x1 = vis_x1.saturating_add(prefetch_ring).min(columns - 1);
        let ring_y1 = vis_y1.saturating_add(prefetch_ring).min(rows - 1);

        for ty in ring_y0..=ring_y1 {
            for tx in ring_x0..=ring_x1 {
                let inside = tx >= vis_x0 && tx <= vis_x1 && ty >= vis_y0 && ty <= vis_y1;
                if inside {
                    plan.visible.push((tx, ty));
                } else {
                    plan.prefetch.push((tx, ty));
                }
            }
        }
        plan
    }

    /// Whether a 1:1 request must read source level 0.
    ///
    /// The renderer picks the mip from the region footprint (`1 / scale`); a
    /// footprint above 1.0 reads a downscaled level, so a 100% zoom that maps
    /// one output pixel onto one source pixel (or onto *less* than one) must read
    /// level 0 or the preview would upsample a mip and lose real local pixels.
    pub(crate) fn level_for_footprint(footprint: f32) -> u32 {
        if footprint.is_finite() && footprint > 1.0 {
            footprint.log2().floor() as u32
        } else {
            0
        }
    }

    /// The mip level that keeps real local pixels for a 1:1 zoom of `region` at
    /// `out` size. `footprint` is source pixels per output pixel.
    pub(crate) fn level_for_zoom(source_long_side: u32, out_long_side: u32) -> u32 {
        if out_long_side == 0 {
            return 0;
        }
        level_for_footprint(source_long_side as f32 / out_long_side as f32)
    }

    /// A cache layer a tile invalidation can drop.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) enum TileCacheLayer {
        /// Sampled source tiles (source snapshot / geometry / region / size).
        Sample,
        /// The composited preview frame.
        Frame,
        /// Face/skin inference results.
        PortraitInference,
        /// Everything, including the RAW decode and source bytes.
        All,
    }

    /// The layers an [`InvalMask`] must drop.
    ///
    /// A develop/detail/local/portrait edit invalidates the composite frame but
    /// not the sampled source tiles. A geometry or source change invalidates the
    /// tiles too. A decode change invalidates everything above the decoder.
    ///
    /// Any non-empty mask drops [`TileCacheLayer::Frame`]: the frame composites
    /// every stage, so an input change at *any* stage (including a hand-built
    /// mask that only names `PortraitInference` or `Develop`) must never leave a
    /// stale rendered frame behind. [`super::PipelineStage::Tile`] being
    /// downstream of every processing stage is what normally puts `Frame` in a
    /// mask built by [`InvalMask::for_stage`]; this makes the guarantee hold for
    /// arbitrary masks too, which is why `Frame` is pushed unconditionally.
    pub(crate) fn layers_for_inval(mask: InvalMask) -> Vec<TileCacheLayer> {
        if mask.is_empty() {
            return Vec::new();
        }
        let mut layers = Vec::new();
        if mask.invalidates_raw_decode() || mask.invalidates_source() {
            layers.push(TileCacheLayer::All);
        } else {
            if mask.invalidates_portrait_inference() {
                layers.push(TileCacheLayer::PortraitInference);
            }
            // A geometry change alters the sampling grid; a develop change only
            // the composite.
            if mask.contains(super::PipelineStage::Geometry) {
                layers.push(TileCacheLayer::Sample);
            }
        }
        // Every non-empty mask drops the composited frame, unconditionally. The
        // `All` case already implies it, but naming `Frame` here makes the
        // "upstream change always invalidates the frame" contract hold for every
        // mask a caller can hand in.
        layers.push(TileCacheLayer::Frame);
        layers
    }

    /// Bounded LRU of sampled tiles keyed by [`TileCacheKey`], grouped by key.
    ///
    /// The byte budget is shared across keys. A new key never evicts another
    /// key's tiles until the budget demands it, so switching back to a recent
    /// image still hits. `stores` is most-recently-used first, so eviction
    /// under budget pressure takes the oldest sampling key and then its least
    /// recently used tiles.
    pub(crate) struct SampledTileCache {
        stores: Vec<TileStore>,
        max_keys: usize,
        max_bytes: usize,
        bytes: usize,
    }

    struct TileStore {
        key: TileCacheKey,
        tiles: HashMap<(u32, u32), std::sync::Arc<CachedTile>>,
        order: Vec<(u32, u32)>,
        bytes: usize,
    }

    impl Default for TileStore {
        fn default() -> Self {
            Self {
                key: TileCacheKey::new(0, 0, [0.0; 4], 0, 0, 0, false, 0),
                tiles: HashMap::new(),
                order: Vec::new(),
                bytes: 0,
            }
        }
    }

    impl SampledTileCache {
        /// `max_keys` sampling configurations, at most `max_bytes` of samples.
        pub(crate) fn new(max_keys: usize, max_bytes: usize) -> Self {
            Self { stores: Vec::new(), max_keys: max_keys.max(1), max_bytes, bytes: 0 }
        }

        pub(crate) fn get(
            &mut self,
            key: &TileCacheKey,
            tx: u32,
            ty: u32,
        ) -> Option<std::sync::Arc<CachedTile>> {
            let index = self.stores.iter().position(|store| &store.key == key)?;
            let mut store = self.stores.remove(index);
            let found = store.tiles.get(&(tx, ty)).cloned();
            if found.is_some() {
                if let Some(at) = store.order.iter().position(|coord| *coord == (tx, ty)) {
                    store.order.remove(at);
                }
                store.order.push((tx, ty));
            }
            self.stores.insert(0, store);
            found
        }

        pub(crate) fn insert(
            &mut self,
            key: TileCacheKey,
            tx: u32,
            ty: u32,
            tile: std::sync::Arc<CachedTile>,
        ) {
            let index = match self.stores.iter().position(|store| store.key == key) {
                Some(index) => index,
                None => {
                    self.stores.insert(0, TileStore { key, ..TileStore::default() });
                    0
                }
            };
            let mut store = self.stores.remove(index);
            if let Some(previous) = store.tiles.insert((tx, ty), std::sync::Arc::clone(&tile)) {
                store.bytes = store.bytes.saturating_sub(previous.bytes());
                if let Some(at) = store.order.iter().position(|coord| *coord == (tx, ty)) {
                    store.order.remove(at);
                }
            }
            store.bytes = store.bytes.saturating_add(tile.bytes());
            store.order.push((tx, ty));
            self.stores.insert(0, store);
            self.bytes = self.stores.iter().map(|store| store.bytes).sum();
            self.enforce_limits();
        }

        fn enforce_limits(&mut self) {
            while self.stores.len() > self.max_keys {
                let removed = self.stores.pop().expect("non-empty");
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
            while self.bytes > self.max_bytes && self.stores.len() > 1 {
                let removed = self.stores.pop().expect("non-empty");
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
            // Within the newest key, drop the least recently used tiles first.
            while self.bytes > self.max_bytes {
                let Some(store) = self.stores.last_mut() else { break };
                let Some(coord) = store.order.first().copied() else { break };
                store.order.remove(0);
                if let Some(tile) = store.tiles.remove(&coord) {
                    store.bytes = store.bytes.saturating_sub(tile.bytes());
                    self.bytes = self.bytes.saturating_sub(tile.bytes());
                } else {
                    break;
                }
            }
        }

        /// Drop the sample tiles of one key (a geometry change for that frame).
        pub(crate) fn drop_key(&mut self, key: &TileCacheKey) {
            if let Some(index) = self.stores.iter().position(|store| &store.key == key) {
                let removed = self.stores.remove(index);
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }

        /// Drop every sample tile.
        pub(crate) fn clear(&mut self) {
            self.stores.clear();
            self.bytes = 0;
        }

        pub(crate) fn bytes(&self) -> usize {
            self.bytes
        }

        pub(crate) fn keys(&self) -> usize {
            self.stores.len()
        }

        pub(crate) fn tiles(&self) -> usize {
            self.stores.iter().map(|store| store.tiles.len()).sum()
        }
    }
}

/// FNV-1a writer over whatever `serde_json` emits. Every field is tagged so
/// adjacent values cannot alias each other, and optional/empty fields are
/// always written (as `null`/`[]`), so a defaulted field still contributes.
struct Fnv(u64);

impl Fnv {
    fn new(tag: &str) -> Self {
        let mut hash = Self(FNV_OFFSET_BASIS);
        hash.tag(tag);
        hash
    }

    fn tag(&mut self, tag: &str) {
        let _ = self.write_all(tag.as_bytes());
        let _ = self.write_all(&[0xff]);
    }

    fn raw(&mut self, bytes: &[u8]) {
        let _ = self.write_all(bytes);
    }

    fn u64(&mut self, tag: &str, value: u64) {
        self.tag(tag);
        self.raw(&value.to_le_bytes());
    }

    fn bytes(&mut self, tag: &str, value: &[u8]) {
        self.tag(tag);
        self.u64("len", value.len() as u64);
        self.raw(value);
    }

    fn f32s(&mut self, tag: &str, values: &[f32]) {
        self.tag(tag);
        self.u64("len", values.len() as u64);
        for value in values {
            self.raw(&value.to_bits().to_le_bytes());
        }
    }

    fn f64s(&mut self, tag: &str, values: &[f64]) {
        self.tag(tag);
        self.u64("len", values.len() as u64);
        for value in values {
            self.raw(&value.to_bits().to_le_bytes());
        }
    }

    fn json<T: Serialize + ?Sized>(&mut self, tag: &str, value: &T) {
        self.tag(tag);
        if serde_json::to_writer(&mut *self, value).is_err() {
            self.tag("<serialize-error>");
        }
        self.tag(";");
    }
}

impl Write for Fnv {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        for byte in bytes {
            self.0 ^= *byte as u64;
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// `base` without `engine_version`: a display string no render path reads.
#[derive(Serialize)]
struct BaseView<'a> {
    icc_profile: &'a Option<String>,
    curve: ToneCurvePreset,
    processing_method: TechnicalProcessingMethod,
    film_curve: &'a Option<String>,
}

/// `white_balance` without `skin_tone`: a UI preset name the renderer never
/// reads (the tone it would describe comes from `mode`/`kelvin`/`tint`/`gains`).
#[derive(Serialize)]
struct WhiteBalanceView<'a> {
    mode: WhiteBalanceMode,
    kelvin: f32,
    tint: f32,
    gains: &'a Option<[f32; 3]>,
}

/// A layer minus the three fields that only label or catalogue it.
#[derive(Serialize)]
struct LayerView<'a> {
    id: u64,
    kind: LayerKind,
    enabled: bool,
    opacity: f32,
    mask: &'a Mask,
    adjustments: &'a LocalAdjustments,
    select_point: &'a Option<[f32; 2]>,
    cover: &'a [CoverPatch],
}

/// A node without its editor position.
#[derive(Serialize)]
struct NodeView {
    id: u64,
    kind: NodeKind,
}

#[derive(Serialize)]
struct NodeGraphView<'a> {
    nodes: Vec<NodeView>,
    links: &'a [NodeLink],
}

fn characterization_fingerprint(adj: &AdjustmentSet) -> u64 {
    let mut hash = Fnv::new("characterization-v1");
    let base = BaseView {
        icc_profile: &adj.base.icc_profile,
        curve: adj.base.curve,
        processing_method: adj.base.processing_method,
        film_curve: &adj.base.film_curve,
    };
    hash.json("base", &base);
    hash.json("style", &adj.style);
    // `extensions` holds top-level keys this build does not understand
    // (`#[serde(flatten)]`). They are document data that another writer may
    // mean to affect any stage, so they are folded into the earliest group:
    // every stage cache then sees the change, which can only cost work. This
    // engine renders no extension key, so today the effect is a frame miss.
    hash.json("extensions", &adj.extensions);
    hash.0
}

fn geometry_fingerprint(adj: &AdjustmentSet) -> u64 {
    let mut hash = Fnv::new("geometry-v1");
    hash.json("geometry", &adj.geometry);
    hash.json("lens", &adj.lens);
    // `serde(skip)` hides these from the document, but they still decide
    // pixels, so hash the values themselves.
    let geometry = &adj.geometry;
    hash.f64s("geometry.distortion.v", &geometry.distortion.v);
    hash.f64s("geometry.distortion.x", &geometry.distortion.x);
    hash.f64s("geometry.distortion.m", &geometry.distortion.m);
    hash.f32s("geometry.optical_center", &geometry.optical_center);
    match adj.lens.uniform_light_grid.as_deref() {
        Some(grid) => {
            hash.tag("lens.uniform_light_grid.some");
            hash.u64("columns", u64::from(grid.columns));
            hash.u64("rows", u64::from(grid.rows));
            hash.u64("nodes", grid.nodes.len() as u64);
            for node in &grid.nodes {
                hash.u64("luminance", u64::from(node.luminance));
                hash.u64("dx", node.dx as i64 as u64);
                hash.u64("dy", node.dy as i64 as u64);
            }
            hash.bytes("header", &grid.header);
        }
        None => hash.tag("lens.uniform_light_grid.none"),
    }
    hash.0
}

fn develop_fingerprint(adj: &AdjustmentSet) -> u64 {
    let mut hash = Fnv::new("develop-v1");
    let white_balance = WhiteBalanceView {
        mode: adj.white_balance.mode,
        kelvin: adj.white_balance.kelvin,
        tint: adj.white_balance.tint,
        gains: &adj.white_balance.gains,
    };
    hash.json("white_balance", &white_balance);
    hash.json("exposure", &adj.exposure);
    hash.json("hdr", &adj.hdr);
    hash.json("levels", &adj.levels);
    hash.json("curves", &adj.curves);
    hash.json("clarity", &adj.clarity);
    hash.json("dehaze", &adj.dehaze);
    hash.json("vignetting", &adj.vignetting);
    hash.json("color_balance", &adj.color_balance);
    hash.json("color_balance_gains", &adj.color_balance_gains);
    hash.json("color_editor", &adj.color_editor);
    hash.json("black_white", &adj.black_white);
    hash.json("film_grain", &adj.film_grain);
    hash.0
}

fn detail_fingerprint(adj: &AdjustmentSet) -> u64 {
    let mut hash = Fnv::new("detail-v1");
    hash.json("sharpening", &adj.sharpening);
    hash.json("noise_reduction", &adj.noise_reduction);
    hash.json("moire", &adj.moire);
    hash.0
}

/// Local inputs that are not a layer row or the node graph. The graph half is
/// re-derived by [`NodeGraph::dirty_between`]; spots and reflection removal are
/// not, so they must still match before a frame can be reused.
fn local_rest_fingerprint(adj: &AdjustmentSet) -> u64 {
    let mut hash = Fnv::new("local-rest-v1");
    hash.json("spots", &adj.spots);
    // Reflection removal runs after dust detection and before retouch, so the
    // Local stage is where it belongs: a change must not reach the decode or
    // the face/skin inference, but must reach every later stage.
    hash.json("dereflect", &adj.dereflect);
    hash.0
}

/// Layer rows and node topology, exactly the part [`NodeGraph::dirty_between`]
/// compares.
fn local_graph_fingerprint(adj: &AdjustmentSet) -> u64 {
    let mut hash = Fnv::new("local-graph-v1");
    let layers: Vec<LayerView<'_>> = adj
        .layers
        .iter()
        .map(|layer| LayerView {
            id: layer.id,
            kind: layer.kind,
            enabled: layer.enabled,
            opacity: layer.opacity,
            mask: &layer.mask,
            adjustments: &layer.adjustments,
            select_point: &layer.select_point,
            cover: &layer.cover,
        })
        .collect();
    hash.json("layers", &layers);
    match adj.nodes.as_ref() {
        Some(graph) => {
            let view = NodeGraphView {
                nodes: graph
                    .nodes
                    .iter()
                    .map(|node| NodeView { id: node.id, kind: node.kind })
                    .collect(),
                links: &graph.links,
            };
            hash.json("nodes", &view);
        }
        None => hash.tag("nodes.none"),
    }
    hash.0
}

/// The whole local group, from its two halves, so the frame key still moves
/// whenever any layer, node or spot moves.
fn local_fingerprint_of(rest: u64, graph: u64) -> u64 {
    let mut hash = Fnv::new("local-v1");
    hash.u64("rest", rest);
    hash.u64("graph", graph);
    hash.0
}

fn portrait_fingerprint(adj: &AdjustmentSet) -> u64 {
    let mut hash = Fnv::new("portrait-v1");
    hash.json("retouch", &adj.retouch);
    hash.json("extra", &adj.extra);
    hash.0
}

/// Fingerprints of the parameter groups that run before automatic dust
/// detection reads the developed frame.
///
/// `Local` (spots, reflection removal, layers/nodes) and `Portrait`
/// (retouch/extras) are applied after dust consumes the frame, so they must not
/// invalidate its cache.
/// Everything else — `Characterization` (base/style; preserved unknown keys in
/// `extensions` are folded in conservatively, so an extension edit can only
/// over-invalidate this key, never hide a pixel change), `Geometry` (geometry
/// and the whole lens group, including LCC and diffraction), `Develop` (white
/// balance through film grain) and `Detail` (sharpening/NR/moire) — changes the
/// pixels the model sees. The schema test above assigns every top-level
/// `AdjustmentSet` field to exactly one group, so a new field cannot silently
/// escape this key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DustInputFingerprint {
    pub characterization: u64,
    pub geometry: u64,
    pub develop: u64,
    pub detail: u64,
}

impl DustInputFingerprint {
    /// Whether a change between these two inputs can alter what dust detection
    /// sees: exactly the stages at or before `Detail`. A `Local` or `Portrait`
    /// edit runs after dust reads the frame, so it returns `false`.
    #[cfg_attr(not(test), allow(dead_code))] // callers compare the fields directly
    pub(crate) fn differs(self, other: &Self) -> bool {
        self.characterization != other.characterization
            || self.geometry != other.geometry
            || self.develop != other.develop
            || self.detail != other.detail
    }
}

pub(crate) fn dust_input_fingerprint(adj: &AdjustmentSet) -> DustInputFingerprint {
    DustInputFingerprint {
        characterization: characterization_fingerprint(adj),
        geometry: geometry_fingerprint(adj),
        develop: develop_fingerprint(adj),
        detail: detail_fingerprint(adj),
    }
}

/// Package version plus an optional build id, so a rebuilt engine never reuses
/// frames rendered by the previous build.
fn build_fingerprint() -> u64 {
    static FINGERPRINT: OnceLock<u64> = OnceLock::new();
    *FINGERPRINT.get_or_init(|| {
        let id = option_env!("AURORA_BUILD_ID").unwrap_or(env!("CARGO_PKG_VERSION"));
        build_fingerprint_of(id, RENDER_VERSION)
    })
}

fn build_fingerprint_of(id: &str, render_version: u32) -> u64 {
    let bytes = format!("{id}\0{render_version}");
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests that touch the process-wide source epoch run one at a time: a bump
    /// in one test must not clear a cache another test is inspecting.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        test_source_epoch_lock()
    }

    fn key_for(image: u64, exposure: f32) -> PreviewKey {
        let mut adj = AdjustmentSet::default();
        adj.exposure.exposure = exposure;
        key(ImageId(image), &adj, NormRect::FULL, 1400, false, None, false)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ParamGroup {
        Characterization,
        Geometry,
        Develop,
        Detail,
        Local,
        Portrait,
    }

    impl ParamGroup {
        const ALL: [Self; 6] = [
            Self::Characterization,
            Self::Geometry,
            Self::Develop,
            Self::Detail,
            Self::Local,
            Self::Portrait,
        ];
    }

    /// Every serialized top-level field of [`AdjustmentSet`], exactly once.
    /// The schema test below keeps this list honest when a field is added.
    const GROUPED_FIELDS: &[(&str, ParamGroup)] = &[
        ("base", ParamGroup::Characterization),
        ("white_balance", ParamGroup::Develop),
        ("exposure", ParamGroup::Develop),
        ("hdr", ParamGroup::Develop),
        ("levels", ParamGroup::Develop),
        ("curves", ParamGroup::Develop),
        ("clarity", ParamGroup::Develop),
        ("dehaze", ParamGroup::Develop),
        ("vignetting", ParamGroup::Develop),
        ("color_balance", ParamGroup::Develop),
        ("color_balance_gains", ParamGroup::Develop),
        ("color_editor", ParamGroup::Develop),
        ("black_white", ParamGroup::Develop),
        ("sharpening", ParamGroup::Detail),
        ("noise_reduction", ParamGroup::Detail),
        ("film_grain", ParamGroup::Develop),
        ("moire", ParamGroup::Detail),
        ("lens", ParamGroup::Geometry),
        ("geometry", ParamGroup::Geometry),
        ("spots", ParamGroup::Local),
        ("dereflect", ParamGroup::Local),
        ("retouch", ParamGroup::Portrait),
        ("layers", ParamGroup::Local),
        ("nodes", ParamGroup::Local),
        ("style", ParamGroup::Characterization),
        ("extra", ParamGroup::Portrait),
    ];

    /// Top-level fields hidden from the document by `serde(skip)`; they are
    /// still assigned to a group and hashed by hand where the value is known.
    /// Empty today: per-job runtime inputs live in `crate::document::RuntimeInputs`,
    /// not in `AdjustmentSet`.
    const NON_SERIALIZED_FIELDS: &[(&str, ParamGroup)] = &[];

    /// Fields that never appear as a key of their own in the serialized object
    /// because they are `#[serde(flatten)]`-ed, yet are still document data
    /// with an owning group. `extensions` carries unknown top-level keys from
    /// another writer, so a change must move the frame key and must not be
    /// adjudicated by `NodeGraph::dirty_between`.
    const FLATTENED_FIELDS: &[(&str, ParamGroup)] =
        &[("extensions", ParamGroup::Characterization)];

    fn group_of(fingerprint: ParamsFingerprint, group: ParamGroup) -> u64 {
        match group {
            ParamGroup::Characterization => fingerprint.characterization,
            ParamGroup::Geometry => fingerprint.geometry,
            ParamGroup::Develop => fingerprint.develop,
            ParamGroup::Detail => fingerprint.detail,
            ParamGroup::Local => fingerprint.local,
            ParamGroup::Portrait => fingerprint.portrait,
        }
    }

    fn changed_groups(before: ParamsFingerprint, after: ParamsFingerprint) -> Vec<ParamGroup> {
        ParamGroup::ALL
            .iter()
            .copied()
            .filter(|group| group_of(before, *group) != group_of(after, *group))
            .collect()
    }

    fn key_of(adj: &AdjustmentSet) -> PreviewKey {
        key(ImageId(1), adj, NormRect::FULL, 1400, false, None, false)
    }

    /// A set where every grouped field differs from `Default`, so clearing one
    /// field through the serialized schema must change exactly its group.
    fn populated() -> AdjustmentSet {
        let mut adj = AdjustmentSet::default();
        adj.base.icc_profile = Some("Probe ICC".into());
        adj.base.curve = crate::ToneCurvePreset::Linear;
        adj.base.processing_method = crate::TechnicalProcessingMethod::Scientific;
        adj.base.film_curve = Some("Probe.fcrv".into());
        adj.base.engine_version = "Probe 9".into();
        adj.white_balance.mode = crate::WhiteBalanceMode::Custom;
        adj.white_balance.kelvin = 5000.0;
        adj.white_balance.tint = 7.0;
        adj.white_balance.skin_tone = Some("Skin".into());
        adj.white_balance.gains = Some([1.1, 1.0, 0.9]);
        adj.exposure.exposure = 0.5;
        adj.exposure.contrast = 3.0;
        adj.exposure.brightness = 4.0;
        adj.exposure.saturation = 5.0;
        adj.hdr.highlights = 6.0;
        adj.hdr.shadows = 7.0;
        adj.hdr.whites = 8.0;
        adj.hdr.blacks = 9.0;
        adj.levels.rgb.input_black = 0.05;
        adj.levels.rgb.gamma = 1.2;
        adj.levels.red.input_white = 0.9;
        adj.curves.rgb.points =
            vec![crate::CurvePoint::new(0.0, 0.0), crate::CurvePoint::new(0.5, 0.6), crate::CurvePoint::new(1.0, 1.0)];
        adj.curves.red.points = vec![crate::CurvePoint::new(0.0, 0.1), crate::CurvePoint::new(1.0, 0.9)];
        adj.clarity.method = crate::ClarityMethod::Punch;
        adj.clarity.clarity = 12.0;
        adj.dehaze.amount = 12.0;
        adj.dehaze.shadow_tone = [0.1, 0.2, 0.3];
        adj.dehaze.level_low = [0.01, 0.02, 0.03];
        adj.dehaze.level_high = [0.9, 0.91, 0.92];
        adj.vignetting.amount = 1.5;
        adj.vignetting.method = crate::VignetteMethod::Circular;
        adj.vignetting.center = crate::VignetteCenter::Custom;
        adj.vignetting.x = 10.0;
        adj.vignetting.y = 20.0;
        adj.color_balance.master.hue = 20.0;
        adj.color_balance_gains = Some(crate::ColorBalanceGains {
            master: [0.9, 1.0, 1.1],
            ..Default::default()
        });
        adj.color_editor.basic[0].hue = 4.0;
        adj.color_editor.bands[0].center_hue = 2.0;
        adj.color_editor.global.smoothness = 3.0;
        adj.black_white.enabled = true;
        adj.black_white.sensitivity[0] = 5.0;
        adj.sharpening.amount = 200.0;
        adj.noise_reduction.luminance = 61.0;
        adj.film_grain.kind = crate::GrainKind::SoftGrain;
        adj.film_grain.impact = 30.0;
        adj.film_grain.granularity = 40.0;
        adj.film_grain.density = 20.0;
        adj.moire.amount = 5.0;
        adj.lens.profile = Some("Probe Lens".into());
        adj.lens.use_profile = true;
        adj.lens.distortion = 3.0;
        adj.lens.light_falloff = 4.0;
        adj.lens.uniform_light = 5.0;
        adj.lens.uniform_light_enabled = true;
        adj.lens.chromatic_aberration = true;
        adj.lens.purple_fringing = 6.0;
        adj.lens.diffraction_enabled = true;
        adj.lens.aperture = 5.6;
        adj.lens.shift_x = 1.0;
        adj.lens.tilt = 2.0;
        adj.lens.mount = Some("Probe Mount".into());
        adj.geometry.rotation = 1.5;
        adj.geometry.orientation = 1;
        adj.geometry.flip_horizontal = true;
        adj.geometry.crop_outside_image = true;
        adj.geometry.crop = crate::NormRect { x: 0.1, y: 0.1, width: 0.8, height: 0.8 };
        adj.geometry.canvas = [100.0, 50.0];
        adj.geometry.aspect = crate::AspectRatio::R4x5;
        adj.geometry.portrait = true;
        adj.geometry.keystone.vertical = 5.0;
        adj.geometry.optical_center = [3.0, 4.0];
        adj.geometry.distortion.v = vec![1.0, 2.0];
        adj.geometry.distortion.x = vec![1.1, 2.2];
        adj.geometry.distortion.m = vec![0.5, 0.6];
        adj.spots.push(crate::Spot {
            id: 1,
            kind: crate::SpotKind::Spot,
            x: 0.5,
            y: 0.5,
            radius: 0.1,
        });
        adj.dereflect.enabled = true;
        adj.dereflect.amount = 60;
        adj.dereflect.quality = crate::DereflectQuality::Best;
        adj.retouch.push(crate::RetouchFace { skin_amount: 10.0, ..Default::default() });
        adj.layers.push(crate::Layer {
            id: 7,
            name: "Probe Layer".into(),
            enabled: true,
            opacity: 80.0,
            mask: crate::Mask {
                shapes: vec![crate::MaskShape::Linear(crate::LinearGradient {
                    op: crate::MaskOp::Add,
                    start: [0.2, 0.3],
                    end: [0.8, 0.7],
                })],
                ..Default::default()
            },
            ..Default::default()
        });
        adj.nodes = Some(crate::NodeGraph {
            nodes: vec![
                crate::GraphNode { id: crate::NodeGraph::INPUT, kind: crate::NodeKind::Input, pos: [0.0, 0.0] },
                crate::GraphNode { id: 7, kind: crate::NodeKind::Layer, pos: [10.0, 20.0] },
                crate::GraphNode { id: crate::NodeGraph::OUTPUT, kind: crate::NodeKind::Output, pos: [30.0, 0.0] },
            ],
            links: vec![
                crate::NodeLink { from: crate::NodeGraph::INPUT, to: 7, input: 0 },
                crate::NodeLink { from: 7, to: crate::NodeGraph::OUTPUT, input: 0 },
            ],
        });
        adj.style = Some("Probe Style".into());
        adj.extra.insert("pc:21093".into(), 1.0);
        adj
    }

    /// The declared field list must match the serialized schema. A field added
    /// to `AdjustmentSet` without a group fails here.
    #[test]
    fn declared_fields_match_the_serialized_schema() {
        let _serial = serial();
        let value = serde_json::to_value(populated()).unwrap();
        let mut keys: Vec<String> = value.as_object().unwrap().keys().cloned().collect();
        keys.sort_unstable();
        let mut expected: Vec<String> =
            GROUPED_FIELDS.iter().map(|(field, _)| (*field).to_owned()).collect();
        expected.sort_unstable();
        assert_eq!(keys, expected, "GROUPED_FIELDS must list every serialized top-level field");

        // A flattened field is serialized as its *entries*, never as a key of
        // its own, so listing it in GROUPED_FIELDS would break the equality
        // above; it still has to name a group.
        for &(field, _) in FLATTENED_FIELDS {
            assert!(
                !expected.iter().any(|key| key.as_str() == field),
                "{field} is flattened and must not also appear as its own key"
            );
        }

        let mut all: Vec<&str> = GROUPED_FIELDS
            .iter()
            .chain(NON_SERIALIZED_FIELDS.iter())
            .chain(FLATTENED_FIELDS.iter())
            .map(|(field, _)| *field)
            .collect();
        all.sort_unstable();
        let count = all.len();
        all.dedup();
        assert_eq!(all.len(), count, "every field must belong to exactly one group");
    }

    /// Clearing one top-level field to its default through the serialized
    /// schema must change exactly the group the table assigns it to.
    #[test]
    fn every_serialized_field_changes_exactly_its_group() {
        let _serial = serial();
        let full = populated();
        let full_value = serde_json::to_value(&full).unwrap();
        let default_value = serde_json::to_value(&AdjustmentSet::default()).unwrap();
        let roundtripped: AdjustmentSet = serde_json::from_value(full_value.clone()).unwrap();
        let before = ParamsFingerprint::of(&roundtripped);
        for (field, group) in GROUPED_FIELDS {
            let mut value = full_value.clone();
            let object = value.as_object_mut().unwrap();
            match default_value.get(*field) {
                Some(default_field) => {
                    object.insert((*field).to_owned(), default_field.clone());
                }
                None => {
                    object.remove(*field);
                }
            }
            let cleared: AdjustmentSet = serde_json::from_value(value).unwrap();
            let after = ParamsFingerprint::of(&cleared);
            assert_eq!(changed_groups(before, after), vec![*group], "field {field}");
        }
    }

    /// `extensions` is flattened, so its entries are top-level keys of the
    /// document while the map itself is never emitted under its own name. That
    /// is why it cannot be listed in `GROUPED_FIELDS` yet still owns a group.
    #[test]
    fn flattened_extensions_serialize_as_top_level_keys() {
        let _serial = serial();
        let mut adj = AdjustmentSet::default();
        adj.extensions.insert("vendor:probe".into(), serde_json::json!("x"));
        let value = serde_json::to_value(&adj).unwrap();
        assert_eq!(value.get("vendor:probe"), Some(&serde_json::json!("x")));
        assert!(value.get("extensions").is_none(), "the map itself is flattened away");
    }

    /// Preserved unknown keys are document data. Two documents that differ only
    /// in such a key must not share a frame, even though no typed field moved.
    #[test]
    fn extension_keys_change_the_preview_key() {
        let _serial = serial();
        let mut adj = populated();
        let before = key_of(&adj);

        adj.extensions.insert("vendor:probe".into(), serde_json::json!({ "gain": 1 }));
        let after = key_of(&adj);
        assert_ne!(before, after, "an unknown top-level key must miss the frame");

        let mut changed = adj.clone();
        changed.extensions.insert("vendor:probe".into(), serde_json::json!({ "gain": 2 }));
        assert_ne!(after, key_of(&changed), "the value of an unknown key counts too");

        // The old `portrait_producer_inputs` field can only arrive this way.
        let mut legacy = populated();
        legacy
            .extensions
            .insert("portrait_producer_inputs".into(), serde_json::json!({ "job": 7 }));
        assert_ne!(before, key_of(&legacy));
    }

    /// Reflection removal is a serialized pixel field applied after dust, so it
    /// must move the frame key through the local group.
    #[test]
    fn reflection_removal_changes_exactly_the_local_group() {
        let _serial = serial();
        let base = populated();
        let before = ParamsFingerprint::of(&base);

        let mut changed = base.clone();
        changed.dereflect.amount -= 1;
        assert_eq!(
            changed_groups(before, ParamsFingerprint::of(&changed)),
            vec![ParamGroup::Local]
        );
        assert_ne!(key_of(&base), key_of(&changed), "and the frame key moves");
    }

    fn assert_ui_only(
        before: &ParamsFingerprint,
        serialized: &serde_json::Value,
        changed: &AdjustmentSet,
    ) {
        assert_eq!(
            before,
            &ParamsFingerprint::of(changed),
            "a non-pixel field changed the pixel fingerprint"
        );
        assert_ne!(
            serialized,
            &serde_json::to_value(changed).unwrap(),
            "the field must still be serialized, or this test proves nothing"
        );
    }

    #[test]
    fn ui_only_fields_are_not_hashed() {
        let _serial = serial();
        let base = populated();
        let before = ParamsFingerprint::of(&base);
        let serialized = serde_json::to_value(&base).unwrap();

        let mut changed = base.clone();
        changed.base.engine_version = "Probe 10".into();
        assert_ui_only(&before, &serialized, &changed);

        let mut changed = base.clone();
        changed.white_balance.skin_tone = Some("Deep".into());
        assert_ui_only(&before, &serialized, &changed);

        let mut changed = base.clone();
        changed.layers[0].name = "Renamed".into();
        assert_ui_only(&before, &serialized, &changed);

        let mut changed = base.clone();
        changed.layers[0].mask_uuid = Some("mask-uuid".into());
        assert_ui_only(&before, &serialized, &changed);

        let mut changed = base.clone();
        changed.layers[0].style = Some(crate::LayerStyle {
            uuid: "style-uuid".into(),
            source: Some("Styles".into()),
            modified: true,
        });
        assert_ui_only(&before, &serialized, &changed);

        let mut changed = base.clone();
        changed.nodes.as_mut().unwrap().nodes[1].pos = [999.0, -999.0];
        assert_ui_only(&before, &serialized, &changed);
    }

    /// `serde(skip)` fields do reach pixels; the manual hash must cover them.
    #[test]
    fn nested_serde_skipped_pixel_inputs_are_hashed() {
        let _serial = serial();
        let base = populated();
        let before = ParamsFingerprint::of(&base);

        let mut changed = base.clone();
        changed.geometry.distortion.v.push(3.0);
        changed.geometry.distortion.x.push(3.3);
        changed.geometry.distortion.m.push(0.7);
        assert_eq!(
            changed_groups(before, ParamsFingerprint::of(&changed)),
            vec![ParamGroup::Geometry]
        );

        let mut changed = base.clone();
        changed.geometry.optical_center = [11.0, 12.0];
        assert_eq!(
            changed_groups(before, ParamsFingerprint::of(&changed)),
            vec![ParamGroup::Geometry]
        );

        let mut changed = base.clone();
        changed.lens.uniform_light_grid = Some(Arc::new(crate::dust_lcc::LightFalloff {
            header: vec![1, 2],
            columns: 2,
            rows: 1,
            nodes: vec![crate::dust_lcc::LightFalloffNode { luminance: 7, dx: 1, dy: -1 }],
        }));
        assert_eq!(
            changed_groups(before, ParamsFingerprint::of(&changed)),
            vec![ParamGroup::Geometry]
        );
    }

    /// The DAG lane report listed `select_point` as non-pixel. At this HEAD a
    /// heal/clone layer with no cover patch uses it as the repair source
    /// (`mock/process.rs:4612`), so it must stay in the fingerprint, as must an
    /// AI mask's cache key, which selects the stored segmentation.
    #[test]
    fn pixel_bearing_layer_metadata_stays_in_the_fingerprint() {
        let _serial = serial();
        let mut base = populated();
        base.layers.push(crate::Layer {
            id: 9,
            kind: crate::LayerKind::Heal,
            select_point: Some([100.0, 200.0]),
            ..Default::default()
        });
        let before = ParamsFingerprint::of(&base);
        let mut changed = base.clone();
        changed.layers.last_mut().unwrap().select_point = Some([101.0, 200.0]);
        assert_eq!(
            changed_groups(before, ParamsFingerprint::of(&changed)),
            vec![ParamGroup::Local]
        );

        let mut base = populated();
        base.layers.push(crate::Layer {
            id: 11,
            mask: crate::Mask {
                shapes: vec![crate::MaskShape::Ai(crate::AiMask {
                    op: crate::MaskOp::Add,
                    kind: crate::AiMaskKind::Subject,
                    cache_key: Some("ai-a".into()),
                })],
                ..Default::default()
            },
            ..Default::default()
        });
        let before = ParamsFingerprint::of(&base);
        let mut changed = base.clone();
        changed.layers.last_mut().unwrap().mask.shapes =
            vec![crate::MaskShape::Ai(crate::AiMask {
                op: crate::MaskOp::Add,
                kind: crate::AiMaskKind::Subject,
                cache_key: Some("ai-b".into()),
            })];
        assert_eq!(
            changed_groups(before, ParamsFingerprint::of(&changed)),
            vec![ParamGroup::Local]
        );
    }

    #[test]
    fn moving_a_node_keeps_the_preview_key() {
        let _serial = serial();
        let mut adj = populated();
        let before = key_of(&adj);
        adj.nodes.as_mut().unwrap().nodes[1].pos = [1234.0, 5678.0];
        assert_eq!(before, key_of(&adj), "node-editor layout must not invalidate a frame");
    }

    #[test]
    fn every_semantic_group_changes_the_preview_key() {
        let _serial = serial();
        let base = populated();
        let before = key_of(&base);

        let mut changed = base.clone();
        changed.base.icc_profile = Some("Other ICC".into());
        assert_ne!(before, key_of(&changed), "characterization group");

        let mut changed = base.clone();
        changed.geometry.rotation += 0.5;
        assert_ne!(before, key_of(&changed), "geometry group");

        let mut changed = base.clone();
        changed.exposure.exposure += 0.25;
        assert_ne!(before, key_of(&changed), "develop group");

        let mut changed = base.clone();
        changed.sharpening.amount += 10.0;
        assert_ne!(before, key_of(&changed), "detail group");

        let mut changed = base.clone();
        changed.layers[0].opacity = 42.0;
        assert_ne!(before, key_of(&changed), "local group");

        let mut changed = base.clone();
        changed.retouch[0].skin_amount = 20.0;
        assert_ne!(before, key_of(&changed), "portrait group");
    }

    fn frame(tag: u8) -> CachedFrame {
        CachedFrame {
            width: 2,
            height: 2,
            pixels: Arc::new(vec![tag; 16]),
            histogram: Histogram::default(),
        }
    }

    #[test]
    fn one_parameter_change_misses() {
        let _serial = serial();
        assert_eq!(key_for(1, 0.5), key_for(1, 0.5));
        assert_ne!(key_for(1, 0.5), key_for(1, 0.500_001));
        assert_ne!(key_for(1, 0.5), key_for(2, 0.5));
    }

    #[test]
    fn lru_evicts_the_least_recently_used() {
        let _serial = serial();
        let mut cache = PreviewCache::new(2);
        cache.insert(key_for(1, 0.0), frame(1));
        cache.insert(key_for(2, 0.0), frame(2));
        // Touch the first one so the second becomes the eviction candidate.
        assert!(cache.get(key_for(1, 0.0)).is_some());
        cache.insert(key_for(3, 0.0), frame(3));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(key_for(2, 0.0)).is_none());
        assert!(cache.get(key_for(1, 0.0)).is_some());
        assert!(cache.get(key_for(3, 0.0)).is_some());
    }

    #[test]
    fn the_byte_budget_evicts_before_the_entry_limit() {
        let _serial = serial();
        let mut cache = PreviewCache::with_budget(8, 20);
        cache.insert(key_for(1, 0.0), frame(1));
        cache.insert(key_for(2, 0.0), frame(2));
        assert_eq!(cache.len(), 1);
        assert!(cache.get(key_for(1, 0.0)).is_none());
        assert!(cache.get(key_for(2, 0.0)).is_some());
    }

    #[test]
    fn the_same_build_fingerprint_hits() {
        let _serial = serial();
        let mut cache = PreviewCache::new(4);
        cache.insert(key_for(1, 0.0), frame(1));
        assert_eq!(key_for(1, 0.0).build, build_fingerprint());
        assert!(cache.get(key_for(1, 0.0)).is_some());
    }

    #[test]
    fn a_different_build_fingerprint_misses() {
        let _serial = serial();
        let mut cache = PreviewCache::new(4);
        let cached = key_for(1, 0.0);
        cache.insert(cached, frame(1));
        let other_build = PreviewKey { build: build_fingerprint_of("9.9.9", RENDER_VERSION), ..cached };
        assert_ne!(other_build.build, cached.build);
        assert!(cache.get(other_build).is_none());
    }

    #[test]
    fn a_source_identity_change_drops_rendered_frames() {
        let _serial = serial();
        let mut cache = PreviewCache::new(4);
        let key = key_for(1, 0.0);
        cache.insert(key, frame(1));
        assert!(cache.get(key).is_some());
        invalidate_source_identity();
        assert!(
            cache.get(key).is_none(),
            "a frame rendered from replaced source bytes must not be served"
        );
        cache.insert(key, frame(2));
        assert_eq!(cache.get(key).unwrap().pixels[0], 2);
    }

    #[test]
    fn the_build_fingerprint_tracks_the_version_text() {
        let _serial = serial();
        assert_eq!(build_fingerprint_of("1.2.3", 1), build_fingerprint_of("1.2.3", 1));
        assert_ne!(build_fingerprint_of("1.2.3", 1), build_fingerprint_of("1.2.4", 1));
        assert_ne!(build_fingerprint_of("1.2.3", 1), build_fingerprint_of("1.2.3", 2));
    }

    #[test]
    fn clear_drops_every_frame() {
        let _serial = serial();
        let mut cache = PreviewCache::new(4);
        cache.insert(key_for(1, 0.0), frame(1));
        cache.insert(key_for(2, 0.0), frame(2));
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.get(key_for(1, 0.0)).is_none());
        assert!(cache.get(key_for(2, 0.0)).is_none());
    }

    // ── Graph-dirty reuse gate ──────────────────────────────────────────

    fn gate_layer(id: u64, exposure: f32) -> Layer {
        let mut layer = Layer { id, ..Default::default() };
        layer.adjustments.exposure.exposure = exposure;
        layer
    }

    fn gate_graph(links: &[(u64, u64, u32)], ids: &[u64]) -> NodeGraph {
        let mut nodes = vec![
            crate::GraphNode { id: NodeGraph::INPUT, kind: NodeKind::Input, pos: [0.0; 2] },
            crate::GraphNode { id: NodeGraph::OUTPUT, kind: NodeKind::Output, pos: [0.0; 2] },
        ];
        nodes.extend(
            ids.iter().map(|id| crate::GraphNode { id: *id, kind: NodeKind::Layer, pos: [0.0; 2] }),
        );
        NodeGraph {
            nodes,
            links: links.iter().map(|&(from, to, input)| NodeLink { from, to, input }).collect(),
        }
    }

    /// The graph the render path uses, so a row without a node still renders.
    fn repaired(adj: &AdjustmentSet) -> NodeGraph {
        adj.nodes.clone().unwrap_or_default().repaired(&adj.layers)
    }

    fn gate_set() -> AdjustmentSet {
        let mut adj = AdjustmentSet::default();
        adj.layers = vec![gate_layer(1, 0.0), gate_layer(2, 0.0), gate_layer(3, 0.0)];
        // 3 hangs off 1 but never reaches the output.
        adj.nodes = Some(gate_graph(
            &[
                (NodeGraph::INPUT, 1, 0),
                (1, 2, 0),
                (1, 3, 0),
                (2, NodeGraph::OUTPUT, 0),
            ],
            &[1, 2, 3],
        ));
        adj
    }

    #[test]
    fn graph_gate_reuses_a_frame_after_a_pruned_layer_edit() {
        let _serial = serial();
        let adj = gate_set();
        let key = key_of(&adj);
        let mut gate = GraphGate::new();
        gate.record(key, key, repaired(&adj), adj.layers.clone());

        let mut edited = adj.clone();
        edited.layers[2].adjustments.exposure.exposure = 2.0;
        let new_key = key_of(&edited);
        assert_ne!(key, new_key, "the frame key still sees the pruned edit");
        assert_eq!(
            gate.reuse(&new_key, &repaired(&edited), &edited.layers),
            Some(key),
            "the pruned edit cannot change a pixel, so the earlier frame is reused"
        );
    }

    #[test]
    fn graph_gate_rejects_a_live_layer_edit() {
        let _serial = serial();
        let adj = gate_set();
        let key = key_of(&adj);
        let mut gate = GraphGate::new();
        gate.record(key, key, repaired(&adj), adj.layers.clone());

        let mut edited = adj.clone();
        edited.layers[1].adjustments.exposure.exposure = 1.0;
        assert_eq!(gate.reuse(&key_of(&edited), &repaired(&edited), &edited.layers), None);
    }

    #[test]
    fn graph_gate_rejects_edits_outside_the_graph() {
        let _serial = serial();
        let adj = gate_set();
        let key = key_of(&adj);
        let mut gate = GraphGate::new();
        gate.record(key, key, repaired(&adj), adj.layers.clone());

        // A develop change keeps the graph identical but still changes pixels.
        let mut exposed = adj.clone();
        exposed.exposure.exposure = 0.6;
        assert_eq!(gate.reuse(&key_of(&exposed), &repaired(&exposed), &exposed.layers), None);

        // A spot is local but not part of the graph, so it is not reusable.
        let mut spotted = adj.clone();
        spotted.spots.push(crate::Spot {
            id: 1,
            kind: crate::SpotKind::Spot,
            x: 0.5,
            y: 0.5,
            radius: 0.1,
        });
        assert_eq!(gate.reuse(&key_of(&spotted), &repaired(&spotted), &spotted.layers), None);

        // Reflection removal and preserved unknown keys sit outside the graph
        // too, so the gate must not carry a frame across their edits.
        let mut dereflected = adj.clone();
        dereflected.dereflect.enabled = true;
        assert_eq!(
            gate.reuse(&key_of(&dereflected), &repaired(&dereflected), &dereflected.layers),
            None
        );

        let mut extended = adj.clone();
        extended.extensions.insert("vendor:probe".into(), serde_json::json!(1));
        assert_eq!(
            gate.reuse(&key_of(&extended), &repaired(&extended), &extended.layers),
            None
        );

        // A different image must never reuse.
        let other_image = super::key(ImageId(2), &adj, NormRect::FULL, 1400, false, None, false);
        assert_eq!(gate.reuse(&other_image, &repaired(&adj), &adj.layers), None);
    }

    #[test]
    fn graph_gate_rejects_a_deleted_live_layer() {
        let _serial = serial();
        let adj = gate_set();
        let key = key_of(&adj);
        let mut gate = GraphGate::new();
        gate.record(key, key, repaired(&adj), adj.layers.clone());

        let mut edited = adj.clone();
        edited.layers.retain(|layer| layer.id != 2);
        // Repair reconnects 1 straight to the output; the removed layer's
        // contribution is gone even though no current layer replaced it.
        assert_eq!(gate.reuse(&key_of(&edited), &repaired(&edited), &edited.layers), None);
    }

    // ── Invalidation dependency mask (I04) ──────────────────────────────

    /// Every dependency edge points at a lower index, which is what lets
    /// [`InvalMask::for_stage`] propagate downstream in one forward pass.
    #[test]
    fn stage_graph_is_topological() {
        let _serial = serial();
        assert_eq!(PipelineStage::ALL.len(), PipelineStage::COUNT);
        for (index, stage) in PipelineStage::ALL.into_iter().enumerate() {
            assert_eq!(stage.index(), index, "{stage:?} must sit at its index");
            for dependency in stage.direct_dependencies() {
                assert!(
                    dependency.index() < stage.index(),
                    "{stage:?} depends on {dependency:?}, which is not upstream"
                );
            }
        }
        assert!(PipelineStage::Source.direct_dependencies().is_empty());
    }

    /// The stage graph is acyclic and `for_stage` equals the transitive
    /// closure of `direct_dependencies` computed independently.
    #[test]
    fn invalidating_a_stage_reaches_exactly_its_dependents() {
        let _serial = serial();
        for stage in PipelineStage::ALL {
            let mut expected = vec![stage];
            let mut cursor = 0;
            while cursor < expected.len() {
                let current = expected[cursor];
                cursor += 1;
                for candidate in PipelineStage::ALL {
                    if candidate.direct_dependencies().contains(&current)
                        && !expected.contains(&candidate)
                    {
                        expected.push(candidate);
                    }
                }
            }
            let mask = InvalMask::for_stage(stage);
            for candidate in PipelineStage::ALL {
                assert_eq!(
                    mask.contains(candidate),
                    expected.contains(&candidate),
                    "invalidating {stage:?}: {candidate:?}"
                );
            }
            assert!(!mask.is_empty());
        }
    }

    /// The core I04 requirement: moving a single develop slider invalidates
    /// the develop stage and everything downstream, but not the RAW decode or
    /// the portrait inference that reads the decoded frame.
    #[test]
    fn a_develop_slider_does_not_invalidate_the_decode_or_portrait_inference() {
        let _serial = serial();
        let base = populated();
        let before = key_of(&base);

        let mut edited = base.clone();
        edited.exposure.exposure += 0.25;
        let mask = key_of(&edited).inval_mask_between(&before);

        assert!(mask.contains(PipelineStage::Develop));
        assert!(mask.contains(PipelineStage::Detail));
        assert!(mask.contains(PipelineStage::Local));
        assert!(mask.contains(PipelineStage::PortraitComposite));
        assert!(mask.contains(PipelineStage::Tile));
        assert!(!mask.invalidates_raw_decode(), "the RAW decode must survive");
        assert!(!mask.invalidates_source());
        assert!(
            !mask.invalidates_portrait_inference(),
            "a colour slider must not throw the face/skin inference away"
        );
        assert!(!mask.contains(PipelineStage::Characterization));
        assert!(!mask.contains(PipelineStage::Geometry));

        // And the frame key still moves, so the mask never lets a stale frame
        // be served by the frame cache.
        assert_ne!(before, key_of(&edited));
    }

    /// Every semantic group invalidates its own stage and only downstream
    /// stages; the upstream half stays clear.
    #[test]
    fn each_group_invalidates_its_stage_and_downstream_only() {
        let _serial = serial();
        let base = populated();
        let before = key_of(&base);
        let cases: [(ParamGroup, PipelineStage, &[PipelineStage]); 6] = [
            (
                ParamGroup::Characterization,
                PipelineStage::Characterization,
                &[PipelineStage::Source, PipelineStage::RawDecode],
            ),
            (
                ParamGroup::Geometry,
                PipelineStage::Geometry,
                &[
                    PipelineStage::Source,
                    PipelineStage::RawDecode,
                    PipelineStage::Characterization,
                ],
            ),
            (
                ParamGroup::Develop,
                PipelineStage::Develop,
                &[
                    PipelineStage::Source,
                    PipelineStage::RawDecode,
                    PipelineStage::Characterization,
                    PipelineStage::Geometry,
                    PipelineStage::PortraitInference,
                ],
            ),
            (
                ParamGroup::Detail,
                PipelineStage::Detail,
                &[
                    PipelineStage::Source,
                    PipelineStage::RawDecode,
                    PipelineStage::Characterization,
                    PipelineStage::Geometry,
                    PipelineStage::Develop,
                    PipelineStage::PortraitInference,
                ],
            ),
            (
                ParamGroup::Local,
                PipelineStage::Local,
                &[
                    PipelineStage::Source,
                    PipelineStage::RawDecode,
                    PipelineStage::Characterization,
                    PipelineStage::Geometry,
                    PipelineStage::Develop,
                    PipelineStage::Detail,
                    PipelineStage::PortraitInference,
                ],
            ),
            (
                ParamGroup::Portrait,
                PipelineStage::PortraitComposite,
                &[
                    PipelineStage::Source,
                    PipelineStage::RawDecode,
                    PipelineStage::Characterization,
                    PipelineStage::Geometry,
                    PipelineStage::Develop,
                    PipelineStage::Detail,
                    PipelineStage::PortraitInference,
                    PipelineStage::Local,
                ],
            ),
        ];
        assert_eq!(cases.len(), ParamGroup::ALL.len());

        for (group, stage, untouched) in cases {
            let mut edited = base.clone();
            match group {
                ParamGroup::Characterization => edited.base.icc_profile = Some("Other".into()),
                ParamGroup::Geometry => edited.geometry.rotation += 0.5,
                ParamGroup::Develop => edited.dehaze.amount += 0.5,
                ParamGroup::Detail => edited.sharpening.amount += 10.0,
                ParamGroup::Local => edited.layers[0].opacity = 42.0,
                ParamGroup::Portrait => edited.retouch[0].skin_amount = 20.0,
            }
            let after_key = key_of(&edited);
            assert_ne!(before, after_key, "{group:?} must move the frame key");
            let mask = after_key.inval_mask_between(&before);
            assert_eq!(
                mask.stages().collect::<Vec<_>>(),
                InvalMask::for_stage(stage).stages().collect::<Vec<_>>(),
                "{group:?} must invalidate {stage:?} and downstream"
            );
            for upstream in untouched {
                assert!(
                    !mask.contains(*upstream),
                    "{group:?} must not invalidate upstream {upstream:?}"
                );
            }
        }
    }

    /// Non-parameter inputs map onto the same mask conservatively.
    #[test]
    fn non_parameter_inputs_map_onto_the_mask() {
        let _serial = serial();
        let base = key_of(&populated());
        let same = base.inval_mask_between(&base);
        assert!(same.is_empty(), "an identical request invalidates nothing");

        let other_image = super::key(ImageId(2), &populated(), NormRect::FULL, 1400, false, None, false);
        assert_eq!(
            other_image.inval_mask_between(&base),
            InvalMask::ALL,
            "a different image clears every stage"
        );

        let other_build = PreviewKey {
            build: build_fingerprint_of("9.9.9", RENDER_VERSION),
            ..base
        };
        assert_eq!(other_build.inval_mask_between(&base), InvalMask::ALL);

        let other_source = base.with_source(7);
        let mask = other_source.inval_mask_between(&base);
        assert!(mask.invalidates_source());
        assert!(mask.invalidates_raw_decode());
        assert!(mask.invalidates_portrait_inference());

        let other_portrait = base.with_portrait_source(Some(3));
        let mask = other_portrait.inval_mask_between(&base);
        assert!(mask.invalidates_portrait_inference());
        assert!(!mask.invalidates_raw_decode(), "the decode is unchanged");

        let resized = super::key(ImageId(1), &populated(), NormRect::FULL, 700, false, None, false);
        let mask = resized.inval_mask_between(&base);
        assert!(mask.invalidates_tile());
        assert!(!mask.invalidates_raw_decode());
        assert!(!mask.invalidates_portrait_inference());

        let bypassed = super::key(ImageId(1), &populated(), NormRect::FULL, 1400, true, None, false);
        let mask = bypassed.inval_mask_between(&base);
        // Bypass skips the adjustment chain, which the dependency graph models
        // as "everything after the RAW decode", inference included.
        assert_eq!(mask, InvalMask::after_decode());
        assert!(mask.contains(PipelineStage::Characterization));
        assert!(mask.contains(PipelineStage::Tile));
        assert!(!mask.invalidates_raw_decode());
        assert!(
            mask.invalidates_portrait_inference(),
            "bypass changes the whole chain, so inference is recomputed too"
        );
    }

    /// The mask helpers themselves.
    #[test]
    fn mask_bits_and_predicates() {
        let _serial = serial();
        assert!(InvalMask::NONE.is_empty());
        assert_eq!(InvalMask::ALL.stages().count(), PipelineStage::COUNT);
        assert!(!InvalMask::ALL.without(PipelineStage::Tile).invalidates_tile());

        let after = InvalMask::after_decode();
        assert!(!after.invalidates_source());
        assert!(!after.invalidates_raw_decode());
        assert!(after.invalidates_portrait_inference());
        assert!(after.invalidates_tile());

        let decode = InvalMask::bit(PipelineStage::RawDecode);
        assert!(decode.invalidates_raw_decode());
        assert!(!decode.invalidates_source());
        assert_eq!(decode.bits(), 1 << PipelineStage::RawDecode.index());

        // A decode invalidation necessarily propagates to every consumer.
        let propagated = InvalMask::NONE.with_stage(PipelineStage::RawDecode);
        assert_eq!(propagated, InvalMask::for_stage(PipelineStage::RawDecode));
        assert!(propagated.contains(PipelineStage::Characterization));
        assert!(propagated.contains(PipelineStage::Tile));
    }

    /// The mask agrees with the dust-detection key: dust sees exactly the
    /// stages at or before `Detail`.
    #[test]
    fn dust_inputs_match_the_mask_up_to_detail() {
        let _serial = serial();
        let base = populated();
        let dust_before = dust_input_fingerprint(&base);
        assert!(!dust_before.differs(&dust_input_fingerprint(&base)));

        let mut developed = base.clone();
        developed.exposure.exposure += 0.5;
        let dust_after = dust_input_fingerprint(&developed);
        assert!(dust_before.differs(&dust_after));
        assert!(
            InvalMask::for_stage(PipelineStage::Develop).contains(PipelineStage::Detail),
            "a develop change reaches dust through detail"
        );

        // Local and portrait edits are after dust and must not invalidate it.
        let mut local = base.clone();
        local.layers[0].opacity = 12.0;
        assert!(!dust_before.differs(&dust_input_fingerprint(&local)));
        let mut portrait = base.clone();
        portrait.retouch[0].skin_amount = 1.0;
        assert!(!dust_before.differs(&dust_input_fingerprint(&portrait)));
        assert!(
            InvalMask::for_stage(PipelineStage::Local).invalidates_tile(),
            "a local edit still reaches the rendered tile"
        );
        assert!(
            !InvalMask::for_stage(PipelineStage::Develop).contains(PipelineStage::PortraitInference),
            "dust and inference both sit after develop's own output; neither is downstream of it"
        );
    }

    // ── Tile / preview cache wiring (P78-D04) ───────────────────────────

    use super::tile_cache::*;

    fn sample_tile(x: u32, y: u32, w: u32, h: u32) -> std::sync::Arc<CachedTile> {
        std::sync::Arc::new(
            CachedTile::new(x, y, w, h, vec![0.5; (w * h * 3) as usize]).expect("tile"),
        )
    }

    fn tile_key(source: u64) -> TileCacheKey {
        TileCacheKey::new(
            source,
            /*geometry*/ 0x1234,
            [0.0, 0.0, 1.0, 1.0],
            /*out*/ 800,
            /*out*/ 600,
            /*level*/ 0,
            /*cubic*/ false,
            /*halo*/ 4,
        )
    }

    /// A full-frame plan covers every tile exactly once, split into visible and
    /// prefetch halves with no overlap.
    #[test]
    fn visible_tile_plan_partitions_the_grid() {
        let plan = plan_visible_tiles(800, 600, 256, 8, [0, 0, 800, 600], 0);
        assert_eq!(plan.tile_size, 256);
        assert_eq!(plan.visible.len(), 4 * 3, "ceil(800/256) x ceil(600/256)");
        assert!(plan.prefetch.is_empty(), "a full-frame viewport prefetches nothing");
        let mut seen = std::collections::HashSet::new();
        for coord in &plan.visible {
            assert!(seen.insert(*coord), "tile {coord:?} listed twice");
        }
    }

    /// A small viewport inside a large frame marks only the intersecting tiles
    /// visible and puts the ring around it in the prefetch list.
    #[test]
    fn visible_tile_plan_prioritises_the_viewport() {
        // 1024x1024 at 256 => 4x4 grid. Viewport is the single tile (1,1).
        let plan = plan_visible_tiles(1024, 1024, 256, 0, [256, 256, 256, 256], 1);
        assert_eq!(plan.visible, vec![(1, 1)]);
        let mut expected: Vec<(u32, u32)> = Vec::new();
        for ty in 0..=2 {
            for tx in 0..=2 {
                if (tx, ty) != (1, 1) {
                    expected.push((tx, ty));
                }
            }
        }
        expected.sort_unstable();
        let mut prefetch = plan.prefetch.clone();
        prefetch.sort_unstable();
        assert_eq!(prefetch, expected, "the one-tile ring around the viewport");

        // At 1:1 zoom there is no ring: off-screen speculative work is dropped.
        let no_ring = plan_visible_tiles(1024, 1024, 256, 0, [256, 256, 256, 256], 0);
        assert_eq!(no_ring.visible, vec![(1, 1)]);
        assert!(no_ring.prefetch.is_empty());
    }

    /// A viewport that does not intersect the frame produces nothing, and an
    /// empty frame produces nothing.
    #[test]
    fn visible_tile_plan_handles_empty_and_offscreen_requests() {
        assert!(plan_visible_tiles(0, 100, 256, 0, [0, 0, 10, 10], 1).visible.is_empty());
        assert!(plan_visible_tiles(100, 0, 256, 0, [0, 0, 10, 10], 1).visible.is_empty());
        assert!(plan_visible_tiles(100, 100, 0, 0, [0, 0, 10, 10], 1).visible.is_empty());
        let offscreen = plan_visible_tiles(1024, 1024, 256, 0, [5000, 5000, 256, 256], 1);
        assert!(offscreen.visible.is_empty());
        assert!(offscreen.prefetch.is_empty());
        // A zero-area viewport intersects nothing either.
        let zero = plan_visible_tiles(1024, 1024, 256, 0, [0, 0, 0, 0], 1);
        assert!(zero.visible.is_empty());
    }

    /// The 1:1 rule: a footprint at or below one source pixel per output pixel
    /// reads level 0, and a coarser footprint reads the matching mip.
    #[test]
    fn one_to_one_zoom_reads_source_level_zero() {
        assert_eq!(level_for_footprint(1.0), 0, "exactly 1:1 keeps real pixels");
        assert_eq!(level_for_footprint(0.5), 0, "upsampled zoom still reads level 0");
        assert_eq!(level_for_footprint(0.0), 0);
        assert_eq!(level_for_footprint(f32::NAN), 0);
        assert_eq!(level_for_footprint(2.0), 1);
        assert_eq!(level_for_footprint(4.0), 2);
        assert_eq!(level_for_footprint(3.9), 1);

        // A 6000 px source shown at 6000 px is 1:1; at 1200 px it is a 5x
        // downscale and reads mip 2.
        assert_eq!(level_for_zoom(6000, 6000), 0);
        assert_eq!(level_for_zoom(6000, 1200), 2);
        assert_eq!(level_for_zoom(6000, 0), 0);
    }

    /// A develop edit invalidates the frame but not the sampled tiles; a
    /// geometry edit invalidates the tiles too; a decode/source change drops
    /// everything.
    #[test]
    fn inval_mask_maps_onto_tile_cache_layers() {
        assert!(layers_for_inval(InvalMask::NONE).is_empty());

        let develop = layers_for_inval(InvalMask::for_stage(PipelineStage::Develop));
        assert!(develop.contains(&TileCacheLayer::Frame));
        assert!(
            !develop.contains(&TileCacheLayer::Sample),
            "a colour slider must reuse sampled source tiles"
        );
        assert!(!develop.contains(&TileCacheLayer::PortraitInference));

        let geometry = layers_for_inval(InvalMask::for_stage(PipelineStage::Geometry));
        assert!(geometry.contains(&TileCacheLayer::Sample), "geometry changes the sampling grid");
        assert!(geometry.contains(&TileCacheLayer::Frame));

        let inference = layers_for_inval(InvalMask::for_stage(PipelineStage::PortraitInference));
        assert!(inference.contains(&TileCacheLayer::PortraitInference));
        assert!(inference.contains(&TileCacheLayer::Frame));
        assert!(!inference.contains(&TileCacheLayer::Sample));

        let decode = layers_for_inval(InvalMask::for_stage(PipelineStage::RawDecode));
        assert_eq!(decode, vec![TileCacheLayer::All, TileCacheLayer::Frame]);
        let source = layers_for_inval(InvalMask::for_stage(PipelineStage::Source));
        assert_eq!(source, vec![TileCacheLayer::All, TileCacheLayer::Frame]);
    }

    /// D04-1: any non-empty mask must drop the composited frame, including a
    /// hand-built bit set that does not name `Tile` (a caller is free to build
    /// one with `InvalMask::bit`/`without`). Under-invalidating the frame would
    /// serve a stale render.
    #[test]
    fn every_non_empty_mask_drops_the_frame_layer() {
        for stage in PipelineStage::ALL {
            let mask = InvalMask::bit(stage);
            assert!(!mask.is_empty());
            let layers = layers_for_inval(mask);
            assert!(
                layers.contains(&TileCacheLayer::Frame),
                "a lone {stage:?} bit must still drop the frame: {layers:?}"
            );
        }

        // `InvalMask::for_stage(Develop)` with `Tile` stripped out: still the
        // frame, and still no sampled tiles.
        let stripped = InvalMask::for_stage(PipelineStage::Develop).without(PipelineStage::Tile);
        let layers = layers_for_inval(stripped);
        assert!(layers.contains(&TileCacheLayer::Frame));
        assert!(!layers.contains(&TileCacheLayer::Sample));

        // A lone inference bit names both its own layer and the frame.
        let inference = layers_for_inval(InvalMask::bit(PipelineStage::PortraitInference));
        assert_eq!(
            inference,
            vec![TileCacheLayer::PortraitInference, TileCacheLayer::Frame]
        );

        // An empty mask still drops nothing.
        assert!(layers_for_inval(InvalMask::NONE).is_empty());
    }

    /// The tile key never folds a colour parameter: the same source, geometry,
    /// region and size name the same tiles. A different region, size, level or
    /// source never aliases.
    #[test]
    fn tile_key_separates_sampling_inputs() {
        let base = tile_key(1);
        assert_eq!(base, tile_key(1));
        assert_eq!(base.region(), [0.0, 0.0, 1.0, 1.0]);

        let other_source = TileCacheKey::new(2, 0x1234, [0.0, 0.0, 1.0, 1.0], 800, 600, 0, false, 4);
        assert_ne!(base, other_source);

        let other_geometry = TileCacheKey::new(1, 0x9999, [0.0, 0.0, 1.0, 1.0], 800, 600, 0, false, 4);
        assert_ne!(base, other_geometry);

        let other_region = TileCacheKey::new(1, 0x1234, [0.25, 0.25, 0.5, 0.5], 800, 600, 0, false, 4);
        assert_ne!(base, other_region);

        let other_size = TileCacheKey::new(1, 0x1234, [0.0, 0.0, 1.0, 1.0], 1600, 1200, 0, false, 4);
        assert_ne!(base, other_size);

        let other_level = TileCacheKey::new(1, 0x1234, [0.0, 0.0, 1.0, 1.0], 800, 600, 2, false, 4);
        assert_ne!(base, other_level);

        // Same sampling inputs but a different render version: the key moves,
        // while the sampling half still matches.
        let other_render = base.with_render_version(base.render_version() + 1);
        assert_ne!(base, other_render);
        assert!(base.same_sampling_as(&other_render));
        assert!(!base.same_sampling_as(&other_region));
    }

    /// A cached tile hits after an unrelated key was touched, and a replaced
    /// tile never double-counts its bytes.
    #[test]
    fn sampled_tile_cache_hits_and_replaces_without_double_counting() {
        let mut cache = SampledTileCache::new(4, 1 << 20);
        let key = tile_key(1);
        let tile = sample_tile(0, 0, 4, 4);
        let bytes = tile.bytes();
        cache.insert(key, 0, 0, std::sync::Arc::clone(&tile));
        assert_eq!(cache.bytes(), bytes);

        // A hit returns the same allocation.
        let hit = cache.get(&key, 0, 0).expect("hit");
        assert_eq!(hit.as_ref(), tile.as_ref());
        assert!(cache.get(&key, 1, 0).is_none(), "a different tile coordinate misses");

        // Replacing the same coordinate keeps the byte count flat.
        cache.insert(key, 0, 0, sample_tile(0, 0, 4, 4));
        assert_eq!(cache.bytes(), bytes);
        assert_eq!(cache.tiles(), 1);

        // A different sampling key is a separate store; switching back still
        // hits the first.
        let other = tile_key(2);
        cache.insert(other, 0, 0, sample_tile(0, 0, 4, 4));
        assert_eq!(cache.keys(), 2);
        assert!(cache.get(&key, 0, 0).is_some());

        cache.drop_key(&other);
        assert_eq!(cache.keys(), 1);
        assert!(cache.get(&other, 0, 0).is_none());
        cache.clear();
        assert_eq!(cache.bytes(), 0);
        assert_eq!(cache.tiles(), 0);
    }

    /// The byte budget evicts the oldest sampling key first, then the least
    /// recently used tiles of the newest key, never going over budget.
    #[test]
    fn sampled_tile_cache_enforces_the_byte_budget() {
        // 4x4 tile = 16 samples * 3 * 4 B = 192 B. Budget holds two tiles.
        let tile_bytes = 4 * 4 * SOURCE_SAMPLE_BYTES;
        let mut cache = SampledTileCache::new(8, tile_bytes * 2);
        let key = tile_key(1);
        cache.insert(key, 0, 0, sample_tile(0, 0, 4, 4));
        cache.insert(key, 1, 0, sample_tile(4, 0, 4, 4));
        assert_eq!(cache.bytes(), tile_bytes * 2);

        // A third tile of the same key evicts the least recently used (0,0).
        let _ = cache.get(&key, 0, 0); // touch 0,0 so 1,0 becomes LRU
        cache.insert(key, 2, 0, sample_tile(8, 0, 4, 4));
        assert!(cache.bytes() <= tile_bytes * 2);
        assert!(cache.get(&key, 1, 0).is_none(), "least recently used tile dropped");
        assert!(cache.get(&key, 0, 0).is_some());
        assert!(cache.get(&key, 2, 0).is_some());

        // A brand-new key evicts the older key entirely once over budget.
        let other = tile_key(2);
        cache.insert(other, 0, 0, sample_tile(0, 0, 4, 4));
        cache.insert(other, 1, 0, sample_tile(4, 0, 4, 4));
        assert!(cache.bytes() <= tile_bytes * 2);
        assert_eq!(cache.keys(), 1, "the older sampling key is gone");
        assert!(cache.get(&other, 0, 0).is_some());
    }

    /// `CachedTile::new` rejects a buffer that is not exactly width*height*3.
    #[test]
    fn cached_tile_requires_three_channels_per_sample() {
        assert!(CachedTile::new(0, 0, 2, 2, vec![0.0; 12]).is_some());
        assert!(CachedTile::new(0, 0, 2, 2, vec![0.0; 11]).is_none());
        assert!(CachedTile::new(0, 0, 0, 0, Vec::new()).is_some());
    }
}
