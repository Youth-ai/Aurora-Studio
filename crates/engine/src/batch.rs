//! Bounded-parallel batch export on top of [`ImageEngine`].
//!
//! A batch keeps up to `max_concurrency` images in flight at once. The ceiling
//! is a *request*: the engine's own global export scheduler still applies its
//! slot and memory-budget admission, so a large batch can never outrun the
//! process-wide safety gate. The batch ceiling only bounds how many submissions
//! one batch keeps queued, and it can be changed while the batch runs by an
//! upper layer (a ResourceGovernor) through [`Batch::set_max_concurrency`].
//!
//! Concurrency never changes the recipe: the same [`ProcessRecipe`] (format,
//! bit depth, quality, scale, sharpening, output name) is handed to every
//! image. The engine writes each image into a staging folder on the
//! destination's volume and renames the finished file; a failed or cancelled
//! image therefore leaves the existing output untouched. Cancelling a batch
//! cancels every in-flight job, and the final progress names the interrupted
//! images and how many were never started.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::{ExportJob, ImageEngine, ImageId, ImageInfo, JobStatus, ProcessRecipe};

const POLL: Duration = Duration::from_millis(5);
/// Retain recent completion details without unbounded growth in long sessions.
const MAX_RETAINED_FINISHED_BATCHES: usize = 128;

/// Hard ceiling on how many images one batch may keep in flight. It exists so a
/// misconfigured concurrency request (or a governor wired to a huge value) can
/// never make a single batch spawn an unbounded number of submissions; the
/// engine's admission gate remains the authority on real resource use.
pub const MAX_BATCH_CONCURRENCY: usize = 8;

static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);
static NEXT_JOB: AtomicU64 = AtomicU64::new(1);
static NEXT_COMPLETED: AtomicU64 = AtomicU64::new(1);
static DEFAULT_CONCURRENCY: AtomicUsize = AtomicUsize::new(0);
static REGISTRY: OnceLock<Mutex<HashMap<BatchId, Arc<BatchState>>>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BatchId(pub u64);

#[derive(Clone, Debug)]
pub struct BatchJob {
    pub images: Vec<ImageId>,
    pub recipe: ProcessRecipe,
    /// Upper bound on images exported concurrently. `0` asks for the governed
    /// default ([`Batch::default_max_concurrency`]); any value is clamped to
    /// `1..=MAX_BATCH_CONCURRENCY`.
    pub max_concurrency: usize,
}

impl BatchJob {
    pub fn new(images: Vec<ImageId>, recipe: ProcessRecipe) -> Self {
        Self { images, recipe, max_concurrency: 0 }
    }

    /// Requests a concurrency ceiling for this batch (clamped when it starts).
    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }
}

impl Default for BatchJob {
    fn default() -> Self {
        Self { images: Vec::new(), recipe: ProcessRecipe::default(), max_concurrency: 0 }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchProgress {
    /// Images exported successfully.
    pub done: usize,
    /// Images that failed; `failures` holds one reason per image.
    pub failed: usize,
    pub total: usize,
    /// The most recently started image. With concurrency this is a hint, not a
    /// claim that exactly one export is running.
    pub current: Option<ImageId>,
    pub cancelled: bool,
    pub finished: bool,
    pub failures: Vec<(ImageId, String)>,
    /// The last image whose export was running when the batch was cancelled.
    /// It is neither `done` nor `failed`; see [`Self::interrupted_images`] for
    /// the complete set when several were in flight.
    pub interrupted: Option<ImageId>,
    /// Every image that was in flight when the batch was cancelled. Empty for
    /// a batch that was not cancelled (or was cancelled between images).
    pub interrupted_images: Vec<ImageId>,
    /// Images the batch never started because it was cancelled before them.
    pub not_started: usize,
}

struct BatchState {
    progress: Mutex<BatchProgress>,
    cancel: AtomicBool,
    /// Monotonic completion order; zero while the batch is still active.
    completed_order: AtomicU64,
    /// Live concurrency ceiling; changeable from outside the batch.
    max_concurrency: AtomicUsize,
    /// Next image index claimed by any worker.
    next_index: AtomicUsize,
    workers: Mutex<WorkerBook>,
    /// Held only while the batch is active so a finished batch does not pin the
    /// engine (or its catalog) for as long as its progress record is retained.
    context: Mutex<Option<Arc<BatchContext>>>,
}

struct WorkerBook {
    /// Worker threads that have not exited yet.
    alive: usize,
    /// Set exactly once, by the last worker to exit, before finalising progress.
    finalised: bool,
}

struct BatchContext {
    engine: Arc<dyn ImageEngine>,
    job: Arc<BatchJob>,
    infos: Arc<Vec<ImageInfo>>,
}

impl BatchState {
    fn update(&self, f: impl FnOnce(&mut BatchProgress)) {
        f(&mut self.progress.lock().unwrap());
    }

    fn snapshot(&self) -> BatchProgress {
        self.progress.lock().unwrap().clone()
    }

    fn requested_concurrency(&self) -> usize {
        self.max_concurrency.load(Ordering::Acquire).clamp(1, MAX_BATCH_CONCURRENCY)
    }

    /// Called by a worker before claiming another image. Returns `true` when
    /// the live ceiling shrank below the number of workers; this worker's slot
    /// is released here, so an exiting caller must not call [`Self::worker_exited`].
    fn leave_for_shrink(&self) -> bool {
        let target = self.requested_concurrency();
        let mut book = self.workers.lock().unwrap();
        // Never drop the last worker: target is at least 1, so `alive > 1`
        // guarantees a worker remains to drain the queue and finalise.
        if !book.finalised && book.alive > target && book.alive > 1 {
            book.alive -= 1;
            return true;
        }
        false
    }

    /// Releases a worker's slot. The last worker to leave finalises the
    /// progress exactly once and releases the engine reference.
    fn worker_exited(&self) {
        let last = {
            let mut book = self.workers.lock().unwrap();
            book.alive = book.alive.saturating_sub(1);
            if book.alive == 0 && !book.finalised {
                book.finalised = true;
                true
            } else {
                false
            }
        };
        if last {
            self.finalise();
        }
    }

    fn finalise(&self) {
        // A finished batch keeps only its progress snapshot and failure list.
        self.context.lock().unwrap().take();
        let cancelled = self.cancel.load(Ordering::SeqCst);
        self.completed_order.store(NEXT_COMPLETED.fetch_add(1, Ordering::Relaxed), Ordering::Release);
        self.update(|p| {
            p.current = None;
            p.cancelled = cancelled;
            let last_interrupted = p.interrupted_images.last().copied();
            p.interrupted = last_interrupted;
            p.not_started =
                p.total.saturating_sub(p.done + p.failed + p.interrupted_images.len());
            p.finished = true;
        });
        prune_global_registry();
    }
}

/// Starts a batch and returns immediately; work happens on a bounded pool of
/// background workers. Images are handed to the engine concurrently, up to the
/// batch's (clamped) ceiling.
pub struct Batch;

impl Batch {
    pub fn start(engine: Arc<dyn ImageEngine>, job: BatchJob) -> BatchId {
        let id = BatchId(NEXT_BATCH.fetch_add(1, Ordering::Relaxed));
        let total = job.images.len();
        let requested = if job.max_concurrency == 0 {
            Self::default_max_concurrency()
        } else {
            job.max_concurrency
        }
        .clamp(1, MAX_BATCH_CONCURRENCY);
        let state = Arc::new(BatchState {
            progress: Mutex::new(BatchProgress { total, ..Default::default() }),
            cancel: AtomicBool::new(false),
            completed_order: AtomicU64::new(0),
            max_concurrency: AtomicUsize::new(requested),
            next_index: AtomicUsize::new(0),
            workers: Mutex::new(WorkerBook { alive: 0, finalised: false }),
            context: Mutex::new(None),
        });
        registry().lock().unwrap().insert(id, state.clone());
        if total == 0 {
            state.finalise();
            return id;
        }

        // The catalog is read once and shared; every worker needs it only for
        // the legacy temp-file cleanup on failure.
        let infos = Arc::new(engine.images());
        let context = Arc::new(BatchContext { engine, job: Arc::new(job), infos });
        *state.context.lock().unwrap() = Some(context.clone());
        spawn_workers(&context, &state, requested.min(total), requested);
        id
    }

    pub fn progress(id: BatchId) -> Option<BatchProgress> {
        registry().lock().unwrap().get(&id).map(|state| state.snapshot())
    }

    /// Idempotent: cancelling twice, or after the batch finished, is safe.
    /// Returns whether the batch exists.
    pub fn cancel(id: BatchId) -> bool {
        match registry().lock().unwrap().get(&id) {
            Some(state) => {
                state.cancel.store(true, Ordering::SeqCst);
                true
            }
            None => false,
        }
    }

    /// Changes a running batch's concurrency ceiling. Values are clamped to
    /// `1..=MAX_BATCH_CONCURRENCY`; raising the ceiling spawns more workers,
    /// lowering it lets surplus workers exit once their current image finishes.
    /// In-flight images are never abandoned. Returns whether the batch exists.
    pub fn set_max_concurrency(id: BatchId, max_concurrency: usize) -> bool {
        let Some(state) = registry().lock().unwrap().get(&id).cloned() else {
            return false;
        };
        let target = max_concurrency.clamp(1, MAX_BATCH_CONCURRENCY);
        state.max_concurrency.store(target, Ordering::Release);
        let Some(context) = state.context.lock().unwrap().clone() else {
            return true; // finished: the ceiling is recorded but nothing to spawn
        };
        let missing = {
            let book = state.workers.lock().unwrap();
            if book.finalised {
                0
            } else {
                target.saturating_sub(book.alive)
            }
        };
        spawn_workers(&context, &state, missing, target);
        true
    }

    /// The ceiling currently applied to a batch, or `None` for an unknown id.
    pub fn max_concurrency(id: BatchId) -> Option<usize> {
        registry().lock().unwrap().get(&id).map(|state| state.requested_concurrency())
    }

    /// Process-wide default used when a [`BatchJob`] asks for `0`. Derived from
    /// `AURORA_BATCH_CONCURRENCY`, then the machine's parallelism, clamped to
    /// `1..=4`; never above the hard ceiling.
    pub fn default_max_concurrency() -> usize {
        let configured = DEFAULT_CONCURRENCY.load(Ordering::Acquire);
        if configured != 0 {
            return configured.clamp(1, MAX_BATCH_CONCURRENCY);
        }
        if let Some(n) = std::env::var_os("AURORA_BATCH_CONCURRENCY")
            .and_then(|value| value.to_str().and_then(|text| text.trim().parse::<usize>().ok()))
        {
            return n.clamp(1, MAX_BATCH_CONCURRENCY);
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 4)
    }

    /// Overrides the process-wide default for batches started afterwards. The
    /// value is clamped to the hard ceiling; `0` restores the automatic default.
    pub fn set_default_max_concurrency(max_concurrency: usize) {
        let stored = if max_concurrency == 0 {
            0
        } else {
            max_concurrency.clamp(1, MAX_BATCH_CONCURRENCY)
        };
        DEFAULT_CONCURRENCY.store(stored, Ordering::Release);
    }
}

fn registry() -> &'static Mutex<HashMap<BatchId, Arc<BatchState>>> {
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Increments the live-worker count and starts `count` workers, never letting
/// the pool exceed `limit` (the batch's live ceiling). The count is raised
/// under the lock before any thread runs, so concurrent callers cannot
/// under-count or overshoot the ceiling.
fn spawn_workers(
    context: &Arc<BatchContext>,
    state: &Arc<BatchState>,
    count: usize,
    limit: usize,
) {
    let count = {
        let mut book = state.workers.lock().unwrap();
        if book.finalised {
            return;
        }
        let room = limit.clamp(1, MAX_BATCH_CONCURRENCY).saturating_sub(book.alive);
        let actual = count.min(room);
        book.alive += actual;
        actual
    };
    if count == 0 {
        return;
    }
    for _ in 0..count {
        let context = context.clone();
        let state = state.clone();
        std::thread::spawn(move || worker_loop(context, state));
    }
}

/// Evict the oldest completed batches while retaining every active batch.
/// This bounds registry metadata and potentially large failure messages.
fn prune_finished_registry(entries: &mut HashMap<BatchId, Arc<BatchState>>) {
    let mut finished: Vec<(u64, BatchId)> = entries
        .iter()
        .filter_map(|(id, state)| {
            let is_finished = state.progress.lock().unwrap().finished;
            if !is_finished {
                return None;
            }
            Some((state.completed_order.load(Ordering::Acquire), *id))
        })
        .collect();

    if finished.len() <= MAX_RETAINED_FINISHED_BATCHES {
        return;
    }
    finished.sort_unstable_by_key(|(order, _)| *order);
    let remove_count = finished.len() - MAX_RETAINED_FINISHED_BATCHES;
    for (_, id) in finished.into_iter().take(remove_count) {
        entries.remove(&id);
    }
}

fn prune_global_registry() {
    let mut entries = registry().lock().unwrap();
    prune_finished_registry(&mut entries);
}

enum Outcome {
    Done,
    Failed(String),
    Cancelled,
}

fn worker_loop(context: Arc<BatchContext>, state: Arc<BatchState>) {
    loop {
        if state.cancel.load(Ordering::SeqCst) {
            break;
        }
        if state.leave_for_shrink() {
            return; // the slot was already released
        }
        // Claim the next image. The atomic index guarantees each image is
        // handed to the engine exactly once, regardless of worker scheduling.
        let index = state.next_index.fetch_add(1, Ordering::SeqCst);
        if index >= context.job.images.len() {
            break;
        }
        if state.cancel.load(Ordering::SeqCst) {
            break; // claimed but never started: counted as not_started
        }
        let image = context.job.images[index];
        state.update(|p| p.current = Some(image));
        let job_id = NEXT_JOB.fetch_add(1, Ordering::Relaxed);
        let started = context.engine.start_export(ExportJob {
            job_id,
            image,
            recipe: context.job.recipe.clone(),
        });
        let outcome = match started {
            Ok(()) => wait(context.engine.as_ref(), job_id, &state),
            Err(err) => Outcome::Failed(err.to_string()),
        };
        match outcome {
            Outcome::Done => state.update(|p| p.done += 1),
            Outcome::Failed(message) => {
                remove_partial(&context.job.recipe, context.infos.iter().find(|info| info.id == image));
                state.update(|p| {
                    p.failed += 1;
                    p.failures.push((image, message));
                });
            }
            Outcome::Cancelled => {
                // The engine keeps rendering for a moment; `cancel_job` makes
                // it discard the staged file instead of publishing it.
                context.engine.cancel_job(job_id);
                remove_partial(&context.job.recipe, context.infos.iter().find(|info| info.id == image));
                state.update(|p| p.interrupted_images.push(image));
                break;
            }
        }
    }
    state.worker_exited();
}

fn wait(engine: &dyn ImageEngine, job_id: u64, state: &BatchState) -> Outcome {
    loop {
        match engine.job_status(job_id) {
            JobStatus::Done { .. } => return Outcome::Done,
            JobStatus::Failed { message } => {
                // A job cancelled by the engine reports `Failed { "cancelled" }`;
                // report it as a cancellation, not as a retryable failure.
                if state.cancel.load(Ordering::SeqCst) && message.to_ascii_lowercase().contains("cancel") {
                    return Outcome::Cancelled;
                }
                return Outcome::Failed(message);
            }
            JobStatus::Queued | JobStatus::Running { .. } => {
                if state.cancel.load(Ordering::SeqCst) {
                    // Ask the engine to drop the staged output as well.
                    engine.cancel_job(job_id);
                    return Outcome::Cancelled;
                }
                std::thread::sleep(POLL);
            }
        }
    }
}

/// Engines that stage their output need no cleanup here; this removes the
/// legacy `<name>.<ext>.tmp` a foreign [`ImageEngine`] implementation may
/// leave after a failed or cancelled image.
fn remove_partial(recipe: &ProcessRecipe, info: Option<&ImageInfo>) {
    let Some(info) = info else { return };
    let dir = recipe
        .destination
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("portrait-output"));
    let name = crate::output_name(recipe, info, info.variant as usize);
    let tmp: PathBuf = dir.join(format!("{name}.{}.tmp", recipe.format.extension()));
    let _ = std::fs::remove_file(tmp);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::path::Path;
    use std::time::Instant;

    use crate::{
        AdjustmentSet, AutoResult, AutoTarget, Collection, ExportFormat, PreviewFrame, PreviewRequest,
        RgbaImage, ScaleMode,
    };

    #[test]
    fn registry_prunes_oldest_finished_batches_but_keeps_active_batches() {
        let mut entries = HashMap::new();
        for id in 1..=(MAX_RETAINED_FINISHED_BATCHES as u64 + 2) {
            let state = Arc::new(BatchState {
                progress: Mutex::new(BatchProgress { finished: true, ..Default::default() }),
                cancel: AtomicBool::new(false),
                completed_order: AtomicU64::new(id),
                max_concurrency: AtomicUsize::new(1),
                next_index: AtomicUsize::new(0),
                workers: Mutex::new(WorkerBook { alive: 0, finalised: true }),
                context: Mutex::new(None),
            });
            entries.insert(BatchId(id), state);
        }
        let active = Arc::new(BatchState {
            progress: Mutex::new(BatchProgress::default()),
            cancel: AtomicBool::new(false),
            completed_order: AtomicU64::new(0),
            max_concurrency: AtomicUsize::new(2),
            next_index: AtomicUsize::new(0),
            workers: Mutex::new(WorkerBook { alive: 1, finalised: false }),
            context: Mutex::new(None),
        });
        entries.insert(BatchId(10_000), active);

        prune_finished_registry(&mut entries);

        assert_eq!(
            entries.values().filter(|state| state.progress.lock().unwrap().finished).count(),
            MAX_RETAINED_FINISHED_BATCHES
        );
        assert!(!entries.contains_key(&BatchId(1)));
        assert!(!entries.contains_key(&BatchId(2)));
        assert!(entries.contains_key(&BatchId(3)));
        assert!(entries.contains_key(&BatchId(10_000)));
    }

    /// Deterministic per-image bytes. Independent of thread scheduling, so two
    /// runs of the same image must produce identical bytes.
    fn deterministic_bytes(image: u64) -> Vec<u8> {
        let mut state = image.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(512);
        for _ in 0..512 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            out.push((state >> 33) as u8);
        }
        out
    }

    /// Publishes deterministic bytes with a same-directory temp + rename, the
    /// same contract the real engine uses.
    fn publish_test_bytes(dir: &Path, image: u64, job_id: u64) -> std::io::Result<PathBuf> {
        let target = dir.join(format!("{image}.bin"));
        let temp = dir.join(format!(".{image}-{job_id}.tmp"));
        std::fs::write(&temp, deterministic_bytes(image))?;
        let _ = std::fs::remove_file(&target);
        std::fs::rename(&temp, &target)?;
        Ok(target)
    }

    struct TempFolder(PathBuf);

    impl TempFolder {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::SeqCst);
            let path = std::env::temp_dir().join(format!(
                "aurora-batch-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFolder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct MockEngine {
        infos: Vec<ImageInfo>,
        fail: Vec<u64>,
        delay: Duration,
        dir: Option<PathBuf>,
        started: Mutex<Vec<u64>>,
        cancelled: Mutex<Vec<u64>>,
        jobs: Mutex<HashMap<u64, (u64, Instant)>>,
        recipes: Mutex<Vec<ProcessRecipe>>,
        in_flight: AtomicUsize,
        peak_in_flight: AtomicUsize,
        settled: Mutex<HashSet<u64>>,
    }

    impl MockEngine {
        fn new(count: u64, fail: &[u64], delay_ms: u64) -> Arc<Self> {
            Self::build(count, fail, delay_ms, None)
        }

        fn with_dir(count: u64, fail: &[u64], delay_ms: u64, dir: &Path) -> Arc<Self> {
            Self::build(count, fail, delay_ms, Some(dir.to_path_buf()))
        }

        fn build(count: u64, fail: &[u64], delay_ms: u64, dir: Option<PathBuf>) -> Arc<Self> {
            let infos = (1..=count)
                .map(|id| ImageInfo {
                    id: ImageId(id),
                    path: PathBuf::from(format!("C:/mock/{id}.jpg")),
                    file_name: format!("{id}.jpg"),
                    kind: crate::FileKind::Jpeg,
                    width: 100,
                    height: 100,
                    file_size: 1,
                    exif: Default::default(),
                    iptc: Default::default(),
                    keywords: Vec::new(),
                    rating: 0,
                    color_tag: Default::default(),
                    variant: 1,
                    has_adjustments: false,
                    trashed: false,
                    heif: None,
                })
                .collect();
            Arc::new(Self {
                infos,
                fail: fail.to_vec(),
                delay: Duration::from_millis(delay_ms),
                dir,
                started: Mutex::new(Vec::new()),
                cancelled: Mutex::new(Vec::new()),
                jobs: Mutex::new(HashMap::new()),
                recipes: Mutex::new(Vec::new()),
                in_flight: AtomicUsize::new(0),
                peak_in_flight: AtomicUsize::new(0),
                settled: Mutex::new(HashSet::new()),
            })
        }

        fn started(&self) -> Vec<u64> {
            self.started.lock().unwrap().clone()
        }

        fn cancelled(&self) -> Vec<u64> {
            self.cancelled.lock().unwrap().clone()
        }

        fn recipes(&self) -> Vec<ProcessRecipe> {
            self.recipes.lock().unwrap().clone()
        }

        fn peak_in_flight(&self) -> usize {
            self.peak_in_flight.load(Ordering::SeqCst)
        }

        /// Marks a job terminal exactly once and releases its live slot.
        fn settle(&self, job_id: u64) {
            if self.settled.lock().unwrap().insert(job_id) {
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
            }
        }

        fn cancel_marker(&self, job_id: u64) -> Option<u64> {
            let image = self.jobs.lock().unwrap().get(&job_id).map(|(image, _)| *image);
            if image.is_some() {
                self.cancelled.lock().unwrap().push(job_id);
                self.settle(job_id);
            }
            image
        }
    }

    impl ImageEngine for MockEngine {
        fn name(&self) -> String {
            "mock".into()
        }

        fn images(&self) -> Vec<ImageInfo> {
            self.infos.clone()
        }

        fn import(&self, _paths: &[std::path::PathBuf]) -> anyhow::Result<Vec<ImageInfo>> {
            Ok(Vec::new())
        }

        fn collections(&self) -> Vec<Collection> {
            Vec::new()
        }

        fn update_info(&self, _info: &ImageInfo) -> anyhow::Result<()> {
            Ok(())
        }

        fn load_adjustments(&self, _image: ImageId) -> AdjustmentSet {
            AdjustmentSet::default()
        }

        fn save_adjustments(&self, _image: ImageId, _adjustments: &AdjustmentSet) -> anyhow::Result<()> {
            Ok(())
        }

        fn new_variant(&self, _image: ImageId, _adjustments: &AdjustmentSet) -> anyhow::Result<ImageInfo> {
            anyhow::bail!("not supported")
        }

        fn thumbnail(&self, _image: ImageId, _adjustments: &AdjustmentSet, _max_size: u32) -> anyhow::Result<RgbaImage> {
            Ok(RgbaImage::new(1, 1, vec![0; 4]))
        }

        fn render_preview(&self, _request: &PreviewRequest) -> anyhow::Result<PreviewFrame> {
            anyhow::bail!("not supported")
        }

        fn sample_color(&self, _image: ImageId, _adjustments: &AdjustmentSet, _point: [f32; 2]) -> anyhow::Result<[f32; 3]> {
            anyhow::bail!("not supported")
        }

        fn auto_adjust(&self, _image: ImageId, _current: &AdjustmentSet, _target: AutoTarget) -> anyhow::Result<AutoResult> {
            anyhow::bail!("not supported")
        }

        fn pick_white_balance(&self, _image: ImageId, _point: [f32; 2]) -> anyhow::Result<(f32, f32)> {
            anyhow::bail!("not supported")
        }

        fn compute_ai_mask(&self, _image: ImageId, _kind: crate::AiMaskKind) -> anyhow::Result<String> {
            anyhow::bail!("not supported")
        }

        fn icc_profiles(&self) -> Vec<String> {
            Vec::new()
        }

        fn lens_profiles(&self) -> Vec<String> {
            Vec::new()
        }

        fn styles(&self) -> Vec<crate::StyleInfo> {
            Vec::new()
        }

        fn start_export(&self, job: ExportJob) -> anyhow::Result<()> {
            self.recipes.lock().unwrap().push(job.recipe.clone());
            self.started.lock().unwrap().push(job.image.0);
            self.jobs.lock().unwrap().insert(job.job_id, (job.image.0, Instant::now()));
            let live = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_in_flight.fetch_max(live, Ordering::SeqCst);
            Ok(())
        }

        fn cancel_job(&self, job_id: u64) -> bool {
            let Some(image) = self.cancel_marker(job_id) else {
                return false;
            };
            if let Some(dir) = &self.dir {
                let _ = std::fs::remove_file(dir.join(format!(".{image}-{job_id}.tmp")));
            }
            true
        }

        fn job_status(&self, job_id: u64) -> JobStatus {
            let Some((image, at)) = self.jobs.lock().unwrap().get(&job_id).copied() else {
                return JobStatus::Failed { message: "unknown job".into() };
            };
            if self.cancelled.lock().unwrap().contains(&job_id) {
                return JobStatus::Failed { message: "cancelled".into() };
            }
            if at.elapsed() < self.delay {
                return JobStatus::Running { progress: 0.5 };
            }
            if self.fail.contains(&image) {
                self.settle(job_id);
                return JobStatus::Failed { message: format!("image {image} failed") };
            }
            let output = match &self.dir {
                Some(dir) => match publish_test_bytes(dir, image, job_id) {
                    Ok(path) => path,
                    Err(err) => {
                        self.settle(job_id);
                        return JobStatus::Failed { message: err.to_string() };
                    }
                },
                None => PathBuf::from(format!("C:/mock/out/{image}.jpg")),
            };
            self.settle(job_id);
            JobStatus::Done { output }
        }
    }

    fn job(images: &[u64]) -> BatchJob {
        job_with(images, 1)
    }

    fn job_with(images: &[u64], max_concurrency: usize) -> BatchJob {
        BatchJob {
            images: images.iter().copied().map(ImageId).collect(),
            recipe: ProcessRecipe::default(),
            max_concurrency,
        }
    }

    fn wait_done(id: BatchId) -> BatchProgress {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let progress = Batch::progress(id).expect("batch is registered");
            if progress.finished {
                return progress;
            }
            assert!(Instant::now() < deadline, "batch did not finish");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn three_images_all_succeed_in_order() {
        let engine = MockEngine::new(3, &[], 1);
        let id = Batch::start(engine.clone(), job(&[1, 2, 3]));
        let progress = wait_done(id);

        assert_eq!((progress.done, progress.failed, progress.total), (3, 0, 3));
        assert!(progress.failures.is_empty());
        assert!(progress.finished && !progress.cancelled);
        assert_eq!(engine.started(), vec![1, 2, 3]);
    }

    #[test]
    fn middle_failure_continues_and_keeps_the_reason() {
        let engine = MockEngine::new(3, &[2], 1);
        let id = Batch::start(engine.clone(), job(&[1, 2, 3]));
        let progress = wait_done(id);

        assert_eq!((progress.done, progress.failed, progress.total), (2, 1, 3));
        assert_eq!(progress.failures.len(), 1);
        assert_eq!(progress.failures[0].0, ImageId(2));
        assert!(progress.failures[0].1.contains("failed"));
        assert_eq!(engine.started(), vec![1, 2, 3], "the image after the failure still ran");
    }

    #[test]
    fn cancel_stops_the_queue() {
        let engine = MockEngine::new(5, &[], 40);
        let id = Batch::start(engine.clone(), job(&[1, 2, 3, 4, 5]));
        assert!(Batch::cancel(id));
        let progress = wait_done(id);

        assert!(progress.cancelled);
        assert!(progress.done < 5, "cancel must stop before the whole queue runs");
        assert!(engine.started().len() < 5);
    }

    #[test]
    fn progress_counts_only_move_forward() {
        let engine = MockEngine::new(4, &[], 15);
        let id = Batch::start(engine, job(&[1, 2, 3, 4]));
        let (mut last_done, mut last_failed, mut last_total) = (0, 0, 0);
        loop {
            let progress = Batch::progress(id).unwrap();
            assert!(progress.done >= last_done);
            assert!(progress.failed >= last_failed);
            assert!(progress.total >= last_total);
            assert!(progress.done + progress.failed <= progress.total);
            last_done = progress.done;
            last_failed = progress.failed;
            last_total = progress.total;
            if progress.finished {
                assert_eq!(last_total, 4);
                break;
            }
            std::thread::sleep(Duration::from_millis(3));
        }
        assert_eq!(last_done, 4);
    }

    #[test]
    fn cancel_twice_is_safe() {
        let engine = MockEngine::new(2, &[], 40);
        let id = Batch::start(engine, job(&[1, 2]));
        assert!(Batch::cancel(id));
        assert!(Batch::cancel(id));
        let progress = wait_done(id);
        assert!(progress.cancelled);
        assert!(Batch::cancel(id), "cancelling a finished batch stays harmless");
        assert!(!Batch::cancel(BatchId(99_999)), "unknown ids are reported, not panicked on");
    }

    #[test]
    fn failure_deletes_the_partial_temp_file() {
        let engine = MockEngine::new(2, &[1], 1);
        let dir = std::env::temp_dir().join(format!("portrait-batch-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut recipe = ProcessRecipe::default();
        recipe.destination = Some(dir.clone());
        let tmp = dir.join("1.jpg.tmp");
        std::fs::write(&tmp, b"partial").unwrap();

        let id = Batch::start(engine, BatchJob { images: vec![ImageId(1)], recipe, max_concurrency: 1 });
        let progress = wait_done(id);
        assert_eq!(progress.failed, 1);
        assert!(!tmp.exists(), "the failed image's .tmp file must be deleted");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn cancel_reports_the_interrupted_image_and_the_never_started_ones() {
        let engine = MockEngine::new(6, &[], 300);
        let id = Batch::start(engine.clone(), job(&[1, 2, 3, 4, 5, 6]));
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.started().is_empty() {
            assert!(Instant::now() < deadline, "the batch never started");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(Batch::cancel(id));

        let progress = wait_done(id);
        assert!(progress.cancelled);
        assert_eq!(progress.total, 6);
        assert_eq!(progress.current, None);
        let interrupted = progress.interrupted.expect("the in-flight image is named");
        assert_eq!(progress.interrupted_images, vec![interrupted]);
        assert_eq!(
            progress.done + progress.failed + progress.not_started + 1,
            6,
            "done + failed + never started + the in-flight image must account for every image"
        );
        assert_eq!(
            engine.started().last().copied(),
            Some(interrupted.0),
            "the interrupted image is the last one handed to the engine"
        );

        // No further image is started after the cancel settles.
        let started_after_cancel = engine.started().len();
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(engine.started().len(), started_after_cancel);
    }

    #[test]
    fn cancel_asks_the_engine_to_drop_the_in_flight_output() {
        let engine = MockEngine::new(4, &[], 300);
        let id = Batch::start(engine.clone(), job(&[1, 2, 3, 4]));
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.started().is_empty() {
            assert!(Instant::now() < deadline, "the batch never started");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(Batch::cancel(id));
        let _ = wait_done(id);
        assert!(
            !engine.cancelled().is_empty(),
            "a cancelled batch cancels the running job so the engine discards its staged file"
        );
    }

    // ---- controlled concurrency ------------------------------------------

    #[test]
    fn serial_batch_keeps_exactly_one_image_in_flight() {
        let engine = MockEngine::new(4, &[], 20);
        let id = Batch::start(engine.clone(), job_with(&[1, 2, 3, 4], 1));
        let progress = wait_done(id);
        assert_eq!((progress.done, progress.failed), (4, 0));
        assert_eq!(engine.peak_in_flight(), 1, "a serial batch must not overlap exports");
    }

    #[test]
    fn parallel_batch_overlaps_exports_without_exceeding_the_cap() {
        let engine = MockEngine::new(12, &[], 60);
        let id = Batch::start(engine.clone(), job_with(&(1..=12).collect::<Vec<_>>(), 4));
        let progress = wait_done(id);
        assert_eq!((progress.done, progress.failed, progress.total), (12, 0, 12));
        let peak = engine.peak_in_flight();
        assert!(peak >= 2, "expected overlapping exports, peak in flight was {peak}");
        assert!(peak <= 4, "the configured ceiling was exceeded: peak {peak}");
    }

    #[test]
    fn parallel_and_serial_batches_write_identical_bytes() {
        let serial_dir = TempFolder::new("serial");
        let parallel_dir = TempFolder::new("parallel");
        let serial_engine = MockEngine::with_dir(6, &[], 5, serial_dir.path());
        let parallel_engine = MockEngine::with_dir(6, &[], 5, parallel_dir.path());

        let serial = wait_done(Batch::start(serial_engine, job_with(&[1, 2, 3, 4, 5, 6], 1)));
        let parallel = wait_done(Batch::start(parallel_engine, job_with(&[1, 2, 3, 4, 5, 6], 4)));
        assert_eq!((serial.done, serial.failed), (6, 0));
        assert_eq!((parallel.done, parallel.failed), (6, 0));

        for image in 1..=6u64 {
            let name = format!("{image}.bin");
            let a = std::fs::read(serial_dir.path().join(&name)).unwrap();
            let b = std::fs::read(parallel_dir.path().join(&name)).unwrap();
            assert_eq!(a, b, "{name} differs between serial and parallel export");
            assert_eq!(a, deterministic_bytes(image), "{name} is not the expected payload");
        }
    }

    #[test]
    fn cancelled_parallel_batch_leaves_no_partial_or_temp_files() {
        let dir = TempFolder::new("cancel-parallel");
        let engine = MockEngine::with_dir(8, &[], 300, dir.path());
        let id = Batch::start(engine.clone(), job_with(&(1..=8).collect::<Vec<_>>(), 4));

        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.started().len() < 2 {
            assert!(Instant::now() < deadline, "the batch never reached concurrency");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(Batch::cancel(id));
        let progress = wait_done(id);

        assert!(progress.cancelled);
        assert!(!progress.interrupted_images.is_empty(), "in-flight images are named");
        for entry in std::fs::read_dir(dir.path()).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = entry.path();
            assert!(!name.starts_with('.'), "a cancelled batch left a temp file: {name}");
            let image: u64 = name
                .strip_suffix(".bin")
                .and_then(|stem| stem.parse().ok())
                .unwrap_or_else(|| panic!("unexpected output file {name}"));
            assert_eq!(
                std::fs::read(&path).unwrap(),
                deterministic_bytes(image),
                "{name} is not a complete published image"
            );
        }
    }

    #[test]
    fn concurrency_never_changes_the_recipe() {
        let engine = MockEngine::new(4, &[], 5);
        let mut recipe = ProcessRecipe::default();
        recipe.format = ExportFormat::Tiff;
        recipe.bit_depth = 16;
        recipe.quality = 97;
        recipe.scale = ScaleMode::LongEdge;
        recipe.scale_value = (6000, 0);
        let job = BatchJob {
            images: (1..=4).map(ImageId).collect(),
            recipe: recipe.clone(),
            max_concurrency: 4,
        };
        let progress = wait_done(Batch::start(engine.clone(), job));
        assert_eq!((progress.done, progress.failed), (4, 0));

        let seen = engine.recipes();
        assert_eq!(seen.len(), 4);
        for handed in seen {
            assert_eq!(handed, recipe, "concurrency must hand the engine the untouched recipe");
        }
    }

    #[test]
    fn dynamic_concurrency_is_clamped_to_the_safety_ceiling() {
        let engine = MockEngine::new(2, &[], 60);
        let id = Batch::start(engine, job_with(&[1, 2], 1));
        assert_eq!(Batch::max_concurrency(id), Some(1));

        assert!(Batch::set_max_concurrency(id, 10_000));
        assert_eq!(
            Batch::max_concurrency(id),
            Some(MAX_BATCH_CONCURRENCY),
            "a governor cannot lift one batch above the hard ceiling"
        );
        assert!(Batch::set_max_concurrency(id, 0));
        assert_eq!(Batch::max_concurrency(id), Some(1), "zero clamps to one");

        let _ = wait_done(id);
        assert!(!Batch::set_max_concurrency(BatchId(99_999), 2), "unknown ids are reported");
    }

    #[test]
    fn an_empty_batch_finishes_immediately() {
        let engine = MockEngine::new(0, &[], 0);
        let id = Batch::start(engine, job_with(&[], 4));
        let progress = wait_done(id);
        assert!(progress.finished && !progress.cancelled);
        assert_eq!(progress.total, 0);
    }
}
