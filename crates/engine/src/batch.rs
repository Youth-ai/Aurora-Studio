//! Bounded-parallel batch export on top of [`ImageEngine`].
//!
//! A batch keeps up to `max_concurrency` images in flight at once. The ceiling
//! is a *request*: the engine's own global export scheduler still applies its
//! slot and memory-budget admission, so a large batch can never outrun the
//! process-wide safety gate. The batch ceiling only bounds how many submissions
//! one batch keeps queued, and it can be changed while the batch runs by an
//! upper layer (a ResourceGovernor) through [`Batch::set_max_concurrency`].
//!
//! ## Protecting the foreground (I05)
//!
//! A count alone is not enough: four 24 MP TIFF exports can hold more memory
//! than the whole preview working set. Every started image therefore also
//! acquires an estimated-bytes permit from the batch's memory budget
//! ([`BatchLimits::max_in_flight_bytes`], or the governed default), so the
//! **peak** in-flight memory stays under the budget no matter how many workers
//! exist. An image that cannot fit waits until an in-flight one finishes; when
//! nothing is in flight one image is always admitted, so a budget smaller than
//! one image degrades to serial export instead of deadlocking.
//!
//! While an interactive render runs ([`begin_foreground_interaction`], raised
//! by the preview path) a batch stops *starting* new images. In-flight exports
//! always finish; no staged file is abandoned. The guard is process-wide and on
//! by default; `AURORA_BATCH_FOREGROUND=0` disables it for throughput runs.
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
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use crate::resource_governor::{EngineGovernor, GovernorLease, Refusal};
use crate::{ExportJob, ImageEngine, ImageId, ImageInfo, JobStatus, ProcessRecipe};

const POLL: Duration = Duration::from_millis(5);
/// Retain recent completion details without unbounded growth in long sessions.
const MAX_RETAINED_FINISHED_BATCHES: usize = 128;

/// Hard ceiling on how many images one batch may keep in flight. It exists so a
/// misconfigured concurrency request (or a governor wired to a huge value) can
/// never make a single batch spawn an unbounded number of submissions; the
/// engine's admission gate remains the authority on real resource use.
pub const MAX_BATCH_CONCURRENCY: usize = 8;

/// Process-wide default for the estimated in-flight export bytes one batch may
/// hold. Conservative on purpose: the preview working set and the decoded
/// source cache must stay resident while a batch runs.
pub const DEFAULT_BATCH_MEMORY_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;

/// Source dimensions assumed when the catalog has no usable size, so an
/// unmeasured image is never priced as free.
const UNKNOWN_IMAGE_WIDTH: u32 = 6000;
const UNKNOWN_IMAGE_HEIGHT: u32 = 4000;
/// Channels and resident planes one export is charged for: the source frame,
/// the developed frame and the encoded output.
const EXPORT_CHANNELS: u64 = 4;
const EXPORT_PLANES: u64 = 3;

static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);
static NEXT_JOB: AtomicU64 = AtomicU64::new(1);
static NEXT_COMPLETED: AtomicU64 = AtomicU64::new(1);
static DEFAULT_CONCURRENCY: AtomicUsize = AtomicUsize::new(0);
static DEFAULT_MEMORY_BUDGET: AtomicU64 = AtomicU64::new(0);
static REGISTRY: OnceLock<Mutex<HashMap<BatchId, Arc<BatchState>>>> = OnceLock::new();
/// Interactive renders currently in progress, process-wide. Batch workers only
/// read it; the preview path raises and lowers it.
static FOREGROUND_ACTIVE: AtomicUsize = AtomicUsize::new(0);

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

/// Resource limits one batch runs under.
///
/// The concurrency ceiling lives on [`BatchJob`]; these limits bound the
/// *memory* one batch may hold in flight and say whether interactive renders
/// pause new starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchLimits {
    /// Estimated bytes one batch may hold in flight. `0` asks for the governed
    /// default ([`Batch::default_memory_budget`]). The value is a hard budget:
    /// an image is only started when its estimated charge fits (or when
    /// nothing else is in flight).
    pub max_in_flight_bytes: u64,
    /// Yield new starts while an interactive render is in progress. On by
    /// default; throughput-only runs may turn it off per batch.
    pub respect_foreground: bool,
}

impl BatchLimits {
    pub const fn new(max_in_flight_bytes: u64) -> Self {
        Self { max_in_flight_bytes, respect_foreground: true }
    }

    /// Keeps the memory budget but ignores interactive renders.
    pub const fn without_foreground_guard(max_in_flight_bytes: u64) -> Self {
        Self { max_in_flight_bytes, respect_foreground: false }
    }
}

impl Default for BatchLimits {
    fn default() -> Self {
        Self { max_in_flight_bytes: 0, respect_foreground: true }
    }
}

/// One interactive render in progress. Dropping it releases the signal; clone
/// is deliberately not implemented so the count cannot drift.
#[derive(Debug)]
pub struct ForegroundInteraction {
    active: bool,
}

impl ForegroundInteraction {
    fn new() -> Self {
        let enabled = !std::env::var_os("AURORA_BATCH_FOREGROUND")
            .and_then(|value| value.to_str().map(|text| text.trim().to_owned()))
            .is_some_and(|text| text == "0");
        if enabled {
            FOREGROUND_ACTIVE.fetch_add(1, Ordering::SeqCst);
        }
        Self { active: enabled }
    }
}

impl Drop for ForegroundInteraction {
    fn drop(&mut self) {
        if self.active {
            FOREGROUND_ACTIVE.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Marks one interactive render (a preview frame) in progress so budgeted
/// batches stop starting new images until it is dropped.
pub fn begin_foreground_interaction() -> ForegroundInteraction {
    ForegroundInteraction::new()
}

/// Whether at least one interactive render is in progress.
pub fn foreground_active() -> bool {
    FOREGROUND_ACTIVE.load(Ordering::SeqCst) > 0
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
    /// Estimated bytes of the exports in flight right now.
    pub in_flight_bytes: u64,
    /// Highest value [`Self::in_flight_bytes`] ever reached for this batch.
    pub peak_in_flight_bytes: u64,
    /// Budget generation the attached [`EngineGovernor`] enforced when this
    /// progress was snapshotted. `None` for an ungoverned batch.
    pub governor_budget_generation: Option<u64>,
    /// Exports that had to wait for governor admission. This counts scheduling
    /// contention, not failures; a batch that never waited reports 0.
    pub governor_waits: u64,
    /// Longest single wait for governor admission, in milliseconds.
    pub governor_wait_ms: u64,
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
    /// Estimated in-flight bytes and the hard budget they are admitted against.
    memory: Mutex<MemoryBook>,
    memory_ready: Condvar,
    memory_budget: AtomicU64,
    peak_in_flight_bytes: AtomicU64,
    /// Whether interactive renders pause new starts for this batch.
    respect_foreground: bool,
    /// Optional engine resource governor. When set, every export acquires an
    /// atomic admission lease (an [`crate::resource_governor::ResourceId::ExportAdmission`]
    /// slot plus export in-flight bytes) before it starts, in addition to the
    /// batch's own memory budget.
    governor: Option<Arc<EngineGovernor>>,
    /// Held only while the batch is active so a finished batch does not pin the
    /// engine (or its catalog) for as long as its progress record is retained.
    context: Mutex<Option<Arc<BatchContext>>>,
}

/// Estimated bytes currently leased by in-flight exports.
#[derive(Clone, Copy, Debug, Default)]
struct MemoryBook {
    in_flight_bytes: u64,
    holders: usize,
}

/// One admitted export's memory lease. Dropping it releases the bytes, so a
/// failed, cancelled or panicking worker can never leak the budget.
struct MemoryPermit {
    state: Arc<BatchState>,
    charge: u64,
}

impl Drop for MemoryPermit {
    fn drop(&mut self) {
        let mut book = self.state.memory.lock().unwrap();
        book.in_flight_bytes = book.in_flight_bytes.saturating_sub(self.charge);
        book.holders = book.holders.saturating_sub(1);
        drop(book);
        self.state.memory_ready.notify_all();
    }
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
        let mut progress = self.progress.lock().unwrap().clone();
        progress.in_flight_bytes = self.memory.lock().unwrap().in_flight_bytes;
        progress.peak_in_flight_bytes = self.peak_in_flight_bytes.load(Ordering::Relaxed);
        progress.governor_budget_generation =
            self.governor.as_ref().map(|governor| governor.budget_generation());
        progress
    }

    fn requested_concurrency(&self) -> usize {
        self.max_concurrency.load(Ordering::Acquire).clamp(1, MAX_BATCH_CONCURRENCY)
    }

    /// Waits while an interactive render is in progress, so a slider drag is
    /// not competing with a new export for CPU or memory. Returns `false` when
    /// the batch was cancelled while waiting. In-flight exports are untouched.
    fn wait_for_foreground(&self) -> bool {
        if !self.respect_foreground || !foreground_active() {
            return true;
        }
        loop {
            if self.cancel.load(Ordering::SeqCst) {
                return false;
            }
            if !foreground_active() {
                return true;
            }
            std::thread::sleep(POLL);
        }
    }

    /// Admits one export of `charge` estimated bytes, waiting until it fits.
    /// Nothing in flight always admits, so a budget below one image degrades to
    /// serial export rather than a deadlock. `None` means the batch was
    /// cancelled while waiting.
    fn acquire_memory(self: &Arc<Self>, charge: u64) -> Option<MemoryPermit> {
        let budget = self.memory_budget.load(Ordering::Acquire).max(1);
        let charge = charge.clamp(1, budget);
        let mut book = self.memory.lock().unwrap();
        loop {
            if self.cancel.load(Ordering::SeqCst) {
                return None;
            }
            if book.holders == 0 || book.in_flight_bytes.saturating_add(charge) <= budget {
                book.in_flight_bytes = book.in_flight_bytes.saturating_add(charge);
                book.holders += 1;
                self.peak_in_flight_bytes
                    .fetch_max(book.in_flight_bytes, Ordering::Relaxed);
                return Some(MemoryPermit { state: Arc::clone(self), charge });
            }
            let (guard, _timeout) = self.memory_ready.wait_timeout(book, POLL).unwrap();
            book = guard;
        }
    }

    fn notify_memory_changed(&self) {
        self.memory_ready.notify_all();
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
    /// Starts a batch with the governed defaults ([`BatchLimits::default`]).
    pub fn start(engine: Arc<dyn ImageEngine>, job: BatchJob) -> BatchId {
        Self::start_with_limits(engine, job, BatchLimits::default())
    }

    /// Starts a batch under explicit resource limits. Returns immediately; work
    /// happens on a bounded pool of background workers. Images are handed to
    /// the engine concurrently, up to the batch's (clamped) concurrency ceiling
    /// and its in-flight memory budget.
    pub fn start_with_limits(engine: Arc<dyn ImageEngine>, job: BatchJob, limits: BatchLimits) -> BatchId {
        Self::start_internal(engine, job, limits, None)
    }

    /// Starts a batch whose exports are admitted through `governor`.
    ///
    /// This is the E04 wiring point: besides the batch-local memory budget,
    /// each export takes an atomic process-wide lease from the governor before
    /// it is handed to the engine. A batch that is refused by the governor waits
    /// (and reports the wait in [`BatchProgress`]) instead of bypassing it; a
    /// structural refusal fails that one image with the governor's reason.
    /// In-flight exports are never abandoned, and dropping the batch's leases
    /// releases every grant even on cancellation or panic.
    pub fn start_governed(
        engine: Arc<dyn ImageEngine>,
        job: BatchJob,
        limits: BatchLimits,
        governor: Arc<EngineGovernor>,
    ) -> BatchId {
        Self::start_internal(engine, job, limits, Some(governor))
    }

    fn start_internal(
        engine: Arc<dyn ImageEngine>,
        job: BatchJob,
        limits: BatchLimits,
        governor: Option<Arc<EngineGovernor>>,
    ) -> BatchId {
        let id = BatchId(NEXT_BATCH.fetch_add(1, Ordering::Relaxed));
        let total = job.images.len();
        let requested = if job.max_concurrency == 0 {
            Self::default_max_concurrency()
        } else {
            job.max_concurrency
        }
        .clamp(1, MAX_BATCH_CONCURRENCY);
        let budget = if limits.max_in_flight_bytes == 0 {
            Self::default_memory_budget()
        } else {
            limits.max_in_flight_bytes
        }
        .max(1);
        let state = Arc::new(BatchState {
            progress: Mutex::new(BatchProgress { total, ..Default::default() }),
            cancel: AtomicBool::new(false),
            completed_order: AtomicU64::new(0),
            max_concurrency: AtomicUsize::new(requested),
            next_index: AtomicUsize::new(0),
            workers: Mutex::new(WorkerBook { alive: 0, finalised: false }),
            memory: Mutex::new(MemoryBook::default()),
            memory_ready: Condvar::new(),
            memory_budget: AtomicU64::new(budget),
            peak_in_flight_bytes: AtomicU64::new(0),
            respect_foreground: limits.respect_foreground,
            governor,
            context: Mutex::new(None),
        });
        registry().lock().unwrap().insert(id, state.clone());
        if total == 0 {
            state.finalise();
            return id;
        }

        // The catalog is read once and shared; every worker needs it only for
        // the legacy temp-file cleanup on failure and for the memory estimate.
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

    /// The in-flight memory budget currently applied to a batch, or `None` for
    /// an unknown id.
    pub fn memory_budget(id: BatchId) -> Option<u64> {
        registry()
            .lock()
            .unwrap()
            .get(&id)
            .map(|state| state.memory_budget.load(Ordering::Acquire))
    }

    /// Changes a running batch's in-flight memory budget. Lowering it never
    /// abandons an in-flight image: the new budget applies to the next start.
    /// Returns whether the batch exists.
    pub fn set_memory_budget(id: BatchId, max_in_flight_bytes: u64) -> bool {
        let Some(state) = registry().lock().unwrap().get(&id).cloned() else {
            return false;
        };
        state
            .memory_budget
            .store(max_in_flight_bytes.max(1), Ordering::Release);
        state.notify_memory_changed();
        true
    }

    /// Highest estimated in-flight bytes this batch ever held, or `None` for an
    /// unknown id. Also carried in [`BatchProgress::peak_in_flight_bytes`].
    pub fn peak_in_flight_bytes(id: BatchId) -> Option<u64> {
        registry()
            .lock()
            .unwrap()
            .get(&id)
            .map(|state| state.peak_in_flight_bytes.load(Ordering::Relaxed))
    }

    /// Budget generation of the governor attached to a batch, or `None` for an
    /// unknown id or an ungoverned batch.
    pub fn governor_budget_generation(id: BatchId) -> Option<u64> {
        registry()
            .lock()
            .unwrap()
            .get(&id)
            .and_then(|state| state.governor.as_ref())
            .map(|governor| governor.budget_generation())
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

    /// Process-wide default in-flight memory budget. `AURORA_BATCH_MEMORY_MB`
    /// overrides [`DEFAULT_BATCH_MEMORY_BUDGET_BYTES`]; the value is clamped to
    /// at least 16 MiB so a typo cannot serialise every batch to one byte.
    pub fn default_memory_budget() -> u64 {
        let configured = DEFAULT_MEMORY_BUDGET.load(Ordering::Acquire);
        if configured != 0 {
            return configured.max(16 * 1024 * 1024);
        }
        if let Some(mb) = std::env::var_os("AURORA_BATCH_MEMORY_MB")
            .and_then(|value| value.to_str().and_then(|text| text.trim().parse::<u64>().ok()))
        {
            return mb.saturating_mul(1024 * 1024).max(16 * 1024 * 1024);
        }
        DEFAULT_BATCH_MEMORY_BUDGET_BYTES
    }

    /// Overrides the process-wide memory default for batches started
    /// afterwards; `0` restores the automatic default.
    pub fn set_default_memory_budget(max_in_flight_bytes: u64) {
        DEFAULT_MEMORY_BUDGET.store(max_in_flight_bytes, Ordering::Release);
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
        // A slider drag or a settled preview is in progress: do not start a new
        // export until it finishes. In-flight exports keep running.
        if !state.wait_for_foreground() {
            break;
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
        // Memory admission: the permit lives until this iteration ends, so the
        // peak in-flight estimate can never exceed the batch's budget.
        let charge = estimated_export_charge(
            &context.job.recipe,
            context.infos.iter().find(|info| info.id == image),
        );
        // Process-wide admission first. Acquiring the governor lease before the
        // batch-local memory permit means no worker ever holds memory while
        // waiting on another worker's export slot, which would be a deadlock.
        let governor_lease = match state.governor.as_ref() {
            Some(governor) => match acquire_governed_export(governor, &state, charge) {
                GovernedAdmission::Granted(lease) => Some(lease),
                GovernedAdmission::Cancelled => break,
                GovernedAdmission::Refused(message) => {
                    // Surface a structural refusal as a failed image rather than
                    // silently exporting outside the governor.
                    state.update(|p| {
                        p.failed += 1;
                        p.failures.push((image, message));
                    });
                    continue;
                }
            },
            None => None,
        };
        let Some(permit) = state.acquire_memory(charge) else {
            break; // cancelled while waiting for room
        };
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
        // Borrow, don't move: `Outcome` owns a `String` on the failure path and
        // is matched again below.
        let cancelled = matches!(&outcome, Outcome::Cancelled);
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
            }
        }
        // Release the governor admission only after cancellation has been asked
        // to converge: the engine may still hold the export working set for a
        // moment after `cancel_job`, and returning the lease earlier would let
        // another worker start a new export on top of it. The governor lease is
        // dropped before the batch-local memory permit so process-wide headroom
        // becomes available to other work first.
        drop(governor_lease);
        drop(permit);
        if cancelled {
            break;
        }
    }
    state.worker_exited();
}

/// Conservative host bytes one export is expected to hold while in flight.
///
/// The estimate is catalog-only, so it is known before a pixel is decoded: the
/// recipe's output size (its scale mode applied to the catalog dimensions) at
/// the recipe's bit depth, times the resident planes. An unmeasured image is
/// priced at [`UNKNOWN_IMAGE_WIDTH`] x [`UNKNOWN_IMAGE_HEIGHT`] rather than
/// free, so a missing measurement can never lift the budget.
pub(crate) fn estimated_export_charge(recipe: &ProcessRecipe, info: Option<&ImageInfo>) -> u64 {
    let (width, height) = info
        .filter(|info| info.width > 0 && info.height > 0)
        .map(|info| (info.width, info.height))
        .unwrap_or((UNKNOWN_IMAGE_WIDTH, UNKNOWN_IMAGE_HEIGHT));
    let (width, height) = crate::recipe::output_size(recipe, (width, height));
    let bytes_per_channel = if recipe.bit_depth > 8 { 2 } else { 1 };
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(EXPORT_CHANNELS)
        .saturating_mul(bytes_per_channel)
        .saturating_mul(EXPORT_PLANES)
}

/// Outcome of one governor admission attempt for a batch export.
enum GovernedAdmission {
    /// The export holds a process-wide lease.
    Granted(GovernorLease),
    /// The batch was cancelled while waiting.
    Cancelled,
    /// The governor refused admission for a reason waiting cannot fix (for
    /// example the export slot account is invalid); the message names it.
    Refused(String),
}

/// Polls the governor until it admits one export or the batch is cancelled.
///
/// A waitable refusal ([`Refusal::BudgetExhausted`],
/// [`Refusal::ExportBytesExhausted`], [`Refusal::SharedPoolExhausted`]) means
/// another export currently holds the resource; the worker waits for it to be
/// released. Any other refusal is structural and returned as [`Refused`], so
/// the batch reports it instead of exporting outside the governor.
fn acquire_governed_export(
    governor: &Arc<EngineGovernor>,
    state: &BatchState,
    charge: u64,
) -> GovernedAdmission {
    let task_id = governor.new_task_id();
    let mut waited = false;
    let wait_started = std::time::Instant::now();
    loop {
        if state.cancel.load(Ordering::SeqCst) {
            return GovernedAdmission::Cancelled;
        }
        match Arc::clone(governor).try_reserve_export(task_id, charge) {
            Ok(lease) => {
                if waited {
                    let elapsed_ms = u64::try_from(wait_started.elapsed().as_millis())
                        .unwrap_or(u64::MAX);
                    state.update(|p| {
                        p.governor_waits = p.governor_waits.saturating_add(1);
                        p.governor_wait_ms = p.governor_wait_ms.max(elapsed_ms);
                    });
                }
                return GovernedAdmission::Granted(lease);
            }
            Err(Refusal::BudgetExhausted { .. })
            | Err(Refusal::ExportBytesExhausted { .. })
            | Err(Refusal::SharedPoolExhausted { .. }) => {
                waited = true;
                std::thread::sleep(POLL);
            }
            Err(error) => return GovernedAdmission::Refused(error.to_string()),
        }
    }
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
    use crate::resource_governor::{global_governor, MemoryTopology, ResourceId};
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
                memory: Mutex::new(MemoryBook::default()),
                memory_ready: Condvar::new(),
                memory_budget: AtomicU64::new(DEFAULT_BATCH_MEMORY_BUDGET_BYTES),
                peak_in_flight_bytes: AtomicU64::new(0),
                respect_foreground: false,
                governor: None,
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
            memory: Mutex::new(MemoryBook::default()),
            memory_ready: Condvar::new(),
            memory_budget: AtomicU64::new(DEFAULT_BATCH_MEMORY_BUDGET_BYTES),
            peak_in_flight_bytes: AtomicU64::new(0),
            respect_foreground: false,
            governor: None,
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

        /// The in-flight charge the batch will compute for one of these images.
        fn charge(&self, recipe: &ProcessRecipe) -> u64 {
            estimated_export_charge(recipe, self.infos.first())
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

    // ---- in-flight memory and foreground protection (I05) ----------------

    #[test]
    fn estimated_charge_is_conservative_and_scales_with_bit_depth() {
        let engine = MockEngine::new(1, &[], 0);
        let info = engine.infos.first();
        let eight = ProcessRecipe::default();
        let mut sixteen = ProcessRecipe::default();
        sixteen.bit_depth = 16;

        let eight_charge = estimated_export_charge(&eight, info);
        assert!(eight_charge > 0);
        assert_eq!(
            estimated_export_charge(&sixteen, info),
            eight_charge * 2,
            "a 16-bit output holds twice the bytes of an 8-bit one"
        );

        // A missing catalog size is priced at the documented floor, never free.
        let unknown = estimated_export_charge(&eight, None);
        assert!(unknown > eight_charge);
        assert_eq!(
            unknown,
            u64::from(UNKNOWN_IMAGE_WIDTH)
                * u64::from(UNKNOWN_IMAGE_HEIGHT)
                * EXPORT_CHANNELS
                * EXPORT_PLANES
        );
    }

    #[test]
    fn memory_budget_caps_the_peak_in_flight_bytes() {
        let engine = MockEngine::new(8, &[], 40);
        let recipe = ProcessRecipe::default();
        let charge = engine.charge(&recipe);
        assert!(charge > 0);

        let id = Batch::start_with_limits(
            engine.clone(),
            job_with(&(1..=8).collect::<Vec<_>>(), 4),
            BatchLimits::new(charge),
        );
        let progress = wait_done(id);

        assert_eq!((progress.done, progress.failed, progress.total), (8, 0, 8));
        assert_eq!(
            engine.peak_in_flight(),
            1,
            "one image's budget must admit exactly one export at a time"
        );
        assert_eq!(progress.peak_in_flight_bytes, charge);
        assert_eq!(Batch::peak_in_flight_bytes(id), Some(charge));
        assert_eq!(Batch::memory_budget(id), Some(charge));
        assert_eq!(
            progress.in_flight_bytes, 0,
            "every memory lease must be released before the batch finishes"
        );
    }

    #[test]
    fn memory_budget_admits_exactly_what_fits() {
        let engine = MockEngine::new(10, &[], 80);
        let recipe = ProcessRecipe::default();
        let charge = engine.charge(&recipe);
        let budget = charge * 2;

        let id = Batch::start_with_limits(
            engine.clone(),
            job_with(&(1..=10).collect::<Vec<_>>(), 4),
            BatchLimits::new(budget),
        );
        let progress = wait_done(id);

        assert_eq!((progress.done, progress.failed), (10, 0));
        let peak = engine.peak_in_flight();
        assert!(peak >= 2, "a two-image budget must overlap exports, peak {peak}");
        assert!(peak <= 2, "the memory budget was exceeded: peak {peak}");
        assert!(
            progress.peak_in_flight_bytes <= budget,
            "peak {} exceeded the {} byte budget",
            progress.peak_in_flight_bytes,
            budget
        );
    }

    #[test]
    fn a_budget_smaller_than_one_image_still_completes() {
        // The budget is clamped to the first image, so the batch degrades to
        // serial export instead of deadlocking.
        let engine = MockEngine::new(4, &[], 20);
        let id = Batch::start_with_limits(
            engine.clone(),
            job_with(&[1, 2, 3, 4], 4),
            BatchLimits::new(1),
        );
        let progress = wait_done(id);
        assert_eq!((progress.done, progress.failed), (4, 0));
        assert_eq!(engine.peak_in_flight(), 1);
    }

    #[test]
    fn memory_budget_can_change_while_the_batch_runs() {
        let engine = MockEngine::new(6, &[], 60);
        let recipe = ProcessRecipe::default();
        let charge = engine.charge(&recipe);
        let id = Batch::start_with_limits(
            engine.clone(),
            job_with(&(1..=6).collect::<Vec<_>>(), 2),
            BatchLimits::new(charge * 2),
        );
        assert!(Batch::set_memory_budget(id, charge));
        assert_eq!(Batch::memory_budget(id), Some(charge));
        let progress = wait_done(id);
        assert_eq!((progress.done, progress.failed), (6, 0));
        assert!(!Batch::set_memory_budget(BatchId(99_999), 1), "unknown ids are reported");
    }

    #[test]
    fn foreground_interaction_defers_new_starts() {
        if std::env::var_os("AURORA_BATCH_FOREGROUND").as_deref()
            == Some(std::ffi::OsStr::new("0"))
        {
            return; // the operator disabled foreground protection for this run
        }
        let engine = MockEngine::new(6, &[], 10);
        // Another concurrently running test may already hold a preview render;
        // only the assertions about *our* guard are conditional on an idle start.
        let foreground_idle = !foreground_active();
        let guard = begin_foreground_interaction();
        if foreground_idle {
            assert!(foreground_active());
        }

        let id = Batch::start_with_limits(
            engine.clone(),
            job_with(&(1..=6).collect::<Vec<_>>(), 2),
            BatchLimits::default(),
        );
        std::thread::sleep(Duration::from_millis(80));
        assert!(
            engine.started().is_empty(),
            "no export may start while an interactive render is in progress"
        );
        assert_eq!(Batch::progress(id).unwrap().done, 0);

        drop(guard);
        if foreground_idle {
            assert!(!foreground_active());
        }
        let progress = wait_done(id);
        assert_eq!((progress.done, progress.failed), (6, 0));
    }

    // ---- governor admission (E04) ---------------------------------------

    fn test_governor(export_bytes: u64) -> Arc<EngineGovernor> {
        let governor = Arc::new(EngineGovernor::new(MemoryTopology::Discrete {
            host_bytes: 0,
            device_bytes: 0,
        }));
        governor.set_export_bytes_budget(export_bytes);
        governor
    }

    #[test]
    fn governed_batch_holds_and_releases_process_wide_export_admission() {
        let governor = test_governor(64 * 1024 * 1024);
        let engine = MockEngine::new(4, &[], 5);
        let id = Batch::start_governed(
            engine.clone(),
            job_with(&[1, 2, 3, 4], 2),
            BatchLimits::default(),
            Arc::clone(&governor),
        );
        let progress = wait_done(id);
        assert_eq!((progress.done, progress.failed, progress.total), (4, 0, 4));
        assert_eq!(progress.governor_budget_generation, Some(0));

        // Every export admission was released with the batch.
        let occupancy = governor.occupancy();
        assert_eq!(occupancy.export_bytes_used, 0);
        assert!(occupancy.commitments.is_empty(), "no lease outlives its export");
        assert_eq!(
            occupancy
                .accounts
                .get(&ResourceId::ExportAdmission)
                .map(|stats| stats.used),
            Some(0)
        );
    }

    #[test]
    fn global_governor_is_shared_by_batch_and_cache_accounts() {
        let governor = global_governor();
        // A cache-style reservation on the process governor is visible to the
        // same ledger the export path draws its slot from.
        let cache = Arc::clone(governor)
            .reserve_source(123, 4 * 1024 * 1024)
            .expect("source reservation on the global ledger");
        let occupancy = governor.occupancy();
        assert_eq!(
            occupancy
                .accounts
                .get(&ResourceId::SourceCache)
                .map(|stats| stats.used),
            Some(4 * 1024 * 1024)
        );
        drop(cache);
        assert_eq!(governor.export_bytes_used(), 0);
    }

    #[test]
    fn governed_batch_never_exceeds_the_governor_export_bytes_budget() {
        let recipe = ProcessRecipe::default();
        let engine = MockEngine::new(6, &[], 40);
        let charge = engine.charge(&recipe);
        // A budget of one export must serialise the batch even though its own
        // concurrency ceiling is four.
        let governor = test_governor(charge);
        let id = Batch::start_governed(
            engine.clone(),
            job_with(&(1..=6).collect::<Vec<_>>(), 4),
            BatchLimits::default(),
            Arc::clone(&governor),
        );
        let progress = wait_done(id);

        assert_eq!((progress.done, progress.failed), (6, 0));
        assert_eq!(
            engine.peak_in_flight(),
            1,
            "the governor's export byte budget admits one export at a time"
        );
        assert!(
            progress.governor_waits > 0,
            "waiting workers must be counted, not silently dropped"
        );
        assert_eq!(governor.occupancy().export_bytes_used, 0);
    }

    #[test]
    fn governed_batch_waits_for_a_held_export_slot_and_never_bypasses_it() {
        let governor = test_governor(64 * 1024 * 1024);
        // Another producer holds the single ExportAdmission slot. The batch must
        // wait for it rather than exporting outside the governor.
        let held = Arc::clone(&governor)
            .try_reserve_export(999, 1)
            .expect("external export holds the slot");
        let engine = MockEngine::new(1, &[], 1);
        let id = Batch::start_governed(
            engine.clone(),
            job(&[1]),
            BatchLimits::default(),
            Arc::clone(&governor),
        );
        std::thread::sleep(Duration::from_millis(60));
        assert!(
            engine.started().is_empty(),
            "the export must not bypass a held governor slot"
        );
        held.release();
        let progress = wait_done(id);
        assert_eq!((progress.done, progress.failed), (1, 0));
        assert!(progress.governor_waits > 0);
        assert_eq!(governor.occupancy().export_bytes_used, 0);
    }

    #[test]
    fn ungoverned_batch_reports_no_budget_generation() {
        let engine = MockEngine::new(2, &[], 1);
        let id = Batch::start(engine, job(&[1, 2]));
        let progress = wait_done(id);
        assert_eq!(progress.governor_budget_generation, None);
        assert_eq!(progress.governor_waits, 0);
        assert_eq!(Batch::governor_budget_generation(id), None);
    }

    #[test]
    fn default_memory_budget_is_positive_and_overridable() {
        let original = Batch::default_memory_budget();
        assert!(original >= 16 * 1024 * 1024);

        Batch::set_default_memory_budget(64 * 1024 * 1024);
        assert_eq!(Batch::default_memory_budget(), 64 * 1024 * 1024);
        Batch::set_default_memory_budget(1);
        assert_eq!(
            Batch::default_memory_budget(),
            16 * 1024 * 1024,
            "a tiny override is floored so a batch cannot serialise to a byte"
        );
        Batch::set_default_memory_budget(0);
        assert_eq!(Batch::default_memory_budget(), original);
    }
}
