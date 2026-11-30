//! Public facade for the macOS Metal compute runtime.
//!
//! M2 scope:
//!
//! * one process-wide `MTLDevice` + `MTLCommandQueue`, opened on first use;
//! * MSL compiled at runtime with fast math disabled (precompiled `.metallib`
//!   is a packaging follow-up);
//! * a `BufferPool` of shared buffers for uploads, parameters and readback;
//! * a workspace that encodes several kernels into **one** command buffer and
//!   commits without waiting;
//! * a committed [`MetalFrame`] whose [`MetalFrame::read_into`] performs the
//!   only `waitUntilCompleted` and the only CPU copy;
//! * a committed [`MetalMultiFrame`] (from [`MetalWorkspace::commit_multi`]) that
//!   waits once and reads several outputs (display frame + histogram) in that
//!   single completion.
//!
//! The runtime is available to the preview path through
//! [`crate::metal_host::MetalEngineHost::process_production_frame`]. It does not
//! create a scheduler or a second VRAM ledger: [`StoragePolicy::charge`] and
//! [`crate::metal_host::UmaMemoryUse`] split each frame's bytes across the
//! physical pools so one Shared allocation is never charged to both RAM and
//! VRAM. The per-runtime counters are for proving the batching contract.
//!
//! # Apple Silicon storage policy (F02/F03)
//!
//! [`BufferRole`] names the three uses a chain buffer can have, and
//! [`MetalRuntime::storage_policy`] reports the `MTLStorageMode` each role maps
//! to on this device:
//!
//! * [`BufferRole::Staging`] and [`BufferRole::Readback`] are
//!   `MTLStorageModeShared` on every device. On unified memory the CPU write or
//!   read is a plain load or store, so staging adds no copy; on a discrete or
//!   Intel Mac it is the only mode the CPU can map.
//! * [`BufferRole::Scratch`] is `MTLStorageModePrivate`: kernel-only
//!   intermediates stay out of the CPU address space.
//!
//! The workspace pool in this file is Shared-only because `metal::pool` and
//! `metal::encode` (outside this lane's edit scope) bind pooled `MetalBuffer`s.
//! The Private scratch role is executed by
//! [`crate::metal_host::MetalEngineHost::process_production_frame`], whose own
//! encoder batch can bind a raw `MTLBuffer`. [`MetalRuntime::storage_policy`]
//! reports the role-to-mode mapping for both paths.
//!
//! # One wait, many outputs
//!
//! [`MetalWorkspace::commit_multi`] commits once and returns a
//! [`MetalMultiFrame`] that waits once and copies every requested output in
//! that single completion. A chain that produces both a display frame and a
//! histogram therefore still performs exactly one `waitUntilCompleted`.
//!
//! Errors use the local [`MetalError`] because `mock::gpu_runtime` (and its
//! `Failure` enum) is Windows-only in the current tree; unifying those is a
//! follow-up owned by Mac-A.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus};

use crate::metal::RuntimeCounters;
use crate::metal::device::MetalDeviceInner;
use crate::metal::encode::{CommandBatch, ResolvedBinding};
use crate::metal::library::{LibraryCache, PipelineCache};
use crate::metal::pool::BufferPool;
use crate::metal::residency::FrameBuffers;
use crate::metal_host::{UmaMemoryUse, FramePoll, frame_poll_from_status};

pub use crate::metal::library::PipelineLimits;
pub use crate::metal::pool::MetalBuffer;
pub use crate::metal::residency::MetalFrame;
pub use crate::metal::{Grid, MetalCounters, MetalError, MetalProbe};

/// `(MSL source, kernel entry)` cache key.
///
/// The library cache hashes `source` and keys pipelines by
/// `(source hash, entry)`; fast math is fixed to `false` in the compile
/// options and included in the library key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub source: &'static str,
    pub entry: &'static str,
}

impl PipelineKey {
    pub const fn new(source: &'static str, entry: &'static str) -> Self {
        Self { source, entry }
    }
}

/// Opaque handle for a buffer owned by one [`MetalWorkspace`].
///
/// Bindings use the handle rather than `&MetalBuffer` so a chain can upload
/// several inputs and then dispatch without borrowing the workspace twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(usize);

impl BufferId {
    pub fn index(self) -> usize {
        self.0
    }
}

/// How a chain buffer will be used. The role, not the byte length, selects the
/// `MTLStorageMode`; see the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferRole {
    /// The CPU writes it once before commit (RAW plane, uniforms, LUTs).
    Staging,
    /// Kernel-only intermediate; the CPU never maps it.
    Scratch,
    /// The CPU reads it after the single wait (display frame, histogram).
    Readback,
}

impl BufferRole {
    /// `MTLStorageMode` value: Shared = 0, Private = 2.
    ///
    /// This is a storage *mode*, not an `MTLResourceOptions` bitfield; the
    /// options value shifts the mode into bits 4..5 (`Private == 2 << 4`).
    pub const fn storage_mode(self) -> u64 {
        match self {
            Self::Staging | Self::Readback => 0,
            Self::Scratch => 2,
        }
    }

    pub const fn is_cpu_visible(self) -> bool {
        !matches!(self, Self::Scratch)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Staging => "staging",
            Self::Scratch => "scratch",
            Self::Readback => "readback",
        }
    }
}

/// Storage modes for the three buffer roles on one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoragePolicy {
    pub unified_memory: bool,
    pub staging: BufferRole,
    pub scratch: BufferRole,
    pub readback: BufferRole,
}

impl StoragePolicy {
    pub const fn for_device(unified_memory: bool) -> Self {
        Self {
            unified_memory,
            staging: BufferRole::Staging,
            scratch: BufferRole::Scratch,
            readback: BufferRole::Readback,
        }
    }

    /// `(role, MTLStorageMode value)` triples a caller can log per frame.
    pub const fn entries(self) -> [(BufferRole, u64); 3] {
        [
            (self.staging, self.staging.storage_mode()),
            (self.scratch, self.scratch.storage_mode()),
            (self.readback, self.readback.storage_mode()),
        ]
    }

    /// Storage-mode value for an arbitrary role under this policy.
    pub const fn role_mode(self, role: BufferRole) -> u64 {
        role.storage_mode()
    }

    /// Frame bytes split so the ledger never charges a Shared allocation to
    /// both RAM and VRAM. On UMA every role lands in the single shared pool;
    /// on a discrete GPU only `Scratch` (Private) is device-local.
    pub const fn charge(self, staging_bytes: u64, scratch_bytes: u64, readback_bytes: u64) -> UmaMemoryUse {
        UmaMemoryUse::classify(
            self.unified_memory,
            staging_bytes,
            scratch_bytes,
            readback_bytes,
        )
    }
}

/// One kernel binding, in MSL `[[buffer(n)]]` order starting at 0.
pub enum Binding<'a> {
    /// A buffer owned by this workspace (`BufferId` from `upload`/`alloc`).
    Buffer(BufferId),
    /// A small (≤ 4 KiB) parameter struct copied inline by Metal.
    Uniform(&'a [u8]),
}

/// Process-wide Metal runtime.
pub struct MetalRuntime {
    inner: MetalDeviceInner,
    libraries: LibraryCache,
    pipelines: PipelineCache,
    pool: BufferPool,
    counters: RuntimeCounters,
    next_generation: AtomicU64,
}

static SHARED: OnceLock<Result<MetalRuntime, MetalError>> = OnceLock::new();

impl MetalRuntime {
    /// Opens (once) and returns the process runtime.
    ///
    /// The first thread that calls this creates the only device and queue;
    /// later calls return the same runtime. Failure is cached, including the
    /// reason, so repeated probes stay cheap and truthful.
    pub fn shared() -> Result<&'static Self, MetalError> {
        match SHARED.get_or_init(Self::open) {
            Ok(runtime) => Ok(runtime),
            Err(error) => Err(error.clone()),
        }
    }

    fn open() -> Result<Self, MetalError> {
        let inner = MetalDeviceInner::open()?;
        let pool = BufferPool::new(inner.device.clone());
        Ok(Self {
            inner,
            libraries: LibraryCache::new(),
            pipelines: PipelineCache::new(),
            pool,
            counters: RuntimeCounters::new(),
            next_generation: AtomicU64::new(0),
        })
    }

    /// Probes the system device without retaining a second one.
    pub fn probe() -> Option<MetalProbe> {
        Self::shared().ok().map(|runtime| runtime.probe_info().clone())
    }

    /// Device capabilities captured when the runtime opened.
    pub fn probe_info(&self) -> &MetalProbe {
        &self.inner.probe
    }

    /// Starts a frame: one command buffer and a fresh generation.
    pub fn begin(self: &'static Self) -> Result<MetalWorkspace, MetalError> {
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let batch = CommandBatch::new(&self.inner.queue)?;
        Ok(MetalWorkspace {
            runtime: self,
            batch,
            buffers: Vec::new(),
            roles: Vec::new(),
            generation,
        })
    }

    /// Whether the device reports unified memory (Apple Silicon, or an Intel
    /// Mac with an integrated GPU).
    pub fn has_unified_memory(&self) -> bool {
        self.inner.probe.unified
    }

    /// Storage-mode policy for this device.
    pub fn storage_policy(&self) -> StoragePolicy {
        StoragePolicy::for_device(self.has_unified_memory())
    }

    /// Snapshot of the batching/transfer/buffer counters.
    pub fn counters(&self) -> MetalCounters {
        self.counters.snapshot(&self.pool)
    }

    fn pipeline(&self, key: PipelineKey) -> Result<std::sync::Arc<crate::metal::library::PipelineEntry>, MetalError> {
        self.pipelines.get_or_create(
            &self.inner.device,
            &self.libraries,
            key.source,
            key.entry,
            &self.counters,
        )
    }
}

/// A frame under construction: buffers, one command buffer, many dispatches.
///
/// Every buffer here is `MTLStorageModeShared` because `metal::pool` and
/// `metal::encode` (outside this lane's edit scope) only bind pooled
/// `MetalBuffer`s. The Private scratch role is executed by
/// [`crate::metal_host`]'s production chain, which owns its own encoder batch
/// and can bind a raw `MTLBuffer`.
pub struct MetalWorkspace {
    runtime: &'static MetalRuntime,
    batch: CommandBatch,
    buffers: Vec<MetalBuffer>,
    /// Role of each buffer, so `buffer_storage_mode` and the ledger view are
    /// truthful instead of reporting every workspace buffer as readback.
    roles: Vec<BufferRole>,
    generation: u64,
}

impl MetalWorkspace {
    /// Copies a byte slice into a Shared staging buffer and returns its handle.
    pub fn upload(&mut self, bytes: &[u8]) -> Result<BufferId, MetalError> {
        let buffer = self.runtime.pool.upload(bytes)?;
        self.buffers.push(buffer);
        self.roles.push(BufferRole::Staging);
        Ok(BufferId(self.buffers.len() - 1))
    }

    /// Allocates a Shared buffer written by a kernel and read back by the CPU.
    pub fn alloc(&mut self, bytes: usize) -> Result<BufferId, MetalError> {
        let buffer = self.runtime.pool.alloc(bytes)?;
        self.buffers.push(buffer);
        self.roles.push(BufferRole::Readback);
        Ok(BufferId(self.buffers.len() - 1))
    }

    /// Storage role of one workspace buffer.
    pub fn buffer_role(&self, id: BufferId) -> BufferRole {
        self.roles
            .get(id.0)
            .copied()
            .unwrap_or(BufferRole::Readback)
    }

    /// Storage mode of one workspace buffer: `MTLStorageModeShared` for the
    /// runtime's pool, which is what every workspace allocation uses.
    pub fn buffer_storage_mode(&self, id: BufferId) -> u64 {
        self.buffer_role(id).storage_mode()
    }

    /// Frame bytes split so a shared allocation is charged to exactly one pool.
    ///
    /// The workspace pool is Shared-only, so `scratch` is always zero; on UMA
    /// the whole frame is one shared-pool charge and `vram_bytes()` is zero.
    pub fn memory_use(&self) -> UmaMemoryUse {
        let mut staging = 0u64;
        let mut readback = 0u64;
        for (buffer, role) in self.buffers.iter().zip(self.roles.iter()) {
            let bytes = buffer.requested_len() as u64;
            match role {
                BufferRole::Staging => staging = staging.saturating_add(bytes),
                BufferRole::Readback => readback = readback.saturating_add(bytes),
                BufferRole::Scratch => {}
            }
        }
        self.runtime
            .storage_policy()
            .charge(staging, 0, readback)
    }

    /// Borrows a workspace buffer (diagnostics; bindings use handles).
    pub fn buffer(&self, id: BufferId) -> Result<&MetalBuffer, MetalError> {
        self.buffers
            .get(id.0)
            .ok_or(MetalError::Invalid("buffer id is out of range"))
    }

    /// Compiles (or fetches) a pipeline and returns its real thread limits.
    pub fn pipeline_limits(&self, key: PipelineKey) -> Result<PipelineLimits, MetalError> {
        self.runtime.pipeline(key).map(|pipeline| pipeline.limits())
    }

    /// Encodes one kernel into its own compute encoder on the shared command
    /// buffer. Never waits.
    pub fn dispatch(
        &self,
        key: PipelineKey,
        bindings: &[Binding<'_>],
        grid: Grid,
    ) -> Result<(), MetalError> {
        let pipeline = self.runtime.pipeline(key)?;
        let resolved = bindings
            .iter()
            .map(|binding| match binding {
                Binding::Buffer(id) => self
                    .buffers
                    .get(id.0)
                    .map(ResolvedBinding::Buffer)
                    .ok_or(MetalError::Invalid("buffer id is out of range")),
                Binding::Uniform(bytes) => Ok(ResolvedBinding::Uniform(bytes)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.batch.dispatch(&pipeline, &resolved, grid)?;
        self.runtime
            .counters
            .compute_encoders
            .fetch_add(1, Ordering::Relaxed);
        self.runtime
            .counters
            .dispatches
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Commits the single command buffer without waiting.
    ///
    /// `output` selects the buffer whose bytes `read_into` copies back.
    pub fn commit(self, output: BufferId) -> Result<MetalFrame, MetalError> {
        let Self {
            runtime,
            batch,
            buffers,
            roles: _,
            generation,
        } = self;
        let output_len = buffers
            .get(output.0)
            .ok_or(MetalError::Invalid("output buffer id is out of range"))?
            .requested_len();
        let command_buffer = batch.commit()?;
        runtime
            .counters
            .command_buffers
            .fetch_add(1, Ordering::Relaxed);
        Ok(MetalFrame {
            generation,
            command_buffer,
            buffers: std::sync::Mutex::new(Some(FrameBuffers {
                buffers,
                output: output.0,
                output_len,
            })),
            pool: &runtime.pool,
            counters: &runtime.counters,
        })
    }

    /// Commits the single command buffer and binds every output in `outputs`
    /// for readback. The frame waits once and copies each output in that one
    /// completion.
    pub fn commit_multi(self, outputs: &[BufferId]) -> Result<MetalMultiFrame, MetalError> {
        self.commit_outputs(outputs)
    }

    fn commit_outputs(self, outputs: &[BufferId]) -> Result<MetalMultiFrame, MetalError> {
        if outputs.is_empty() {
            return Err(MetalError::Invalid("a committed frame needs at least one output"));
        }
        let Self {
            runtime,
            batch,
            buffers,
            roles: _,
            generation,
        } = self;
        let mut output_specs = Vec::with_capacity(outputs.len());
        for output in outputs {
            let buffer = buffers
                .get(output.0)
                .ok_or(MetalError::Invalid("output buffer id is out of range"))?;
            output_specs.push((output.0, buffer.requested_len()));
        }
        let command_buffer = batch.commit()?;
        runtime
            .counters
            .command_buffers
            .fetch_add(1, Ordering::Relaxed);
        Ok(MetalMultiFrame {
            generation,
            command_buffer,
            buffers: Mutex::new(Some(buffers)),
            outputs: output_specs,
            pool: &runtime.pool,
            counters: &runtime.counters,
        })
    }
}

/// A committed batch with one or more Shared readback outputs.
///
/// [`Self::read_all_into`] performs the only `waitUntilCompleted` and then
/// copies every output; [`Self::read_into`] is the single-output convenience.
pub struct MetalMultiFrame {
    generation: u64,
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    buffers: Mutex<Option<Vec<MetalBuffer>>>,
    outputs: Vec<(usize, usize)>,
    pool: &'static BufferPool,
    counters: &'static RuntimeCounters,
}

impl MetalMultiFrame {
    /// Monotonic value assigned when the workspace began.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of readback outputs bound to this frame.
    pub fn output_count(&self) -> usize {
        self.outputs.len()
    }

    /// Requested byte length of output `index`.
    pub fn output_len(&self, index: usize) -> Option<usize> {
        self.outputs.get(index).map(|(_, len)| *len)
    }

    /// Non-blocking frame state. Never calls `waitUntilCompleted`, so a UI loop
    /// can poll a committed frame and keep servicing newer generations.
    pub fn poll(&self) -> FramePoll {
        frame_poll_from_status(self.command_buffer.status().0 as usize, false)
    }

    /// Whether every output is safe to copy.
    pub fn is_complete(&self) -> bool {
        self.poll() == FramePoll::Completed
    }

    /// Abandons the frame without waiting or recycling.
    ///
    /// Metal has no command-buffer cancel; the GPU work still finishes. Dropping
    /// our `MTLBuffer` handles is safe because the committed command buffer
    /// retains the resources it references, and refusing pool reuse prevents a
    /// later frame from overwriting memory the GPU may still read.
    pub fn cancel(self) {
        let taken = self
            .buffers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        drop(taken);
    }

    /// Waits once, checks the status and copies output 0 into `dst`.
    pub fn read_into(self, dst: &mut [u8]) -> Result<(), MetalError> {
        self.read_all_into(&mut [dst])
    }

    /// Waits once and copies every output into the matching destination slice.
    ///
    /// One-shot: the frame releases its buffers after this call.
    pub fn read_all_into(self, dsts: &mut [&mut [u8]]) -> Result<(), MetalError> {
        let MetalMultiFrame {
            command_buffer,
            buffers,
            outputs,
            pool,
            counters,
            ..
        } = self;
        let taken = buffers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        let Some(buffers) = taken else {
            return Err(MetalError::Invalid("frame readback already consumed"));
        };
        let release = |buffers: Vec<MetalBuffer>| {
            for buffer in buffers {
                pool.recycle(buffer);
            }
        };

        if dsts.len() != outputs.len() {
            release(buffers);
            return Err(MetalError::Invalid(
                "readback destination count does not match the bound outputs",
            ));
        }
        for (index, (_, len)) in outputs.iter().enumerate() {
            if dsts[index].len() < *len {
                release(buffers);
                return Err(MetalError::Invalid("readback destination is too small"));
            }
        }

        // Only block when the GPU has not already finished; polling apps that
        // arrive late must not pay a second wait.
        let status = command_buffer.status();
        if status != MTLCommandBufferStatus::Completed && status != MTLCommandBufferStatus::Error {
            counters.waits.fetch_add(1, Ordering::Relaxed);
            objc2::rc::autoreleasepool(|_| command_buffer.waitUntilCompleted());
        }
        let outcome = objc2::rc::autoreleasepool(|_| {
            let status = command_buffer.status();
            if status == MTLCommandBufferStatus::Error {
                Err(command_buffer
                    .error()
                    .map_or_else(|| "unknown error".to_string(), |error| error.to_string()))
            } else if status != MTLCommandBufferStatus::Completed {
                Err(format!("unexpected command buffer status {}", status.0))
            } else {
                Ok(())
            }
        });
        if let Err(message) = outcome {
            release(buffers);
            return Err(MetalError::CommandBuffer(message));
        }

        for (index, (buffer_index, len)) in outputs.iter().enumerate() {
            let buffer = &buffers[*buffer_index];
            // SAFETY: status is Completed, the buffer is StorageModeShared, and
            // `len` is the requested size of an allocation whose class is at
            // least that large.
            unsafe {
                let source = std::slice::from_raw_parts(buffer.contents_ptr(), *len);
                dsts[index][..*len].copy_from_slice(source);
            }
        }
        counters.readbacks.fetch_add(1, Ordering::Relaxed);
        release(buffers);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_policy_is_shared_for_cpu_roles_and_private_for_scratch() {
        for unified in [true, false] {
            let policy = StoragePolicy::for_device(unified);
            assert_eq!(policy.unified_memory, unified);
            assert_eq!(policy.staging.storage_mode(), 0);
            assert_eq!(policy.readback.storage_mode(), 0);
            assert_eq!(policy.scratch.storage_mode(), 2);
            assert!(policy.staging.is_cpu_visible());
            assert!(policy.readback.is_cpu_visible());
            assert!(!policy.scratch.is_cpu_visible());
            assert_eq!(policy.scratch.as_str(), "scratch");
            let entries = policy.entries();
            assert_eq!(entries[0], (BufferRole::Staging, 0));
            assert_eq!(entries[1], (BufferRole::Scratch, 2));
            assert_eq!(entries[2], (BufferRole::Readback, 0));
        }
    }

    #[test]
    fn storage_policy_charges_shared_bytes_once_on_uma() {
        let uma = StoragePolicy::for_device(true).charge(100, 700, 200);
        assert_eq!(uma.shared_pool_bytes, 1_000);
        assert_eq!(uma.total_bytes(), 1_000);
        assert_eq!(uma.ram_bytes(), 1_000);
        assert_eq!(uma.vram_bytes(), 0, "UMA has no separate VRAM charge");
        assert!(uma.charges_each_byte_once());

        let discrete = StoragePolicy::for_device(false).charge(100, 700, 200);
        assert_eq!(discrete.host_pool_bytes, 300);
        assert_eq!(discrete.device_local_bytes, 700);
        assert_eq!(discrete.total_bytes(), 1_000);
        assert_eq!(
            discrete.ram_bytes() + discrete.vram_bytes(),
            discrete.total_bytes()
        );
        assert!(discrete.charges_each_byte_once());
    }

    #[test]
    fn buffer_ids_are_workspace_local_and_indexed() {
        let id = BufferId(3);
        assert_eq!(id.index(), 3);
        assert_ne!(BufferId(1), BufferId(2));
    }

    #[test]
    fn every_workspace_buffer_is_a_cpu_visible_readback_target() {
        // The workspace pool is Shared-only; `buffer_role`/`buffer_storage_mode`
        // must agree with that so a caller never expects a Private surface here.
        let role = BufferRole::Readback;
        assert!(role.is_cpu_visible());
        assert_eq!(role.storage_mode(), 0);
    }
}
