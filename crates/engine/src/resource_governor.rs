//! Unified resource ledger and dynamic budget controller.
//!
//! This module is the engine-side enforcement half of the AAPE contracts:
//! [`ResourceLedger`] tracks reserved/admitted/allocated bytes and slots for
//! every bounded resource, and [`DynamicBudgetController`] turns the original
//! fixed thresholds into an adjustable, hard-bound policy that Dot (the
//! AutoTune profile) may retune at runtime.
//!
//! The module is deliberately `std`-only so it can be wired into the engine
//! crate without new dependencies.
//!
//! Two further contracts live here:
//!
//! * **Device resource identity (A04).** [`DeviceId`], [`ContextId`] and
//!   [`Generation`] are carried by every [`Buffer`], [`Texture`] and
//!   [`Tensor`]. [`DeviceDomain`] validates a handle against the live
//!   backend/device/context/generation before it may be used, so a handle
//!   from another backend instance (or from before a device reset) is
//!   rejected instead of silently aliasing memory.
//! * **Memory topology and pressure (A05).** [`MemoryTopology`] separates a
//!   unified shared pool from discrete device VRAM; [`MemoryPressure`] grades
//!   occupancy as Normal / Elevated / Critical; [`ResourceLedger::reclaim`]
//!   drives registered [`ReclaimTarget`] callbacks (cache/pool owners) and
//!   asks [`LeaseReclaimer`]s to drop evictable leases. [`QueueGate`] receives
//!   admission-limit signals for the GPU in-flight, decode and export queues.
//!
//! Hard safety rules (enforced everywhere, never adjustable by policy):
//!
//! 1. No arithmetic path may overflow: all accounting uses checked adds, and
//!    release/evict subtract saturating so a double release cannot wrap.
//! 2. Every budget component has a nonzero minimum floor; a dynamic update
//!    that would push a component below its floor is clamped to the floor.
//! 3. On UMA devices CPU and GPU byte accounts draw from one shared pool; free
//!    space is never double-counted, and the pool is the smaller of the
//!    declared hardware size and the live limit sum.
//! 4. Shrinking a budget never evicts leases held by in-flight tasks; eviction
//!    only takes evictable, unleased bytes. A lease is released only by its
//!    owning ticket or by an opt-in [`LeaseReclaimer`] under Critical pressure.
//! 5. Every accepted budget change bumps a monotonic generation that the
//!    ledger enforces ([`ResourceLedger::generation`]), so a task can tell
//!    whether the policy it planned against is still current.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use aurora_performance_contracts::{
    AppLifecycle, CacheHitRates, Confidence, ElapsedTime, InteractionLatency, MeasuredValue,
    PressureMemory, QueuePressure, RuntimePressureSnapshot, TelemetryStamp, ThermalPowerState,
    Utilization, CONTRACT_VERSION,
};

// ---------------------------------------------------------------------------
// Resource identities and ledger state
// ---------------------------------------------------------------------------

/// Every bounded resource the runtime accounts for.
///
/// The byte-backed caches come first, then slot-based admissions. The order is
/// also the eviction preference order used by [`ResourceLedger::evict`]:
/// background/prefetch-adjacent caches before working-set memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ResourceId {
    /// Decoded source cache.
    SourceCache,
    /// Preview cache.
    PreviewCache,
    /// Cross-image tile cache.
    TileCache,
    /// Portrait intermediate cache.
    PortraitCache,
    /// Model / session cache.
    ModelCache,
    /// Tensor scratch arena.
    TensorArena,
    /// GPU buffer pool.
    GpuBufferPool,
    /// GPU texture pool.
    GpuTexturePool,
    /// CPU worker slots.
    CpuWorkers,
    /// GPU in-flight dispatch slots.
    GpuInFlight,
    /// Decode admission slots.
    DecodeAdmission,
    /// Export admission slots.
    ExportAdmission,
    /// Background prefetch account.
    BackgroundPrefetch,
}

impl ResourceId {
    /// Whether this resource is counted in bytes (`true`) or slots (`false`).
    pub const fn is_byte_account(self) -> bool {
        !matches!(
            self,
            Self::CpuWorkers | Self::GpuInFlight | Self::DecodeAdmission | Self::ExportAdmission
        )
    }

    /// Whether entries in this account may be evicted when over budget.
    ///
    /// The working-set tensor arena and in-flight GPU accounts are not
    /// evictable: their bytes are either leased by live tasks or must be
    /// cancelled explicitly. The GPU buffer/texture pools *are* evictable —
    /// idle pooled allocations can be dropped and re-created on demand — so
    /// VRAM pressure can be relieved without touching live work.
    pub const fn is_evictable(self) -> bool {
        matches!(
            self,
            Self::SourceCache
                | Self::PreviewCache
                | Self::TileCache
                | Self::PortraitCache
                | Self::ModelCache
                | Self::GpuBufferPool
                | Self::GpuTexturePool
                | Self::BackgroundPrefetch
        )
    }

    /// Whether the account draws from device-local VRAM (discrete GPUs) rather
    /// than host memory.
    ///
    /// Only the GPU buffer and texture pools are VRAM-resident. On a unified
    /// memory machine these same accounts are served by the shared pool; see
    /// [`MemoryTopology::pool_of`].
    pub const fn is_device_local(self) -> bool {
        matches!(self, Self::GpuBufferPool | Self::GpuTexturePool)
    }

    /// Whether the account participates in the UMA shared pool rather than a
    /// device-local pool.
    pub const fn is_shared_pool_account(self) -> bool {
        !self.is_device_local()
    }

    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SourceCache => "source_cache",
            Self::PreviewCache => "preview_cache",
            Self::TileCache => "tile_cache",
            Self::PortraitCache => "portrait_cache",
            Self::ModelCache => "model_cache",
            Self::TensorArena => "tensor_arena",
            Self::GpuBufferPool => "gpu_buffer_pool",
            Self::GpuTexturePool => "gpu_texture_pool",
            Self::CpuWorkers => "cpu_workers",
            Self::GpuInFlight => "gpu_in_flight",
            Self::DecodeAdmission => "decode_admission",
            Self::ExportAdmission => "export_admission",
            Self::BackgroundPrefetch => "background_prefetch",
        }
    }
}

// ---------------------------------------------------------------------------
// Device, context and generation identity (A04)
// ---------------------------------------------------------------------------

/// Opaque process-local identifier for one backend device instance.
///
/// Zero is [`DeviceId::UNASSIGNED`]; real backends start numbering at one.
/// The value is only meaningful together with a [`BackendKind`]: backend A's
/// device 1 and backend B's device 1 are different physical devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceId(u64);

impl DeviceId {
    /// Placeholder used before a backend has selected a device.
    pub const UNASSIGNED: Self = Self(0);

    /// Wrap a raw backend device index.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Raw backend device index.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for DeviceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "device#{}", self.0)
    }
}

/// Identifier for one device context (a Vulkan `VkDevice`, D3D12 device,
/// Metal command-queue family, CUDA primary context, ...).
///
/// A context may be destroyed and recreated on the same physical device; the
/// device id alone therefore cannot prove that a handle is still valid. That
/// is what [`Generation`] is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContextId(u64);

impl ContextId {
    /// Placeholder used before a backend has created a context.
    pub const UNASSIGNED: Self = Self(0);

    /// Wrap a raw backend context index.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Raw backend context index.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for ContextId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "context#{}", self.0)
    }
}

/// Monotonic generation of a device/context lifetime.
///
/// Every successful device or context recreation bumps the generation. Any
/// handle stamped with an older generation is stale, even when the backend
/// reuses the same numeric [`DeviceId`] and [`ContextId`]. Generations never
/// wrap: an exhausted generation is a hard error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Generation(u64);

impl Generation {
    /// Generation of a freshly created device/context.
    pub const INITIAL: Self = Self(1);

    /// Wrap a raw generation counter (for deserialized backend state).
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Raw counter value.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Next generation, or an error at `u64::MAX`.
    pub fn bump(self) -> Result<Self, OwnershipError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(OwnershipError::GenerationOverflow)
    }
}

impl std::fmt::Display for Generation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "generation#{}", self.0)
    }
}

/// Backend that owns a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// CPU reference path.
    Cpu,
    /// Direct3D 12.
    D3d12,
    /// Vulkan.
    Vulkan,
    /// Apple Metal.
    Metal,
    /// NVIDIA CUDA.
    Cuda,
}

impl BackendKind {
    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::D3d12 => "d3d12",
            Self::Vulkan => "vulkan",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
        }
    }
}

/// Kind of device object a handle refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    /// Linear device buffer.
    Buffer,
    /// 2D device texture.
    Texture,
    /// Device tensor.
    Tensor,
}

impl ResourceKind {
    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Buffer => "buffer",
            Self::Texture => "texture",
            Self::Tensor => "tensor",
        }
    }
}

/// Why a device handle could not be validated against the live domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnershipError {
    /// The handle belongs to a different backend implementation.
    BackendMismatch {
        /// Backend that owns the domain.
        expected: BackendKind,
        /// Backend the handle was created on.
        found: BackendKind,
    },
    /// The handle belongs to a different physical device.
    DeviceMismatch {
        /// Device that owns the domain.
        expected: DeviceId,
        /// Device the handle was created on.
        found: DeviceId,
    },
    /// The handle belongs to a different context of the same device.
    ContextMismatch {
        /// Context that owns the domain.
        expected: ContextId,
        /// Context the handle was created in.
        found: ContextId,
    },
    /// The handle predates the current device/context generation.
    StaleGeneration {
        /// Current generation.
        expected: Generation,
        /// Generation the handle was created in.
        found: Generation,
    },
    /// The handle is not the kind of object the caller needs.
    KindMismatch {
        /// Kind required by the caller.
        expected: ResourceKind,
        /// Kind the handle actually is.
        found: ResourceKind,
    },
    /// The object's byte size overflowed `u64`.
    SizeOverflow {
        /// Kind of object whose size overflowed.
        kind: ResourceKind,
    },
    /// The generation counter cannot be advanced further.
    GenerationOverflow,
}

impl std::fmt::Display for OwnershipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BackendMismatch { expected, found } => write!(
                f,
                "device handle from backend {} used on backend {}",
                found.as_str(),
                expected.as_str()
            ),
            Self::DeviceMismatch { expected, found } => {
                write!(f, "device handle from {found} used on {expected}")
            }
            Self::ContextMismatch { expected, found } => {
                write!(f, "device handle from {found} used on {expected}")
            }
            Self::StaleGeneration { expected, found } => {
                write!(f, "stale device handle: {found} used on {expected}")
            }
            Self::KindMismatch { expected, found } => write!(
                f,
                "device handle kind mismatch: expected {}, found {}",
                expected.as_str(),
                found.as_str()
            ),
            Self::SizeOverflow { kind } => {
                write!(f, "{} byte size overflows u64", kind.as_str())
            }
            Self::GenerationOverflow => write!(f, "device generation counter exhausted"),
        }
    }
}

impl std::error::Error for OwnershipError {}

/// The identity a device object is stamped with at creation.
///
/// [`DeviceIdentity::validate`] is the single ownership gate: it compares
/// backend, device, context and generation in that order, so the most
/// fundamental mismatch is reported first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceIdentity {
    /// Backend implementation (Vulkan, D3D12, Metal, CUDA, CPU).
    pub backend: BackendKind,
    /// Physical device.
    pub device: DeviceId,
    /// Device context.
    pub context: ContextId,
    /// Device/context lifetime generation.
    pub generation: Generation,
}

impl DeviceIdentity {
    /// Build an identity from its parts.
    pub const fn new(
        backend: BackendKind,
        device: DeviceId,
        context: ContextId,
        generation: Generation,
    ) -> Self {
        Self {
            backend,
            device,
            context,
            generation,
        }
    }

    /// Whether two identities name the same device instance, ignoring
    /// generation. Used to tell "same device, old lifetime" (recoverable by
    /// re-uploading) from "different device" (never interchangeable).
    pub fn same_instance(&self, other: &Self) -> bool {
        self.backend == other.backend
            && self.device == other.device
            && self.context == other.context
    }

    /// Advance to the next generation, invalidating every existing handle.
    pub fn advance_generation(&mut self) -> Result<Generation, OwnershipError> {
        self.generation = self.generation.bump()?;
        Ok(self.generation)
    }

    /// Validate a handle stamped with `object` against this live identity.
    pub fn validate(&self, object: &DeviceIdentity) -> Result<(), OwnershipError> {
        if object.backend != self.backend {
            return Err(OwnershipError::BackendMismatch {
                expected: self.backend,
                found: object.backend,
            });
        }
        if object.device != self.device {
            return Err(OwnershipError::DeviceMismatch {
                expected: self.device,
                found: object.device,
            });
        }
        if object.context != self.context {
            return Err(OwnershipError::ContextMismatch {
                expected: self.context,
                found: object.context,
            });
        }
        if object.generation != self.generation {
            return Err(OwnershipError::StaleGeneration {
                expected: self.generation,
                found: object.generation,
            });
        }
        Ok(())
    }
}

/// Common interface implemented by [`Buffer`], [`Texture`] and [`Tensor`].
pub trait DeviceObject {
    /// What kind of object this is.
    fn kind(&self) -> ResourceKind;

    /// Identity stamped at creation.
    fn device_identity(&self) -> DeviceIdentity;

    /// Byte size, or [`OwnershipError::SizeOverflow`].
    fn size_bytes(&self) -> Result<u64, OwnershipError>;
}

/// Linear device buffer with an ownership identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Buffer {
    identity: DeviceIdentity,
    size_bytes: u64,
}

impl Buffer {
    /// Create a buffer of `size_bytes` on `identity`.
    pub const fn new(identity: DeviceIdentity, size_bytes: u64) -> Self {
        Self {
            identity,
            size_bytes,
        }
    }

    /// Identity stamped at creation.
    pub const fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    /// Size in bytes. A buffer is created with a fixed `u64` size, so this
    /// cannot overflow.
    pub const fn byte_size(&self) -> Result<u64, OwnershipError> {
        Ok(self.size_bytes)
    }

    /// Validate this buffer against the live identity.
    pub fn check(&self, live: &DeviceIdentity) -> Result<(), OwnershipError> {
        live.validate(&self.identity)
    }
}

impl DeviceObject for Buffer {
    fn kind(&self) -> ResourceKind {
        ResourceKind::Buffer
    }

    fn device_identity(&self) -> DeviceIdentity {
        self.identity
    }

    fn size_bytes(&self) -> Result<u64, OwnershipError> {
        self.byte_size()
    }
}

/// 2D device texture with an ownership identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Texture {
    identity: DeviceIdentity,
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
}

impl Texture {
    /// Create a `width` x `height` texture with `bytes_per_pixel` storage.
    pub const fn new(
        identity: DeviceIdentity,
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
    ) -> Self {
        Self {
            identity,
            width,
            height,
            bytes_per_pixel,
        }
    }

    /// Identity stamped at creation.
    pub const fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    /// Width in texels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height in texels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Validate this texture against the live identity.
    pub fn check(&self, live: &DeviceIdentity) -> Result<(), OwnershipError> {
        live.validate(&self.identity)
    }

    /// Size in bytes, checked.
    pub fn byte_size(&self) -> Result<u64, OwnershipError> {
        let pixels = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .ok_or(OwnershipError::SizeOverflow {
                kind: ResourceKind::Texture,
            })?;
        pixels
            .checked_mul(u64::from(self.bytes_per_pixel))
            .ok_or(OwnershipError::SizeOverflow {
                kind: ResourceKind::Texture,
            })
    }
}

impl DeviceObject for Texture {
    fn kind(&self) -> ResourceKind {
        ResourceKind::Texture
    }

    fn device_identity(&self) -> DeviceIdentity {
        self.identity
    }

    fn size_bytes(&self) -> Result<u64, OwnershipError> {
        self.byte_size()
    }
}

/// Device tensor with an ownership identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tensor {
    identity: DeviceIdentity,
    elements: u64,
    element_bytes: u32,
}

impl Tensor {
    /// Create a tensor of `elements` elements of `element_bytes` each.
    pub const fn new(identity: DeviceIdentity, elements: u64, element_bytes: u32) -> Self {
        Self {
            identity,
            elements,
            element_bytes,
        }
    }

    /// Identity stamped at creation.
    pub const fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    /// Number of elements.
    pub const fn elements(&self) -> u64 {
        self.elements
    }

    /// Validate this tensor against the live identity.
    pub fn check(&self, live: &DeviceIdentity) -> Result<(), OwnershipError> {
        live.validate(&self.identity)
    }

    /// Size in bytes, checked.
    pub fn byte_size(&self) -> Result<u64, OwnershipError> {
        self.elements
            .checked_mul(u64::from(self.element_bytes))
            .ok_or(OwnershipError::SizeOverflow {
                kind: ResourceKind::Tensor,
            })
    }
}

impl DeviceObject for Tensor {
    fn kind(&self) -> ResourceKind {
        ResourceKind::Tensor
    }

    fn device_identity(&self) -> DeviceIdentity {
        self.identity
    }

    fn size_bytes(&self) -> Result<u64, OwnershipError> {
        self.byte_size()
    }
}

/// The host-side authority for one live device instance.
///
/// Every handle that crosses a queue or pool boundary is validated here
/// before use. Recreating the device/context bumps the generation, which
/// invalidates all handles created under the previous lifetime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceDomain {
    identity: DeviceIdentity,
}

impl DeviceDomain {
    /// Create a domain for a freshly created device/context.
    pub const fn new(identity: DeviceIdentity) -> Self {
        Self { identity }
    }

    /// Current live identity.
    pub const fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    /// Bump the generation after the device or context was recreated.
    pub fn recreate_context(&mut self) -> Result<Generation, OwnershipError> {
        self.identity.advance_generation()
    }

    /// Validate any device object against this domain.
    pub fn validate_object<O: DeviceObject>(&self, object: &O) -> Result<(), OwnershipError> {
        // Size is checked first: a handle whose dimensions overflow cannot be
        // turned into a copy length even if its identity happens to match.
        object.size_bytes()?;
        self.identity.validate(&object.device_identity())
    }

    /// Validate a buffer against this domain.
    pub fn check_buffer(&self, buffer: &Buffer) -> Result<(), OwnershipError> {
        self.validate_object(buffer)
    }

    /// Validate a texture against this domain.
    pub fn check_texture(&self, texture: &Texture) -> Result<(), OwnershipError> {
        self.validate_object(texture)
    }

    /// Validate a tensor against this domain.
    pub fn check_tensor(&self, tensor: &Tensor) -> Result<(), OwnershipError> {
        self.validate_object(tensor)
    }
}

/// Why a reserve/admit request was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The account is over budget and cannot admit more right now.
    BudgetExhausted {
        /// Resource that was full.
        resource: ResourceId,
        /// Bytes (or slots) requested.
        requested: u64,
        /// Bytes (or slots) still free.
        available: u64,
    },
    /// The request would overflow the account's counter.
    Overflow {
        /// Resource whose accounting overflowed.
        resource: ResourceId,
    },
    /// The shared UMA pool is exhausted across all its accounts.
    SharedPoolExhausted {
        /// Bytes requested.
        requested: u64,
        /// Bytes free in the whole shared pool.
        available: u64,
    },
    /// The request is not internally consistent (zero size, unknown task).
    Invalid {
        /// Human-readable detail.
        detail: String,
    },
    /// The process-wide export in-flight byte budget is exhausted.
    ///
    /// Export working set is admitted by [`EngineGovernor`] alongside the
    /// [`ResourceId::ExportAdmission`] slot; it is not one of the cache byte
    /// accounts, because an export's source/developed/encoded planes are
    /// working memory rather than cache residency.
    ExportBytesExhausted {
        /// Bytes requested.
        requested: u64,
        /// Bytes still free in the export byte budget.
        available: u64,
    },
}

impl Refusal {
    /// Short stable identifier for telemetry.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::BudgetExhausted { .. } => "budget_exhausted",
            Self::Overflow { .. } => "overflow",
            Self::SharedPoolExhausted { .. } => "shared_pool_exhausted",
            Self::Invalid { .. } => "invalid",
            Self::ExportBytesExhausted { .. } => "export_bytes_exhausted",
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BudgetExhausted {
                resource,
                requested,
                available,
            } => write!(
                f,
                "budget exhausted on {resource:?}: requested {requested}, available {available}"
            ),
            Self::Overflow { resource } => write!(f, "overflow accounting {resource:?}"),
            Self::SharedPoolExhausted {
                requested,
                available,
            } => write!(
                f,
                "UMA shared pool exhausted: requested {requested}, available {available}"
            ),
            Self::Invalid { detail } => write!(f, "invalid request: {detail}"),
            Self::ExportBytesExhausted {
                requested,
                available,
            } => write!(
                f,
                "export byte budget exhausted: requested {requested}, available {available}"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

/// One admission ticket. Held (or dropped) by the task that owns the grant.
///
/// Dropping a ticket does **not** release the grant — the task must call
/// [`ResourceLedger::release`] explicitly so a failed task cannot be
/// silently forgotten. `ticket_id` is unique per ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GrantTicket {
    id: u64,
    task_id: u64,
}

impl GrantTicket {
    /// Ledger-unique ticket id.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Owning task id.
    pub const fn task_id(&self) -> u64 {
        self.task_id
    }
}

/// What one grant holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrantAmount {
    /// Resource account.
    pub resource: ResourceId,
    /// Bytes or slots granted.
    pub amount: u64,
}

/// Grant state within its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrantState {
    /// Reserved, task not yet admitted.
    Reserved,
    /// Task admitted, allocation active.
    Active,
    /// Released; kept one generation for diagnostics.
    Released,
}

/// A live grant record.
///
/// `task_id` is stored on the grant itself, not recovered from the ticket, so
/// [`ResourceLedger::release_task`] can find a failed task's grants without
/// trusting a caller-supplied ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grant {
    amount: GrantAmount,
    state: GrantState,
    task_id: u64,
}

// ---------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------

/// Hard floor and soft ceiling for one resource account.
///
/// Floors are the hard safety boundary: no dynamic update, no Dot profile and
/// no pressure reaction may push a component below its floor. Ceilings are the
/// conservative startup defaults; they may be raised by policy up to
/// [`DynamicLimits::absolute_ceiling`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccountBounds {
    /// Never go below this (slots, or bytes where noted).
    pub floor: u64,
    /// Conservative startup default (the original fixed threshold).
    pub default: u64,
}

/// Conservative startup defaults — the original fixed thresholds — plus the
/// absolute ceilings they may be raised to.
///
/// Defaults mirror the pre-Dot behavior: Draft 1280 px, Final 8192 px,
/// Source Cache 1.5 GiB, GPU pool 2560 MiB, CPU model cache 512 MiB,
/// CPU MatMul 8 threads, and modest fixed admission concurrency.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicLimits {
    /// Absolute maximum any byte account may reach.
    pub absolute_ceiling_bytes: u64,
    /// Per-account floor/default pairs.
    pub bounds: HashMap<ResourceId, AccountBounds>,
    /// Draft preview width in pixels (default 1280).
    pub draft_preview_px: AccountBounds,
    /// Final export width in pixels (default 8192).
    pub final_render_px: AccountBounds,
}

impl DynamicLimits {
    /// The original fixed thresholds as floors/defaults.
    pub fn conservative_defaults() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let mut bounds = HashMap::new();
        bounds.insert(
            ResourceId::SourceCache,
            AccountBounds {
                floor: 256 * MIB,
                default: (3 * GIB) / 2,
            },
        );
        bounds.insert(
            ResourceId::PreviewCache,
            AccountBounds {
                floor: 64 * MIB,
                default: 512 * MIB,
            },
        );
        bounds.insert(
            ResourceId::TileCache,
            AccountBounds {
                floor: 64 * MIB,
                default: 768 * MIB,
            },
        );
        bounds.insert(
            ResourceId::PortraitCache,
            AccountBounds {
                floor: 64 * MIB,
                default: 512 * MIB,
            },
        );
        bounds.insert(
            ResourceId::ModelCache,
            AccountBounds {
                floor: 128 * MIB,
                default: 512 * MIB,
            },
        );
        bounds.insert(
            ResourceId::TensorArena,
            AccountBounds {
                floor: 64 * MIB,
                default: 512 * MIB,
            },
        );
        bounds.insert(
            ResourceId::GpuBufferPool,
            AccountBounds {
                floor: 256 * MIB,
                default: 2560 * MIB,
            },
        );
        bounds.insert(
            ResourceId::GpuTexturePool,
            AccountBounds {
                floor: 128 * MIB,
                default: 512 * MIB,
            },
        );
        bounds.insert(
            ResourceId::CpuWorkers,
            AccountBounds {
                floor: 1,
                default: 8,
            },
        );
        bounds.insert(
            ResourceId::GpuInFlight,
            AccountBounds {
                floor: 1,
                default: 2,
            },
        );
        bounds.insert(
            ResourceId::DecodeAdmission,
            AccountBounds {
                floor: 1,
                default: 2,
            },
        );
        bounds.insert(
            ResourceId::ExportAdmission,
            AccountBounds {
                floor: 1,
                default: 1,
            },
        );
        bounds.insert(
            ResourceId::BackgroundPrefetch,
            AccountBounds {
                floor: 0,
                default: 128 * MIB,
            },
        );
        Self {
            absolute_ceiling_bytes: 64 * 1024 * 1024 * 1024,
            bounds,
            draft_preview_px: AccountBounds {
                floor: 640,
                default: 1280,
            },
            final_render_px: AccountBounds {
                floor: 2048,
                default: 8192,
            },
        }
    }

    /// Effective limit for one account after applying a target, clamped into
    /// `[floor, ceiling]`.
    ///
    /// The ceiling is the absolute byte ceiling, raised to the account's
    /// startup default if that default is itself above the absolute ceiling
    /// (so a deliberately large default is never silently reduced). Clamping
    /// is not an error; the caller records the adjustment in
    /// [`LimitChange`].
    fn clamp_account(&self, resource: ResourceId, target: u64) -> Result<u64, GovernorError> {
        let bounds = self
            .bounds
            .get(&resource)
            .ok_or(GovernorError::UnknownResource(resource))?;
        let ceiling = self.absolute_ceiling_bytes.max(bounds.default);
        Ok(target.clamp(bounds.floor, ceiling))
    }
}

/// Controller-level failure that is not a per-request refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GovernorError {
    /// A resource id was not covered by the limits table.
    UnknownResource(ResourceId),
    /// Arithmetic overflow while summing budgets or usage.
    Overflow {
        /// What overflowed.
        what: &'static str,
    },
    /// An account's floor would exceed its ceiling, or a floor is above the
    /// absolute ceiling; the update was rejected and the previous bounds kept.
    InconsistentBounds {
        /// Resource with the bad bounds.
        resource: ResourceId,
    },
    /// The requested memory topology has a different pool kind (unified vs
    /// discrete) from the live one. Live grants were admitted against the old
    /// pool semantics and cannot be reinterpreted.
    TopologyMismatch,
    /// A Dot proposal was built against a budget generation that is no longer
    /// live. Replaying it would move limits that other tasks already planned
    /// against, so it is refused; Dot must re-read the current generation.
    StaleProposal {
        /// Generation the proposal was based on.
        based_on: u64,
        /// Generation actually live.
        current: u64,
    },
    /// A budget proposal did not carry verified evidence, or was marked
    /// invalid/expired. Dot may suggest, but the engine only applies a policy
    /// it can prove is still valid.
    UnverifiedProposal {
        /// Verification state the proposal declared.
        status: PolicyStatus,
    },
}

impl std::fmt::Display for GovernorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownResource(resource) => write!(f, "unknown resource {resource:?}"),
            Self::Overflow { what } => write!(f, "overflow computing {what}"),
            Self::InconsistentBounds { resource } => {
                write!(f, "inconsistent bounds for {resource:?}")
            }
            Self::TopologyMismatch => {
                write!(f, "memory topology kind cannot change while a ledger is live")
            }
            Self::StaleProposal { based_on, current } => write!(
                f,
                "budget proposal is stale: based on generation {based_on}, live {current}"
            ),
            Self::UnverifiedProposal { status } => write!(
                f,
                "budget proposal is not executable: policy status {}",
                status.as_str()
            ),
        }
    }
}

impl std::error::Error for GovernorError {}

/// The controller's live budget: one limit per account, plus render widths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveBudget {
    /// Effective limit per account (bytes or slots).
    pub limits: HashMap<ResourceId, u64>,
    /// Effective draft preview width in pixels.
    pub draft_preview_px: u64,
    /// Effective final render width in pixels.
    pub final_render_px: u64,
    /// Monotonic budget generation, incremented on every accepted change.
    pub generation: u64,
}

impl LiveBudget {
    /// Effective limit for one account; `0` when unknown (deny all).
    pub fn limit(&self, resource: ResourceId) -> u64 {
        self.limits.get(&resource).copied().unwrap_or(0)
    }

    /// Freeze the parts of this budget a task needs for its whole lifetime.
    ///
    /// A task takes one of these when it starts. Later budget generations do
    /// not change it, so a task never has its render width or scratch budget
    /// moved underneath it mid-flight; the live budget's *headroom* still
    /// applies to new admissions.
    pub fn snapshot_for_task(&self, task_id: u64) -> ActiveTaskSnapshot {
        ActiveTaskSnapshot {
            task_id,
            generation: self.generation,
            draft_preview_px: self.draft_preview_px,
            final_render_px: self.final_render_px,
            limits: self.limits.clone(),
        }
    }
}

/// The budget configuration one task planned against, frozen at start.
///
/// This is the task's own copy; it is intentionally not kept in sync with the
/// live budget. Compare [`ActiveTaskSnapshot::generation`] with
/// [`DynamicBudgetController::generation`] to learn whether the policy has
/// moved since the task started.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveTaskSnapshot {
    /// Owning task id.
    pub task_id: u64,
    /// Budget generation at the moment the snapshot was taken.
    pub generation: u64,
    /// Draft preview width the task should render at.
    pub draft_preview_px: u64,
    /// Final render width the task should export at.
    pub final_render_px: u64,
    /// Per-account limits at the moment the snapshot was taken.
    pub limits: HashMap<ResourceId, u64>,
}

impl ActiveTaskSnapshot {
    /// Limit this task planned against for one account.
    pub fn limit(&self, resource: ResourceId) -> u64 {
        self.limits.get(&resource).copied().unwrap_or(0)
    }

    /// Whether the live budget has moved on since this snapshot.
    pub fn is_stale(&self, live_generation: u64) -> bool {
        self.generation != live_generation
    }
}

// ---------------------------------------------------------------------------
// ResourceLedger
// ---------------------------------------------------------------------------

/// Per-account occupancy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AccountUsage {
    /// Bytes or slots currently held by active grants.
    used: u64,
    /// Bytes or slots reserved but not yet admitted.
    reserved: u64,
}

impl AccountUsage {
    const fn total(&self) -> u64 {
        // Saturating rather than `+`: pressure and availability queries run on
        // every frame and must never panic on a corrupt counter.
        self.used.saturating_add(self.reserved)
    }
}

/// Statistics for one account.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccountStats {
    /// Bytes or slots in active grants.
    pub used: u64,
    /// Bytes or slots in reserved (not yet admitted) grants.
    pub reserved: u64,
    /// Effective limit.
    pub limit: u64,
    /// Bytes or slots admitted since the ledger was created.
    pub total_admitted: u64,
    /// Bytes or slots released since the ledger was created.
    pub total_released: u64,
    /// Bytes or slots evicted since the ledger was created.
    pub total_evicted: u64,
    /// Requests refused since the ledger was created.
    pub total_refused: u64,
    /// Bytes or slots handed back by reclaim targets or lease revocation.
    pub total_reclaimed: u64,
}

// ---------------------------------------------------------------------------
// Memory topology and pressure (A05)
// ---------------------------------------------------------------------------

/// How host and device memory relate on this machine.
///
/// * [`MemoryTopology::Unified`] — one physical pool serves CPU and GPU
///   (Apple silicon, integrated GPUs, some ARM SoCs). Every byte account
///   draws from [`MemoryPool::Shared`], so GPU bytes reduce host cache
///   headroom and vice versa.
/// * [`MemoryTopology::Discrete`] — GPU VRAM is separate from host RAM
///   (add-in cards). The GPU pool accounts draw from
///   [`MemoryPool::DeviceLocal`]; every other byte account draws from
///   [`MemoryPool::Host`]. Host caches never count against VRAM, but two GPU
///   accounts do share the VRAM pool.
///
/// The topology is what makes "is this byte free?" well-defined; it is not a
/// policy knob. Its pool kind (unified vs discrete) cannot change while a
/// ledger is live, because live grants were admitted against its semantics;
/// only the declared sizes may be updated with
/// [`ResourceLedger::set_topology`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTopology {
    /// One shared physical pool for CPU and GPU.
    Unified {
        /// Total bytes in the shared pool.
        pool_bytes: u64,
    },
    /// Separate host RAM and device VRAM.
    Discrete {
        /// Total host RAM bytes.
        host_bytes: u64,
        /// Total device VRAM bytes.
        device_bytes: u64,
    },
}

impl MemoryTopology {
    /// Whether CPU and GPU accounts share one pool.
    pub const fn is_unified(self) -> bool {
        matches!(self, Self::Unified { .. })
    }

    /// The byte pool a resource draws from.
    pub const fn pool_of(self, resource: ResourceId) -> MemoryPool {
        match self {
            Self::Unified { .. } => MemoryPool::Shared,
            Self::Discrete { .. } => {
                if resource.is_device_local() {
                    MemoryPool::DeviceLocal
                } else {
                    MemoryPool::Host
                }
            }
        }
    }

    /// Total bytes of one pool.
    pub const fn pool_capacity(self, pool: MemoryPool) -> u64 {
        match (self, pool) {
            // A unified machine has exactly one pool; asking about Host or
            // DeviceLocal still refers to the same physical memory.
            (Self::Unified { pool_bytes }, _) => pool_bytes,
            (Self::Discrete { host_bytes, .. }, MemoryPool::Host) => host_bytes,
            (Self::Discrete { device_bytes, .. }, MemoryPool::DeviceLocal) => device_bytes,
            // A discrete machine has no shared pool; report host as the
            // conservative fallback rather than inventing capacity.
            (Self::Discrete { host_bytes, .. }, MemoryPool::Shared) => host_bytes,
        }
    }

    /// Whether the ledger should run in UMA shared-pool mode.
    pub const fn uma_shared_pool(self) -> bool {
        self.is_unified()
    }
}

/// One of the physical byte pools a resource may draw from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryPool {
    /// Host RAM.
    Host,
    /// Device-local VRAM.
    DeviceLocal,
    /// Unified pool shared by host and device.
    Shared,
}

impl MemoryPool {
    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::DeviceLocal => "device_local",
            Self::Shared => "shared",
        }
    }
}

/// Graded memory pressure.
///
/// The grades are ordered: `Normal < Elevated < Critical`. A controller may
/// act more aggressively as pressure rises, but never below the hard floors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryPressure {
    /// Plenty of headroom; no action.
    Normal,
    /// Above the elevated watermark: shrink prefetch and evict caches.
    Elevated,
    /// Above the critical watermark: evict aggressively, cap queue
    /// admission, and refuse non-essential reserves.
    Critical,
}

impl MemoryPressure {
    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Elevated => "elevated",
            Self::Critical => "critical",
        }
    }

    /// Grade a `used / capacity` ratio given the two watermarks.
    ///
    /// Watermarks are fractions in `(0, 1]`; a capacity of zero is treated as
    /// fully occupied, because nothing can be admitted.
    pub fn grade(used: u64, capacity: u64, elevated_at: f32, critical_at: f32) -> Self {
        if capacity == 0 {
            return Self::Critical;
        }
        let ratio = used as f32 / capacity as f32;
        if ratio >= critical_at {
            Self::Critical
        } else if ratio >= elevated_at {
            Self::Elevated
        } else {
            Self::Normal
        }
    }

    /// Whether this grade demands immediate eviction.
    pub const fn needs_reclaim(self) -> bool {
        !matches!(self, Self::Normal)
    }
}

/// Default fraction of a pool at which pressure becomes [`MemoryPressure::Elevated`].
pub const PRESSURE_ELEVATED_WATERMARK: f32 = 0.80;
/// Default fraction of a pool at which pressure becomes [`MemoryPressure::Critical`].
pub const PRESSURE_CRITICAL_WATERMARK: f32 = 0.94;

/// Watermarks that map pool occupancy to a [`MemoryPressure`] grade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PressureWatermarks {
    /// Fraction at or above which pressure is Elevated.
    pub elevated: f32,
    /// Fraction at or above which pressure is Critical.
    pub critical: f32,
}

impl Default for PressureWatermarks {
    fn default() -> Self {
        Self {
            elevated: PRESSURE_ELEVATED_WATERMARK,
            critical: PRESSURE_CRITICAL_WATERMARK,
        }
    }
}

impl PressureWatermarks {
    /// Clamp both watermarks into `(0, 1]` and keep `elevated <= critical`.
    pub fn normalized(self) -> Self {
        let clamp = |v: f32| {
            if v.is_finite() {
                v.clamp(f32::MIN_POSITIVE, 1.0)
            } else {
                1.0
            }
        };
        let elevated = clamp(self.elevated);
        let critical = clamp(self.critical).max(elevated);
        Self { elevated, critical }
    }

    /// Grade a `used / capacity` ratio.
    pub fn grade(self, used: u64, capacity: u64) -> MemoryPressure {
        let normalized = self.normalized();
        MemoryPressure::grade(used, capacity, normalized.elevated, normalized.critical)
    }
}

/// Pressure state for one pool, as reported to queues and telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolPressure {
    /// Which pool.
    pub pool: MemoryPool,
    /// Bytes in use across all accounts drawing from this pool.
    pub used: u64,
    /// Total bytes in the pool.
    pub capacity: u64,
    /// Graded pressure.
    pub pressure: MemoryPressure,
}

impl PoolPressure {
    /// Fraction of the pool in use, clamped to `[0, 1]`.
    pub fn utilization(&self) -> f32 {
        if self.capacity == 0 {
            return 1.0;
        }
        (self.used as f32 / self.capacity as f32).clamp(0.0, 1.0)
    }

    /// Bytes free in the pool.
    pub fn free(&self) -> u64 {
        self.capacity.saturating_sub(self.used)
    }
}

/// A registered owner of evictable bytes that the ledger can ask to give
/// memory back.
///
/// Implementors are the cache and pool owners (source cache, tile cache, GPU
/// buffer/texture pools, tensor arena). The ledger calls
/// [`ReclaimTarget::reclaim`] with a byte target during eviction; the owner
/// frees what it can and reports how much it actually freed.
///
/// Rules for implementations:
///
/// * Never free memory leased by a live task.
/// * Never report more bytes than were actually released.
/// * A failed reclaim must report `0`, not an error that stalls the ledger.
pub trait ReclaimTarget: Send {
    /// The account this target manages.
    fn resource(&self) -> ResourceId;

    /// Free up to `target_bytes`, returning the bytes actually freed.
    fn reclaim(&mut self, target_bytes: u64) -> u64;

    /// Whether this target is willing to be reclaimed at `pressure`.
    ///
    /// Defaults to always. A cache that only wants to shrink when the machine
    /// is actually under pressure can override this; an explicit
    /// [`ResourceLedger::reclaim`] call is a request the owner may still
    /// honour under Normal pressure (for example, an export that wants its
    /// scratch back).
    fn accepts_reclaim(&self, pressure: MemoryPressure) -> bool {
        let _ = pressure;
        true
    }
}

/// A live task lease that may be revoked under pressure.
///
/// Unlike a cache entry, a lease is held by a running task. The ledger cannot
/// free it directly; it asks the owner, which must either drop the lease (if
/// the work is re-runnable) or decline. Declining is always allowed, so
/// correctness never depends on a task cooperating.
pub trait LeaseReclaimer: Send {
    /// Owning task id.
    fn task_id(&self) -> u64;

    /// Account the lease is held in.
    fn resource(&self) -> ResourceId;

    /// Leased bytes this owner holds.
    ///
    /// This is the owner's own share, not the account-wide lease total; the
    /// ledger caps its write-off at what it registered for this owner's task.
    fn leased_bytes(&self) -> u64;

    /// Ask the owner to drop the lease. Return `true` when it was dropped.
    ///
    /// Revocation is all-or-nothing: a `true` return means the whole lease is
    /// gone, so the ledger writes off everything it registered for this task
    /// rather than only the bytes the current pass still wants.
    fn revoke(&mut self) -> bool;

    /// Whether this lease may be revoked under `pressure`.
    ///
    /// Defaults to "only under Critical", because revoking a live lease makes
    /// the owning task redo work; Elevated pressure should first be met from
    /// cache eviction.
    fn revokes_under(&self, pressure: MemoryPressure) -> bool {
        pressure >= MemoryPressure::Critical
    }
}

/// Receives admission-limit changes so queues can throttle themselves.
///
/// The ledger calls [`QueueGate::set_admission_limit`] whenever a reclaim
/// pass runs, the budget is re-applied, or limits are replaced, and primes it
/// once at registration. A queue must treat the value as an upper bound on
/// concurrent admissions, not as a suggestion.
pub trait QueueGate: Send {
    /// Account whose admission the queue controls
    /// ([`ResourceId::GpuInFlight`], [`ResourceId::DecodeAdmission`] or
    /// [`ResourceId::ExportAdmission`]).
    fn resource(&self) -> ResourceId;

    /// New maximum concurrent admissions.
    fn set_admission_limit(&mut self, limit: u64);
}

/// Outcome of one reclaim pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimReport {
    /// Bytes requested from the pass.
    pub requested: u64,
    /// Bytes freed by reclaim targets.
    pub freed: u64,
    /// Bytes freed by revoking leases.
    pub leases_revoked: u64,
    /// Bytes evicted from the ledger's own accounting.
    pub evicted: u64,
    /// Pressure grade at the start of the pass.
    pub pressure: Option<MemoryPressure>,
}

impl ReclaimReport {
    /// Total bytes freed by every mechanism.
    pub const fn total_freed(&self) -> u64 {
        self.freed
            .saturating_add(self.leases_revoked)
            .saturating_add(self.evicted)
    }

    /// Whether the pass reached its target.
    pub const fn satisfied(&self) -> bool {
        self.total_freed() >= self.requested
    }
}

/// Cumulative exception handling record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerEvents {
    /// Grants released because their task failed.
    pub failed_task_releases: u64,
    /// Eviction passes that ran.
    pub eviction_passes: u64,
    /// Budget applications (accepted changes).
    pub budget_generations: u64,
    /// Refusals of any kind.
    pub refusals: u64,
    /// Reclaim passes that ran (registered targets and leases).
    pub reclaim_passes: u64,
    /// Leases revoked under pressure.
    pub leases_revoked: u64,
    /// Pressure grade transitions observed by the ledger.
    pub pressure_changes: u64,
}

/// Unified resource ledger.
///
/// The ledger owns grant lifecycles (`reserve` → `admit` → `release`), byte
/// and slot accounting, eviction of unleased cache entries, and failure
/// handling for tasks that die without releasing.
///
/// UMA handling: when the topology is [`MemoryTopology::Unified`], every byte
/// account (including the GPU buffer and texture pools) draws from one shared
/// pool. The per-account limit still applies, but free space is also computed
/// against the pool, so CPU and GPU cache bytes can never be double-counted.
/// On [`MemoryTopology::Discrete`], the GPU pools draw from VRAM and every
/// other byte account from host memory, and the two pools never trade
/// headroom.
///
/// Pressure and reclaim: [`ResourceLedger::pressure`] grades each pool as
/// Normal / Elevated / Critical; [`ResourceLedger::reclaim`] drives registered
/// [`ReclaimTarget`] owners, revokes opt-in [`LeaseReclaimer`] leases, and
/// finally evicts unleased accounting itself. Registered [`QueueGate`]s are
/// kept in step with admission limits whenever pressure or the budget moves.
pub struct ResourceLedger {
    uma_shared_pool: bool,
    topology: MemoryTopology,
    watermarks: PressureWatermarks,
    limits: HashMap<ResourceId, u64>,
    usage: HashMap<ResourceId, AccountUsage>,
    /// Per-account leased bytes. Bytes counted here are in `usage.used` and
    /// may not be evicted; they are released only by the lease owner.
    leases: HashMap<ResourceId, u64>,
    grants: HashMap<u64, Grant>,
    /// Lease registrations per grant, so `release` can undo `register_lease`.
    grant_leases: HashMap<u64, Vec<(ResourceId, u64)>>,
    /// Callbacks that can free evictable cache bytes.
    reclaimers: Vec<Box<dyn ReclaimTarget>>,
    /// Leases owned by live tasks that may be revoked under pressure.
    lease_reclaimers: Vec<Box<dyn LeaseReclaimer>>,
    /// Queue admission gates fed by pressure and budget changes.
    gates: Vec<Box<dyn QueueGate>>,
    /// Budget generation this ledger enforces (owned by the controller).
    budget_generation: u64,
    /// Last observed pressure grade, for transition accounting.
    last_pressure: MemoryPressure,
    next_ticket: u64,
    cumulative: HashMap<ResourceId, AccountStats>,
    events: LedgerEvents,
}

impl ResourceLedger {
    /// Create a ledger from a live budget.
    ///
    /// `uma_shared_pool` selects shared-pool accounting. It must agree with
    /// the topology: [`ResourceLedger::with_topology`] derives it, and this
    /// constructor synthesizes a matching topology for callers that only know
    /// the flag.
    pub fn new(budget: &LiveBudget, uma_shared_pool: bool) -> Self {
        let topology = if uma_shared_pool {
            // `0` means "no separate hardware cap": the effective pool is the
            // sum of the live account limits (see `pool_capacity`).
            MemoryTopology::Unified { pool_bytes: 0 }
        } else {
            MemoryTopology::Discrete {
                host_bytes: 0,
                device_bytes: 0,
            }
        };
        Self::with_topology(budget, topology)
    }

    /// Create a ledger from a live budget and an explicit memory topology.
    ///
    /// Shared-pool mode follows from the topology rather than a separate flag,
    /// so the two can never disagree.
    pub fn with_topology(budget: &LiveBudget, topology: MemoryTopology) -> Self {
        Self {
            uma_shared_pool: topology.uma_shared_pool(),
            topology,
            watermarks: PressureWatermarks::default(),
            limits: budget.limits.clone(),
            usage: HashMap::new(),
            leases: HashMap::new(),
            grants: HashMap::new(),
            grant_leases: HashMap::new(),
            reclaimers: Vec::new(),
            lease_reclaimers: Vec::new(),
            gates: Vec::new(),
            budget_generation: budget.generation,
            last_pressure: MemoryPressure::Normal,
            next_ticket: 1,
            cumulative: HashMap::new(),
            events: LedgerEvents::default(),
        }
    }

    /// Whether this ledger enforces a single shared UMA pool.
    pub const fn uma_shared_pool(&self) -> bool {
        self.uma_shared_pool
    }

    /// Memory topology this ledger accounts against.
    pub const fn topology(&self) -> MemoryTopology {
        self.topology
    }

    /// Replace the pressure watermarks. Non-finite or out-of-range values are
    /// clamped; `elevated` is never allowed above `critical`.
    pub fn set_watermarks(&mut self, watermarks: PressureWatermarks) {
        self.watermarks = watermarks.normalized();
    }

    /// Current watermarks.
    pub const fn watermarks(&self) -> PressureWatermarks {
        self.watermarks
    }

    /// Current generation of the budget this ledger enforces.
    ///
    /// Kept in step with the controller via [`ResourceLedger::apply_budget`].
    pub const fn generation(&self) -> u64 {
        self.budget_generation
    }

    /// Effective limit for one account.
    pub fn limit(&self, resource: ResourceId) -> u64 {
        self.limits.get(&resource).copied().unwrap_or(0)
    }

    /// Occupancy statistics for one account.
    pub fn stats(&self, resource: ResourceId) -> AccountStats {
        let usage = self.usage.get(&resource).copied().unwrap_or_default();
        let cumulative = self.cumulative.get(&resource).copied().unwrap_or_default();
        AccountStats {
            limit: self.limit(resource),
            ..cumulative
        }
        .with_live(usage)
    }

    /// Bytes (or slots) free in one account, honouring the shared UMA pool.
    ///
    /// Every byte account's free space is also bounded by the free bytes of
    /// the pool it draws from, so accounts sharing a pool can never together
    /// exceed it. On UMA that pool holds both CPU and GPU accounts; on a
    /// discrete machine it holds only host accounts or only GPU accounts.
    /// Slot accounts are bounded by their own limit only.
    pub fn available(&self, resource: ResourceId) -> Result<u64, GovernorError> {
        let limit = self.limit(resource);
        let usage = self.usage.get(&resource).copied().unwrap_or_default();
        let account_free = limit.saturating_sub(usage.total());

        // Slot accounts are counted in units, not bytes, so no byte pool can
        // bind them.
        if !resource.is_byte_account() {
            return Ok(account_free);
        }

        // Byte accounts are additionally bound by the capacity of the pool
        // they draw from. On UMA one pool is shared by CPU and GPU accounts,
        // so GPU bytes reduce host cache headroom (and vice versa). On a
        // discrete machine the GPU pools draw from VRAM and everything else
        // from host RAM; neither pool borrows the other's headroom, but both
        // are still enforced pool-wide so two accounts in the same pool cannot
        // together exceed it.
        Ok(account_free.min(self.pool_free(resource)?))
    }

    /// Effective capacity of one physical pool.
    ///
    /// The topology declares the hardware limit; the sum of the live account
    /// limits declares what policy is willing to use. The pool is the smaller
    /// of the two, so a policy retune immediately moves the effective pool
    /// (and the pressure it produces) without touching the topology, while a
    /// machine with less memory than the policy defaults is still bounded by
    /// its real hardware.
    ///
    /// A topology whose declared capacity is `0` declares no separate hardware
    /// limit (it was derived from a budget, or the backend has not probed the
    /// hardware yet); the live sum is then the capacity.
    pub fn pool_capacity(&self, pool: MemoryPool) -> u64 {
        let mut live = 0u64;
        for (resource, limit) in &self.limits {
            if !resource.is_byte_account() || self.topology.pool_of(*resource) != pool {
                continue;
            }
            live = live.saturating_add(*limit);
        }
        let declared = self.topology.pool_capacity(pool);
        if declared == 0 {
            live
        } else {
            declared.min(live)
        }
    }

    /// Bytes free in the physical pool `resource` draws from.
    ///
    /// This is the *pool-wide* free space: one account's reservation reduces
    /// every other account's headroom in the same pool. Slot accounts are
    /// bounded by their own limit, so `u64::MAX` is reported for them and
    /// `min` leaves the account free space alone.
    pub fn pool_free(&self, resource: ResourceId) -> Result<u64, GovernorError> {
        if !resource.is_byte_account() {
            return Ok(u64::MAX);
        }
        let pool = self.topology.pool_of(resource);
        let capacity = self.pool_capacity(pool);
        if capacity == 0 {
            return Ok(u64::MAX);
        }
        Ok(capacity.saturating_sub(self.pool_usage(pool)?))
    }

    /// Reserve bytes/slots for a task that may still be rejected later.
    ///
    /// Reservation holds the amount against `available` so concurrent
    /// reservations cannot oversubscribe, but the task has not been admitted.
    pub fn reserve(
        &mut self,
        task_id: u64,
        resource: ResourceId,
        amount: u64,
    ) -> Result<GrantTicket, Refusal> {
        if amount == 0 {
            return Err(Refusal::Invalid {
                detail: "amount must be greater than zero".to_owned(),
            });
        }
        self.check_admissible(resource, amount)?;
        let ticket = self.grant(task_id, resource, amount, GrantState::Reserved);
        self.bump_usage(resource, amount)?;
        Ok(ticket)
    }

    /// Admit a previously reserved grant, transitioning it to active.
    ///
    /// Admission does not change occupancy; reservation already held the
    /// bytes. A task may also admit directly without reserving first.
    pub fn admit(&mut self, ticket: GrantTicket) -> Result<(), Refusal> {
        let grant = self
            .grants
            .get_mut(&ticket.id)
            .ok_or_else(|| Refusal::Invalid {
                detail: format!("unknown ticket {}", ticket.id),
            })?;
        match grant.state {
            GrantState::Active => return Ok(()),
            GrantState::Released => {
                // Re-admitting a released ticket would re-add bytes that
                // `release` already gave back, leaking the account upward.
                return Err(Refusal::Invalid {
                    detail: format!("ticket {} is already released", ticket.id),
                });
            }
            GrantState::Reserved => {}
        }
        grant.state = GrantState::Active;
        let resource = grant.amount.resource;
        let amount = grant.amount.amount;
        let entry = self.usage.entry(resource).or_default();
        entry.reserved = entry.reserved.saturating_sub(amount);
        entry.used = entry
            .used
            .checked_add(amount)
            .ok_or(Refusal::Overflow { resource })?;
        let stats = self.stats_entry(resource);
        stats.total_admitted = stats
            .total_admitted
            .checked_add(amount)
            .ok_or(Refusal::Overflow { resource })?;
        Ok(())
    }

    /// Reserve and admit in one step.
    pub fn admit_new(
        &mut self,
        task_id: u64,
        resource: ResourceId,
        amount: u64,
    ) -> Result<GrantTicket, Refusal> {
        let ticket = self.reserve(task_id, resource, amount)?;
        self.admit(ticket)?;
        Ok(ticket)
    }

    /// Record an actual allocation on top of an admitted grant (for example,
    /// a decode that ended up larger than estimated). Refuses when the extra
    /// bytes do not fit.
    pub fn allocate(
        &mut self,
        ticket: GrantTicket,
        extra: u64,
    ) -> Result<(), Refusal> {
        if extra == 0 {
            return Ok(());
        }
        let grant = self
            .grants
            .get(&ticket.id)
            .copied()
            .ok_or_else(|| Refusal::Invalid {
                detail: format!("unknown ticket {}", ticket.id),
            })?;
        if grant.state != GrantState::Active {
            return Err(Refusal::Invalid {
                detail: "cannot allocate on a non-active grant".to_owned(),
            });
        }
        let resource = grant.amount.resource;
        self.check_admissible(resource, extra)?;
        // The grant is already active, so the extra bytes belong in `used`,
        // not `reserved`: `release` returns an active grant's bytes from
        // `used`, and putting them anywhere else would leak them forever.
        let entry = self.usage.entry(resource).or_default();
        entry.used = entry
            .used
            .checked_add(extra)
            .ok_or(Refusal::Overflow { resource })?;
        // The ticket's recorded amount grows so release() gives it all back.
        let grant = self
            .grants
            .get_mut(&ticket.id)
            .ok_or_else(|| Refusal::Invalid {
                detail: "ticket vanished".to_owned(),
            })?;
        grant.amount.amount = grant
            .amount
            .amount
            .checked_add(extra)
            .ok_or(Refusal::Overflow { resource })?;
        let stats = self.stats_entry(resource);
        stats.total_admitted = stats.total_admitted.saturating_add(extra);
        Ok(())
    }

    /// Release a grant (any state). Idempotent for already-released tickets.
    pub fn release(&mut self, ticket: GrantTicket) -> Result<(), Refusal> {
        let Some(grant) = self.grants.get_mut(&ticket.id) else {
            return Err(Refusal::Invalid {
                detail: format!("unknown ticket {}", ticket.id),
            });
        };
        if grant.state == GrantState::Released {
            return Ok(());
        }
        let released_amount = grant.amount.amount;
        let resource = grant.amount.resource;
        let was_reserved = grant.state == GrantState::Reserved;
        grant.state = GrantState::Released;

        let entry = self.usage.entry(resource).or_default();
        if was_reserved {
            entry.reserved = entry.reserved.saturating_sub(released_amount);
        } else {
            entry.used = entry.used.saturating_sub(released_amount);
        }
        // Leases registered against this ticket die with it; otherwise the
        // account would stay permanently "leased" and never be evictable.
        if let Some(held) = self.grant_leases.remove(&ticket.id) {
            for (leased_resource, amount) in held {
                let leased = self.leases.entry(leased_resource).or_insert(0);
                *leased = leased.saturating_sub(amount);
            }
            self.leases.retain(|_, amount| *amount > 0);
        }
        let stats = self.stats_entry(resource);
        stats.total_released = stats.total_released.saturating_add(released_amount);
        Ok(())
    }

    /// Release every grant belonging to a task that failed.
    ///
    /// Returns the number of grants released. Called by the task runner's
    /// panic/failure path so resources are never leaked by an aborted task.
    pub fn release_task(&mut self, task_id: u64) -> usize {
        let tickets: Vec<u64> = self
            .grants
            .iter()
            .filter(|(_, grant)| {
                grant.task_id == task_id && grant.state != GrantState::Released
            })
            .map(|(id, _)| *id)
            .collect();
        let mut released = 0;
        for id in tickets {
            let ticket = GrantTicket { id, task_id };
            if self.release(ticket).is_ok() {
                released += 1;
            }
        }
        if released > 0 {
            self.events.failed_task_releases += 1;
        }
        released
    }

    /// Evict up to `target` bytes from evictable caches that hold no live
    /// leases.
    ///
    /// Shrinking a budget calls this; it never touches bytes held by active
    /// tasks. Returns the bytes actually evicted.
    pub fn evict(&mut self, target: u64) -> Result<u64, GovernorError> {
        if target == 0 {
            return Ok(0);
        }
        self.events.eviction_passes += 1;
        let mut remaining = target;
        for resource in evictable_order() {
            if remaining == 0 {
                break;
            }
            let freed = self.evict_account(resource, remaining);
            remaining -= freed;
        }
        Ok(target - remaining)
    }

    /// Bytes in one account that are leased by active (admitted) grants and
    /// therefore untouchable by eviction.
    ///
    /// For evictable cache accounts the ledger distinguishes cache residency
    /// (evictable) from task leases (not): a cache entry promoted to a live
    /// task is registered as a lease with [`register_lease`].
    pub fn leased_bytes(&self, resource: ResourceId) -> u64 {
        self.leases.get(&resource).copied().unwrap_or(0)
    }

    /// Register a lease of `amount` bytes in `resource` held by `ticket`.
    ///
    /// Leased bytes are subtracted from the evictable share. The lease is
    /// removed automatically when its ticket is released, so a failed task
    /// cannot leave a permanent lease behind.
    ///
    /// The lease amount may not exceed the grant's own recorded amount in the
    /// same account, and the total leased in an account may not exceed the
    /// account's used bytes: a lease protects bytes that must exist.
    pub fn register_lease(
        &mut self,
        ticket: GrantTicket,
        resource: ResourceId,
        amount: u64,
    ) -> Result<(), Refusal> {
        if amount == 0 {
            return Ok(());
        }
        // A lease without a lease owner would protect bytes from eviction
        // forever with nothing able to drop it, so every lease must have a
        // registered owner (or be revoked explicitly by its ticket release).
        if !self.lease_reclaimers.is_empty()
            && !self
                .lease_reclaimers
                .iter()
                .any(|owner| owner.task_id() == ticket.task_id)
        {
            return Err(Refusal::Invalid {
                detail: format!(
                    "no lease owner registered for task {}",
                    ticket.task_id
                ),
            });
        }
        let grant = self
            .grants
            .get(&ticket.id)
            .ok_or_else(|| Refusal::Invalid {
                detail: format!("unknown ticket {}", ticket.id),
            })?;
        if grant.state != GrantState::Active {
            return Err(Refusal::Invalid {
                detail: "leases require an active grant".to_owned(),
            });
        }
        // A lease protects bytes the grant itself accounted for. Registering it
        // in a different account would let one task shield bytes it never
        // held, so the lease account must be the grant's account.
        if grant.amount.resource != resource {
            return Err(Refusal::Invalid {
                detail: format!(
                    "lease account {resource:?} differs from grant account {:?}",
                    grant.amount.resource
                ),
            });
        }
        let grant_amount = grant.amount.amount;
        // The ticket's own existing registrations in this account, so several
        // leases on one ticket are bounded together by the grant.
        let own = self
            .grant_leases
            .get(&ticket.id)
            .map(|held| {
                held.iter()
                    .filter(|(held_resource, _)| *held_resource == resource)
                    .fold(0u64, |sum, (_, held_amount)| {
                        sum.saturating_add(*held_amount)
                    })
            })
            .unwrap_or(0);
        if own
            .checked_add(amount)
            .is_none_or(|total| total > grant_amount)
        {
            return Err(Refusal::Invalid {
                detail: format!(
                    "lease of {amount} on {resource:?} exceeds the ticket's own grant \
                     of {grant_amount} (already leased {own})"
                ),
            });
        }
        let used = self
            .usage
            .get(&resource)
            .copied()
            .unwrap_or_default()
            .used;
        let already = self.leased_bytes(resource);
        // `used` excludes the account's own grant still sitting in
        // `reserved` (a lease may only be taken after admission), so the
        // comparison is against the live used bytes of the whole account.
        if already
            .checked_add(amount)
            .is_none_or(|total| total > used)
        {
            return Err(Refusal::Invalid {
                detail: format!(
                    "lease of {amount} on {resource:?} exceeds used bytes {used} \
                     (already leased {already})"
                ),
            });
        }
        let leased = self.leases.entry(resource).or_insert(0);
        *leased = leased
            .checked_add(amount)
            .ok_or(Refusal::Overflow { resource })?;
        self.grant_leases
            .entry(ticket.id)
            .or_default()
            .push((resource, amount));
        Ok(())
    }

    /// Snapshot of occupancy across all accounts.
    pub fn snapshot(&self) -> HashMap<ResourceId, AccountStats> {
        let mut snapshot = HashMap::new();
        for resource in all_resources() {
            snapshot.insert(resource, self.stats(resource));
        }
        snapshot
    }

    /// Cumulative exception-handling events.
    pub const fn events(&self) -> &LedgerEvents {
        &self.events
    }

    /// Apply new limits from a controller-approved budget.
    ///
    /// This does not bump the generation (the controller owns that) but does
    /// re-publish admission limits, because the effective pool capacity is
    /// derived from the limits and can change pressure immediately.
    pub fn apply_limits(&mut self, limits: HashMap<ResourceId, u64>) {
        self.limits = limits;
        self.publish_admission_limits();
    }

    /// Apply a full controller budget: limits, generation and render widths.
    ///
    /// Unlike [`apply_limits`], this also records the budget generation, so
    /// [`ResourceLedger::generation`] reflects the budget the ledger actually
    /// enforces, and it re-publishes admission limits to every queue gate.
    pub fn apply_budget(&mut self, budget: &LiveBudget) {
        self.limits = budget.limits.clone();
        self.budget_generation = budget.generation;
        self.events.budget_generations = self.events.budget_generations.saturating_add(1);
        self.publish_admission_limits();
    }

    // -- pressure and reclaim (A05) ---------------------------------------

    /// Bytes in use (used + reserved) across every byte account drawing from
    /// `pool`, with checked arithmetic.
    pub fn pool_usage(&self, pool: MemoryPool) -> Result<u64, GovernorError> {
        let mut total = 0u64;
        for (resource, usage) in &self.usage {
            // Slot accounts are counted in units, not bytes; adding them to a
            // byte pool would corrupt both the usage figure and the pressure
            // ratio.
            if !resource.is_byte_account() || self.topology.pool_of(*resource) != pool {
                continue;
            }
            total = total
                .checked_add(usage.total())
                .ok_or(GovernorError::Overflow {
                    what: "pool_usage",
                })?;
        }
        Ok(total)
    }

    /// Pressure state of one pool.
    ///
    /// Capacity is the effective pool capacity — the smaller of the declared
    /// hardware size and the live limit sum — so neither a policy retune nor
    /// a missing hardware declaration can hide real pressure.
    pub fn pressure_of(&self, pool: MemoryPool) -> Result<PoolPressure, GovernorError> {
        let used = self.pool_usage(pool)?;
        let capacity = self.pool_capacity(pool);
        Ok(PoolPressure {
            pool,
            used,
            capacity,
            pressure: self.watermarks.grade(used, capacity),
        })
    }

    /// Replace the topology when a backend learns the real hardware size
    /// after the policy was built.
    ///
    /// The effective pool capacity is `min(topology, live limits)`, so this
    /// only ever tightens or loosens the *hardware* bound; it never changes a
    /// policy limit and never invalidates live grants. Callers must keep the
    /// topology's pool kind (unified vs discrete) unchanged, because live
    /// reservations were admitted against that pool's semantics.
    pub fn set_topology(&mut self, topology: MemoryTopology) -> Result<(), GovernorError> {
        if topology.is_unified() != self.topology.is_unified() {
            return Err(GovernorError::TopologyMismatch);
        }
        self.topology = topology;
        self.uma_shared_pool = topology.uma_shared_pool();
        Ok(())
    }

    /// Pressure of every pool this topology has.
    pub fn pressure(&self) -> Result<Vec<PoolPressure>, GovernorError> {
        let mut pools = Vec::with_capacity(3);
        match self.topology {
            MemoryTopology::Unified { .. } => pools.push(self.pressure_of(MemoryPool::Shared)?),
            MemoryTopology::Discrete { .. } => {
                pools.push(self.pressure_of(MemoryPool::Host)?);
                pools.push(self.pressure_of(MemoryPool::DeviceLocal)?);
            }
        }
        Ok(pools)
    }

    /// Highest pressure grade across all pools (Normal when idle).
    pub fn peak_pressure(&self) -> Result<MemoryPressure, GovernorError> {
        Ok(self
            .pressure()?
            .into_iter()
            .map(|p| p.pressure)
            .max()
            .unwrap_or(MemoryPressure::Normal))
    }

    /// Register a cache/pool owner that can free evictable bytes.
    pub fn register_reclaimer(&mut self, target: Box<dyn ReclaimTarget>) {
        self.reclaimers.push(target);
    }

    /// Register a lease owner whose lease may be revoked under pressure.
    pub fn register_lease_reclaimer(&mut self, reclaimer: Box<dyn LeaseReclaimer>) {
        self.lease_reclaimers.push(reclaimer);
    }

    /// Register a queue gate that receives admission-limit updates.
    ///
    /// The gate is immediately primed with the current limit for its account,
    /// so it never starts unthrottled by accident.
    pub fn register_queue_gate(&mut self, mut gate: Box<dyn QueueGate>) {
        let limit = self.admission_limit(gate.resource());
        gate.set_admission_limit(limit);
        self.gates.push(gate);
    }

    /// Admission limit a queue should enforce right now.
    ///
    /// For slot accounts this is the account limit, reduced to 75% under
    /// [`MemoryPressure::Elevated`] and 50% under
    /// [`MemoryPressure::Critical`], never below one admission. Byte accounts
    /// already refuse when full and are returned unchanged. The result is a
    /// pure function of ledger state, so queues can poll it as well as receive
    /// pushes.
    pub fn admission_limit(&self, resource: ResourceId) -> u64 {
        let limit = self.limit(resource);
        // Only queues (slot accounts) are throttled by pressure. Byte accounts
        // already refuse when full; halving their limit as well would make a
        // transient spike reject work twice over.
        if resource.is_byte_account() {
            return limit;
        }
        let pressure = self
            .pressure_of(self.topology.pool_of(resource))
            .map(|p| p.pressure)
            .unwrap_or(MemoryPressure::Critical);
        match pressure {
            MemoryPressure::Normal => limit,
            // 75% at Elevated, 50% at Critical, never below one admission.
            MemoryPressure::Elevated => (limit.saturating_mul(3) / 4).max(1),
            MemoryPressure::Critical => (limit / 2).max(1),
        }
    }

    /// Re-publish admission limits to every registered queue gate.
    pub fn publish_admission_limits(&mut self) {
        // Collect first so a gate cannot observe a half-updated ledger.
        let updates: Vec<(usize, u64)> = self
            .gates
            .iter()
            .enumerate()
            .map(|(index, gate)| (index, self.admission_limit(gate.resource())))
            .collect();
        for (index, limit) in updates {
            if let Some(gate) = self.gates.get_mut(index) {
                gate.set_admission_limit(limit);
            }
        }
    }

    /// Run a full reclaim pass toward `target_bytes`.
    ///
    /// Order of mechanisms, least disruptive first:
    ///
    /// 1. Revoke leases whose owner opts in at the current pressure grade
    ///    (the default is Critical only).
    /// 2. Ask registered [`ReclaimTarget`]s to free their own cache bytes.
    /// 3. Evict any remaining unleased accounting directly.
    ///
    /// Owner-driven reclaim is bounded by the account's *unleased* share, so
    /// no callback can cause leased bytes to be freed. The pass is
    /// best-effort: if owners decline, the report says so rather than forcing
    /// eviction of protected bytes.
    pub fn reclaim(&mut self, target_bytes: u64) -> Result<ReclaimReport, GovernorError> {
        let pressure = self.peak_pressure()?;
        let mut report = ReclaimReport {
            requested: target_bytes,
            pressure: Some(pressure),
            ..ReclaimReport::default()
        };
        if target_bytes == 0 {
            return Ok(report);
        }
        self.events.reclaim_passes = self.events.reclaim_passes.saturating_add(1);
        let mut remaining = target_bytes;

        // 1. Revocable leases. Only owners that opt in under this pressure
        // grade are asked; the default owner declines below Critical so live
        // work is never thrown away for a soft watermark.
        let mut revoked_bytes = 0u64;
        let mut revoked_count = 0u64;
        // Indexed for the same reason as the reclaim targets below: the
        // ledger must update its own accounting after each owner call.
        let lease_owner_count = self.lease_reclaimers.len();
        for index in 0..lease_owner_count {
            if remaining == 0 {
                break;
            }
            if !self.lease_reclaimers[index].revokes_under(pressure) {
                continue;
            }
            let task_id = self.lease_reclaimers[index].task_id();
            let resource = self.lease_reclaimers[index].resource();
            // What the owner says it holds, and what the ledger actually
            // registered for *this* task. The ledger writes off the smaller of
            // the two: a self-report larger than the registration must not
            // release bytes that belong to another task.
            let reported = self.lease_reclaimers[index].leased_bytes();
            let registered = self.registered_lease(task_id, resource);
            if self.lease_reclaimers[index].revoke() {
                // Revoking drops the whole lease, not just what this pass
                // still wants, so the ledger mirrors the full amount and the
                // leftover target is treated as met rather than under-counted.
                let freed = reported.min(registered);
                if freed > 0 {
                    // The owner has dropped the memory, so both the lease and
                    // the used bytes it protected are gone. Only this task's
                    // own registrations are trimmed and its grant's recorded
                    // amount shrinks with them, so a later `release` returns
                    // exactly the bytes that are still live.
                    self.forget_lease(task_id, resource, freed);
                    revoked_bytes = revoked_bytes.saturating_add(freed);
                    remaining = remaining.saturating_sub(freed);
                    revoked_count = revoked_count.saturating_add(1);
                }
            }
        }
        self.events.leases_revoked = self.events.leases_revoked.saturating_add(revoked_count);
        report.leases_revoked = revoked_bytes;

        // 2. Registered cache owners.
        //
        // Indexed rather than iterated: each owner call is a separate borrow
        // of the ledger so the accounting that follows can use `&mut self`.
        if remaining > 0 {
            let mut freed_total = 0u64;
            let target_count = self.reclaimers.len();
            for index in 0..target_count {
                if remaining == 0 {
                    break;
                }
                let resource = self.reclaimers[index].resource();
                if !self.reclaimers[index].accepts_reclaim(pressure) {
                    continue;
                }
                // Cap the request by what the ledger believes is evictable so
                // an owner cannot be asked for bytes that do not exist.
                let leased = self.leased_bytes(resource);
                let unleased = self
                    .usage
                    .get(&resource)
                    .copied()
                    .unwrap_or_default()
                    .used
                    .saturating_sub(leased);
                let ask = remaining.min(unleased);
                if ask == 0 {
                    continue;
                }
                // `ask` was already capped at the unleased share, so an owner
                // returning more than it was asked for is clamped here too.
                let freed = self.reclaimers[index].reclaim(ask).min(ask);
                if freed == 0 {
                    continue;
                }
                // The owner freed bytes; mirror it in the ledger accounting.
                let applied = self.evict_account(resource, freed);
                if applied > 0 {
                    let stats = self.stats_entry(resource);
                    stats.total_reclaimed = stats.total_reclaimed.saturating_add(applied);
                }
                freed_total = freed_total.saturating_add(applied);
                remaining -= applied;
            }
            report.freed = freed_total;
        }

        // 3. Direct eviction of whatever is left.
        if remaining > 0 {
            report.evicted = self.evict(remaining)?;
        }

        self.observe_pressure(pressure);
        self.publish_admission_limits();
        Ok(report)
    }

    /// Run a pressure-driven reclaim pass sized to bring the hottest pool
    /// back under the elevated watermark.
    ///
    /// Returns the report; when pressure is already Normal nothing is freed.
    pub fn reclaim_for_pressure(&mut self) -> Result<ReclaimReport, GovernorError> {
        let peak = self.peak_pressure()?;
        if !peak.needs_reclaim() {
            return Ok(ReclaimReport {
                requested: 0,
                pressure: Some(peak),
                ..ReclaimReport::default()
            });
        }
        // Aim to drop just *below* the elevated watermark of the fullest
        // pool. "Just below" must agree with `grade`, which compares
        // `used as f32 / capacity as f32 >= watermark`: an occupancy sitting
        // exactly on a separately-rounded byte watermark can still grade
        // Elevated, so the largest occupancy that actually grades Normal is
        // found with the same f32 comparison instead of a parallel fixed-point
        // estimate. The search is monotone (the ratio never falls as `used`
        // grows) and bounded to 64 steps.
        let mut target = 0u64;
        for pool_pressure in self.pressure()? {
            if !pool_pressure.pressure.needs_reclaim() {
                continue;
            }
            let capacity = pool_pressure.capacity;
            if capacity == 0 {
                // Nothing can grade Normal without capacity; free whatever
                // the accounts still hold.
                target = target.saturating_add(pool_pressure.used);
                continue;
            }
            // Normalized watermarks are strictly positive, so `used == 0`
            // grades Normal and the search always has a valid floor.
            let mut normal = 0u64;
            let mut pressured = pool_pressure.used;
            while pressured - normal > 1 {
                let mid = normal + (pressured - normal) / 2;
                if self.watermarks.grade(mid, capacity) == MemoryPressure::Normal {
                    normal = mid;
                } else {
                    pressured = mid;
                }
            }
            let excess = pool_pressure.used.saturating_sub(normal);
            target = target.saturating_add(excess);
        }
        self.reclaim(target)
    }

    /// Record a pressure observation, counting grade transitions.
    pub fn observe_pressure(&mut self, pressure: MemoryPressure) -> MemoryPressure {
        if pressure != self.last_pressure {
            self.events.pressure_changes = self.events.pressure_changes.saturating_add(1);
            self.last_pressure = pressure;
        }
        pressure
    }

    /// Last pressure grade the ledger observed.
    pub const fn last_pressure(&self) -> MemoryPressure {
        self.last_pressure
    }

    // -- internals ---------------------------------------------------------

    fn check_admissible(&mut self, resource: ResourceId, amount: u64) -> Result<(), Refusal> {
        let available = self
            .available(resource)
            .map_err(|_| Refusal::Overflow { resource })?;
        if amount > available {
            self.events.refusals += 1;
            let stats = self.stats_entry(resource);
            stats.total_refused = stats.total_refused.saturating_add(1);
            // Report the pool as the reason only when the pool, not the
            // account's own limit, is what is actually exhausted. Otherwise a
            // caller would blame the shared pool for a per-account ceiling and
            // retry against the wrong constraint.
            if self.uma_shared_pool && resource.is_byte_account() {
                let account_free = self
                    .limit(resource)
                    .saturating_sub(
                        self.usage
                            .get(&resource)
                            .copied()
                            .unwrap_or_default()
                            .total(),
                    );
                if account_free > available {
                    return Err(Refusal::SharedPoolExhausted {
                        requested: amount,
                        available,
                    });
                }
            }
            return Err(Refusal::BudgetExhausted {
                resource,
                requested: amount,
                available,
            });
        }
        Ok(())
    }

    fn bump_usage(&mut self, resource: ResourceId, amount: u64) -> Result<(), Refusal> {
        let entry = self.usage.entry(resource).or_default();
        entry.reserved = entry
            .reserved
            .checked_add(amount)
            .ok_or(Refusal::Overflow { resource })?;
        Ok(())
    }

    fn grant(
        &mut self,
        task_id: u64,
        resource: ResourceId,
        amount: u64,
        state: GrantState,
    ) -> GrantTicket {
        let id = self.next_ticket;
        // Saturating rather than wrapping: at u64::MAX every future ticket
        // would collide, which the ledger would surface as an unknown/reused
        // ticket error instead of silently aliasing another task's grant.
        self.next_ticket = self.next_ticket.saturating_add(1);
        self.grants.insert(
            id,
            Grant {
                amount: GrantAmount { resource, amount },
                state,
                task_id,
            },
        );
        GrantTicket { id, task_id }
    }

    /// Cumulative stats entry for `resource`, initialized on first use.
    fn stats_entry(&mut self, resource: ResourceId) -> &mut AccountStats {
        let limit = self.limit(resource);
        self.cumulative.entry(resource).or_insert(AccountStats {
            used: 0,
            reserved: 0,
            limit,
            ..AccountStats::default()
        })
    }

    /// Total leased bytes the ledger registered against `task_id` in
    /// `resource`.
    ///
    /// Registrations are per ticket, and one task may hold several tickets in
    /// the same account, so the sum across its matching tickets is that task's
    /// own protected share. The revoke path caps its write-off with this, so an
    /// owner cannot free bytes another task registered.
    fn registered_lease(&self, task_id: u64, resource: ResourceId) -> u64 {
        let mut total = 0u64;
        for (id, grant) in &self.grants {
            if grant.task_id != task_id || grant.amount.resource != resource {
                continue;
            }
            let Some(held) = self.grant_leases.get(id) else {
                continue;
            };
            for (held_resource, held_amount) in held {
                if *held_resource == resource {
                    total = total.saturating_add(*held_amount);
                }
            }
        }
        total
    }

    /// Remove `amount` leased bytes from an account after `task_id` revoked
    /// them, and drop the corresponding used bytes.
    ///
    /// Only that task's own lease registrations are trimmed. Walking every
    /// ticket's registrations (for example in hash order) would let task A's
    /// revoke consume task B's registration, so B's later `release` would
    /// over-credit the account and its lease would stop protecting bytes. The
    /// owning tickets' recorded amounts shrink in step, so a later `release`
    /// does not subtract the revoked bytes a second time and wipe another
    /// task's live used bytes.
    fn forget_lease(&mut self, task_id: u64, resource: ResourceId, amount: u64) {
        if amount == 0 {
            return;
        }
        let remaining = {
            let leased = self.leases.entry(resource).or_insert(0);
            *leased = leased.saturating_sub(amount);
            *leased
        };
        if remaining == 0 {
            self.leases.remove(&resource);
        }
        let entry = self.usage.entry(resource).or_default();
        entry.used = entry.used.saturating_sub(amount);
        // A ticket may register several leases in one account; `left` makes
        // the trim exact and leaves any surplus registration alone. Tickets are
        // visited in id order so the outcome is deterministic.
        let mut ticket_ids: Vec<u64> = self
            .grants
            .iter()
            .filter(|(_, grant)| grant.task_id == task_id && grant.amount.resource == resource)
            .map(|(id, _)| *id)
            .collect();
        ticket_ids.sort_unstable();
        let mut trims: Vec<(u64, u64)> = Vec::new();
        let mut left = amount;
        for id in ticket_ids {
            if left == 0 {
                break;
            }
            let Some(held) = self.grant_leases.get_mut(&id) else {
                continue;
            };
            let mut trimmed = 0u64;
            for (held_resource, held_amount) in held.iter_mut() {
                if left == 0 {
                    break;
                }
                if *held_resource != resource || *held_amount == 0 {
                    continue;
                }
                let trim = (*held_amount).min(left);
                *held_amount -= trim;
                left -= trim;
                trimmed += trim;
            }
            held.retain(|(held_resource, held_amount)| {
                *held_resource != resource || *held_amount > 0
            });
            if trimmed > 0 {
                trims.push((id, trimmed));
            }
        }
        self.grant_leases.retain(|_, held| !held.is_empty());
        for (id, trimmed) in trims {
            if let Some(grant) = self.grants.get_mut(&id) {
                grant.amount.amount = grant.amount.amount.saturating_sub(trimmed);
            }
        }
    }

    /// Remove up to `amount` unleased used bytes from one account.
    ///
    /// Shared by [`ResourceLedger::evict`] and [`ResourceLedger::reclaim`] so
    /// both paths enforce the same "never touch leased bytes" rule. Returns
    /// the bytes actually removed.
    fn evict_account(&mut self, resource: ResourceId, amount: u64) -> u64 {
        if amount == 0 || !resource.is_evictable() {
            return 0;
        }
        let Some(usage) = self.usage.get(&resource).copied() else {
            return 0;
        };
        let evictable = usage.used.saturating_sub(self.leased_bytes(resource));
        let take = evictable.min(amount);
        if take == 0 {
            return 0;
        }
        let entry = self.usage.entry(resource).or_default();
        entry.used = entry.used.saturating_sub(take);
        let stats = self.stats_entry(resource);
        stats.total_evicted = stats.total_evicted.saturating_add(take);
        take
    }
}

/// All resources, stable order for snapshots.
const fn all_resources() -> [ResourceId; 13] {
    [
        ResourceId::SourceCache,
        ResourceId::PreviewCache,
        ResourceId::TileCache,
        ResourceId::PortraitCache,
        ResourceId::ModelCache,
        ResourceId::TensorArena,
        ResourceId::GpuBufferPool,
        ResourceId::GpuTexturePool,
        ResourceId::CpuWorkers,
        ResourceId::GpuInFlight,
        ResourceId::DecodeAdmission,
        ResourceId::ExportAdmission,
        ResourceId::BackgroundPrefetch,
    ]
}

/// Eviction preference order: background prefetch first, then preview-facing
/// caches, then source and models.
const fn evictable_order() -> [ResourceId; 8] {
    [
        ResourceId::BackgroundPrefetch,
        ResourceId::PreviewCache,
        ResourceId::TileCache,
        ResourceId::PortraitCache,
        ResourceId::GpuBufferPool,
        ResourceId::GpuTexturePool,
        ResourceId::SourceCache,
        ResourceId::ModelCache,
    ]
}

impl AccountStats {
    fn with_live(self, usage: AccountUsage) -> Self {
        Self {
            used: usage.used,
            reserved: usage.reserved,
            ..self
        }
    }
}

// ---------------------------------------------------------------------------
// DynamicBudgetController
// ---------------------------------------------------------------------------

/// What one account's limit did during a budget update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LimitChange {
    /// Account.
    pub resource: ResourceId,
    /// Limit before the update.
    pub before: u64,
    /// Limit requested by the caller.
    pub requested: u64,
    /// Limit actually applied (after floors and ceilings).
    pub after: u64,
}

impl LimitChange {
    /// Whether the applied limit differs from the request.
    pub const fn was_clamped(&self) -> bool {
        self.after != self.requested
    }

    /// Whether the limit decreased.
    pub const fn shrank(&self) -> bool {
        self.after < self.before
    }
}

/// One accepted budget update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetUpdate {
    /// New generation (monotonic, starts at 1 for the first accepted change).
    pub generation: u64,
    /// Per-account changes, only for accounts the caller touched.
    pub changes: Vec<LimitChange>,
    /// Bytes the ledger had to evict to fit the new limits.
    pub evicted_bytes: u64,
}

impl BudgetUpdate {
    /// Whether any account limit shrank.
    pub fn any_shrank(&self) -> bool {
        self.changes.iter().any(LimitChange::shrank)
    }

    /// Whether any request had to be clamped to a floor or ceiling.
    pub fn any_clamped(&self) -> bool {
        self.changes.iter().any(LimitChange::was_clamped)
    }
}

/// Turns startup defaults into an adjustable, hard-bound policy.
///
/// The controller owns [`DynamicLimits`] and the live [`LiveBudget`]. It is
/// the only type allowed to change limits; the ledger only enforces them.
/// Three invariants hold across every update:
///
/// 1. A limit is never below its account floor.
/// 2. A byte limit is never above [`DynamicLimits::absolute_ceiling_bytes`].
/// 3. Render widths are never below their floors.
///
/// A shrink that does not fit in the current usage is applied after asking
/// the ledger to evict unleased bytes; if eviction cannot free enough, the
/// shrink is still applied (the account is then over budget and new reserves
/// are refused until usage falls) rather than silently rolled back. That
/// keeps the memory ceiling hard and the failure mode visible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicBudgetController {
    limits: DynamicLimits,
    live: LiveBudget,
    /// Bytes the last accepted update had to evict.
    last_evicted_bytes: u64,
}

impl DynamicBudgetController {
    /// Build a controller at the conservative startup defaults.
    pub fn new() -> Self {
        Self::from_limits(DynamicLimits::conservative_defaults())
    }

    /// Build a controller from an explicit limits table, starting at the
    /// startup defaults (`AccountBounds::default`), clamped to bounds.
    pub fn from_limits(limits: DynamicLimits) -> Self {
        let mut live_limits = HashMap::new();
        for (resource, bounds) in &limits.bounds {
            live_limits.insert(*resource, bounds.default);
        }
        // Read the width defaults before `limits` is moved into the struct.
        let draft_preview_px = limits.draft_preview_px.default;
        let final_render_px = limits.final_render_px.default;
        Self {
            limits,
            live: LiveBudget {
                limits: live_limits,
                draft_preview_px,
                final_render_px,
                generation: 0,
            },
            last_evicted_bytes: 0,
        }
    }

    /// Immutable view of the limits table.
    pub const fn limits(&self) -> &DynamicLimits {
        &self.limits
    }

    /// The live budget this controller has applied.
    pub const fn budget(&self) -> &LiveBudget {
        &self.live
    }

    /// Current generation.
    pub const fn generation(&self) -> u64 {
        self.live.generation
    }

    /// Bytes evicted by the most recent accepted update.
    pub const fn last_evicted_bytes(&self) -> u64 {
        self.last_evicted_bytes
    }

    /// Set the floor for one account. Rejects a floor above the absolute
    /// ceiling; the live limit is raised to the new floor if needed.
    ///
    /// The absolute ceiling bounds every account, not just byte accounts: for
    /// slot accounts it is the same numeric upper bound, so a floor can never
    /// lift a slot ceiling to `u64::MAX` and defeat the ceiling clamping in
    /// [`DynamicLimits`].
    pub fn set_floor(
        &mut self,
        resource: ResourceId,
        floor: u64,
    ) -> Result<(), GovernorError> {
        if floor > self.limits.absolute_ceiling_bytes {
            return Err(GovernorError::InconsistentBounds { resource });
        }
        let bounds = self
            .limits
            .bounds
            .get_mut(&resource)
            .ok_or(GovernorError::UnknownResource(resource))?;
        if floor > bounds.default {
            bounds.default = floor;
        }
        bounds.floor = floor;
        if let Some(limit) = self.live.limits.get_mut(&resource) {
            *limit = (*limit).max(floor);
        }
        Ok(())
    }

    /// Retune one account limit. Clamped into `[floor, ceiling]`.
    pub fn retune(
        &mut self,
        ledger: &mut ResourceLedger,
        resource: ResourceId,
        target: u64,
    ) -> Result<BudgetUpdate, GovernorError> {
        self.retune_many(ledger, &[(resource, target)])
    }

    /// Retune several accounts atomically.
    ///
    /// All targets are validated and clamped before any is applied, so a bad
    /// entry leaves the whole budget unchanged. Then the new budget is
    /// applied to the ledger, which evicts what it can; the accepted
    /// generation is only bumped once the ledger has the new limits.
    pub fn retune_many(
        &mut self,
        ledger: &mut ResourceLedger,
        targets: &[(ResourceId, u64)],
    ) -> Result<BudgetUpdate, GovernorError> {
        if targets.is_empty() {
            return Ok(BudgetUpdate {
                generation: self.live.generation,
                changes: Vec::new(),
                evicted_bytes: 0,
            });
        }

        // Validate and clamp everything first.
        let mut changes = Vec::with_capacity(targets.len());
        for (resource, requested) in targets {
            let after = self.limits.clamp_account(*resource, *requested)?;
            let before = self.live.limit(*resource);
            changes.push(LimitChange {
                resource: *resource,
                before,
                requested: *requested,
                after,
            });
        }

        let mut next_limits = self.live.limits.clone();
        for change in &changes {
            next_limits.insert(change.resource, change.after);
        }
        let next_generation = self
            .live
            .generation
            .checked_add(1)
            .ok_or(GovernorError::Overflow {
                what: "budget_generation",
            })?;
        let next = LiveBudget {
            limits: next_limits,
            draft_preview_px: self.live.draft_preview_px,
            final_render_px: self.live.final_render_px,
            generation: next_generation,
        };

        // Let the ledger shed unleased bytes before the stricter limits bite.
        let over: u64 = changes
            .iter()
            .filter(|change| change.shrank())
            .map(|change| {
                let used = ledger.stats(change.resource).used;
                used.saturating_sub(change.after)
            })
            .sum();
        let evicted = if over > 0 {
            ledger.evict(over)?
        } else {
            0
        };

        self.live = next;
        ledger.apply_budget(&self.live);
        self.last_evicted_bytes = evicted;
        ledger.observe_pressure(
            ledger
                .peak_pressure()
                .unwrap_or(MemoryPressure::Critical),
        );

        Ok(BudgetUpdate {
            generation: next_generation,
            changes,
            evicted_bytes: evicted,
        })
    }

    /// Set the draft preview width, clamped into `[floor, ceiling]`.
    ///
    /// The ceiling is the same absolute pixel ceiling as the final render
    /// width: a draft larger than the export would be pointless work.
    pub fn set_draft_preview_px(
        &mut self,
        ledger: &mut ResourceLedger,
        width: u64,
    ) -> Result<u64, GovernorError> {
        let bounds = self.limits.draft_preview_px;
        let ceiling = self.limits.final_render_px.default.max(bounds.floor);
        let clamped = width.clamp(bounds.floor, ceiling);
        self.live.draft_preview_px = clamped;
        self.live.generation = self
            .live
            .generation
            .checked_add(1)
            .ok_or(GovernorError::Overflow {
                what: "budget_generation",
            })?;
        ledger.apply_budget(&self.live);
        Ok(clamped)
    }

    /// Set the final render width, clamped into `[floor, ceiling]`.
    ///
    /// There is no separate pixel ceiling in [`DynamicLimits`], so the
    /// startup default is the ceiling: raising the export width past the
    /// conservative default is a deliberate future change, not something a
    /// runtime retune should do silently.
    pub fn set_final_render_px(
        &mut self,
        ledger: &mut ResourceLedger,
        width: u64,
    ) -> Result<u64, GovernorError> {
        let bounds = self.limits.final_render_px;
        let clamped = width.clamp(bounds.floor, bounds.default.max(bounds.floor));
        self.live.final_render_px = clamped;
        self.live.generation = self
            .live
            .generation
            .checked_add(1)
            .ok_or(GovernorError::Overflow {
                what: "budget_generation",
            })?;
        ledger.apply_budget(&self.live);
        Ok(clamped)
    }

    /// Create a ledger that enforces this controller's live budget.
    pub fn make_ledger(&self, topology: MemoryTopology) -> ResourceLedger {
        ResourceLedger::with_topology(&self.live, topology)
    }

    /// Apply a pressure reaction: reclaim, then tighten admission limits.
    ///
    /// Returns the reclaim report. Normal pressure is a no-op. The controller
    /// does not change any limit here; pressure reaction only frees memory and
    /// throttles queues, so a transient spike cannot permanently shrink the
    /// budget.
    pub fn react_to_pressure(
        &mut self,
        ledger: &mut ResourceLedger,
    ) -> Result<ReclaimReport, GovernorError> {
        // `reclaim` already re-publishes admission limits at the end, so the
        // queue gates are throttled in the same pass that frees memory.
        ledger.reclaim_for_pressure()
    }
}

impl Default for DynamicBudgetController {
    fn default() -> Self {
        Self::new()
    }
}

// ===========================================================================
// Engine integration: governed caches, atomic admission, proposals (E04)
// ===========================================================================

/// Poison-tolerant lock helper.
///
/// A governor mutex that was poisoned by a panicking task still holds valid
/// accounting (all mutations are checked and saturating), so refusing to use it
/// would turn one panic into a process-wide resource leak.
fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Byte budget an export may hold in flight before the governor refuses the
/// next start. Mirrors the batch default; a caller may retune it with
/// [`EngineGovernor::set_export_bytes_budget`].
pub const DEFAULT_EXPORT_IN_FLIGHT_BYTES: u64 = 1024 * 1024 * 1024;

/// A cache the engine accounts through the governor.
///
/// The mapping is the contract between the cache implementations and
/// [`EngineGovernor`]: every lookup is recorded through
/// [`EngineGovernor::record_cache_lookup`] so hit rates are real measurements
/// (`Unknown` until at least one lookup has been seen), never estimates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheKind {
    /// Decoded source cache.
    Source,
    /// Preview cache.
    Preview,
    /// Cross-image tile cache.
    Tile,
    /// Portrait intermediate cache.
    Portrait,
    /// Model / session cache.
    Model,
}

impl CacheKind {
    /// Ledger account this cache draws from.
    pub const fn resource(self) -> ResourceId {
        match self {
            Self::Source => ResourceId::SourceCache,
            Self::Preview => ResourceId::PreviewCache,
            Self::Tile => ResourceId::TileCache,
            Self::Portrait => ResourceId::PortraitCache,
            Self::Model => ResourceId::ModelCache,
        }
    }

    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Preview => "preview",
            Self::Tile => "tile",
            Self::Portrait => "portrait",
            Self::Model => "model",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CacheCounter {
    hits: u64,
    lookups: u64,
}

/// Real cache hit/lookup counters.
///
/// A cache with zero recorded lookups reports [`MeasuredValue::Unknown`]: the
/// governor did not observe a hit rate, and a `0.0` would falsely claim it did.
#[derive(Default)]
pub struct CacheHitCounters {
    inner: Mutex<HashMap<CacheKind, CacheCounter>>,
}

impl CacheHitCounters {
    /// An empty counter set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one cache lookup.
    pub fn record(&self, kind: CacheKind, hit: bool) {
        let mut counters = lock_unpoisoned(&self.inner);
        let counter = counters.entry(kind).or_default();
        counter.lookups = counter.lookups.saturating_add(1);
        if hit {
            counter.hits = counter.hits.saturating_add(1);
        }
    }

    /// `(hits, lookups)` observed for one cache.
    pub fn observed(&self, kind: CacheKind) -> (u64, u64) {
        lock_unpoisoned(&self.inner)
            .get(&kind)
            .copied()
            .map(|counter| (counter.hits, counter.lookups))
            .unwrap_or((0, 0))
    }

    /// Measured hit fraction for one cache, or `Unknown` when it was never
    /// sampled.
    pub fn rate(&self, kind: CacheKind) -> MeasuredValue<f32> {
        let (hits, lookups) = self.observed(kind);
        if lookups == 0 {
            MeasuredValue::Unknown
        } else {
            MeasuredValue::known(hits as f32 / lookups as f32)
        }
    }

    /// Contract hit-rate record. Every cache without samples stays `Unknown`.
    pub fn rates(&self) -> CacheHitRates {
        CacheHitRates {
            source_cache: self.rate(CacheKind::Source),
            preview_cache: self.rate(CacheKind::Preview),
            tile_cache: self.rate(CacheKind::Tile),
            portrait_cache: self.rate(CacheKind::Portrait),
            model_cache: self.rate(CacheKind::Model),
        }
    }
}

/// How much the engine trusts a policy or budget proposal.
///
/// Only [`PolicyStatus::Verified`] may execute. `Unverified`, `Invalid` and
/// `Expired` are refused even when Dot recommends them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyStatus {
    /// Evidence backs the policy and it is current.
    Verified,
    /// The policy was produced but its correctness evidence is missing.
    Unverified,
    /// The policy is internally inconsistent or names an illegal value.
    Invalid,
    /// The policy was built for a generation that is no longer live.
    Expired,
}

impl PolicyStatus {
    /// Whether a policy in this state may be executed.
    pub const fn is_executable(self) -> bool {
        matches!(self, Self::Verified)
    }

    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Unverified => "unverified",
            Self::Invalid => "invalid",
            Self::Expired => "expired",
        }
    }
}

/// Who produced a budget proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposalSource {
    /// Dot's AutoTune profile.
    Dot,
    /// An operator or diagnostic tool.
    Operator,
}

/// A budget proposal from Dot (or an operator).
///
/// Dot may suggest new limits, but it never mutates the ledger directly. The
/// governor validates the generation and evidence state, then applies every
/// target atomically through [`DynamicBudgetController::retune_many`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetProposal {
    /// Who produced the proposal.
    pub source: ProposalSource,
    /// Budget generation the proposal was computed against.
    pub based_on_generation: u64,
    /// Evidence state attached to the proposal.
    pub status: PolicyStatus,
    /// Requested limits, applied atomically.
    pub targets: Vec<(ResourceId, u64)>,
    /// Optional human-readable rationale.
    pub note: Option<String>,
}

impl BudgetProposal {
    /// Build a proposal. `status` is deliberately explicit: a caller cannot
    /// accidentally mark a suggestion as verified by omitting it.
    pub fn new(
        source: ProposalSource,
        based_on_generation: u64,
        status: PolicyStatus,
        targets: Vec<(ResourceId, u64)>,
    ) -> Self {
        Self {
            source,
            based_on_generation,
            status,
            targets,
            note: None,
        }
    }
}

/// One in-flight resource commitment issued by [`EngineGovernor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InFlightCommitment {
    /// Commitment id, unique within the governor.
    pub id: u64,
    /// Task that owns the commitment.
    pub task_id: u64,
    /// Budget generation under which the commitment was admitted.
    pub budget_generation: u64,
    /// Ledger grants held by the commitment.
    pub grants: Vec<GrantAmount>,
    /// Export working-set bytes admitted outside the cache byte accounts.
    pub export_bytes: u64,
}

struct CommitmentRecord {
    public: InFlightCommitment,
    tickets: Vec<GrantTicket>,
    export_lease: bool,
}

struct ExportByteBook {
    used: u64,
    budget: u64,
    holders: u64,
}

struct GovernorInner {
    controller: DynamicBudgetController,
    ledger: ResourceLedger,
    commitments: HashMap<u64, CommitmentRecord>,
    next_commitment: u64,
    export_bytes: ExportByteBook,
}

/// Process-wide occupancy/commitment report with the budget generation it
/// belongs to.
///
/// `accounts` comes straight from the ledger's admitted grants, so `used` is
/// real admission accounting rather than an estimate. A consumer must compare
/// `budget_generation` with its own planned generation before acting on it.
#[derive(Clone, Debug, PartialEq)]
pub struct GovernorOccupancy {
    /// Budget generation the ledger currently enforces.
    pub budget_generation: u64,
    /// Per-account admitted/reserved/evicted statistics.
    pub accounts: HashMap<ResourceId, AccountStats>,
    /// Pressure of every pool the topology has.
    pub pools: Vec<PoolPressure>,
    /// Highest pool pressure grade.
    pub peak_pressure: MemoryPressure,
    /// Export working-set bytes currently admitted.
    pub export_bytes_used: u64,
    /// Export working-set budget.
    pub export_bytes_budget: u64,
    /// Live resource commitments.
    pub commitments: Vec<InFlightCommitment>,
    /// Measured cache hit rates (each `Unknown` until sampled).
    pub cache_hits: CacheHitRates,
}

/// What [`EngineGovernor::reserve`] hands back. Dropping it releases every
/// grant; an explicit [`GovernorLease::release`] does the same early.
pub struct GovernorLease {
    governor: Arc<EngineGovernor>,
    id: u64,
    task_id: u64,
    grants: Vec<GrantAmount>,
    export_bytes: u64,
    released: bool,
}

impl GovernorLease {
    fn new(
        governor: Arc<EngineGovernor>,
        id: u64,
        task_id: u64,
        grants: Vec<GrantAmount>,
        export_bytes: u64,
    ) -> Self {
        Self {
            governor,
            id,
            task_id,
            grants,
            export_bytes,
            released: false,
        }
    }

    /// Commitment id.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Owning task id.
    pub fn task_id(&self) -> u64 {
        self.task_id
    }

    /// Grants this lease holds.
    pub fn grants(&self) -> &[GrantAmount] {
        &self.grants
    }

    /// Export working-set bytes this lease holds (zero for cache leases).
    pub fn export_bytes(&self) -> u64 {
        self.export_bytes
    }

    /// Release every grant now. Idempotent with `Drop`.
    pub fn release(mut self) {
        self.release_now();
    }

    fn release_now(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        self.governor.release_commitment(self.id);
    }
}

impl Drop for GovernorLease {
    fn drop(&mut self) {
        self.release_now();
    }
}

impl std::fmt::Debug for GovernorLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GovernorLease")
            .field("id", &self.id)
            .field("task_id", &self.task_id)
            .field("grants", &self.grants)
            .field("export_bytes", &self.export_bytes)
            .field("released", &self.released)
            .finish()
    }
}

/// Shared resource governor used by the engine's caches and by batch export.
///
/// One mutex guards the controller, the ledger and the commitment table, so a
/// multi-resource admission is atomic with respect to every other thread:
/// either every component is reserved and admitted, or nothing is.
///
/// The split of responsibility is deliberate: **Dot proposes**
/// ([`BudgetProposal`]) and **the engine admits** ([`EngineGovernor`]). A
/// proposal is applied only when it names the live generation and carries
/// [`PolicyStatus::Verified`]; a cache/task admission is granted only when the
/// ledger can account for every component at once.
pub struct EngineGovernor {
    inner: Mutex<GovernorInner>,
    cache_hits: CacheHitCounters,
    next_task: AtomicU64,
}

impl EngineGovernor {
    /// Create a governor at the conservative startup defaults.
    pub fn new(topology: MemoryTopology) -> Self {
        Self::from_controller(DynamicBudgetController::new(), topology)
    }

    /// Create an [`Arc`]-shared governor at the conservative defaults.
    pub fn shared(topology: MemoryTopology) -> Arc<Self> {
        Arc::new(Self::new(topology))
    }

    /// Create a governor from an explicit controller and topology.
    pub fn from_controller(controller: DynamicBudgetController, topology: MemoryTopology) -> Self {
        let ledger = controller.make_ledger(topology);
        let export_budget = DEFAULT_EXPORT_IN_FLIGHT_BYTES;
        Self {
            inner: Mutex::new(GovernorInner {
                controller,
                ledger,
                commitments: HashMap::new(),
                next_commitment: 1,
                export_bytes: ExportByteBook {
                    used: 0,
                    budget: export_budget,
                    holders: 0,
                },
            }),
            cache_hits: CacheHitCounters::new(),
            next_task: AtomicU64::new(1),
        }
    }

    /// Allocate a task id for a commitment owner.
    pub fn new_task_id(&self) -> u64 {
        self.next_task.fetch_add(1, Ordering::Relaxed)
    }

    /// Live budget generation. A task compares this with the generation it
    /// planned against to detect a policy change.
    pub fn budget_generation(&self) -> u64 {
        lock_unpoisoned(&self.inner).controller.generation()
    }

    /// Live memory topology.
    pub fn topology(&self) -> MemoryTopology {
        lock_unpoisoned(&self.inner).ledger.topology()
    }

    /// Effective limit of one account.
    pub fn limit(&self, resource: ResourceId) -> u64 {
        lock_unpoisoned(&self.inner).ledger.limit(resource)
    }

    /// Set the export in-flight byte budget. `0` is clamped to one byte so the
    /// account can still admit a serial export rather than deadlocking.
    pub fn set_export_bytes_budget(&self, bytes: u64) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.export_bytes.budget = bytes.max(1);
    }

    /// Current export in-flight byte budget.
    pub fn export_bytes_budget(&self) -> u64 {
        lock_unpoisoned(&self.inner).export_bytes.budget
    }

    /// Current export working-set bytes admitted.
    pub fn export_bytes_used(&self) -> u64 {
        lock_unpoisoned(&self.inner).export_bytes.used
    }

    /// Reserve and admit one account atomically.
    pub fn reserve(
        self: Arc<Self>,
        task_id: u64,
        resource: ResourceId,
        amount: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve_many(task_id, &[GrantAmount { resource, amount }])
    }

    /// Reserve and admit several accounts atomically.
    ///
    /// If any component cannot be admitted, every component already reserved
    /// in this call is released before the error is returned, so a partial
    /// reservation can never be mistaken for a complete one.
    pub fn reserve_many(
        self: Arc<Self>,
        task_id: u64,
        grants: &[GrantAmount],
    ) -> Result<GovernorLease, Refusal> {
        let id = {
            let mut inner = lock_unpoisoned(&self.inner);
            reserve_locked(&mut inner, task_id, grants, 0, false)?
        };
        Ok(GovernorLease::new(
            self,
            id,
            task_id,
            grants.to_vec(),
            0,
        ))
    }

    /// Admit a decoded source frame into the source cache.
    pub fn reserve_source(
        self: Arc<Self>,
        task_id: u64,
        bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve(task_id, ResourceId::SourceCache, bytes)
    }

    /// Admit a RAW decode: one decode slot plus the decoded source bytes.
    pub fn reserve_raw_decode(
        self: Arc<Self>,
        task_id: u64,
        source_bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve_many(
            task_id,
            &[
                GrantAmount {
                    resource: ResourceId::DecodeAdmission,
                    amount: 1,
                },
                GrantAmount {
                    resource: ResourceId::SourceCache,
                    amount: source_bytes.max(1),
                },
            ],
        )
    }

    /// Admit a preview frame into the preview cache.
    pub fn reserve_preview(
        self: Arc<Self>,
        task_id: u64,
        bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve(task_id, ResourceId::PreviewCache, bytes)
    }

    /// Admit a model/session into the model cache.
    pub fn reserve_model(
        self: Arc<Self>,
        task_id: u64,
        bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve(task_id, ResourceId::ModelCache, bytes)
    }

    /// Admit a GPU buffer allocation into the GPU buffer pool.
    pub fn reserve_gpu_buffer(
        self: Arc<Self>,
        task_id: u64,
        bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve(task_id, ResourceId::GpuBufferPool, bytes)
    }

    /// Admit a GPU texture allocation into the GPU texture pool.
    pub fn reserve_gpu_texture(
        self: Arc<Self>,
        task_id: u64,
        bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve(task_id, ResourceId::GpuTexturePool, bytes)
    }

    /// Admit background prefetch bytes. Background work is the first account
    /// eviction takes, so it can never protect foreground work by starving it.
    pub fn reserve_background_prefetch(
        self: Arc<Self>,
        task_id: u64,
        bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        self.reserve(task_id, ResourceId::BackgroundPrefetch, bytes)
    }

    /// Admit one export: an [`ResourceId::ExportAdmission`] slot plus the
    /// export working-set bytes.
    ///
    /// The byte charge is clamped to the export budget, so an export larger
    /// than the whole budget degrades to a serial export instead of being
    /// refused forever. The first export always admits when nothing is in
    /// flight, which is what makes that degradation safe.
    pub fn try_reserve_export(
        self: Arc<Self>,
        task_id: u64,
        bytes: u64,
    ) -> Result<GovernorLease, Refusal> {
        let (id, charge) = {
            let mut inner = lock_unpoisoned(&self.inner);
            let budget = inner.export_bytes.budget.max(1);
            let charge = bytes.max(1).min(budget);
            let available = budget.saturating_sub(inner.export_bytes.used);
            if inner.export_bytes.holders > 0 && charge > available {
                return Err(Refusal::ExportBytesExhausted {
                    requested: bytes,
                    available,
                });
            }
            let grants = [GrantAmount {
                resource: ResourceId::ExportAdmission,
                amount: 1,
            }];
            let id = reserve_locked(&mut inner, task_id, &grants, charge, true)?;
            inner.export_bytes.used = inner.export_bytes.used.saturating_add(charge);
            inner.export_bytes.holders = inner.export_bytes.holders.saturating_add(1);
            (id, charge)
        };
        Ok(GovernorLease::new(
            self,
            id,
            task_id,
            vec![GrantAmount {
                resource: ResourceId::ExportAdmission,
                amount: 1,
            }],
            charge,
        ))
    }

    /// Validate and apply a Dot budget proposal atomically.
    ///
    /// Refused when the proposal is stale, unverified, invalid or expired;
    /// otherwise every target is clamped by the controller's floors/ceilings
    /// and applied in one ledger update.
    pub fn apply_proposal(
        &self,
        proposal: &BudgetProposal,
    ) -> Result<BudgetUpdate, GovernorError> {
        let mut inner = lock_unpoisoned(&self.inner);
        let current = inner.controller.generation();
        if proposal.based_on_generation != current {
            return Err(GovernorError::StaleProposal {
                based_on: proposal.based_on_generation,
                current,
            });
        }
        if !proposal.status.is_executable() {
            return Err(GovernorError::UnverifiedProposal {
                status: proposal.status,
            });
        }
        let GovernorInner {
            controller, ledger, ..
        } = &mut *inner;
        controller.retune_many(ledger, &proposal.targets)
    }

    /// Run a pressure reaction (reclaim + queue throttling) through the
    /// governor's own controller/ledger pair.
    pub fn react_to_pressure(&self) -> Result<ReclaimReport, GovernorError> {
        let mut inner = lock_unpoisoned(&self.inner);
        let GovernorInner {
            controller, ledger, ..
        } = &mut *inner;
        controller.react_to_pressure(ledger)
    }

    /// Register a cache/pool owner that can free evictable bytes.
    pub fn register_reclaimer(&self, target: Box<dyn ReclaimTarget>) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.ledger.register_reclaimer(target);
    }

    /// Register a lease owner that may be revoked under pressure.
    pub fn register_lease_reclaimer(&self, reclaimer: Box<dyn LeaseReclaimer>) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.ledger.register_lease_reclaimer(reclaimer);
    }

    /// Register a queue gate and prime it with the current admission limit.
    pub fn register_queue_gate(&self, gate: Box<dyn QueueGate>) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.ledger.register_queue_gate(gate);
    }

    /// Re-publish admission limits to every registered queue gate.
    pub fn publish_admission_limits(&self) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.ledger.publish_admission_limits();
    }

    /// Record one cache lookup so the hit rate becomes a real measurement.
    pub fn record_cache_lookup(&self, kind: CacheKind, hit: bool) {
        self.cache_hits.record(kind, hit);
    }

    /// Measured cache hit rates. Unsampled caches stay `Unknown`.
    pub fn cache_hit_rates(&self) -> CacheHitRates {
        self.cache_hits.rates()
    }

    /// Snapshot occupancy, pool pressure, commitments and cache hit rates.
    pub fn occupancy(&self) -> GovernorOccupancy {
        let cache_hits = self.cache_hits.rates();
        let guard = lock_unpoisoned(&self.inner);
        let accounts = guard.ledger.snapshot();
        let pools = guard.ledger.pressure().unwrap_or_default();
        let peak_pressure = guard
            .ledger
            .peak_pressure()
            .unwrap_or(MemoryPressure::Critical);
        let mut commitments: Vec<InFlightCommitment> = guard
            .commitments
            .values()
            .map(|record| record.public.clone())
            .collect();
        commitments.sort_unstable_by_key(|commitment| commitment.id);
        GovernorOccupancy {
            budget_generation: guard.controller.generation(),
            accounts,
            pools,
            peak_pressure,
            export_bytes_used: guard.export_bytes.used,
            export_bytes_budget: guard.export_bytes.budget,
            commitments,
            cache_hits,
        }
    }

    /// One live commitment, by id.
    pub fn commitment(&self, id: u64) -> Option<InFlightCommitment> {
        lock_unpoisoned(&self.inner)
            .commitments
            .get(&id)
            .map(|record| record.public.clone())
    }

    /// Set the topology's hardware sizes (the pool kind cannot change).
    pub fn set_topology(&self, topology: MemoryTopology) -> Result<(), GovernorError> {
        lock_unpoisoned(&self.inner).ledger.set_topology(topology)
    }

    fn release_commitment(&self, id: u64) {
        let mut guard = lock_unpoisoned(&self.inner);
        let Some(record) = guard.commitments.remove(&id) else {
            return;
        };
        for ticket in record.tickets {
            let _ = guard.ledger.release(ticket);
        }
        if record.export_lease {
            guard.export_bytes.used = guard
                .export_bytes
                .used
                .saturating_sub(record.public.export_bytes);
            guard.export_bytes.holders = guard.export_bytes.holders.saturating_sub(1);
        }
    }
}

/// Process-wide governor shared by the engine's caches and by batch export.
///
/// Caches (source/RAW/preview/model), the GPU buffer/texture pools, background
/// prefetch and the export path are all supposed to draw from one ledger, so
/// that one task's reservation is visible to every other task. A backend that
/// has probed the machine should install its topology with
/// [`install_global_governor`] once at startup; otherwise the first caller gets
/// the conservative discrete default.
pub fn global_governor() -> &'static Arc<EngineGovernor> {
    GLOBAL.get_or_init(|| Arc::new(EngineGovernor::default()))
}

/// Install the process-wide governor, typically right after hardware probing.
///
/// Returns the existing governor in `Err` when one was already installed (or
/// already created by a [`global_governor`] call); the caller must not replace a
/// live governor, because tasks may already hold leases on it.
pub fn install_global_governor(governor: Arc<EngineGovernor>) -> Result<(), Arc<EngineGovernor>> {
    GLOBAL.set(governor)
}

static GLOBAL: OnceLock<Arc<EngineGovernor>> = OnceLock::new();

impl Default for EngineGovernor {
    fn default() -> Self {
        // Without a probed topology the conservative interpretation is a
        // discrete machine with no declared hardware cap: the policy limits are
        // the bounds. A backend that knows better calls `set_topology`.
        Self::new(MemoryTopology::Discrete {
            host_bytes: 0,
            device_bytes: 0,
        })
    }
}

impl std::fmt::Debug for EngineGovernor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let occupancy = self.occupancy();
        f.debug_struct("EngineGovernor")
            .field("budget_generation", &occupancy.budget_generation)
            .field("peak_pressure", &occupancy.peak_pressure)
            .field("commitments", &occupancy.commitments.len())
            .field("export_bytes_used", &occupancy.export_bytes_used)
            .finish()
    }
}

/// Reserve and admit `grants` then record one commitment. Caller holds the
/// governor mutex, which is what makes the whole operation atomic.
fn reserve_locked(
    inner: &mut GovernorInner,
    task_id: u64,
    grants: &[GrantAmount],
    export_bytes: u64,
    export_lease: bool,
) -> Result<u64, Refusal> {
    if grants.is_empty() {
        return Err(Refusal::Invalid {
            detail: "admission needs at least one resource account".to_owned(),
        });
    }
    let id = inner.next_commitment;
    inner.next_commitment = inner.next_commitment.saturating_add(1);

    let mut tickets = Vec::with_capacity(grants.len());
    for grant in grants {
        match inner
            .ledger
            .reserve(task_id, grant.resource, grant.amount)
        {
            Ok(ticket) => tickets.push(ticket),
            Err(error) => {
                for ticket in tickets {
                    let _ = inner.ledger.release(ticket);
                }
                return Err(error);
            }
        }
    }
    for ticket in &tickets {
        if let Err(error) = inner.ledger.admit(*ticket) {
            for ticket in &tickets {
                let _ = inner.ledger.release(*ticket);
            }
            return Err(error);
        }
    }
    inner.commitments.insert(
        id,
        CommitmentRecord {
            public: InFlightCommitment {
                id,
                task_id,
                budget_generation: inner.ledger.generation(),
                grants: grants.to_vec(),
                export_bytes,
            },
            tickets,
            export_lease,
        },
    );
    Ok(id)
}

// ===========================================================================
// Runtime telemetry and output timing (E05)
// ===========================================================================

/// Source of the measurements behind a [`RuntimePressureSnapshot`].
///
/// Every method returns a [`MeasuredValue`]. A producer that cannot measure a
/// metric returns `Unknown`; it must never substitute a plausible default. The
/// engine ships two implementations:
///
/// * [`UnknownTelemetry`] measures nothing.
/// * [`GovernorTelemetry`] measures queue occupancy and cache hit rates from a
///   live [`EngineGovernor`]; CPU load, RAM/VRAM totals and thermal state stay
///   `Unknown` until a platform probe is composed in.
pub trait TelemetryProvider: Send + Sync {
    /// Process monotonic milliseconds.
    fn monotonic_ms(&self) -> u64;

    /// Unix epoch milliseconds, when a trusted wall clock exists.
    fn unix_ms(&self) -> MeasuredValue<u64> {
        MeasuredValue::Unknown
    }

    /// Component that produced the stamp.
    fn stamp_source(&self) -> MeasuredValue<String> {
        MeasuredValue::Unknown
    }

    /// Application lifecycle phase.
    fn app_lifecycle(&self) -> AppLifecycle {
        AppLifecycle::Unknown
    }

    /// Memory pressure and totals.
    fn memory(&self) -> PressureMemory;

    /// Device utilisation fractions.
    fn utilization(&self) -> Utilization;

    /// Queue occupancy.
    fn queues(&self) -> QueuePressure;

    /// Interactive latency samples.
    fn interaction(&self) -> InteractionLatency;

    /// Measured cache hit rates.
    fn caches(&self) -> CacheHitRates {
        CacheHitRates {
            source_cache: MeasuredValue::Unknown,
            preview_cache: MeasuredValue::Unknown,
            tile_cache: MeasuredValue::Unknown,
            portrait_cache: MeasuredValue::Unknown,
            model_cache: MeasuredValue::Unknown,
        }
    }

    /// Thermal and power state.
    fn thermal(&self) -> ThermalPowerState;
}

/// A provider that refuses to guess any metric.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnknownTelemetry {
    /// Monotonic timestamp to stamp the snapshot with.
    pub monotonic_ms: u64,
}

impl UnknownTelemetry {
    /// A provider stamped at an explicit monotonic time.
    pub const fn at(monotonic_ms: u64) -> Self {
        Self { monotonic_ms }
    }

    /// A provider stamped with the process monotonic clock.
    pub fn now() -> Self {
        Self {
            monotonic_ms: process_monotonic_ms(),
        }
    }
}

impl TelemetryProvider for UnknownTelemetry {
    fn monotonic_ms(&self) -> u64 {
        self.monotonic_ms
    }

    fn memory(&self) -> PressureMemory {
        PressureMemory {
            available_bytes: MeasuredValue::Unknown,
            ram_used_bytes: MeasuredValue::Unknown,
            ram_total_bytes: MeasuredValue::Unknown,
            vram_used_bytes: MeasuredValue::Unknown,
            vram_total_bytes: MeasuredValue::Unknown,
            uma_shared_pool: false,
        }
    }

    fn utilization(&self) -> Utilization {
        Utilization {
            cpu: MeasuredValue::Unknown,
            gpu: MeasuredValue::Unknown,
            npu: MeasuredValue::Unknown,
        }
    }

    fn queues(&self) -> QueuePressure {
        QueuePressure {
            waiting_tasks: MeasuredValue::Unknown,
            in_flight_tasks: MeasuredValue::Unknown,
            decode_waiting: MeasuredValue::Unknown,
            export_waiting: MeasuredValue::Unknown,
            average_wait_ms: MeasuredValue::Unknown,
        }
    }

    fn interaction(&self) -> InteractionLatency {
        InteractionLatency {
            last_input_to_present_ms: MeasuredValue::Unknown,
            p95_input_to_present_ms: MeasuredValue::Unknown,
        }
    }

    fn thermal(&self) -> ThermalPowerState {
        ThermalPowerState {
            temperature_c: MeasuredValue::Unknown,
            throttling: MeasuredValue::Unknown,
            power_source: MeasuredValue::Unknown,
            battery_percent: MeasuredValue::Unknown,
        }
    }
}

/// Telemetry backed by a live [`EngineGovernor`].
///
/// In-flight queue counts and cache hit rates are real ledger observations.
/// Waiting-task counts are not tracked by the governor at all, so they stay
/// `Unknown`; the ledger's `reserved` counter is a grant that is reserved and
/// admitted under one lock and is never observably non-zero, so it must not be
/// reported as a queue depth. Metrics this adapter cannot observe (CPU/GPU
/// load, system RAM/VRAM totals, thermal state, interactive latency) are
/// likewise reported as `Unknown` rather than fabricated.
pub struct GovernorTelemetry {
    /// Governor whose ledger supplies queue and cache measurements.
    pub governor: Arc<EngineGovernor>,
    /// Monotonic timestamp to stamp the snapshot with.
    pub monotonic_ms: u64,
}

impl TelemetryProvider for GovernorTelemetry {
    fn monotonic_ms(&self) -> u64 {
        self.monotonic_ms
    }

    fn memory(&self) -> PressureMemory {
        let occupancy = self.governor.occupancy();
        let available = if occupancy.pools.is_empty() {
            MeasuredValue::Unknown
        } else {
            MeasuredValue::known(
                occupancy
                    .pools
                    .iter()
                    .fold(0u64, |sum, pool| sum.saturating_add(pool.free())),
            )
        };
        PressureMemory {
            available_bytes: available,
            // The ledger knows how many bytes *it* admitted, not how much
            // resident RAM the process uses; reporting the former as the latter
            // would mislabel engine accounting as an OS measurement.
            ram_used_bytes: MeasuredValue::Unknown,
            ram_total_bytes: MeasuredValue::Unknown,
            vram_used_bytes: MeasuredValue::Unknown,
            vram_total_bytes: MeasuredValue::Unknown,
            uma_shared_pool: occupancy.pools.len() == 1
                && self.governor.topology().is_unified(),
        }
    }

    fn utilization(&self) -> Utilization {
        Utilization {
            cpu: MeasuredValue::Unknown,
            gpu: MeasuredValue::Unknown,
            npu: MeasuredValue::Unknown,
        }
    }

    fn queues(&self) -> QueuePressure {
        let occupancy = self.governor.occupancy();
        let slot_used = |resource: ResourceId| {
            occupancy
                .accounts
                .get(&resource)
                .map(|stats| stats.used)
                .unwrap_or(0)
        };
        let in_flight = slot_used(ResourceId::CpuWorkers)
            .saturating_add(slot_used(ResourceId::GpuInFlight))
            .saturating_add(slot_used(ResourceId::DecodeAdmission))
            .saturating_add(slot_used(ResourceId::ExportAdmission));
        QueuePressure {
            // The governor does not track tasks waiting to *try* an admission;
            // only admitted reservations are visible, and a reservation is made
            // and admitted under one lock so it is never observable on its own.
            // Waiting depth therefore stays Unknown rather than a fabricated 0.
            waiting_tasks: MeasuredValue::Unknown,
            in_flight_tasks: MeasuredValue::known(saturating_u32(in_flight)),
            decode_waiting: MeasuredValue::Unknown,
            export_waiting: MeasuredValue::Unknown,
            average_wait_ms: MeasuredValue::Unknown,
        }
    }

    fn interaction(&self) -> InteractionLatency {
        InteractionLatency {
            last_input_to_present_ms: MeasuredValue::Unknown,
            p95_input_to_present_ms: MeasuredValue::Unknown,
        }
    }

    fn caches(&self) -> CacheHitRates {
        self.governor.cache_hit_rates()
    }

    fn thermal(&self) -> ThermalPowerState {
        ThermalPowerState {
            temperature_c: MeasuredValue::Unknown,
            throttling: MeasuredValue::Unknown,
            power_source: MeasuredValue::Unknown,
            battery_percent: MeasuredValue::Unknown,
        }
    }
}

fn saturating_u32(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Process monotonic milliseconds.
pub fn process_monotonic_ms() -> u64 {
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    let elapsed = START.get_or_init(Instant::now).elapsed();
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

/// Collect one [`RuntimePressureSnapshot`] from `provider`.
///
/// Every value is copied from the provider verbatim. The overall
/// [`Confidence`] is `Measured` only when every modelled group is fully known;
/// when nothing is known it is `Unknown`; a partially measured record is
/// `Estimated` **as a coverage statement about the whole record**, while each
/// individual missing value stays `Unknown`. No value is interpolated or
/// guessed to raise the grade.
pub fn collect_runtime_snapshot(provider: &dyn TelemetryProvider) -> RuntimePressureSnapshot {
    let mut snapshot = RuntimePressureSnapshot {
        contract_version: CONTRACT_VERSION.to_owned(),
        telemetry: TelemetryStamp {
            monotonic_ms: provider.monotonic_ms(),
            unix_ms: provider.unix_ms(),
            source: provider.stamp_source(),
        },
        confidence: Confidence::Unknown,
        app_lifecycle: provider.app_lifecycle(),
        memory: provider.memory(),
        utilization: provider.utilization(),
        queues: provider.queues(),
        interaction: provider.interaction(),
        caches: provider.caches(),
        thermal: provider.thermal(),
    };
    snapshot.confidence = snapshot_confidence(&snapshot);
    snapshot
}

fn all_known<T>(values: &[&MeasuredValue<T>]) -> bool {
    values.iter().all(|value| value.is_known())
}

fn snapshot_confidence(snapshot: &RuntimePressureSnapshot) -> Confidence {
    let memory = &snapshot.memory;
    let memory_known = all_known(&[
        &memory.available_bytes,
        &memory.ram_used_bytes,
        &memory.ram_total_bytes,
        &memory.vram_used_bytes,
        &memory.vram_total_bytes,
    ]);
    let utilization_known = all_known(&[
        &snapshot.utilization.cpu,
        &snapshot.utilization.gpu,
        &snapshot.utilization.npu,
    ]);
    // The queue record mixes `u32` counts with an `f32` wait, so it is checked
    // field by field rather than through the homogeneous helper.
    let queues = &snapshot.queues;
    let queues_known = queues.waiting_tasks.is_known()
        && queues.in_flight_tasks.is_known()
        && queues.decode_waiting.is_known()
        && queues.export_waiting.is_known()
        && queues.average_wait_ms.is_known();
    let interaction_known = all_known(&[
        &snapshot.interaction.last_input_to_present_ms,
        &snapshot.interaction.p95_input_to_present_ms,
    ]);
    let caches_known = all_known(&[
        &snapshot.caches.source_cache,
        &snapshot.caches.preview_cache,
        &snapshot.caches.tile_cache,
        &snapshot.caches.portrait_cache,
        &snapshot.caches.model_cache,
    ]);
    // The thermal record mixes `f32`, `bool` and `String` values.
    let thermal = &snapshot.thermal;
    let thermal_known = thermal.temperature_c.is_known()
        && thermal.throttling.is_known()
        && thermal.power_source.is_known()
        && thermal.battery_percent.is_known();
    let groups = [
        memory_known,
        utilization_known,
        queues_known,
        interaction_known,
        caches_known,
        thermal_known,
    ];
    let known = groups.iter().filter(|known| **known).count();
    if known == groups.len() {
        Confidence::Measured
    } else if known == 0 {
        Confidence::Unknown
    } else {
        Confidence::Estimated
    }
}

/// What a timing measurement actually is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimingOrigin {
    /// Fresh work executed and was timed end to end.
    Measured,
    /// Work came from a cache; the duration is a cache-read latency and must
    /// not be reported as output time.
    CacheRead,
    /// A predicted or derived duration. Never reportable as measured.
    Estimated,
    /// Nothing was timed.
    Unknown,
}

impl TimingOrigin {
    /// Whether this duration may be reported as measured output time.
    pub const fn is_measured(self) -> bool {
        matches!(self, Self::Measured)
    }

    /// Stable lowercase identifier for logs and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::CacheRead => "cache_read",
            Self::Estimated => "estimated",
            Self::Unknown => "unknown",
        }
    }
}

/// Whole-output timing with its provenance.
///
/// A cache-read or estimated duration is kept in the same type so a caller can
/// log it, but [`OutputTiming::as_elapsed_time`] returns `None` for both: only
/// [`TimingOrigin::Measured`] becomes a [`ElapsedTime`] contract value. This is
/// the type-level enforcement of "never present an estimate as a measurement".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputTiming {
    /// What the duration represents.
    pub origin: TimingOrigin,
    /// End-to-end duration in microseconds.
    pub total_output_us: MeasuredValue<u64>,
    /// Device kernel time, when measured.
    pub kernel_us: MeasuredValue<u64>,
    /// Transfer time, when measured.
    pub transfer_us: MeasuredValue<u64>,
}

impl OutputTiming {
    /// Fresh execution timed end to end.
    pub const fn measured(total_output_us: u64) -> Self {
        Self {
            origin: TimingOrigin::Measured,
            total_output_us: MeasuredValue::known(total_output_us),
            kernel_us: MeasuredValue::Unknown,
            transfer_us: MeasuredValue::Unknown,
        }
    }

    /// A cache-read latency. It is recorded, but it is not output time.
    pub const fn cache_read(micros: u64) -> Self {
        Self {
            origin: TimingOrigin::CacheRead,
            total_output_us: MeasuredValue::known(micros),
            kernel_us: MeasuredValue::Unknown,
            transfer_us: MeasuredValue::Unknown,
        }
    }

    /// A predicted duration. It is recorded as an estimate, never as output
    /// time.
    pub const fn estimated(micros: u64) -> Self {
        Self {
            origin: TimingOrigin::Estimated,
            total_output_us: MeasuredValue::known(micros),
            kernel_us: MeasuredValue::Unknown,
            transfer_us: MeasuredValue::Unknown,
        }
    }

    /// Nothing was timed.
    pub const fn unknown() -> Self {
        Self {
            origin: TimingOrigin::Unknown,
            total_output_us: MeasuredValue::Unknown,
            kernel_us: MeasuredValue::Unknown,
            transfer_us: MeasuredValue::Unknown,
        }
    }

    /// Attach a measured kernel time.
    pub fn with_kernel_us(mut self, kernel_us: u64) -> Self {
        if self.origin.is_measured() {
            self.kernel_us = MeasuredValue::known(kernel_us);
        }
        self
    }

    /// Attach a measured transfer time.
    pub fn with_transfer_us(mut self, transfer_us: u64) -> Self {
        if self.origin.is_measured() {
            self.transfer_us = MeasuredValue::known(transfer_us);
        }
        self
    }

    /// Whether this may be reported as measured output time.
    pub fn is_reportable_measured(&self) -> bool {
        self.origin.is_measured() && self.total_output_us.is_known()
    }

    /// The contract [`ElapsedTime`], or `None` for cache-read/estimated/unknown
    /// timings.
    pub fn as_elapsed_time(&self) -> Option<ElapsedTime> {
        if !self.is_reportable_measured() {
            return None;
        }
        Some(ElapsedTime {
            total_output_us: self.total_output_us.copied()?,
            kernel_us: self.kernel_us.clone(),
            transfer_us: self.transfer_us.clone(),
        })
    }

    /// Validate that a `Measured` claim actually carries a duration.
    pub fn validate(&self) -> Result<(), TimingError> {
        if self.origin == TimingOrigin::Measured && self.total_output_us.is_unknown() {
            return Err(TimingError::MeasuredTimeUnknown);
        }
        Ok(())
    }
}

/// Why a timing record is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimingError {
    /// A record claimed `Measured` but carried no duration.
    MeasuredTimeUnknown,
}

impl std::fmt::Display for TimingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MeasuredTimeUnknown => {
                write!(f, "measured timing has no duration")
            }
        }
    }
}

impl std::error::Error for TimingError {}

/// Accumulates output timings while keeping cache reads and estimates out of
/// the measured output series.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TimingLedger {
    measured: u64,
    cache_reads: u64,
    unknown: u64,
    last_measured: Option<OutputTiming>,
}

impl TimingLedger {
    /// Record one timing.
    pub fn record(&mut self, timing: OutputTiming) -> Result<(), TimingError> {
        timing.validate()?;
        match timing.origin {
            TimingOrigin::Measured => {
                self.measured = self.measured.saturating_add(1);
                self.last_measured = Some(timing);
            }
            TimingOrigin::CacheRead => {
                self.cache_reads = self.cache_reads.saturating_add(1);
            }
            TimingOrigin::Estimated | TimingOrigin::Unknown => {
                self.unknown = self.unknown.saturating_add(1);
            }
        }
        Ok(())
    }

    /// Measured samples recorded.
    pub const fn measured_count(&self) -> u64 {
        self.measured
    }

    /// Cache-read samples recorded.
    pub const fn cache_read_count(&self) -> u64 {
        self.cache_reads
    }

    /// Estimated or unknown samples recorded.
    pub const fn unknown_count(&self) -> u64 {
        self.unknown
    }

    /// Most recent measured whole-output duration, or `Unknown` when none was
    /// ever measured. Cache reads and estimates never populate this.
    pub fn reportable_output_us(&self) -> MeasuredValue<u64> {
        match &self.last_measured {
            Some(timing) => timing.total_output_us.clone(),
            None => MeasuredValue::Unknown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    fn identity(backend: BackendKind, device: u64, context: u64, generation: u64) -> DeviceIdentity {
        DeviceIdentity::new(
            backend,
            DeviceId::new(device),
            ContextId::new(context),
            Generation::new(generation),
        )
    }

    fn budget() -> LiveBudget {
        let controller = DynamicBudgetController::new();
        controller.budget().clone()
    }

    fn discrete_ledger() -> ResourceLedger {
        ResourceLedger::new(&budget(), false)
    }

    // -- A04: identity ------------------------------------------------------

    #[test]
    fn same_identity_validates() {
        let domain = DeviceDomain::new(identity(BackendKind::Vulkan, 1, 7, 3));
        let buffer = Buffer::new(domain.identity(), 4096);
        let texture = Texture::new(domain.identity(), 1920, 1080, 4);
        let tensor = Tensor::new(domain.identity(), 1024, 4);
        assert_eq!(domain.check_buffer(&buffer), Ok(()));
        assert_eq!(domain.check_texture(&texture), Ok(()));
        assert_eq!(domain.check_tensor(&tensor), Ok(()));
        assert_eq!(texture.byte_size(), Ok(1920 * 1080 * 4));
        assert_eq!(tensor.byte_size(), Ok(4096));
    }

    #[test]
    fn foreign_backend_device_and_context_are_rejected() {
        let domain = DeviceDomain::new(identity(BackendKind::D3d12, 1, 2, 1));

        let other_backend = Buffer::new(identity(BackendKind::Vulkan, 1, 2, 1), 64);
        assert_eq!(
            domain.check_buffer(&other_backend),
            Err(OwnershipError::BackendMismatch {
                expected: BackendKind::D3d12,
                found: BackendKind::Vulkan,
            })
        );

        let other_device = Buffer::new(identity(BackendKind::D3d12, 2, 2, 1), 64);
        assert_eq!(
            domain.check_buffer(&other_device),
            Err(OwnershipError::DeviceMismatch {
                expected: DeviceId::new(1),
                found: DeviceId::new(2),
            })
        );

        let other_context = Texture::new(identity(BackendKind::D3d12, 1, 3, 1), 8, 8, 4);
        assert_eq!(
            domain.check_texture(&other_context),
            Err(OwnershipError::ContextMismatch {
                expected: ContextId::new(2),
                found: ContextId::new(3),
            })
        );
    }

    #[test]
    fn recreating_context_invalidates_old_handles() {
        let mut domain = DeviceDomain::new(identity(BackendKind::Cuda, 1, 1, 1));
        let old = Buffer::new(domain.identity(), 128);
        assert_eq!(domain.check_buffer(&old), Ok(()));

        let generation = domain.recreate_context().expect("generation bump");
        assert_eq!(generation, Generation::new(2));

        assert_eq!(
            domain.check_buffer(&old),
            Err(OwnershipError::StaleGeneration {
                expected: Generation::new(2),
                found: Generation::new(1),
            })
        );

        // A handle from the new lifetime is accepted, and the identity still
        // names the same physical device.
        let fresh = Buffer::new(domain.identity(), 128);
        assert_eq!(domain.check_buffer(&fresh), Ok(()));
        assert!(old.identity().same_instance(&fresh.identity()));
        assert_ne!(old.identity(), fresh.identity());
    }

    #[test]
    fn generation_does_not_wrap() {
        let max = Generation::new(u64::MAX);
        assert_eq!(max.bump(), Err(OwnershipError::GenerationOverflow));
    }

    #[test]
    fn handles_can_be_stamped_at_creation_and_revalidated_later() {
        // A queue boundary is simulated by creating the handle on one
        // identity and validating it against another that may have moved on.
        let created = identity(BackendKind::Vulkan, 1, 1, 1);
        let mut domain = DeviceDomain::new(created);
        let buffer = Buffer::new(created, 64 * MIB);
        let texture = Texture::new(created, 4096, 4096, 8);
        let tensor = Tensor::new(created, 1 << 20, 2);

        // Same device, context recreated: all three become stale.
        domain.recreate_context().expect("bump");
        for result in [
            domain.check_buffer(&buffer),
            domain.check_texture(&texture),
            domain.check_tensor(&tensor),
        ] {
            assert!(matches!(result, Err(OwnershipError::StaleGeneration { .. })));
        }

        // A device switch is reported as a device mismatch even if the
        // generation also changed: the more fundamental cause wins.
        let mut other = DeviceDomain::new(identity(BackendKind::Vulkan, 2, 1, 9));
        assert!(matches!(
            other.validate_object(&buffer),
            Err(OwnershipError::DeviceMismatch { .. })
        ));
        other.recreate_context().expect("bump");
        assert!(matches!(
            other.validate_object(&buffer),
            Err(OwnershipError::DeviceMismatch { .. })
        ));
    }

    #[test]
    fn topology_kind_cannot_change_on_a_live_ledger() {
        let mut ledger = discrete_ledger();
        assert_eq!(
            ledger.set_topology(MemoryTopology::Unified { pool_bytes: 1 }),
            Err(GovernorError::TopologyMismatch)
        );
        assert_eq!(
            ledger.set_topology(MemoryTopology::Discrete {
                host_bytes: 1,
                device_bytes: 1,
            }),
            Ok(())
        );
    }

    #[test]
    fn oversized_texture_is_rejected_not_wrapped() {
        let domain = DeviceDomain::new(identity(BackendKind::Metal, 1, 1, 1));
        let huge = Texture::new(domain.identity(), u32::MAX, u32::MAX, u32::MAX);
        assert_eq!(
            domain.check_texture(&huge),
            Err(OwnershipError::SizeOverflow {
                kind: ResourceKind::Texture,
            })
        );
    }

    // -- Ledger lifecycle ---------------------------------------------------

    #[test]
    fn failed_task_releases_all_its_grants() {
        let mut ledger = discrete_ledger();
        let _a = ledger
            .admit_new(42, ResourceId::PreviewCache, 4 * MIB)
            .expect("admit a");
        let _b = ledger
            .admit_new(42, ResourceId::TileCache, 2 * MIB)
            .expect("admit b");
        let _other = ledger
            .admit_new(7, ResourceId::TileCache, 1 * MIB)
            .expect("admit other");

        assert_eq!(ledger.release_task(42), 2);
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 0);
        assert_eq!(ledger.stats(ResourceId::TileCache).used, 1 * MIB);
        assert_eq!(ledger.events().failed_task_releases, 1);

        // Idempotent: a second failure sweep releases nothing.
        assert_eq!(ledger.release_task(42), 0);
    }

    #[test]
    fn leases_protect_bytes_and_die_with_their_ticket() {
        let mut ledger = discrete_ledger();
        let ticket = ledger
            .admit_new(1, ResourceId::SourceCache, 8 * MIB)
            .expect("admit");
        let cache_only = ledger
            .admit_new(2, ResourceId::SourceCache, 8 * MIB)
            .expect("admit cache-only");

        ledger
            .register_lease(ticket, ResourceId::SourceCache, 6 * MIB)
            .expect("lease");
        assert_eq!(ledger.leased_bytes(ResourceId::SourceCache), 6 * MIB);

        // 16 MiB is used and 6 MiB is leased, so only 10 MiB may be evicted.
        assert_eq!(ledger.evict(100 * MIB), Ok(10 * MIB));
        assert_eq!(ledger.stats(ResourceId::SourceCache).used, 6 * MIB);

        // Releasing the leased ticket returns its lease; releasing the plain
        // cache grant afterwards returns the rest, leaving the account empty.
        ledger.release(ticket).expect("release leased");
        assert_eq!(ledger.leased_bytes(ResourceId::SourceCache), 0);
        ledger.release(cache_only).expect("release cache-only");
        assert_eq!(ledger.stats(ResourceId::SourceCache).used, 0);
    }

    #[test]
    fn lease_requires_a_registered_owner_when_owners_exist() {
        let mut ledger = discrete_ledger();
        let ticket = ledger
            .admit_new(5, ResourceId::TileCache, 4 * MIB)
            .expect("admit");
        ledger.register_lease_reclaimer(Box::new(FakeLease {
            task: 6,
            resource: ResourceId::TileCache,
            bytes: 0,
        }));
        // The only owner belongs to task 6, so task 5's lease is refused.
        assert!(matches!(
            ledger.register_lease(ticket, ResourceId::TileCache, 4 * MIB),
            Err(Refusal::Invalid { .. })
        ));
    }

    #[test]
    fn allocating_more_on_an_active_grant_is_fully_released() {
        let mut ledger = discrete_ledger();
        let ticket = ledger
            .admit_new(1, ResourceId::TileCache, 4 * MIB)
            .expect("admit");
        ledger.allocate(ticket, 3 * MIB).expect("allocate");
        assert_eq!(ledger.stats(ResourceId::TileCache).used, 7 * MIB);
        assert_eq!(ledger.stats(ResourceId::TileCache).reserved, 0);

        // All 7 MiB come back; nothing is stranded in `reserved`.
        ledger.release(ticket).expect("release");
        assert_eq!(ledger.stats(ResourceId::TileCache).used, 0);
        assert_eq!(ledger.stats(ResourceId::TileCache).reserved, 0);
        assert_eq!(
            ledger.available(ResourceId::TileCache),
            Ok(ledger.limit(ResourceId::TileCache))
        );
    }

    #[test]
    fn lease_larger_than_usage_is_refused() {
        let mut ledger = discrete_ledger();
        let ticket = ledger
            .admit_new(1, ResourceId::TileCache, 1 * MIB)
            .expect("admit");
        assert!(matches!(
            ledger.register_lease(ticket, ResourceId::TileCache, 2 * MIB),
            Err(Refusal::Invalid { .. })
        ));
    }

    #[test]
    fn shrink_evicts_only_unleased_bytes() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Discrete {
            host_bytes: 2 * 1024 * MIB,
            device_bytes: 1024 * MIB,
        });
        let leased = ledger
            .admit_new(1, ResourceId::PreviewCache, 32 * MIB)
            .expect("leased admit");
        ledger
            .register_lease(leased, ResourceId::PreviewCache, 32 * MIB)
            .expect("lease");
        ledger
            .admit_new(2, ResourceId::PreviewCache, 32 * MIB)
            .expect("unleased admit");

        // Preview cache's floor is 64 MiB, so 8 MiB clamps up to it.
        let update = controller
            .retune(&mut ledger, ResourceId::PreviewCache, 8 * MIB)
            .expect("retune");
        assert_eq!(update.generation, 1);
        assert_eq!(update.changes.len(), 1);
        assert_eq!(update.changes[0].after, 64 * MIB);
        assert!(update.changes[0].was_clamped());
        // 64 MiB are used, the new limit is 64 MiB: nothing needs evicting.
        assert_eq!(update.evicted_bytes, 0);
        assert_eq!(ledger.generation(), 1);

        // The lease still protects its half; the unleased half is evictable.
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 32 * MIB);
        assert_eq!(ledger.evict(100 * MIB), Ok(32 * MIB));
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 32 * MIB);
    }

    #[test]
    fn retune_clamps_to_floor_and_ceiling() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Discrete {
            host_bytes: 1024 * MIB,
            device_bytes: 1024 * MIB,
        });

        let low = controller
            .retune(&mut ledger, ResourceId::SourceCache, 0)
            .expect("retune low");
        assert_eq!(low.changes[0].after, 256 * MIB);
        assert!(low.changes[0].was_clamped());

        let high = controller
            .retune(&mut ledger, ResourceId::SourceCache, u64::MAX)
            .expect("retune high");
        assert_eq!(
            high.changes[0].after,
            controller.limits().absolute_ceiling_bytes
        );
    }

    #[test]
    fn set_floor_rejects_a_slot_floor_above_the_absolute_ceiling() {
        let mut controller = DynamicBudgetController::new();
        // Slot accounts obey the same absolute ceiling as byte accounts; a
        // floor of u64::MAX would otherwise lift the slot ceiling with it.
        assert_eq!(
            controller.set_floor(ResourceId::CpuWorkers, u64::MAX),
            Err(GovernorError::InconsistentBounds {
                resource: ResourceId::CpuWorkers,
            })
        );
        assert_eq!(controller.budget().limit(ResourceId::CpuWorkers), 8);

        // A floor within the ceiling is accepted and lifts the live limit.
        controller
            .set_floor(ResourceId::CpuWorkers, 16)
            .expect("slot floor");
        assert_eq!(controller.budget().limit(ResourceId::CpuWorkers), 16);
        assert_eq!(
            controller.limits().bounds[&ResourceId::CpuWorkers].floor,
            16
        );
    }

    #[test]
    fn unknown_resource_is_rejected_atomically() {
        let mut stripped = DynamicLimits::conservative_defaults();
        stripped.bounds.remove(&ResourceId::TileCache);
        let mut controller = DynamicBudgetController::from_limits(stripped);
        let mut ledger = controller.make_ledger(MemoryTopology::Discrete {
            host_bytes: 1024 * MIB,
            device_bytes: 1024 * MIB,
        });
        let before = controller.budget().clone();
        assert_eq!(
            controller.retune_many(
                &mut ledger,
                &[
                    (ResourceId::ModelCache, 200 * MIB),
                    (ResourceId::TileCache, 100 * MIB),
                ],
            ),
            Err(GovernorError::UnknownResource(ResourceId::TileCache))
        );
        assert_eq!(controller.budget(), &before);
    }

    // -- A05: topology and pressure ----------------------------------------

    #[test]
    fn uma_ledger_counts_cpu_and_gpu_in_one_pool() {
        let controller = DynamicBudgetController::new();
        let budget = controller.budget().clone();
        // Declare a 2 GiB physical pool, smaller than the policy's 1.5 GiB
        // source cache + 512 MiB preview + 512 MiB tensor + 3 GiB of GPU
        // pools, so the hardware bound is what binds.
        let mut ledger = ResourceLedger::with_topology(
            &budget,
            MemoryTopology::Unified {
                pool_bytes: 2048 * MIB,
            },
        );
        assert!(ledger.uma_shared_pool());
        assert_eq!(
            ledger.topology().pool_of(ResourceId::SourceCache),
            MemoryPool::Shared
        );
        assert_eq!(
            ledger.topology().pool_of(ResourceId::GpuBufferPool),
            MemoryPool::Shared
        );
        assert_eq!(ledger.pool_capacity(MemoryPool::Shared), 2048 * MIB);

        ledger
            .admit_new(1, ResourceId::SourceCache, 64 * MIB)
            .expect("host admit");
        ledger
            .admit_new(2, ResourceId::GpuBufferPool, 1024 * MIB)
            .expect("device admit");
        assert_eq!(ledger.pool_usage(MemoryPool::Shared), Ok(1088 * MIB));
        // GPU bytes consumed shared headroom: the source cache has its own
        // 1.5 GiB minus 64 MiB left, but only 2 GiB minus 1088 MiB of pool,
        // so the pool is the binding constraint.
        assert_eq!(
            ledger.available(ResourceId::SourceCache),
            Ok(2048 * MIB - 1088 * MIB)
        );
        // Filling past the physical pool is refused even though the account
        // limit alone would allow it: only 960 MiB of pool is free. The
        // account still has 1472 MiB of its own limit, so the pool is
        // reported as the reason.
        assert!(matches!(
            ledger.admit_new(3, ResourceId::SourceCache, 1000 * MIB),
            Err(Refusal::SharedPoolExhausted { .. })
        ));
    }

    #[test]
    fn retuning_a_limit_moves_the_effective_pool() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Unified { pool_bytes: 0 });
        let before = ledger.pool_capacity(MemoryPool::Shared);

        controller
            .retune(&mut ledger, ResourceId::SourceCache, 256 * MIB)
            .expect("shrink");
        let after = ledger.pool_capacity(MemoryPool::Shared);
        assert_eq!(after, before - (1536 * MIB - 256 * MIB));
    }

    #[test]
    fn discrete_ledger_separates_host_and_vram() {
        let controller = DynamicBudgetController::new();
        let budget = controller.budget().clone();
        // Zero declared capacity: the effective pools are the live limit sums.
        let mut ledger = ResourceLedger::with_topology(
            &budget,
            MemoryTopology::Discrete {
                host_bytes: 0,
                device_bytes: 1024 * MIB,
            },
        );
        assert!(!ledger.uma_shared_pool());
        // The declared 1 GiB VRAM is smaller than the policy's 3 GiB of GPU
        // pools, so the hardware bound is what binds.
        assert_eq!(ledger.pool_capacity(MemoryPool::DeviceLocal), 1024 * MIB);

        ledger
            .admit_new(1, ResourceId::GpuTexturePool, 128 * MIB)
            .expect("vram admit");
        assert_eq!(ledger.pool_usage(MemoryPool::DeviceLocal), Ok(128 * MIB));
        assert_eq!(ledger.pool_usage(MemoryPool::Host), Ok(0));
        // Host availability is unaffected by VRAM use.
        assert_eq!(
            ledger.available(ResourceId::SourceCache),
            Ok(ledger.limit(ResourceId::SourceCache))
        );
        // Two GPU accounts share the VRAM pool: after 128 MiB of textures,
        // only 896 MiB of VRAM is free for buffers even though the buffer
        // pool's own limit is 2.5 GiB.
        assert_eq!(
            ledger.available(ResourceId::GpuBufferPool),
            Ok(1024 * MIB - 128 * MIB)
        );
        assert!(matches!(
            ledger.admit_new(2, ResourceId::GpuBufferPool, 1000 * MIB),
            Err(Refusal::BudgetExhausted { .. })
        ));
    }

    #[test]
    fn pressure_grades_follow_watermarks() {
        let watermarks = PressureWatermarks::default();
        assert_eq!(watermarks.grade(0, 100), MemoryPressure::Normal);
        assert_eq!(watermarks.grade(79, 100), MemoryPressure::Normal);
        assert_eq!(watermarks.grade(80, 100), MemoryPressure::Elevated);
        assert_eq!(watermarks.grade(93, 100), MemoryPressure::Elevated);
        assert_eq!(watermarks.grade(94, 100), MemoryPressure::Critical);
        assert_eq!(watermarks.grade(100, 100), MemoryPressure::Critical);
        assert_eq!(watermarks.grade(0, 0), MemoryPressure::Critical);

        // Degenerate watermarks are normalized instead of panicking.
        let inverted = PressureWatermarks {
            elevated: 0.99,
            critical: 0.10,
        }
        .normalized();
        assert!(inverted.elevated <= inverted.critical);
        let nan = PressureWatermarks {
            elevated: f32::NAN,
            critical: f32::INFINITY,
        }
        .normalized();
        assert_eq!(nan.elevated, 1.0);
        assert_eq!(nan.critical, 1.0);
    }

    struct FakeCache {
        resource: ResourceId,
        bytes: u64,
        refuse: bool,
    }

    impl ReclaimTarget for FakeCache {
        fn resource(&self) -> ResourceId {
            self.resource
        }

        fn reclaim(&mut self, target_bytes: u64) -> u64 {
            if self.refuse {
                return 0;
            }
            let freed = self.bytes.min(target_bytes);
            self.bytes -= freed;
            freed
        }
    }

    struct FakeLease {
        task: u64,
        resource: ResourceId,
        bytes: u64,
    }

    impl LeaseReclaimer for FakeLease {
        fn task_id(&self) -> u64 {
            self.task
        }

        fn resource(&self) -> ResourceId {
            self.resource
        }

        fn leased_bytes(&self) -> u64 {
            self.bytes
        }

        fn revoke(&mut self) -> bool {
            if self.bytes == 0 {
                return false;
            }
            self.bytes = 0;
            true
        }
    }

    #[test]
    fn reclaim_asks_registered_targets_before_evicting() {
        let mut ledger = ResourceLedger::with_topology(
            &budget(),
            MemoryTopology::Discrete {
                host_bytes: 512 * MIB,
                device_bytes: 256 * MIB,
            },
        );
        ledger
            .admit_new(1, ResourceId::TileCache, 64 * MIB)
            .expect("admit");
        ledger.register_reclaimer(Box::new(FakeCache {
            resource: ResourceId::TileCache,
            bytes: 64 * MIB,
            refuse: false,
        }));

        let report = ledger.reclaim(32 * MIB).expect("reclaim");
        assert_eq!(report.requested, 32 * MIB);
        assert_eq!(report.freed, 32 * MIB);
        assert!(report.satisfied());
        assert_eq!(ledger.stats(ResourceId::TileCache).used, 32 * MIB);
        assert_eq!(ledger.events().reclaim_passes, 1);
    }

    #[test]
    fn reclaim_falls_back_to_eviction_when_targets_refuse() {
        let mut ledger = ResourceLedger::with_topology(
            &budget(),
            MemoryTopology::Discrete {
                host_bytes: 512 * MIB,
                device_bytes: 256 * MIB,
            },
        );
        ledger
            .admit_new(1, ResourceId::TileCache, 64 * MIB)
            .expect("admit");
        ledger.register_reclaimer(Box::new(FakeCache {
            resource: ResourceId::TileCache,
            bytes: 64 * MIB,
            refuse: true,
        }));

        let report = ledger.reclaim(16 * MIB).expect("reclaim");
        assert_eq!(report.freed, 0);
        assert_eq!(report.evicted, 16 * MIB);
        assert!(report.satisfied());
    }

    #[test]
    fn reclaim_frees_leased_bytes_under_pressure() {
        let mut ledger = ResourceLedger::with_topology(
            &budget(),
            MemoryTopology::Unified { pool_bytes: 0 },
        );
        let ticket = ledger
            .admit_new(1, ResourceId::PreviewCache, 64 * MIB)
            .expect("admit");
        ledger
            .register_lease(ticket, ResourceId::PreviewCache, 64 * MIB)
            .expect("lease");
        // A target that insists on reclaiming everything it holds, leased or
        // not, must not be able to talk the ledger into freeing protected
        // bytes: the ledger caps the request at the unleased share.
        ledger.register_reclaimer(Box::new(FakeCache {
            resource: ResourceId::PreviewCache,
            bytes: 64 * MIB,
            refuse: false,
        }));
        let report = ledger.reclaim(16 * MIB).expect("reclaim");
        assert_eq!(report.freed, 0);
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 64 * MIB);
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 64 * MIB);

        // Revoking the lease (Critical only, by default) is what releases it.
        // The budget-derived pool is larger than 64 MiB, so tighten the
        // watermarks until the 64 MiB in use counts as Critical.
        ledger.set_watermarks(PressureWatermarks {
            elevated: 1e-9,
            critical: 1e-9,
        });
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Critical));
        ledger.register_lease_reclaimer(Box::new(FakeLease {
            task: 1,
            resource: ResourceId::PreviewCache,
            bytes: 64 * MIB,
        }));
        let report = ledger.reclaim(16 * MIB).expect("reclaim critical");
        // A revoke has no partial mode: the owner drops the whole 64 MiB
        // lease, so the ledger writes off all of it rather than truncating the
        // release at the 16 MiB this pass still wanted. Under-counting here
        // would leave phantom used/leased bytes forever.
        assert_eq!(report.leases_revoked, 64 * MIB);
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 0);
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 0);
        // Revoking shrank the grant's recorded amount to zero, so its release
        // returns nothing a second time and used bytes never go negative.
        ledger.release(ticket).expect("release");
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 0);
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 0);
    }

    #[test]
    fn revoking_one_tasks_lease_leaves_another_task_protected() {
        let mut ledger = ResourceLedger::with_topology(
            &budget(),
            MemoryTopology::Discrete {
                host_bytes: 100 * MIB,
                device_bytes: 100 * MIB,
            },
        );
        // Any nonzero occupancy is Critical, so the lease is revocable.
        ledger.set_watermarks(PressureWatermarks {
            elevated: 1e-9,
            critical: 1e-9,
        });
        let lease_a = ledger
            .admit_new(1, ResourceId::PreviewCache, 32 * MIB)
            .expect("admit a");
        let lease_b = ledger
            .admit_new(2, ResourceId::PreviewCache, 32 * MIB)
            .expect("admit b");
        ledger
            .register_lease(lease_a, ResourceId::PreviewCache, 32 * MIB)
            .expect("lease a");
        ledger
            .register_lease(lease_b, ResourceId::PreviewCache, 32 * MIB)
            .expect("lease b");
        ledger.register_lease_reclaimer(Box::new(FakeLease {
            task: 1,
            resource: ResourceId::PreviewCache,
            bytes: 32 * MIB,
        }));
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Critical));

        let report = ledger.reclaim(16 * MIB).expect("reclaim");
        // Task 1's whole lease is written off; task 2's 32 MiB stays both
        // leased and used, so the revoke cannot eat its protection.
        assert_eq!(report.leases_revoked, 32 * MIB);
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 32 * MIB);
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 32 * MIB);

        // Task 2's release returns exactly its own half; task 1's release
        // gives back nothing extra because its registration was trimmed.
        ledger.release(lease_a).expect("release a");
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 32 * MIB);
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 32 * MIB);
        ledger.release(lease_b).expect("release b");
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 0);
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 0);
    }

    #[test]
    fn lease_larger_than_its_own_grant_is_refused() {
        let mut ledger = discrete_ledger();
        let small = ledger
            .admit_new(1, ResourceId::TileCache, 1 * MIB)
            .expect("admit small");
        // Another task holds most of the account. The small ticket must not be
        // able to lease bytes it never accounted for, even though the account's
        // total used bytes would cover the request.
        ledger
            .admit_new(2, ResourceId::TileCache, 100 * MIB)
            .expect("admit other");
        assert!(matches!(
            ledger.register_lease(small, ResourceId::TileCache, 2 * MIB),
            Err(Refusal::Invalid { .. })
        ));

        // Leasing exactly what the ticket holds is still allowed.
        ledger
            .register_lease(small, ResourceId::TileCache, 1 * MIB)
            .expect("lease own grant");
        assert_eq!(ledger.leased_bytes(ResourceId::TileCache), 1 * MIB);
    }

    #[test]
    fn lease_in_a_different_account_than_its_grant_is_refused() {
        let mut ledger = discrete_ledger();
        let ticket = ledger
            .admit_new(1, ResourceId::TileCache, 4 * MIB)
            .expect("admit");
        ledger
            .admit_new(2, ResourceId::PreviewCache, 4 * MIB)
            .expect("other account");
        // The bytes exist in PreviewCache, but they were not granted to this
        // ticket, so the lease would shield another task's bytes.
        assert!(matches!(
            ledger.register_lease(ticket, ResourceId::PreviewCache, 4 * MIB),
            Err(Refusal::Invalid { .. })
        ));
    }

    #[test]
    fn leases_are_only_revoked_under_critical_pressure() {
        let watermarks = PressureWatermarks {
            elevated: 0.10,
            critical: 0.90,
        };
        let mut ledger = ResourceLedger::with_topology(
            &budget(),
            MemoryTopology::Discrete {
                host_bytes: 100 * MIB,
                device_bytes: 100 * MIB,
            },
        );
        ledger.set_watermarks(watermarks);
        let ticket = ledger
            .admit_new(9, ResourceId::PreviewCache, 20 * MIB)
            .expect("admit");
        // The cache bytes are real, so the lease is valid.
        ledger
            .register_lease(ticket, ResourceId::PreviewCache, 20 * MIB)
            .expect("lease");
        ledger.register_lease_reclaimer(Box::new(FakeLease {
            task: 9,
            resource: ResourceId::PreviewCache,
            bytes: 20 * MIB,
        }));

        // 20% of the host pool: Elevated, so the live lease is left alone and
        // the leased bytes are not evicted either.
        let report = ledger.reclaim(20 * MIB).expect("reclaim elevated");
        assert_eq!(report.leases_revoked, 0);
        assert_eq!(report.pressure, Some(MemoryPressure::Elevated));
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 20 * MIB);

        // Push the pool to Critical and the lease becomes revocable.
        ledger
            .admit_new(10, ResourceId::SourceCache, 80 * MIB)
            .expect("admit");
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Critical));
        let report = ledger.reclaim(20 * MIB).expect("reclaim critical");
        assert_eq!(report.leases_revoked, 20 * MIB);
        assert_eq!(ledger.events().leases_revoked, 1);
        // Revoking a lease also releases the memory it protected, so the
        // pressure the pass was reacting to actually drops.
        assert_eq!(ledger.leased_bytes(ResourceId::PreviewCache), 0);
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 0);
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Elevated));

        // The owning task releasing its (now-empty) grant must not
        // underflow or subtract a second time.
        ledger.release(ticket).expect("release after revoke");
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 0);
    }

    #[test]
    fn pressure_reaction_is_a_noop_when_normal() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Discrete {
            host_bytes: 4096 * MIB,
            device_bytes: 4096 * MIB,
        });
        ledger
            .admit_new(1, ResourceId::PreviewCache, 16 * MIB)
            .expect("admit");
        let report = controller
            .react_to_pressure(&mut ledger)
            .expect("reaction");
        assert_eq!(report.requested, 0);
        assert_eq!(report.total_freed(), 0);
        assert_eq!(report.pressure, Some(MemoryPressure::Normal));
    }

    #[test]
    fn pressure_reaction_frees_down_to_the_elevated_watermark() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Unified {
            pool_bytes: 100 * MIB,
        });
        // The pool capacity, not the (much larger) account limit, is the
        // binding constraint, so 95 MiB fits and already reads as Critical.
        ledger
            .admit_new(1, ResourceId::PreviewCache, 95 * MIB)
            .expect("admit");
        assert_eq!(ledger.pool_capacity(MemoryPool::Shared), 100 * MIB);
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Critical));

        let report = controller
            .react_to_pressure(&mut ledger)
            .expect("reaction");
        // 95 MiB used against an 80 MiB watermark must free at least 15 MiB,
        // and one byte past the watermark is not enough: the f32 ratio there
        // still reads as Elevated, so the pass ends strictly below it. The
        // exact figure depends on f32 representable steps near 80 MiB, hence
        // the bounded range instead of an exact byte count.
        assert!(report.requested >= 15 * MIB);
        assert!(report.requested < 16 * MIB);
        assert_eq!(report.total_freed(), report.requested);
        let used = ledger.stats(ResourceId::PreviewCache).used;
        assert!(used < 80 * MIB);
        assert!(used > 79 * MIB);
        // The point of freeing one step further: pressure actually returns to
        // Normal instead of staying Elevated forever.
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Normal));
    }

    #[test]
    fn pressure_reaction_with_a_tiny_watermark_frees_the_pool() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Unified {
            pool_bytes: 100 * MIB,
        });
        ledger
            .admit_new(1, ResourceId::PreviewCache, 10 * MIB)
            .expect("admit");
        ledger.set_watermarks(PressureWatermarks {
            elevated: 1e-9,
            critical: 1e-9,
        });
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Critical));

        let report = controller
            .react_to_pressure(&mut ledger)
            .expect("reaction");
        // No non-zero occupancy grades Normal at a 1e-9 watermark, so the pass
        // frees every used byte instead of settling on a rounded watermark.
        assert_eq!(report.requested, 10 * MIB);
        assert_eq!(report.total_freed(), 10 * MIB);
        assert_eq!(ledger.stats(ResourceId::PreviewCache).used, 0);
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Normal));
    }

    /// A queue gate that records the last limit it was pushed, so the test can
    /// verify the push path (not just the pull path) after the gate is boxed.
    struct RecordingGate {
        resource: ResourceId,
        last: Arc<AtomicU64>,
    }

    impl QueueGate for RecordingGate {
        fn resource(&self) -> ResourceId {
            self.resource
        }

        fn set_admission_limit(&mut self, limit: u64) {
            self.last.store(limit, Ordering::Relaxed);
        }
    }

    #[test]
    fn queue_gates_receive_limits_and_are_throttled_under_pressure() {
        let mut ledger = ResourceLedger::with_topology(
            &budget(),
            MemoryTopology::Discrete {
                host_bytes: 0,
                device_bytes: 0,
            },
        );
        let pushed = Arc::new(AtomicU64::new(0u64));
        ledger.register_queue_gate(Box::new(RecordingGate {
            resource: ResourceId::GpuInFlight,
            last: Arc::clone(&pushed),
        }));
        let base = ledger.limit(ResourceId::GpuInFlight);
        assert_eq!(base, 2);
        assert_eq!(ledger.admission_limit(ResourceId::GpuInFlight), base);
        // Registration primes the gate with the current limit.
        assert_eq!(pushed.load(Ordering::Relaxed), base);

        // Fill most of the host pool (its effective capacity is the sum of
        // the host account limits, ~4.6 GiB) so the host pool reads Critical.
        // The slot account lives in the host pool on a discrete machine, so
        // its admission limit halves.
        ledger
            .admit_new(1, ResourceId::SourceCache, 1536 * MIB)
            .expect("source cache");
        ledger
            .admit_new(2, ResourceId::TileCache, 768 * MIB)
            .expect("tile cache");
        ledger
            .admit_new(3, ResourceId::PreviewCache, 512 * MIB)
            .expect("preview cache");
        ledger
            .admit_new(4, ResourceId::PortraitCache, 512 * MIB)
            .expect("portrait cache");
        ledger
            .admit_new(5, ResourceId::ModelCache, 512 * MIB)
            .expect("model cache");
        ledger
            .admit_new(6, ResourceId::TensorArena, 512 * MIB)
            .expect("tensor arena");
        assert_eq!(ledger.peak_pressure(), Ok(MemoryPressure::Critical));

        ledger.publish_admission_limits();
        let throttled = (base / 2).max(1);
        assert_eq!(ledger.admission_limit(ResourceId::GpuInFlight), throttled);
        // The push path reaches the boxed gate, not just the pull path.
        assert_eq!(pushed.load(Ordering::Relaxed), throttled);
        // Byte accounts are not throttled by pressure; they already refuse
        // when full.
        assert_eq!(
            ledger.admission_limit(ResourceId::SourceCache),
            ledger.limit(ResourceId::SourceCache)
        );
    }

    #[test]
    fn budget_generation_is_monotonic_and_shared_with_ledger() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Discrete {
            host_bytes: 1024 * MIB,
            device_bytes: 1024 * MIB,
        });
        assert_eq!(ledger.generation(), 0);
        controller
            .retune(&mut ledger, ResourceId::TileCache, 600 * MIB)
            .expect("retune");
        assert_eq!(ledger.generation(), 1);
        controller
            .retune(&mut ledger, ResourceId::TileCache, 700 * MIB)
            .expect("retune");
        assert_eq!(ledger.generation(), 2);
        assert_eq!(controller.generation(), 2);
    }

    #[test]
    fn task_snapshot_is_frozen_across_budget_changes() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Discrete {
            host_bytes: 0,
            device_bytes: 0,
        });
        let snapshot = controller.budget().snapshot_for_task(1);
        assert_eq!(snapshot.generation, 0);
        assert_eq!(snapshot.task_id, 1);
        assert_eq!(snapshot.limit(ResourceId::TileCache), 768 * MIB);

        controller
            .retune(&mut ledger, ResourceId::TileCache, 128 * MIB)
            .expect("retune");
        controller
            .set_draft_preview_px(&mut ledger, 800)
            .expect("draft");

        // The task's own plan is untouched...
        assert_eq!(snapshot.limit(ResourceId::TileCache), 768 * MIB);
        assert_eq!(snapshot.draft_preview_px, 1280);
        // ...while it can see that the policy has moved.
        assert!(snapshot.is_stale(controller.generation()));
        assert!(!snapshot.is_stale(snapshot.generation));
        assert_eq!(ledger.limit(ResourceId::TileCache), 128 * MIB);
    }

    #[test]
    fn global_governor_is_a_single_shared_instance() {
        // Two calls hand back the same ledger, so a cache's reservation is
        // visible to the export path and vice versa.
        assert!(Arc::ptr_eq(global_governor(), global_governor()));
    }

    #[test]
    fn render_widths_respect_floors() {
        let mut controller = DynamicBudgetController::new();
        let mut ledger = controller.make_ledger(MemoryTopology::Discrete {
            host_bytes: 1024 * MIB,
            device_bytes: 1024 * MIB,
        });
        assert_eq!(controller.set_draft_preview_px(&mut ledger, 1), Ok(640));
        assert_eq!(controller.set_final_render_px(&mut ledger, 1), Ok(2048));
        // Neither width may exceed its conservative default without a policy
        // change: 8192 px final, 8192 px draft (capped by the export width).
        assert_eq!(
            controller.set_final_render_px(&mut ledger, u64::MAX),
            Ok(8192)
        );
        assert_eq!(
            controller.set_draft_preview_px(&mut ledger, u64::MAX),
            Ok(8192)
        );
    }

    // -- E04: engine governor integration --------------------------------

    fn zero_topology() -> MemoryTopology {
        MemoryTopology::Discrete {
            host_bytes: 0,
            device_bytes: 0,
        }
    }

    fn governor() -> Arc<EngineGovernor> {
        Arc::new(EngineGovernor::new(zero_topology()))
    }

    #[test]
    fn governor_admission_is_versioned_and_released_on_drop() {
        let gov = governor();
        assert_eq!(gov.budget_generation(), 0);
        let lease = Arc::clone(&gov)
            .reserve_source(7, 8 * MIB)
            .expect("source cache admission");
        assert_eq!(lease.task_id(), 7);
        assert_eq!(lease.export_bytes(), 0);

        let occupancy = gov.occupancy();
        assert_eq!(occupancy.budget_generation, 0);
        assert_eq!(
            occupancy.accounts.get(&ResourceId::SourceCache).map(|s| s.used),
            Some(8 * MIB)
        );
        assert_eq!(occupancy.commitments.len(), 1);
        assert_eq!(occupancy.commitments[0].task_id, 7);
        assert_eq!(occupancy.commitments[0].grants.len(), 1);

        drop(lease);
        let occupancy = gov.occupancy();
        assert_eq!(
            occupancy.accounts.get(&ResourceId::SourceCache).map(|s| s.used),
            Some(0)
        );
        assert!(occupancy.commitments.is_empty());
        assert_eq!(gov.commitment(1), None);
    }

    #[test]
    fn multi_account_admission_rolls_back_every_component() {
        let gov = governor();
        let source_limit = gov.limit(ResourceId::SourceCache);
        let tile_limit = gov.limit(ResourceId::TileCache);
        let grants = [
            GrantAmount {
                resource: ResourceId::SourceCache,
                amount: source_limit,
            },
            GrantAmount {
                resource: ResourceId::TileCache,
                amount: tile_limit.saturating_add(1),
            },
        ];
        let result = Arc::clone(&gov).reserve_many(1, &grants);
        assert!(
            matches!(
                result,
                Err(Refusal::BudgetExhausted {
                    resource: ResourceId::TileCache,
                    ..
                })
            ),
            "a component over its limit must refuse the whole admission"
        );
        // The source-cache component that did fit must not stay reserved.
        let occupancy = gov.occupancy();
        assert_eq!(
            occupancy.accounts.get(&ResourceId::SourceCache).map(|s| s.used),
            Some(0)
        );
        assert_eq!(
            occupancy
                .accounts
                .get(&ResourceId::SourceCache)
                .map(|s| s.reserved),
            Some(0)
        );
        assert!(occupancy.commitments.is_empty());
    }

    #[test]
    fn only_a_current_verified_proposal_is_applied() {
        let gov = governor();

        let stale = BudgetProposal::new(
            ProposalSource::Dot,
            1,
            PolicyStatus::Verified,
            vec![(ResourceId::TileCache, 600 * MIB)],
        );
        assert_eq!(
            gov.apply_proposal(&stale),
            Err(GovernorError::StaleProposal {
                based_on: 1,
                current: 0,
            })
        );

        let unverified = BudgetProposal::new(
            ProposalSource::Dot,
            0,
            PolicyStatus::Unverified,
            vec![(ResourceId::TileCache, 600 * MIB)],
        );
        assert_eq!(
            gov.apply_proposal(&unverified),
            Err(GovernorError::UnverifiedProposal {
                status: PolicyStatus::Unverified,
            })
        );
        assert_eq!(gov.budget_generation(), 0, "refused proposals change nothing");

        let verified = BudgetProposal::new(
            ProposalSource::Dot,
            0,
            PolicyStatus::Verified,
            vec![(ResourceId::TileCache, 600 * MIB)],
        );
        let update = gov.apply_proposal(&verified).expect("verified proposal");
        assert_eq!(update.generation, 1);
        assert_eq!(gov.budget_generation(), 1);
        let occupancy = gov.occupancy();
        assert_eq!(occupancy.budget_generation, 1);
        assert_eq!(
            occupancy.accounts.get(&ResourceId::TileCache).map(|s| s.limit),
            Some(600 * MIB)
        );
    }

    #[test]
    fn export_admission_serialises_on_slots_and_bytes() {
        let gov = governor();
        gov.set_export_bytes_budget(200);

        let first = Arc::clone(&gov)
            .try_reserve_export(1, 150)
            .expect("first export");
        assert_eq!(first.export_bytes(), 150);
        let occupancy = gov.occupancy();
        assert_eq!(occupancy.export_bytes_used, 150);
        assert_eq!(occupancy.export_bytes_budget, 200);

        assert!(
            matches!(
                Arc::clone(&gov).try_reserve_export(2, 150),
                Err(Refusal::ExportBytesExhausted { .. })
            ),
            "the second export must not exceed the in-flight byte budget"
        );

        first.release();

        // With ample bytes the single ExportAdmission slot is what bounds it.
        gov.set_export_bytes_budget(1024);
        let held = Arc::clone(&gov)
            .try_reserve_export(3, 150)
            .expect("export after release");
        assert!(
            matches!(
                Arc::clone(&gov).try_reserve_export(4, 150),
                Err(Refusal::BudgetExhausted {
                    resource: ResourceId::ExportAdmission,
                    ..
                })
            ),
            "the export slot account admits one export at a time"
        );
        held.release();
        assert_eq!(gov.occupancy().export_bytes_used, 0);
    }

    #[test]
    fn cache_hit_rates_stay_unknown_until_sampled() {
        let gov = governor();
        let empty = gov.cache_hit_rates();
        assert!(empty.source_cache.is_unknown());

        gov.record_cache_lookup(CacheKind::Source, true);
        gov.record_cache_lookup(CacheKind::Source, false);
        let rates = gov.cache_hit_rates();
        assert_eq!(rates.source_cache.copied(), Some(0.5));
        assert!(
            rates.preview_cache.is_unknown(),
            "a cache without lookups must not report a fabricated rate"
        );
        assert_eq!(gov.cache_hits.observed(CacheKind::Source), (1, 2));
    }

    // -- E05: telemetry and timing contracts -----------------------------

    struct TestTelemetry {
        measured: bool,
        monotonic_ms: u64,
    }

    impl TestTelemetry {
        fn measured() -> Self {
            Self {
                measured: true,
                monotonic_ms: 99,
            }
        }

        fn value_u64(&self, value: u64) -> MeasuredValue<u64> {
            if self.measured {
                MeasuredValue::known(value)
            } else {
                MeasuredValue::Unknown
            }
        }

        fn value_f32(&self, value: f32) -> MeasuredValue<f32> {
            if self.measured {
                MeasuredValue::known(value)
            } else {
                MeasuredValue::Unknown
            }
        }

        fn value_u32(&self, value: u32) -> MeasuredValue<u32> {
            if self.measured {
                MeasuredValue::known(value)
            } else {
                MeasuredValue::Unknown
            }
        }
    }

    impl TelemetryProvider for TestTelemetry {
        fn monotonic_ms(&self) -> u64 {
            self.monotonic_ms
        }

        fn unix_ms(&self) -> MeasuredValue<u64> {
            self.value_u64(1_700_000_000_000)
        }

        fn stamp_source(&self) -> MeasuredValue<String> {
            if self.measured {
                MeasuredValue::known("test".to_owned())
            } else {
                MeasuredValue::Unknown
            }
        }

        fn app_lifecycle(&self) -> AppLifecycle {
            AppLifecycle::Foreground
        }

        fn memory(&self) -> PressureMemory {
            PressureMemory {
                available_bytes: self.value_u64(1024 * MIB),
                ram_used_bytes: self.value_u64(512 * MIB),
                ram_total_bytes: self.value_u64(2048 * MIB),
                vram_used_bytes: self.value_u64(256 * MIB),
                vram_total_bytes: self.value_u64(1024 * MIB),
                uma_shared_pool: false,
            }
        }

        fn utilization(&self) -> Utilization {
            Utilization {
                cpu: self.value_f32(0.5),
                gpu: self.value_f32(0.25),
                npu: self.value_f32(0.0),
            }
        }

        fn queues(&self) -> QueuePressure {
            QueuePressure {
                waiting_tasks: self.value_u32(1),
                in_flight_tasks: self.value_u32(2),
                decode_waiting: self.value_u32(0),
                export_waiting: self.value_u32(0),
                average_wait_ms: self.value_f32(12.0),
            }
        }

        fn interaction(&self) -> InteractionLatency {
            InteractionLatency {
                last_input_to_present_ms: self.value_f32(8.0),
                p95_input_to_present_ms: self.value_f32(16.0),
            }
        }

        fn caches(&self) -> CacheHitRates {
            CacheHitRates {
                source_cache: self.value_f32(1.0),
                preview_cache: self.value_f32(0.5),
                tile_cache: self.value_f32(0.25),
                portrait_cache: self.value_f32(0.0),
                model_cache: self.value_f32(0.75),
            }
        }

        fn thermal(&self) -> ThermalPowerState {
            ThermalPowerState {
                temperature_c: self.value_f32(55.0),
                throttling: if self.measured {
                    MeasuredValue::known(false)
                } else {
                    MeasuredValue::Unknown
                },
                power_source: if self.measured {
                    MeasuredValue::known("ac".to_owned())
                } else {
                    MeasuredValue::Unknown
                },
                battery_percent: self.value_f32(1.0),
            }
        }
    }

    #[test]
    fn unknown_telemetry_reports_unknown_not_zero() {
        let snapshot = collect_runtime_snapshot(&UnknownTelemetry::at(42));
        assert_eq!(snapshot.telemetry.monotonic_ms, 42);
        assert_eq!(snapshot.confidence, Confidence::Unknown);
        assert!(snapshot.memory.ram_used_bytes.is_unknown());
        assert!(snapshot.utilization.cpu.is_unknown());
        assert!(snapshot.queues.in_flight_tasks.is_unknown());
        assert!(snapshot.thermal.throttling.is_unknown());
        assert!(snapshot.caches.source_cache.is_unknown());
        assert!(snapshot.validate().is_ok());
    }

    #[test]
    fn fully_measured_telemetry_reaches_measured_confidence() {
        let snapshot = collect_runtime_snapshot(&TestTelemetry::measured());
        assert_eq!(snapshot.confidence, Confidence::Measured);
        assert_eq!(snapshot.memory.ram_total_bytes.copied(), Some(2048 * MIB));
        assert_eq!(snapshot.thermal.temperature_c.copied(), Some(55.0));
        assert_eq!(snapshot.caches.preview_cache.copied(), Some(0.5));
        assert!(snapshot.validate().is_ok());
    }

    #[test]
    fn partially_measured_telemetry_never_claims_measured_confidence() {
        // A provider that knows only queues is simulated by wrapping the
        // unknown provider and overriding `queues`.
        struct QueueOnly(UnknownTelemetry);
        impl TelemetryProvider for QueueOnly {
            fn monotonic_ms(&self) -> u64 {
                self.0.monotonic_ms()
            }
            fn memory(&self) -> PressureMemory {
                self.0.memory()
            }
            fn utilization(&self) -> Utilization {
                self.0.utilization()
            }
            fn queues(&self) -> QueuePressure {
                QueuePressure {
                    waiting_tasks: MeasuredValue::known(0),
                    in_flight_tasks: MeasuredValue::known(1),
                    decode_waiting: MeasuredValue::known(0),
                    export_waiting: MeasuredValue::known(0),
                    average_wait_ms: MeasuredValue::known(0.0),
                }
            }
            fn interaction(&self) -> InteractionLatency {
                self.0.interaction()
            }
            fn thermal(&self) -> ThermalPowerState {
                self.0.thermal()
            }
        }

        let snapshot = collect_runtime_snapshot(&QueueOnly(UnknownTelemetry::at(1)));
        assert_ne!(snapshot.confidence, Confidence::Measured);
        assert_eq!(snapshot.confidence, Confidence::Estimated);
        assert_eq!(snapshot.queues.in_flight_tasks.copied(), Some(1));
        assert!(snapshot.memory.ram_used_bytes.is_unknown());
    }

    #[test]
    fn governor_telemetry_measures_queues_and_caches_but_not_host_ram() {
        let gov = governor();
        let lease = Arc::clone(&gov)
            .try_reserve_export(1, 64 * MIB)
            .expect("export admission");
        gov.record_cache_lookup(CacheKind::Preview, true);
        let telemetry = GovernorTelemetry {
            governor: Arc::clone(&gov),
            monotonic_ms: 5,
        };

        let queues = telemetry.queues();
        assert_eq!(queues.in_flight_tasks.copied(), Some(1));
        // The ledger's `reserved` counter is not a waiting-task count: it is
        // consumed under the same lock that admits, so it is never observable
        // non-zero. Reporting it as a queue depth would be a fabricated `0`.
        assert!(
            queues.decode_waiting.is_unknown(),
            "decode waiting depth is not tracked and must stay Unknown"
        );
        assert!(
            queues.export_waiting.is_unknown(),
            "export waiting depth is not tracked and must stay Unknown"
        );
        assert!(queues.waiting_tasks.is_unknown());
        assert!(queues.average_wait_ms.is_unknown());
        let caches = telemetry.caches();
        assert_eq!(caches.preview_cache.copied(), Some(1.0));
        assert!(caches.source_cache.is_unknown());

        let memory = telemetry.memory();
        assert!(
            memory.ram_used_bytes.is_unknown(),
            "engine accounting is not an OS resident-RAM measurement"
        );
        assert!(memory.available_bytes.is_known());

        drop(lease);
        let queues = telemetry.queues();
        assert_eq!(queues.in_flight_tasks.copied(), Some(0));
    }

    #[test]
    fn cache_reads_and_estimates_never_become_measured_output_time() {
        let measured = OutputTiming::measured(1_000);
        assert_eq!(
            measured
                .as_elapsed_time()
                .map(|elapsed| elapsed.total_output_us),
            Some(1_000)
        );

        let cached = OutputTiming::cache_read(12);
        assert!(cached.as_elapsed_time().is_none());
        assert!(!cached.is_reportable_measured());

        let estimated = OutputTiming::estimated(10);
        assert!(estimated.as_elapsed_time().is_none());
        assert!(!estimated.is_reportable_measured());

        let mut ledger = TimingLedger::default();
        assert_eq!(ledger.record(cached), Ok(()));
        assert_eq!(ledger.record(estimated), Ok(()));
        assert!(
            ledger.reportable_output_us().is_unknown(),
            "no measured sample exists yet"
        );
        assert_eq!(ledger.cache_read_count(), 1);
        assert_eq!(ledger.unknown_count(), 1);

        assert_eq!(ledger.record(measured), Ok(()));
        assert_eq!(ledger.reportable_output_us().copied(), Some(1_000));
        assert_eq!(ledger.measured_count(), 1);
    }

    #[test]
    fn a_measured_origin_without_a_duration_is_rejected() {
        let invalid = OutputTiming {
            origin: TimingOrigin::Measured,
            total_output_us: MeasuredValue::Unknown,
            kernel_us: MeasuredValue::Unknown,
            transfer_us: MeasuredValue::Unknown,
        };
        assert_eq!(invalid.validate(), Err(TimingError::MeasuredTimeUnknown));
        assert!(invalid.as_elapsed_time().is_none());
        let mut ledger = TimingLedger::default();
        assert_eq!(ledger.record(invalid), Err(TimingError::MeasuredTimeUnknown));
        assert_eq!(ledger.measured_count(), 0);
    }
}
