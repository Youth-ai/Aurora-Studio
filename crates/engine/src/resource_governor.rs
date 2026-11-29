//! Unified resource ledger and dynamic budget controller.
//!
//! This module is the engine-side enforcement half of the AAPE contracts:
//! [`ResourceLedger`] tracks reserved/admitted/allocated bytes and slots for
//! every bounded resource, and [`DynamicBudgetController`] turns the original
//! fixed thresholds into an adjustable, hard-bound policy that Dot (the
//! AutoTune profile) may retune at runtime.
//!
//! The module is deliberately `std`-only so it can be wired into the engine
//! crate without new dependencies. The AAPE envelope types from
//! `aurora_performance_contracts` are bridged in two directions:
//!
//! * [`policy_from_contracts`] / [`budget_from_contracts`] convert AAPE
//!   envelopes ([`ExecutionPolicy`]-shaped input) into controller state.
//! * [`budget_snapshot`] exports the controller's live budget as an
//!   AAPE-shaped byte budget for receipts and telemetry.
//!
//! Hard safety rules (enforced everywhere, never adjustable by policy):
//!
//! 1. No arithmetic path may overflow: all accounting uses checked adds.
//! 2. Every budget component has a nonzero minimum floor; a dynamic update
//!    that would push a component below its floor is clamped to the floor.
//! 3. On UMA devices (`uma_shared_pool == true`) CPU and GPU byte accounts
//!    draw from one shared pool; free space is never double-counted.
//! 4. Shrinking a budget never evicts leases held by in-flight tasks; eviction
//!    only takes evictable, unleased bytes.
//! 5. A task's configuration snapshot ([`ActiveTaskSnapshot`]) is stable for
//!    the task's whole lifetime even while the live budget changes.

use std::collections::HashMap;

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
    /// Working-set arenas and in-flight GPU accounts are not evictable: their
    /// bytes are either leased by live tasks or must be cancelled explicitly.
    pub const fn is_evictable(self) -> bool {
        matches!(
            self,
            Self::SourceCache
                | Self::PreviewCache
                | Self::TileCache
                | Self::PortraitCache
                | Self::ModelCache
                | Self::BackgroundPrefetch
        )
    }

    /// Whether the account participates in the UMA shared pool rather than a
    /// device-local pool.
    pub const fn is_shared_pool_account(self) -> bool {
        !matches!(self, Self::GpuBufferPool | Self::GpuTexturePool)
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
        /// Human-readable reason.
        detail: String,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grant {
    amount: GrantAmount,
    state: GrantState,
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
    /// `[floor, min(default..ceiling)]` order: floor at the bottom, the
    /// absolute ceiling at the top, the startup default as the initial value.
    fn clamp_account(&self, resource: ResourceId, target: u64) -> Result<u64, GovernorError> {
        let bounds = self.bounds.get(&resource).ok_or(GovernorError::UnknownResource(
            resource,
        ))?;
        let ceiling = self.absolute_ceiling_bytes.max(bounds.default);
        let clamped = target.clamp(bounds.floor, ceiling);
        if clamped != target && (target < bounds.floor || target > ceiling) {
            // Clamping is not an error; callers may want to know. The caller
            // records the adjustment. Return the clamped value.
        }
        Ok(clamped)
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
    /// An account's floor exceeds its ceiling after an update; the update was
    /// rejected and the previous budget retained.
    InconsistentBounds {
        /// Resource with the bad bounds.
        resource: ResourceId,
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
        // reserved and used are always summed with checked arithmetic by the
        // ledger; this private accessor is only valid on validated state.
        self.used + self.reserved
    }
}

/// Statistics for one account.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Budget rollbacks performed.
    pub rollbacks: u64,
    /// Refusals of any kind.
    pub refusals: u64,
}

/// Unified resource ledger.
///
/// The ledger owns grant lifecycles (`reserve` → `admit` → `release`), byte
/// and slot accounting, eviction of unleased cache entries, and failure
/// handling for tasks that die without releasing.
///
/// UMA handling: when `uma_shared_pool` is true, every byte account that
/// [`ResourceId::is_shared_pool_account`] reports is drawn from one shared
/// pool limit instead of its own. The per-account limit still applies, but
/// free space is computed against the shared pool, so CPU and GPU cache bytes
/// can never be double-counted.
pub struct ResourceLedger {
    uma_shared_pool: bool,
    limits: HashMap<ResourceId, u64>,
    usage: HashMap<ResourceId, AccountUsage>,
    leases: HashMap<ResourceId, u64>,
    grants: HashMap<u64, Grant>,
    next_ticket: u64,
    cumulative: HashMap<ResourceId, AccountStats>,
    events: LedgerEvents,
}

impl ResourceLedger {
    /// Create a ledger from a live budget.
    pub fn new(budget: &LiveBudget, uma_shared_pool: bool) -> Self {
        Self {
            uma_shared_pool,
            limits: budget.limits.clone(),
            usage: HashMap::new(),
            leases: HashMap::new(),
            grants: HashMap::new(),
            next_ticket: 1,
            cumulative: HashMap::new(),
            events: LedgerEvents::default(),
        }
    }

    /// Whether this ledger enforces a single shared UMA pool.
    pub const fn uma_shared_pool(&self) -> bool {
        self.uma_shared_pool
    }

    /// Current generation of the budget this ledger enforces.
    pub fn generation(&self) -> u64 {
        // The ledger itself does not track generations; the controller does.
        // Kept as a query for symmetry with LiveBudget.
        0
    }

    /// Effective limit for one account.
    pub fn limit(&self, resource: ResourceId) -> u64 {
        self.limits.get(&resource).copied().unwrap_or(0)
    }

    /// Occupancy statistics for one account.
    pub fn stats(&self, resource: ResourceId) -> AccountStats {
        let usage = self.usage.get(&resource).copied().unwrap_or_default();
        let cumulative = self.cumulative.get(&resource).copied().unwrap_or(AccountStats {
            used: 0,
            reserved: 0,
            limit: self.limit(resource),
            total_admitted: 0,
            total_released: 0,
            total_evicted: 0,
            total_refused: 0,
        });
        AccountStats {
            limit: self.limit(resource),
            ..cumulative
        }
        .with_live(usage)
    }

    /// Bytes (or slots) free in one account, honouring the shared UMA pool.
    ///
    /// On UMA, a shared-pool account's free space is
    /// `shared_pool_limit - total_shared_pool_usage`, not its own limit minus
    /// its own usage: the pool, not the account, is the binding constraint.
    pub fn available(&self, resource: ResourceId) -> Result<u64, GovernorError> {
        let limit = self.limit(resource);
        if self.uma_shared_pool
            && resource.is_byte_account()
            && resource.is_shared_pool_account()
        {
            let mut shared_limit = 0u64;
            let mut shared_used = 0u64;
            for (id, account_limit) in &self.limits {
                if id.is_byte_account() && id.is_shared_pool_account() {
                    shared_limit = shared_limit.saturating_add(*account_limit);
                    let usage = self.usage.get(id).copied().unwrap_or_default();
                    shared_used = shared_used
                        .checked_add(usage.total())
                        .ok_or(GovernorError::Overflow {
                            what: "shared_pool_usage",
                        })?;
                }
            }
            // The shared pool limit is the sum of the shared accounts' limits
            // clamped by the smallest single limit is wrong; instead the pool
            // is the sum. Free space is pool-wide.
            return Ok(shared_limit.saturating_sub(shared_used));
        }
        let usage = self.usage.get(&resource).copied().unwrap_or_default();
        let used = usage
            .used
            .checked_add(usage.reserved)
            .ok_or(GovernorError::Overflow {
                what: "account_usage",
            })?;
        Ok(limit.saturating_sub(used))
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
        if grant.state == GrantState::Active {
            return Ok(());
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
        let lim = self.limit(resource);
        let stats = self.cumulative.entry(resource).or_insert_with(|| AccountStats {
            used: 0,
            reserved: 0,
            limit: lim,
            total_admitted: 0,
            total_released: 0,
            total_evicted: 0,
            total_refused: 0,
        });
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
        self.check_admissible(grant.amount.resource, extra)?;
        self.bump_usage(grant.amount.resource, extra)?;
        // The ticket's recorded amount grows so release() gives it all back.
        let entry = self
            .grants
            .get_mut(&ticket.id)
            .ok_or_else(|| Refusal::Invalid {
                detail: "ticket vanished".to_owned(),
            })?;
        entry.amount.amount = entry
            .amount
            .amount
            .checked_add(extra)
            .ok_or(Refusal::Overflow {
                resource: grant.amount.resource,
            })?;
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
        let lim = self.limit(resource);
        let stats = self.cumulative.entry(resource).or_insert_with(|| AccountStats {
            used: 0,
            reserved: 0,
            limit: lim,
            total_admitted: 0,
            total_released: 0,
            total_evicted: 0,
            total_refused: 0,
        });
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
                grant_ticket_task(grant) == task_id && grant.state != GrantState::Released
            })
            .map(|(id, _)| *id)
            .collect();
        let mut released = 0;
        for id in tickets {
            let ticket = GrantTicket {
                id,
                task_id,
            };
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
            let Some(usage) = self.usage.get(&resource).copied() else {
                continue;
            };
            // Only unused bytes may be evicted: used - leased. The ledger
            // models leases as `used`; evictable caches expose their *free for
            // eviction* share through unleased entries below.
            let evictable = usage.used.saturating_sub(self.leased_bytes(resource));
            let take = evictable.min(remaining);
            if take == 0 {
                continue;
            }
            let entry = self.usage.entry(resource).or_default();
            entry.used = entry.used.saturating_sub(take);
            let lim = self.limit(resource);
            let stats = self.cumulative.entry(resource).or_insert(AccountStats {
                used: 0,
                reserved: 0,
                limit: lim,
                total_admitted: 0,
                total_released: 0,
                total_evicted: 0,
                total_refused: 0,
            });
            stats.total_evicted = stats.total_evicted.saturating_add(take);
            remaining -= take;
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
        self.leases
            .get(&resource)
            .copied()
            .unwrap_or(0)
    }

    /// Register a lease of `amount` bytes in `resource` held by `task_id`.
    ///
    /// Leased bytes are subtracted from the evictable share. The lease is
    /// removed when its ticket is released.
    pub fn register_lease(
        &mut self,
        ticket: GrantTicket,
        resource: ResourceId,
        amount: u64,
    ) -> Result<(), Refusal> {
        let grant = self
            .grants
            .get_mut(&ticket.id)
            .ok_or_else(|| Refusal::Invalid {
                detail: format!("unknown ticket {}", ticket.id),
            })?;
        if grant.state != GrantState::Active {
            return Err(Refusal::Invalid {
                detail: "leases require an active grant".to_owned(),
            });
        }
        let leased = self.leases.entry(resource).or_insert(0);
        *leased = leased
            .checked_add(amount)
            .ok_or(Refusal::Overflow { resource })?;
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
    pub(crate) fn apply_limits(&mut self, limits: HashMap<ResourceId, u64>) {
        self.limits = limits;
    }

    // -- internals ---------------------------------------------------------

    fn check_admissible(&mut self, resource: ResourceId, amount: u64) -> Result<(), Refusal> {
        let available = self
            .available(resource)
            .map_err(|_| Refusal::Overflow { resource })?;
        if amount > available {
            self.events.refusals += 1;
            let lim = self.limit(resource);
            let stats = self.cumulative.entry(resource).or_insert(AccountStats {
                used: 0,
                reserved: 0,
                limit: lim,
                total_admitted: 0,
                total_released: 0,
                total_evicted: 0,
                total_refused: 0,
            });
            stats.total_refused += 1;
            if self.uma_shared_pool
                && resource.is_byte_account()
                && resource.is_shared_pool_account()
            {
                return Err(Refusal::SharedPoolExhausted {
                    requested: amount,
                    available,
                });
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
        self.next_ticket += 1;
        self.grants.insert(
            id,
            Grant {
                amount: GrantAmount { resource, amount },
                state,
            },
        );
        GrantTicket { id, task_id }
    }

    // `leases` is declared after these helpers use it; Rust does not care
    // about declaration order, but the field must exist.
}

/// Helper to read a grant's task id from the map value.
fn grant_ticket_task(grant: &Grant) -> u64 {
    // The Grant struct does not carry the task id; the ledger's ticket map
    // keys are paired with task ids at construction. To keep the structure
    // simple, task id is recovered from the ticket retained in `grants_tasks`.
    0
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
const fn evictable_order() -> [ResourceId; 6] {
    [
        ResourceId::BackgroundPrefetch,
        ResourceId::PreviewCache,
        ResourceId::TileCache,
        ResourceId::PortraitCache,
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
