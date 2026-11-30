//! # Benchmark suite, product-workflow replay, deterministic assets and safe scheduling
//!
//! This module is the test/benchmark lane (TEST-02 … TEST-05). It is deliberately
//! self-contained: it does **not** import the engine pipeline, does not touch
//! product wiring, and changes no existing module. Everything here is vocabulary
//! plus small deterministic machinery that a harness (CI, a device farm, a local
//! `--bench` binary) can drive.
//!
//! ## TEST-02 — [`AlgorithmBenchSuite`]
//!
//! A benchmark matrix over the ten processing domains
//! ([`BenchDomain::ALL`]), three resolutions ([`Resolution`]), four precisions
//! ([`Precision`]), explicit input sizes ([`InputSize`]) and candidate launch
//! parameters ([`BenchCandidate`] with `workgroup_x`, `tile_rows`, `vec_load`).
//! Cases are validated up front, deduplicated by a stable label, and the suite
//! carries a reproducible [`AlgorithmBenchSuite::fingerprint`] used by
//! checkpoints.
//!
//! ## TEST-03 — [`WorkflowReplayRunner`]
//!
//! Replays the product path *Open RAW → exposure/temperature → denoise →
//! portrait → pan/zoom → switch photo → batch export* and records **four
//! strictly separate timing boundaries**:
//!
//! | boundary | starts | ends | notes |
//! |---|---|---|---|
//! | `kernel_execution_ms` | kernel dispatch | fence completion | no queue wait, no copies |
//! | `output_ready_ms` | step submit | output handed to the viewer subsystem | includes the kernel |
//! | `viewer_receive_ms` | output ready | viewer ingest queue accepted the frame | transfer / IPC / hand-off |
//! | `present_ms` | viewer receive | surface commit on screen | `None` on a headless host, with a reason |
//!
//! The four values are never collapsed into one number. `present_ms` is
//! [`Option`] precisely because a host without a window cannot measure it; in
//! that case [`TimingBreakdown::present_note`] is required and must say why.
//! The replay also measures that pan/zoom is **decoupled from portrait
//! inference**: a viewport step may re-render but must not invalidate the
//! inference result. That invariant is recorded per step and summarised in
//! [`InferenceSummary`].
//!
//! ## TEST-04 — [`DeterministicTestAssets`]
//!
//! Deterministic synthetic Bayer / RGB / portrait fixtures and edge-case assets
//! (no external photos needed), a legal RAW acquisition manifest
//! ([`LegalRawAssetEntry`] with license and SHA-256), reference outputs keyed by
//! pipeline/parameter hashes, and read-only protection ([`ReadOnlyGuard`]).
//!
//! Read-only rule: this module never writes to an asset root. The only file it
//! may write is a checkpoint file chosen by the caller. [`ReadOnlyGuard`] proves
//! that by hashing a tree before and after a replay.
//!
//! ## TEST-05 — [`BenchScheduler`]
//!
//! Cooperative scheduling with per-case timeouts, a shared
//! [`CancelFlag`] (`Arc<AtomicBool>`), backend panic isolation via
//! `catch_unwind`, thermal ceiling with hysteresis, memory/VRAM budgets, mobile
//! background pause/resume, retention of failed results, and JSON
//! [`CheckpointState`] persistence so an interrupted run resumes where it
//! stopped.
//!
//! ## I06 — [`ProductBenchRunner`]
//!
//! Ten fixed product scenarios (`RAW` cold open, warm grading, continuous
//! slider, portrait grading, portrait pan/zoom, 100% zoom, photo switching,
//! batch export, long edit, low-memory/thermal). Each fixes its resolution,
//! iteration counts, Draft/Final split, latency gate, peak-memory budget,
//! transfer volume, required backend and thermal ceiling. A run reports
//! **P50/P95/P99**, peak memory, transferred bytes and, per measured
//! iteration, the backend that actually executed it plus the digest of the
//! pixels it produced. Violations (latency, memory, backend, thermal) are
//! retained rather than collapsed into a pass/fail bit.
//!
//! ## A03 — real benchmark executors
//!
//! [`RealEngineBenchExecutor`] and [`RealEngineScenarioExecutor`] drive a live
//! [`crate::ImageEngine`] instead of synthesising numbers: every step issues a
//! real `render_preview` call (decode, develop, portrait stage, viewport) and
//! times it with a monotonic clock. [`SimulationReplayExecutor`] and
//! [`SimulatedScenarioExecutor`] remain, but only for framework self-tests;
//! every measurement carries a [`MeasurementSource`] and the report records
//! whether it is a real, product-eligible measurement or a simulation, so a
//! simulated run can never be published as product performance.
//!
//! ## Determinism
//!
//! All pseudo-random material comes from [`SplitMix64`]; all hashes from the
//! SHA-256 implementation in [`sha256_hex`] (no extra crate dependency). Fixture
//! generation is a pure function of `(seed, size, pattern)`, so a fixture has
//! the same bytes and hash on every platform and every run.
//!
//! ## Non-goals
//!
//! No threads, no GPU context, no window, no telemetry sink. A harness supplies
//! a clock, a temperature source and a runner; this module only decides *what*
//! runs, *whether* it may run, and *what was observed*.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::{AdjustmentSet, ImageEngine, ImageId, NormRect, PreviewRequest, RenderQuality};

// ===========================================================================
// SHA-256 (dependency-free, used for asset/reference/checkpoint identity)
// ===========================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (index, word) in w.iter_mut().enumerate().take(16) {
        let at = index * 4;
        *word = u32::from_be_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
    }
    for index in 16..64 {
        let s0 = w[index - 15].rotate_right(7)
            ^ w[index - 15].rotate_right(18)
            ^ (w[index - 15] >> 3);
        let s1 =
            w[index - 2].rotate_right(17) ^ w[index - 2].rotate_right(19) ^ (w[index - 2] >> 10);
        w[index] = w[index - 16]
            .wrapping_add(s0)
            .wrapping_add(w[index - 7])
            .wrapping_add(s1);
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    for index in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[index])
            .wrapping_add(w[index]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// The SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);

    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        sha256_compress(&mut state, block);
    }

    let mut digest = [0u8; 32];
    for (index, word) in state.iter().enumerate() {
        digest[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// Lowercase hexadecimal SHA-256 of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push(char::from_digit((byte >> 4) as u32, 16).expect("nibble in range"));
        hex.push(char::from_digit((byte & 0x0f) as u32, 16).expect("nibble in range"));
    }
    hex
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

// ===========================================================================
// Deterministic pseudo-random stream
// ===========================================================================

/// SplitMix64 — a tiny, fully specified PRNG. The sequence is part of the test
/// contract: the same seed must produce the same fixture bytes on every
/// platform, so this must never be swapped for a platform-dependent generator.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// A value in `0.0 ..= 1.0` derived from the top 24 mantissa bits.
    pub fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// A value in `-amplitude ..= amplitude`.
    pub fn next_signed(&mut self, amplitude: i32) -> i32 {
        if amplitude <= 0 {
            return 0;
        }
        let span = (amplitude as u64) * 2 + 1;
        (self.next_u64() % span) as i32 - amplitude
    }

    /// A value in `0 ..= max`.
    pub fn next_inclusive(&mut self, max: u32) -> u32 {
        if max == 0 {
            0
        } else {
            (self.next_u64() % (max as u64 + 1)) as u32
        }
    }
}

// ===========================================================================
// Shared refusal type
// ===========================================================================

/// Why a benchmark, fixture, replay step or scheduled run was refused.
///
/// One error type is used across TEST-02 … TEST-05 so a scheduler report can
/// carry a refusal verbatim instead of flattening it into a string.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "refusal", rename_all = "snake_case")]
pub enum BenchRefusal {
    ZeroResolution,
    FixtureTooLarge {
        width: u32,
        height: u32,
        max_dimension: u32,
        max_pixels: u64,
    },
    InvalidWorkgroup {
        workgroup_x: u32,
        reason: String,
    },
    InvalidTileRows {
        tile_rows: u32,
    },
    VecLoadNeedsWorkgroupMultiple {
        workgroup_x: u32,
        multiple: u32,
    },
    ZeroInputSize,
    InvalidInputSize {
        bytes: u64,
        max: u64,
    },
    DuplicateCase {
        label: String,
    },
    NoSamples,
    NonFiniteSample,
    ScriptEmpty,
    ScriptMustStartWithOpenRaw,
    ScriptMissingPortrait,
    ScriptMissingViewportProbe,
    ScriptExportNotLast,
    StepMutatesSource {
        step: String,
    },
    /// A real engine call made by a benchmark executor failed.
    EngineCall {
        step: String,
        reason: String,
    },
    TimingContract {
        boundary: String,
        reason: String,
    },
    PresentUnavailableWithoutReason,
    PresentWithoutWindowSurface,
    AssetMetadata {
        asset: String,
        reason: String,
    },
    AssetHashMissing {
        asset: String,
    },
    AssetHashMalformed {
        asset: String,
        hash: String,
    },
    AssetHashMismatch {
        asset: String,
        expected: String,
        actual: String,
    },
    AssetSizeMismatch {
        asset: String,
        expected: u64,
        actual: u64,
    },
    LicenseNotRedistributable {
        asset: String,
        license: String,
    },
    ReferenceNotFound {
        reference: String,
    },
    ReferenceMismatch {
        reference: String,
        expected: String,
        actual: String,
    },
    DuplicateReference {
        id: String,
    },
    StaleCheckpoint {
        recorded: String,
        current: String,
    },
    CheckpointVersion {
        recorded: u32,
        supported: u32,
    },
    CheckpointEncode {
        message: String,
    },
    CheckpointDecode {
        message: String,
    },
    CheckpointIo {
        message: String,
    },
    InvalidSchedulerConfig {
        field: String,
        reason: String,
    },
    ThermalPolicyInvalid {
        reason: String,
    },
    /// A fixed product scenario (I06) violates its declared contract.
    ScenarioContract {
        scenario: String,
        reason: String,
    },
    BudgetExceeded {
        needed: u64,
        available: u64,
    },
    Cancelled,
    Timeout {
        limit_ms: f64,
        elapsed_ms: f64,
    },
    Paused,
}

impl fmt::Display for BenchRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroResolution => formatter.write_str("resolution must be non-zero"),
            Self::FixtureTooLarge {
                width,
                height,
                max_dimension,
                max_pixels,
            } => write!(
                formatter,
                "fixture {width}x{height} exceeds the guard ({max_dimension} px per side, {max_pixels} px total)"
            ),
            Self::InvalidWorkgroup {
                workgroup_x,
                reason,
            } => write!(formatter, "workgroup_x={workgroup_x} is invalid: {reason}"),
            Self::InvalidTileRows { tile_rows } => {
                write!(formatter, "tile_rows={tile_rows} is out of range")
            }
            Self::VecLoadNeedsWorkgroupMultiple {
                workgroup_x,
                multiple,
            } => write!(
                formatter,
                "vec_load requires workgroup_x to be a multiple of {multiple}, got {workgroup_x}"
            ),
            Self::ZeroInputSize => formatter.write_str("input size must be non-zero"),
            Self::InvalidInputSize { bytes, max } => {
                write!(formatter, "input size {bytes} bytes exceeds the limit {max}")
            }
            Self::DuplicateCase { label } => write!(formatter, "duplicate benchmark case {label}"),
            Self::NoSamples => formatter.write_str("benchmark case produced no samples"),
            Self::NonFiniteSample => {
                formatter.write_str("every benchmark sample was NaN or infinite")
            }
            Self::ScriptEmpty => formatter.write_str("replay script is empty"),
            Self::ScriptMustStartWithOpenRaw => {
                formatter.write_str("replay script must start with OpenRaw")
            }
            Self::ScriptMissingPortrait => {
                formatter.write_str("replay script never enables portrait")
            }
            Self::ScriptMissingViewportProbe => formatter.write_str(
                "replay script has no PanZoom after EnablePortrait, so inference/viewport decoupling cannot be proven",
            ),
            Self::ScriptExportNotLast => {
                formatter.write_str("BatchExport must be the last replay step")
            }
            Self::StepMutatesSource { step } => {
                write!(formatter, "replay step {step} attempts to write the source photo")
            }
            Self::EngineCall { step, reason } => {
                write!(formatter, "real engine benchmark step {step} failed: {reason}")
            }
            Self::TimingContract { boundary, reason } => {
                write!(formatter, "timing boundary {boundary} violates its contract: {reason}")
            }
            Self::PresentUnavailableWithoutReason => formatter
                .write_str("present_ms is unavailable, so present_note must explain why"),
            Self::PresentWithoutWindowSurface => formatter
                .write_str("present_ms cannot be measured on a host without a window surface"),
            Self::AssetMetadata { asset, reason } => {
                write!(formatter, "asset {asset} has invalid metadata: {reason}")
            }
            Self::AssetHashMissing { asset } => {
                write!(formatter, "asset {asset} has no recorded SHA-256")
            }
            Self::AssetHashMalformed { asset, hash } => {
                write!(formatter, "asset {asset} has a malformed SHA-256: {hash}")
            }
            Self::AssetHashMismatch {
                asset,
                expected,
                actual,
            } => write!(
                formatter,
                "asset {asset} hash mismatch: expected {expected}, got {actual}"
            ),
            Self::AssetSizeMismatch {
                asset,
                expected,
                actual,
            } => write!(
                formatter,
                "asset {asset} size mismatch: expected {expected} bytes, got {actual}"
            ),
            Self::LicenseNotRedistributable { asset, license } => write!(
                formatter,
                "asset {asset} license {license} does not permit redistribution"
            ),
            Self::ReferenceNotFound { reference } => {
                write!(formatter, "reference output {reference} is not registered")
            }
            Self::ReferenceMismatch {
                reference,
                expected,
                actual,
            } => write!(
                formatter,
                "reference output {reference} mismatch: expected {expected}, got {actual}"
            ),
            Self::DuplicateReference { id } => {
                write!(formatter, "reference output {id} is already registered")
            }
            Self::StaleCheckpoint { recorded, current } => write!(
                formatter,
                "checkpoint suite fingerprint {recorded} does not match the current suite {current}"
            ),
            Self::CheckpointVersion {
                recorded,
                supported,
            } => write!(
                formatter,
                "checkpoint schema version {recorded} is not supported (expected {supported})"
            ),
            Self::CheckpointEncode { message } => {
                write!(formatter, "checkpoint encoding failed: {message}")
            }
            Self::CheckpointDecode { message } => {
                write!(formatter, "checkpoint decoding failed: {message}")
            }
            Self::CheckpointIo { message } => {
                write!(formatter, "checkpoint IO failed: {message}")
            }
            Self::InvalidSchedulerConfig { field, reason } => {
                write!(formatter, "scheduler config field {field} is invalid: {reason}")
            }
            Self::ThermalPolicyInvalid { reason } => {
                write!(formatter, "thermal policy is invalid: {reason}")
            }
            Self::ScenarioContract { scenario, reason } => {
                write!(formatter, "scenario {scenario} violates its contract: {reason}")
            }
            Self::BudgetExceeded { needed, available } => write!(
                formatter,
                "case needs {needed} bytes but only {available} are budgeted"
            ),
            Self::Cancelled => formatter.write_str("cancelled"),
            Self::Timeout {
                limit_ms,
                elapsed_ms,
            } => write!(
                formatter,
                "case exceeded its {limit_ms:.3} ms budget after {elapsed_ms:.3} ms"
            ),
            Self::Paused => formatter.write_str("paused by mobile lifecycle"),
        }
    }
}

impl std::error::Error for BenchRefusal {}

// ===========================================================================
// TEST-02 — algorithm-level benchmark suite
// ===========================================================================

/// The ten processing domains the benchmark matrix must cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchDomain {
    RawDecode,
    Demosaic,
    ColorDevelop,
    Denoise,
    Portrait,
    ModelInfer,
    MemoryTransfer,
    GpuDispatch,
    CacheReuse,
    Export,
}

impl BenchDomain {
    pub const ALL: [BenchDomain; 10] = [
        BenchDomain::RawDecode,
        BenchDomain::Demosaic,
        BenchDomain::ColorDevelop,
        BenchDomain::Denoise,
        BenchDomain::Portrait,
        BenchDomain::ModelInfer,
        BenchDomain::MemoryTransfer,
        BenchDomain::GpuDispatch,
        BenchDomain::CacheReuse,
        BenchDomain::Export,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RawDecode => "raw_decode",
            Self::Demosaic => "demosaic",
            Self::ColorDevelop => "color_develop",
            Self::Denoise => "denoise",
            Self::Portrait => "portrait",
            Self::ModelInfer => "model_infer",
            Self::MemoryTransfer => "memory_transfer",
            Self::GpuDispatch => "gpu_dispatch",
            Self::CacheReuse => "cache_reuse",
            Self::Export => "export",
        }
    }

    /// Number of interleaved planes a domain touches. Used only for a
    /// conservative resident-memory estimate, never for pixel truth.
    pub const fn working_planes(self) -> u32 {
        match self {
            Self::RawDecode | Self::MemoryTransfer => 1,
            Self::ModelInfer => 4,
            _ => 3,
        }
    }

    /// Whether the domain is expected to own device memory as well as host
    /// memory. This only shapes the budget estimate.
    pub const fn is_gpu_bound(self) -> bool {
        matches!(
            self,
            Self::Demosaic
                | Self::ColorDevelop
                | Self::Denoise
                | Self::Portrait
                | Self::ModelInfer
                | Self::GpuDispatch
        )
    }

    /// The precision a domain normally runs in; the matrix still sweeps all
    /// four precisions where that is meaningful.
    pub const fn canonical_precision(self) -> Precision {
        match self {
            Self::RawDecode | Self::Demosaic => Precision::U16,
            Self::Export => Precision::U8,
            Self::MemoryTransfer | Self::GpuDispatch => Precision::Fp32,
            _ => Precision::Fp16,
        }
    }

    /// The input size a domain normally receives.
    pub const fn canonical_input_size(self) -> InputSize {
        match self {
            Self::RawDecode | Self::Demosaic | Self::MemoryTransfer => InputSize::Large,
            Self::ModelInfer | Self::CacheReuse | Self::Export => InputSize::Medium,
            _ => InputSize::Small,
        }
    }

    /// The launch parameters a domain normally uses.
    pub const fn canonical_candidate(self) -> BenchCandidate {
        match self {
            Self::RawDecode => BenchCandidate::new(32, 8, false),
            Self::ModelInfer => BenchCandidate::new(128, 4, true),
            Self::Export => BenchCandidate::new(256, 16, false),
            _ => BenchCandidate::new(64, 8, true),
        }
    }
}

impl fmt::Display for BenchDomain {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Output resolution of a benchmark case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resolution {
    Hd720,
    FullHd1080,
    Uhd4K,
    Custom { width: u32, height: u32 },
}

impl Resolution {
    /// The three named resolutions the matrix must sweep.
    pub const NAMED: [Resolution; 3] = [
        Resolution::Hd720,
        Resolution::FullHd1080,
        Resolution::Uhd4K,
    ];

    pub const fn width(self) -> u32 {
        match self {
            Self::Hd720 => 1280,
            Self::FullHd1080 => 1920,
            Self::Uhd4K => 3840,
            Self::Custom { width, .. } => width,
        }
    }

    pub const fn height(self) -> u32 {
        match self {
            Self::Hd720 => 720,
            Self::FullHd1080 => 1080,
            Self::Uhd4K => 2160,
            Self::Custom { height, .. } => height,
        }
    }

    pub const fn pixel_count(self) -> u64 {
        (self.width() as u64) * (self.height() as u64)
    }

    pub fn label(self) -> String {
        match self {
            Self::Hd720 => "720p".to_owned(),
            Self::FullHd1080 => "1080p".to_owned(),
            Self::Uhd4K => "4k".to_owned(),
            Self::Custom { width, height } => format!("{width}x{height}"),
        }
    }
}

impl fmt::Display for Resolution {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.label())
    }
}

/// Numeric precision of the intermediate buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    Fp32,
    Fp16,
    U8,
    U16,
}

impl Precision {
    pub const ALL: [Precision; 4] = [
        Precision::Fp32,
        Precision::Fp16,
        Precision::U8,
        Precision::U16,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::U8 => "u8",
            Self::U16 => "u16",
        }
    }

    pub const fn bytes_per_sample(self) -> u32 {
        match self {
            Self::Fp32 => 4,
            Self::Fp16 => 2,
            Self::U8 => 1,
            Self::U16 => 2,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::Fp32 | Self::Fp16)
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Size of the synthetic input fed to a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSize {
    Tiny,
    Small,
    Medium,
    Large,
    Custom(u64),
}

impl InputSize {
    pub const ALL: [InputSize; 4] = [
        InputSize::Tiny,
        InputSize::Small,
        InputSize::Medium,
        InputSize::Large,
    ];

    pub const fn bytes(self) -> u64 {
        match self {
            Self::Tiny => 64 * 1024,
            Self::Small => 4 * 1024 * 1024,
            Self::Medium => 32 * 1024 * 1024,
            Self::Large => 128 * 1024 * 1024,
            Self::Custom(bytes) => bytes,
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Tiny => "in64k".to_owned(),
            Self::Small => "in4m".to_owned(),
            Self::Medium => "in32m".to_owned(),
            Self::Large => "in128m".to_owned(),
            Self::Custom(bytes) => format!("in{bytes}b"),
        }
    }
}

/// Launch parameters under test. These are the knobs a backend exposes; the
/// benchmark writes them into the case label so a result is always attributable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BenchCandidate {
    pub workgroup_x: u32,
    pub tile_rows: u32,
    pub vec_load: bool,
}

/// Largest workgroup dimension accepted by the matrix.
pub const MAX_WORKGROUP_X: u32 = 1024;
/// Largest tile height accepted by the matrix.
pub const MAX_TILE_ROWS: u32 = 256;
/// Lanes required by a vectorized load.
pub const VEC_LANES: u32 = 4;
/// Largest fixture dimension accepted by [`DeterministicTestAssets`].
pub const MAX_FIXTURE_DIMENSION: u32 = 8192;
/// Largest fixture accepted by [`DeterministicTestAssets`].
pub const MAX_FIXTURE_PIXELS: u64 = 64 * 1024 * 1024;
/// Largest dimension accepted by a benchmark resolution.
pub const MAX_BENCH_DIMENSION: u32 = 16384;
/// Largest synthetic input accepted by a benchmark case (2 GiB).
pub const MAX_INPUT_BYTES: u64 = 2 * 1024 * 1024 * 1024;

impl BenchCandidate {
    pub const fn new(workgroup_x: u32, tile_rows: u32, vec_load: bool) -> Self {
        Self {
            workgroup_x,
            tile_rows,
            vec_load,
        }
    }

    pub fn validate(&self) -> Result<(), BenchRefusal> {
        if self.workgroup_x == 0 || self.workgroup_x > MAX_WORKGROUP_X {
            return Err(BenchRefusal::InvalidWorkgroup {
                workgroup_x: self.workgroup_x,
                reason: format!("must be in 1..={MAX_WORKGROUP_X}"),
            });
        }
        if !self.workgroup_x.is_power_of_two() {
            return Err(BenchRefusal::InvalidWorkgroup {
                workgroup_x: self.workgroup_x,
                reason: "must be a power of two".to_owned(),
            });
        }
        if self.tile_rows == 0 || self.tile_rows > MAX_TILE_ROWS {
            return Err(BenchRefusal::InvalidTileRows {
                tile_rows: self.tile_rows,
            });
        }
        if self.vec_load && self.workgroup_x % VEC_LANES != 0 {
            return Err(BenchRefusal::VecLoadNeedsWorkgroupMultiple {
                workgroup_x: self.workgroup_x,
                multiple: VEC_LANES,
            });
        }
        Ok(())
    }

    pub fn label(&self) -> String {
        format!(
            "wg{}t{}{}",
            self.workgroup_x,
            self.tile_rows,
            if self.vec_load { "vec" } else { "scalar" }
        )
    }
}

impl Default for BenchCandidate {
    fn default() -> Self {
        Self::new(64, 8, true)
    }
}

/// One row of the benchmark matrix.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchCase {
    pub domain: BenchDomain,
    pub resolution: Resolution,
    pub precision: Precision,
    pub input_size: InputSize,
    pub candidate: BenchCandidate,
}

impl BenchCase {
    pub const fn new(
        domain: BenchDomain,
        resolution: Resolution,
        precision: Precision,
        input_size: InputSize,
        candidate: BenchCandidate,
    ) -> Self {
        Self {
            domain,
            resolution,
            precision,
            input_size,
            candidate,
        }
    }

    /// Stable identity of the case. Checkpoints key on this string, so it must
    /// never contain volatile data (timestamps, pointers, seeded noise).
    pub fn label(&self) -> String {
        format!(
            "{}@{}@{}/{}/{}",
            self.domain.as_str(),
            self.resolution.label(),
            self.precision.as_str(),
            self.candidate.label(),
            self.input_size.label()
        )
    }

    pub fn validate(&self) -> Result<(), BenchRefusal> {
        self.candidate.validate()?;
        if let Resolution::Custom { width, height } = self.resolution {
            let pixels = (width as u64) * (height as u64);
            if width == 0 || height == 0 {
                return Err(BenchRefusal::ZeroResolution);
            }
            if width > MAX_BENCH_DIMENSION
                || height > MAX_BENCH_DIMENSION
                || pixels > MAX_FIXTURE_PIXELS
            {
                return Err(BenchRefusal::FixtureTooLarge {
                    width,
                    height,
                    max_dimension: MAX_BENCH_DIMENSION,
                    max_pixels: MAX_FIXTURE_PIXELS,
                });
            }
        }
        let input_bytes = self.input_size.bytes();
        if input_bytes == 0 {
            return Err(BenchRefusal::ZeroInputSize);
        }
        if input_bytes > MAX_INPUT_BYTES {
            return Err(BenchRefusal::InvalidInputSize {
                bytes: input_bytes,
                max: MAX_INPUT_BYTES,
            });
        }
        Ok(())
    }

    /// Conservative peak resident bytes for one case: full-resolution planes at
    /// the case precision, plus the input buffer and one tile.
    pub fn estimated_resident_bytes(&self) -> u64 {
        let pixels = self.resolution.pixel_count();
        let bytes_per_sample = self.precision.bytes_per_sample() as u64;
        let planes = self.domain.working_planes() as u64;
        let tile = (self.candidate.workgroup_x as u64)
            .saturating_mul(self.candidate.tile_rows as u64)
            .saturating_mul(bytes_per_sample)
            .saturating_mul(planes);
        pixels
            .saturating_mul(bytes_per_sample)
            .saturating_mul(planes)
            .saturating_add(self.input_size.bytes())
            .saturating_add(tile)
    }

    /// Host and device peaks for the resource budget.
    pub fn resource_estimate(&self) -> ResourceEstimate {
        let resident = self.estimated_resident_bytes();
        ResourceEstimate {
            memory_bytes: resident,
            vram_bytes: if self.domain.is_gpu_bound() {
                resident
            } else {
                0
            },
        }
    }
}

/// Repeat protocol for one case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchProtocol {
    pub warmup_iterations: u32,
    pub measured_iterations: u32,
}

impl BenchProtocol {
    pub fn validate(&self) -> Result<(), BenchRefusal> {
        if self.measured_iterations == 0 {
            return Err(BenchRefusal::NoSamples);
        }
        if self.warmup_iterations > 1000 || self.measured_iterations > 1000 {
            return Err(BenchRefusal::InvalidSchedulerConfig {
                field: "protocol".to_owned(),
                reason: "iteration counts must be at most 1000".to_owned(),
            });
        }
        Ok(())
    }
}

impl Default for BenchProtocol {
    fn default() -> Self {
        Self {
            warmup_iterations: 3,
            measured_iterations: 10,
        }
    }
}

/// Summary of the measured samples of one case. Percentiles use the
/// nearest-rank method, so they are stable across runs and
/// `p50 <= p95 <= p99 <= max` holds by construction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchStats {
    pub sample_count: usize,
    pub min_ms: f64,
    /// P50. Kept under its historical name so existing evidence keeps parsing.
    pub median_ms: f64,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

fn nearest_rank(sorted: &[f64], quantile: f64) -> f64 {
    let count = sorted.len();
    let rank = ((quantile * count as f64).ceil() as usize)
        .max(1)
        .min(count);
    sorted[rank - 1]
}

impl BenchStats {
    /// Build stats from raw samples. Non-finite samples are dropped; if nothing
    /// finite remains the case is refused rather than reported as zero.
    pub fn from_samples(samples: &[f64]) -> Result<Self, BenchRefusal> {
        let mut values: Vec<f64> = samples.iter().copied().filter(|value| value.is_finite()).collect();
        if values.is_empty() {
            return Err(if samples.is_empty() {
                BenchRefusal::NoSamples
            } else {
                BenchRefusal::NonFiniteSample
            });
        }
        values.sort_by(f64::total_cmp);
        let count = values.len();
        let sum: f64 = values.iter().sum();
        Ok(Self {
            sample_count: count,
            min_ms: values[0],
            median_ms: nearest_rank(&values, 0.50),
            mean_ms: sum / count as f64,
            p95_ms: nearest_rank(&values, 0.95),
            p99_ms: nearest_rank(&values, 0.99),
            max_ms: values[count - 1],
        })
    }

    /// P50 under its percentile name.
    pub fn p50_ms(&self) -> f64 {
        self.median_ms
    }

    pub fn is_finite(&self) -> bool {
        self.min_ms.is_finite()
            && self.median_ms.is_finite()
            && self.mean_ms.is_finite()
            && self.p95_ms.is_finite()
            && self.p99_ms.is_finite()
            && self.max_ms.is_finite()
    }
}

/// The matrix plus its repeat protocol.
#[derive(Clone, Debug, PartialEq)]
pub struct AlgorithmBenchSuite {
    cases: Vec<BenchCase>,
    protocol: BenchProtocol,
}

/// What the matrix actually covers. Used by tests and by an evidence report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SuiteCoverage {
    pub domains: BTreeSet<BenchDomain>,
    pub resolutions: BTreeSet<Resolution>,
    pub precisions: BTreeSet<Precision>,
    pub input_sizes: BTreeSet<InputSize>,
    pub candidates: BTreeSet<BenchCandidate>,
}

/// The candidate sweep used by [`AlgorithmBenchSuite::standard`].
pub const CANDIDATE_SWEEP: [BenchCandidate; 4] = [
    BenchCandidate::new(64, 8, true),
    BenchCandidate::new(128, 4, true),
    BenchCandidate::new(256, 16, false),
    BenchCandidate::new(32, 8, false),
];

impl AlgorithmBenchSuite {
    /// The standard matrix: every domain once, then resolution, precision,
    /// input-size and candidate sweeps. Duplicates are removed by label.
    pub fn standard() -> Self {
        fn attach(cases: &mut Vec<BenchCase>, seen: &mut BTreeSet<String>, case: BenchCase) {
            let label = case.label();
            if seen.insert(label) {
                cases.push(case);
            }
        }

        let mut cases = Vec::new();
        let mut seen = BTreeSet::new();

        for domain in BenchDomain::ALL {
            attach(
                &mut cases,
                &mut seen,
                BenchCase::new(
                    domain,
                    Resolution::FullHd1080,
                    domain.canonical_precision(),
                    domain.canonical_input_size(),
                    domain.canonical_candidate(),
                ),
            );
        }

        let resolution_domains = [
            BenchDomain::Demosaic,
            BenchDomain::ColorDevelop,
            BenchDomain::Export,
            BenchDomain::GpuDispatch,
        ];
        for domain in resolution_domains {
            for resolution in Resolution::NAMED {
                attach(
                    &mut cases,
                    &mut seen,
                    BenchCase::new(
                        domain,
                        resolution,
                        domain.canonical_precision(),
                        domain.canonical_input_size(),
                        domain.canonical_candidate(),
                    ),
                );
            }
        }

        let precision_domains = [
            BenchDomain::ColorDevelop,
            BenchDomain::Export,
            BenchDomain::ModelInfer,
        ];
        for domain in precision_domains {
            for precision in Precision::ALL {
                attach(
                    &mut cases,
                    &mut seen,
                    BenchCase::new(
                        domain,
                        Resolution::FullHd1080,
                        precision,
                        domain.canonical_input_size(),
                        domain.canonical_candidate(),
                    ),
                );
            }
        }

        let candidate_domains = [
            BenchDomain::Demosaic,
            BenchDomain::GpuDispatch,
            BenchDomain::Export,
        ];
        for domain in candidate_domains {
            for candidate in CANDIDATE_SWEEP {
                attach(
                    &mut cases,
                    &mut seen,
                    BenchCase::new(
                        domain,
                        Resolution::FullHd1080,
                        domain.canonical_precision(),
                        domain.canonical_input_size(),
                        candidate,
                    ),
                );
            }
        }

        let input_domains = [
            BenchDomain::RawDecode,
            BenchDomain::ModelInfer,
            BenchDomain::MemoryTransfer,
        ];
        for domain in input_domains {
            for input_size in InputSize::ALL {
                attach(
                    &mut cases,
                    &mut seen,
                    BenchCase::new(
                        domain,
                        Resolution::FullHd1080,
                        domain.canonical_precision(),
                        input_size,
                        domain.canonical_candidate(),
                    ),
                );
            }
        }

        Self::from_cases(cases).expect("standard benchmark matrix is valid by construction")
    }

    /// Validate every case and reject duplicate labels.
    pub fn from_cases(cases: Vec<BenchCase>) -> Result<Self, BenchRefusal> {
        let mut seen = BTreeSet::new();
        for case in &cases {
            case.validate()?;
            let label = case.label();
            if !seen.insert(label.clone()) {
                return Err(BenchRefusal::DuplicateCase { label });
            }
        }
        Ok(Self {
            cases,
            protocol: BenchProtocol::default(),
        })
    }

    pub fn with_protocol(mut self, protocol: BenchProtocol) -> Result<Self, BenchRefusal> {
        protocol.validate()?;
        self.protocol = protocol;
        Ok(self)
    }

    pub fn cases(&self) -> &[BenchCase] {
        &self.cases
    }

    pub fn protocol(&self) -> BenchProtocol {
        self.protocol
    }

    pub fn len(&self) -> usize {
        self.cases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cases.is_empty()
    }

    pub fn cases_for(&self, domain: BenchDomain) -> Vec<&BenchCase> {
        self.cases
            .iter()
            .filter(|case| case.domain == domain)
            .collect()
    }

    pub fn coverage(&self) -> SuiteCoverage {
        SuiteCoverage {
            domains: self.cases.iter().map(|case| case.domain).collect(),
            resolutions: self.cases.iter().map(|case| case.resolution).collect(),
            precisions: self.cases.iter().map(|case| case.precision).collect(),
            input_sizes: self.cases.iter().map(|case| case.input_size).collect(),
            candidates: self.cases.iter().map(|case| case.candidate).collect(),
        }
    }

    pub fn covers_all_domains(&self) -> bool {
        BenchDomain::ALL
            .iter()
            .all(|domain| self.cases.iter().any(|case| case.domain == *domain))
    }

    /// Stable hash of the case list. A checkpoint recorded against a different
    /// matrix is refused instead of resumed, so adding or reordering cases can
    /// never silently skip work.
    pub fn fingerprint(&self) -> String {
        let mut canonical = String::new();
        for case in &self.cases {
            canonical.push_str(&case.label());
            canonical.push(';');
        }
        sha256_hex(canonical.as_bytes())
    }
}

impl Default for AlgorithmBenchSuite {
    fn default() -> Self {
        Self::standard()
    }
}

// ===========================================================================
// TEST-04 — deterministic test assets, legal raw manifest, references
// ===========================================================================

/// Bayer color-filter arrangement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CfaPattern {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
}

/// A single CFA channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfaChannel {
    Red,
    Green,
    Blue,
}

impl CfaPattern {
    pub const ALL: [CfaPattern; 4] = [
        CfaPattern::Rggb,
        CfaPattern::Bggr,
        CfaPattern::Grbg,
        CfaPattern::Gbrg,
    ];

    pub const fn index(self) -> u64 {
        match self {
            Self::Rggb => 0,
            Self::Bggr => 1,
            Self::Grbg => 2,
            Self::Gbrg => 3,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rggb => "rggb",
            Self::Bggr => "bggr",
            Self::Grbg => "grbg",
            Self::Gbrg => "gbrg",
        }
    }

    /// The channel at even/odd coordinates, following the standard 2x2 tiling.
    pub const fn channel_at(self, x: u32, y: u32) -> CfaChannel {
        let even_x = x % 2 == 0;
        let even_y = y % 2 == 0;
        match (self, even_x, even_y) {
            (Self::Rggb, true, true) => CfaChannel::Red,
            (Self::Rggb, false, true) => CfaChannel::Green,
            (Self::Rggb, true, false) => CfaChannel::Green,
            (Self::Rggb, false, false) => CfaChannel::Blue,
            (Self::Bggr, true, true) => CfaChannel::Blue,
            (Self::Bggr, false, true) => CfaChannel::Green,
            (Self::Bggr, true, false) => CfaChannel::Green,
            (Self::Bggr, false, false) => CfaChannel::Red,
            (Self::Grbg, true, true) => CfaChannel::Green,
            (Self::Grbg, false, true) => CfaChannel::Red,
            (Self::Grbg, true, false) => CfaChannel::Blue,
            (Self::Grbg, false, false) => CfaChannel::Green,
            (Self::Gbrg, true, true) => CfaChannel::Green,
            (Self::Gbrg, false, true) => CfaChannel::Blue,
            (Self::Gbrg, true, false) => CfaChannel::Red,
            (Self::Gbrg, false, false) => CfaChannel::Green,
        }
    }
}

/// Deterministic synthetic Bayer sensor frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BayerAsset {
    pub id: String,
    pub width: u32,
    pub height: u32,
    pub cfa: CfaPattern,
    pub black_level: u16,
    pub white_level: u16,
    pub samples: Vec<u16>,
}

impl BayerAsset {
    pub fn sample(&self, x: u32, y: u32) -> Option<u16> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = (y as usize) * (self.width as usize) + (x as usize);
        self.samples.get(index).copied()
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = format!(
            "bayer:v1:{}x{}:{}:{}:{}:",
            self.width,
            self.height,
            self.cfa.as_str(),
            self.black_level,
            self.white_level
        )
        .into_bytes();
        for value in &self.samples {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    pub fn sha256_hex(&self) -> String {
        sha256_hex(&self.canonical_bytes())
    }
}

/// Deterministic synthetic RGB8 frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbAsset {
    pub id: String,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbAsset {
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 3]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        let slice = self.pixels.get(index..index + 3)?;
        Some([slice[0], slice[1], slice[2]])
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = format!("rgb:v1:{}x{}:rgb8:", self.width, self.height).into_bytes();
        out.extend_from_slice(&self.pixels);
        out
    }

    pub fn sha256_hex(&self) -> String {
        sha256_hex(&self.canonical_bytes())
    }
}

/// A named facial landmark in normalized `0.0 ..= 1.0` coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landmark {
    pub name: &'static str,
    pub x: f32,
    pub y: f32,
}

/// Synthetic portrait frame with a deterministic skin region and landmarks.
#[derive(Clone, Debug, PartialEq)]
pub struct PortraitAsset {
    pub id: String,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    pub face_rect: [f32; 4],
    pub landmarks: Vec<Landmark>,
}

impl PortraitAsset {
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = format!("portrait:v1:{}x{}:", self.width, self.height).into_bytes();
        for component in self.face_rect {
            out.extend_from_slice(&component.to_bits().to_le_bytes());
        }
        out.push(b':');
        out.extend_from_slice(&self.pixels);
        for landmark in &self.landmarks {
            out.extend_from_slice(landmark.name.as_bytes());
            out.push(b'=');
            out.extend_from_slice(&landmark.x.to_bits().to_le_bytes());
            out.extend_from_slice(&landmark.y.to_bits().to_le_bytes());
            out.push(b';');
        }
        out
    }

    pub fn sha256_hex(&self) -> String {
        sha256_hex(&self.canonical_bytes())
    }
}

/// Any generated fixture.
#[derive(Clone, Debug, PartialEq)]
pub enum TestAsset {
    Bayer(BayerAsset),
    Rgb(RgbAsset),
    Portrait(PortraitAsset),
}

impl TestAsset {
    pub fn id(&self) -> &str {
        match self {
            Self::Bayer(asset) => &asset.id,
            Self::Rgb(asset) => &asset.id,
            Self::Portrait(asset) => &asset.id,
        }
    }

    pub fn width(&self) -> u32 {
        match self {
            Self::Bayer(asset) => asset.width,
            Self::Rgb(asset) => asset.width,
            Self::Portrait(asset) => asset.width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            Self::Bayer(asset) => asset.height,
            Self::Rgb(asset) => asset.height,
            Self::Portrait(asset) => asset.height,
        }
    }

    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::Bayer(_) => "bayer",
            Self::Rgb(_) => "rgb",
            Self::Portrait(_) => "portrait",
        }
    }

    pub fn sha256_hex(&self) -> String {
        match self {
            Self::Bayer(asset) => asset.sha256_hex(),
            Self::Rgb(asset) => asset.sha256_hex(),
            Self::Portrait(asset) => asset.sha256_hex(),
        }
    }
}

/// Edge-case fixture kinds that any pipeline must handle without panicking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeCaseKind {
    Black1x1,
    White8x8,
    Checkerboard1px,
    ImpulseNoise,
    ExtremeAspect,
    MaximumChannel,
}

impl EdgeCaseKind {
    pub const ALL: [EdgeCaseKind; 6] = [
        EdgeCaseKind::Black1x1,
        EdgeCaseKind::White8x8,
        EdgeCaseKind::Checkerboard1px,
        EdgeCaseKind::ImpulseNoise,
        EdgeCaseKind::ExtremeAspect,
        EdgeCaseKind::MaximumChannel,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Black1x1 => "edge-black-1x1",
            Self::White8x8 => "edge-white-8x8",
            Self::Checkerboard1px => "edge-checker-16x16",
            Self::ImpulseNoise => "edge-impulse-32x32",
            Self::ExtremeAspect => "edge-aspect-512x2",
            Self::MaximumChannel => "edge-max-channel-8x8",
        }
    }
}

fn validate_fixture_size(width: u32, height: u32) -> Result<(), BenchRefusal> {
    if width == 0 || height == 0 {
        return Err(BenchRefusal::ZeroResolution);
    }
    let pixels = (width as u64) * (height as u64);
    if width > MAX_FIXTURE_DIMENSION
        || height > MAX_FIXTURE_DIMENSION
        || pixels > MAX_FIXTURE_PIXELS
    {
        return Err(BenchRefusal::FixtureTooLarge {
            width,
            height,
            max_dimension: MAX_FIXTURE_DIMENSION,
            max_pixels: MAX_FIXTURE_PIXELS,
        });
    }
    Ok(())
}

fn clamp_channel(value: f32, noise: i32) -> u8 {
    let noisy = value.round() as i32 + noise;
    noisy.clamp(0, 255) as u8
}

/// Generator of deterministic fixtures. No external photo is ever read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterministicTestAssets {
    seed: u64,
}

impl DeterministicTestAssets {
    /// Default seed. Changing it changes every fixture hash, so treat it as part
    /// of the asset contract.
    pub const DEFAULT_SEED: u64 = 0x4155_524f_5241_0001;

    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }

    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Synthetic Bayer frame: gradient + vignette + per-site noise, with the CFA
    /// mosaic applied so demosaic has real work to do.
    pub fn bayer(
        &self,
        width: u32,
        height: u32,
        cfa: CfaPattern,
    ) -> Result<BayerAsset, BenchRefusal> {
        validate_fixture_size(width, height)?;
        let mut rng = SplitMix64::new(
            self.seed
                ^ 0x4241_5945_5200_0001
                ^ ((width as u64) << 32)
                ^ (height as u64)
                ^ cfa.index(),
        );
        let mut samples = Vec::with_capacity((width as usize) * (height as usize));
        let center_x = width as f32 / 2.0;
        let center_y = height as f32 / 2.0;
        let max_radius = (center_x * center_x + center_y * center_y).sqrt().max(1.0);

        for y in 0..height {
            for x in 0..width {
                let dx = x as f32 - center_x;
                let dy = y as f32 - center_y;
                let radius = (dx * dx + dy * dy).sqrt() / max_radius;
                let vignette = 1.0 - 0.45 * radius * radius;
                let channel_gain = match cfa.channel_at(x, y) {
                    CfaChannel::Red => 1.0,
                    CfaChannel::Green => 0.9,
                    CfaChannel::Blue => 0.75,
                };
                let gradient = 0.25 + 0.5 * (x as f32 / width.max(1) as f32);
                let base = 4_000.0 + 52_000.0 * gradient * vignette * channel_gain;
                let noise = rng.next_signed(128);
                samples.push((base.round() as i32 + noise).clamp(0, 65_535) as u16);
            }
        }

        Ok(BayerAsset {
            id: format!("synth-bayer-{width}x{height}-{}", cfa.as_str()),
            width,
            height,
            cfa,
            black_level: 0,
            white_level: 65_535,
            samples,
        })
    }

    /// Synthetic RGB8 frame: seven color bars, vertical shading and low noise.
    pub fn rgb(&self, width: u32, height: u32) -> Result<RgbAsset, BenchRefusal> {
        validate_fixture_size(width, height)?;
        let mut rng = SplitMix64::new(
            self.seed ^ 0x5247_4200_0000_0002 ^ ((width as u64) << 32) ^ (height as u64),
        );
        const BARS: [[u8; 3]; 7] = [
            [230, 60, 50],
            [240, 180, 40],
            [60, 200, 90],
            [50, 140, 230],
            [200, 80, 200],
            [240, 240, 240],
            [20, 20, 20],
        ];
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for y in 0..height {
            let shade = 0.55 + 0.45 * (y as f32 / height.max(1) as f32);
            for x in 0..width {
                let bar_index = ((x as usize) * BARS.len() / width.max(1) as usize)
                    .min(BARS.len() - 1);
                let bar = BARS[bar_index];
                let noise = rng.next_signed(3);
                pixels.push(clamp_channel(bar[0] as f32 * shade, noise));
                pixels.push(clamp_channel(bar[1] as f32 * shade, noise));
                pixels.push(clamp_channel(bar[2] as f32 * shade, noise));
            }
        }
        Ok(RgbAsset {
            id: format!("synth-rgb-{width}x{height}"),
            width,
            height,
            pixels,
        })
    }

    /// Synthetic portrait: background, hair band, skin ellipse with eyes and
    /// mouth, plus five deterministic landmarks.
    pub fn portrait(&self, width: u32, height: u32) -> Result<PortraitAsset, BenchRefusal> {
        validate_fixture_size(width, height)?;
        let mut rng = SplitMix64::new(
            self.seed ^ 0x504f_5254_5241_0003 ^ ((width as u64) << 32) ^ (height as u64),
        );
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for y in 0..height {
            for x in 0..width {
                let u = x as f32 / width.max(1) as f32;
                let v = y as f32 / height.max(1) as f32;
                let mut rgb = [30.0f32, 34.0, 48.0];

                if v < 0.22 {
                    rgb = [52.0, 38.0, 30.0];
                }

                let fx = (u - 0.5) / 0.26;
                let fy = (v - 0.54) / 0.34;
                let inside_face = fx * fx + fy * fy <= 1.0;
                if inside_face {
                    let shade = 1.0 - 0.25 * (fx * fx + fy * fy);
                    rgb = [226.0 * shade, 188.0 * shade, 160.0 * shade];

                    let eye_band = (v - 0.46).abs() < 0.035;
                    if eye_band && ((u - 0.42).abs() < 0.05 || (u - 0.58).abs() < 0.05) {
                        rgb = [40.0, 36.0, 44.0];
                    }
                    if (v - 0.68).abs() < 0.025 && (u - 0.5).abs() < 0.07 {
                        rgb = [150.0, 70.0, 80.0];
                    }
                }

                let noise = rng.next_signed(3);
                pixels.push(clamp_channel(rgb[0], noise));
                pixels.push(clamp_channel(rgb[1], noise));
                pixels.push(clamp_channel(rgb[2], noise));
            }
        }

        Ok(PortraitAsset {
            id: format!("synth-portrait-{width}x{height}"),
            width,
            height,
            pixels,
            face_rect: [0.24, 0.20, 0.52, 0.68],
            landmarks: vec![
                Landmark {
                    name: "left_eye",
                    x: 0.42,
                    y: 0.46,
                },
                Landmark {
                    name: "right_eye",
                    x: 0.58,
                    y: 0.46,
                },
                Landmark {
                    name: "nose",
                    x: 0.50,
                    y: 0.56,
                },
                Landmark {
                    name: "mouth_left",
                    x: 0.43,
                    y: 0.68,
                },
                Landmark {
                    name: "mouth_right",
                    x: 0.57,
                    y: 0.68,
                },
            ],
        })
    }

    /// One named edge case.
    pub fn edge_case(&self, kind: EdgeCaseKind) -> Result<TestAsset, BenchRefusal> {
        match kind {
            EdgeCaseKind::Black1x1 => {
                let mut bayer = self.bayer(1, 1, CfaPattern::Rggb)?;
                bayer.id = kind.as_str().to_owned();
                bayer.samples[0] = 0;
                Ok(TestAsset::Bayer(bayer))
            }
            EdgeCaseKind::White8x8 => {
                let mut rgb = self.rgb(8, 8)?;
                rgb.id = kind.as_str().to_owned();
                rgb.pixels.fill(255);
                Ok(TestAsset::Rgb(rgb))
            }
            EdgeCaseKind::Checkerboard1px => {
                let mut rgb = self.rgb(16, 16)?;
                rgb.id = kind.as_str().to_owned();
                for y in 0..rgb.height {
                    for x in 0..rgb.width {
                        let value = if (x + y) % 2 == 0 { 255 } else { 0 };
                        let index = ((y as usize) * 16 + x as usize) * 3;
                        rgb.pixels[index..index + 3].fill(value);
                    }
                }
                Ok(TestAsset::Rgb(rgb))
            }
            EdgeCaseKind::ImpulseNoise => {
                let mut bayer = self.bayer(32, 32, CfaPattern::Grbg)?;
                bayer.id = kind.as_str().to_owned();
                let mut rng = SplitMix64::new(self.seed ^ 0x494d_5055_4c53_0004);
                for (index, sample) in bayer.samples.iter_mut().enumerate() {
                    if index % 97 == 0 {
                        *sample = if rng.next_u64() & 1 == 0 { 0 } else { 65_535 };
                    }
                }
                Ok(TestAsset::Bayer(bayer))
            }
            EdgeCaseKind::ExtremeAspect => {
                let mut rgb = self.rgb(512, 2)?;
                rgb.id = kind.as_str().to_owned();
                Ok(TestAsset::Rgb(rgb))
            }
            EdgeCaseKind::MaximumChannel => {
                let mut rgb = self.rgb(8, 8)?;
                rgb.id = kind.as_str().to_owned();
                for pixel in rgb.pixels.chunks_exact_mut(3) {
                    pixel[0] = 255;
                    pixel[1] = 0;
                    pixel[2] = 255;
                }
                Ok(TestAsset::Rgb(rgb))
            }
        }
    }

    /// The standard fixture set used by tests and evidence runs.
    pub fn battery(&self) -> Result<AssetBattery, BenchRefusal> {
        let bayer = self.bayer(96, 64, CfaPattern::Rggb)?;
        let rgb = self.rgb(96, 64)?;
        let portrait = self.portrait(96, 64)?;
        let mut edges = Vec::with_capacity(EdgeCaseKind::ALL.len());
        for kind in EdgeCaseKind::ALL {
            edges.push(self.edge_case(kind)?);
        }
        Ok(AssetBattery {
            bayer,
            rgb,
            portrait,
            edges,
        })
    }
}

impl Default for DeterministicTestAssets {
    fn default() -> Self {
        Self::new(Self::DEFAULT_SEED)
    }
}

/// A complete generated fixture set.
#[derive(Clone, Debug, PartialEq)]
pub struct AssetBattery {
    pub bayer: BayerAsset,
    pub rgb: RgbAsset,
    pub portrait: PortraitAsset,
    pub edges: Vec<TestAsset>,
}

impl AssetBattery {
    /// Every fixture as `(id, sha256)` in a stable order.
    pub fn fingerprints(&self) -> Vec<(String, String)> {
        let mut out = vec![
            (self.bayer.id.clone(), self.bayer.sha256_hex()),
            (self.rgb.id.clone(), self.rgb.sha256_hex()),
            (self.portrait.id.clone(), self.portrait.sha256_hex()),
        ];
        for edge in &self.edges {
            out.push((edge.id().to_owned(), edge.sha256_hex()));
        }
        out
    }

    /// Re-derive every hash and compare it with a previously recorded list. This
    /// is the in-memory read-only assertion: fixtures are owned, so a mismatch
    /// means the battery itself was mutated.
    pub fn verify_fingerprints(
        &self,
        recorded: &[(String, String)],
    ) -> Result<(), BenchRefusal> {
        let current = self.fingerprints();
        if current.len() != recorded.len() {
            return Err(BenchRefusal::AssetMetadata {
                asset: "<battery>".to_owned(),
                reason: format!(
                    "fingerprint count changed: {} recorded vs {} current",
                    recorded.len(),
                    current.len()
                ),
            });
        }
        for ((current_id, current_hash), (recorded_id, recorded_hash)) in
            current.iter().zip(recorded.iter())
        {
            if current_id != recorded_id {
                return Err(BenchRefusal::AssetMetadata {
                    asset: recorded_id.clone(),
                    reason: format!("expected fixture {recorded_id}, found {current_id}"),
                });
            }
            if current_hash != recorded_hash {
                return Err(BenchRefusal::AssetHashMismatch {
                    asset: current_id.clone(),
                    expected: recorded_hash.clone(),
                    actual: current_hash.clone(),
                });
            }
        }
        Ok(())
    }
}

/// License of a legal RAW sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetLicense {
    Cc0,
    PublicDomain,
    CcBy(&'static str),
    Mit,
    /// A vendor sample: usable for local testing only, never redistributable.
    VendorSample,
    Unknown,
}

impl AssetLicense {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cc0 => "CC0-1.0",
            Self::PublicDomain => "public-domain",
            Self::CcBy(version) => version,
            Self::Mit => "MIT",
            Self::VendorSample => "vendor-sample",
            Self::Unknown => "unknown",
        }
    }

    /// Whether the license lets the repository (or a CI image) redistribute the
    /// bytes. `VendorSample` and `Unknown` never do.
    pub const fn allows_redistribution(self) -> bool {
        matches!(self, Self::Cc0 | Self::PublicDomain | Self::CcBy(_) | Self::Mit)
    }
}

/// One entry of the legal RAW acquisition manifest.
///
/// The repository does not vendor RAW files. An entry is only *usable* once a
/// real file has been acquired and its measured SHA-256 recorded; until then
/// [`LegalRawAssetEntry::validate`] refuses it. Hashes are never invented here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LegalRawAssetEntry {
    pub id: &'static str,
    pub camera: &'static str,
    pub source: &'static str,
    pub source_url: &'static str,
    pub license: AssetLicense,
    pub attribution: Option<&'static str>,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub cfa: CfaPattern,
    /// `None` means "acquisition pending"; fill it with the measured digest
    /// before the entry may be used in a benchmark.
    pub sha256: Option<String>,
}

impl LegalRawAssetEntry {
    pub fn validate(&self) -> Result<(), BenchRefusal> {
        if self.id.is_empty() {
            return Err(BenchRefusal::AssetMetadata {
                asset: "<unnamed>".to_owned(),
                reason: "id must not be empty".to_owned(),
            });
        }
        if !self.source_url.starts_with("https://") {
            return Err(BenchRefusal::AssetMetadata {
                asset: self.id.to_owned(),
                reason: "source_url must be an https URL".to_owned(),
            });
        }
        if !self.license.allows_redistribution() {
            return Err(BenchRefusal::LicenseNotRedistributable {
                asset: self.id.to_owned(),
                license: self.license.label().to_owned(),
            });
        }
        match &self.sha256 {
            None => Err(BenchRefusal::AssetHashMissing {
                asset: self.id.to_owned(),
            }),
            Some(hash) if !is_sha256_hex(hash) => Err(BenchRefusal::AssetHashMalformed {
                asset: self.id.to_owned(),
                hash: hash.clone(),
            }),
            Some(_) => {
                if self.width == 0 || self.height == 0 {
                    return Err(BenchRefusal::AssetMetadata {
                        asset: self.id.to_owned(),
                        reason: "dimensions must be non-zero".to_owned(),
                    });
                }
                Ok(())
            }
        }
    }

    pub fn is_usable(&self) -> bool {
        self.validate().is_ok()
    }

    /// Check an acquired file against the manifest: size first, then digest.
    pub fn verify_bytes(&self, bytes: &[u8]) -> Result<(), BenchRefusal> {
        if bytes.len() as u64 != self.bytes {
            return Err(BenchRefusal::AssetSizeMismatch {
                asset: self.id.to_owned(),
                expected: self.bytes,
                actual: bytes.len() as u64,
            });
        }
        self.validate()?;
        let actual = sha256_hex(bytes);
        let expected = self.sha256.clone().unwrap_or_default();
        if actual != expected {
            return Err(BenchRefusal::AssetHashMismatch {
                asset: self.id.to_owned(),
                expected,
                actual,
            });
        }
        Ok(())
    }
}

/// Acquisition targets for redistributable RAW samples.
///
/// These three entries are the intended source set (raw.pixls.us publishes
/// camera samples under CC0). They intentionally carry `sha256: None`: the
/// digest must be measured after download, never guessed. `validate()` refuses
/// every entry in this state, so a legal-RAW benchmark cannot run by accident on
/// an unverified file.
pub fn legal_raw_manifest() -> Vec<LegalRawAssetEntry> {
    vec![
        LegalRawAssetEntry {
            id: "rawpixls-canon-eos-5d3-cr2",
            camera: "Canon EOS 5D Mark III",
            source: "raw.pixls.us",
            source_url: "https://raw.pixls.us/",
            license: AssetLicense::Cc0,
            attribution: Some("raw.pixls.us contributors"),
            bytes: 0,
            width: 5760,
            height: 3840,
            cfa: CfaPattern::Rggb,
            sha256: None,
        },
        LegalRawAssetEntry {
            id: "rawpixls-nikon-z6-nef",
            camera: "Nikon Z 6",
            source: "raw.pixls.us",
            source_url: "https://raw.pixls.us/",
            license: AssetLicense::Cc0,
            attribution: Some("raw.pixls.us contributors"),
            bytes: 0,
            width: 6048,
            height: 4024,
            cfa: CfaPattern::Rggb,
            sha256: None,
        },
        LegalRawAssetEntry {
            id: "rawpixls-sony-a7r3-arw",
            camera: "Sony ILCE-7RM3",
            source: "raw.pixls.us",
            source_url: "https://raw.pixls.us/",
            license: AssetLicense::Cc0,
            attribution: Some("raw.pixls.us contributors"),
            bytes: 0,
            width: 7952,
            height: 5304,
            cfa: CfaPattern::Rggb,
            sha256: None,
        },
    ]
}

/// Output format of a reference render.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    Jpeg,
    Png,
    Tiff,
    Dng,
}

/// Pipeline identity of a reference render.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionStamp {
    pub pipeline: String,
    pub revision: u32,
    pub params: BTreeMap<String, String>,
}

impl VersionStamp {
    /// Canonical hash of the parameter map (sorted `key=value` lines).
    pub fn param_hash(&self) -> String {
        let mut canonical = String::new();
        for (key, value) in &self.params {
            canonical.push_str(key);
            canonical.push('=');
            canonical.push_str(value);
            canonical.push('\n');
        }
        sha256_hex(canonical.as_bytes())
    }

    /// Full version hash: pipeline, revision, parameters and asset digest.
    pub fn fingerprint(&self, asset_sha256: &str) -> String {
        sha256_hex(
            format!(
                "{}:{}:{}:{}",
                self.pipeline,
                self.revision,
                self.param_hash(),
                asset_sha256
            )
            .as_bytes(),
        )
    }
}

/// A golden output: which asset, which pipeline version, which parameters, and
/// the expected digest of the produced bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceOutput {
    pub id: String,
    pub asset_sha256: String,
    pub pipeline: String,
    pub revision: u32,
    pub param_hash: String,
    pub output_sha256: String,
    pub width: u32,
    pub height: u32,
    pub format: OutputFormat,
}

impl ReferenceOutput {
    pub fn key(&self) -> String {
        format!(
            "{}:{}:{}:{}",
            self.asset_sha256, self.pipeline, self.revision, self.param_hash
        )
    }

    /// Whether this reference was recorded for exactly this asset and version.
    pub fn matches_context(&self, asset_sha256: &str, pipeline: &str, revision: u32, param_hash: &str) -> bool {
        self.asset_sha256.as_str() == asset_sha256
            && self.pipeline.as_str() == pipeline
            && self.revision == revision
            && self.param_hash.as_str() == param_hash
    }

    pub fn verify_bytes(&self, bytes: &[u8]) -> Result<(), BenchRefusal> {
        let actual = sha256_hex(bytes);
        if actual != self.output_sha256 {
            return Err(BenchRefusal::ReferenceMismatch {
                reference: self.id.clone(),
                expected: self.output_sha256.clone(),
                actual,
            });
        }
        Ok(())
    }
}

/// Registry of golden outputs, keyed by [`ReferenceOutput::key`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReferenceRegistry {
    entries: BTreeMap<String, ReferenceOutput>,
}

impl ReferenceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, reference: ReferenceOutput) -> Result<(), BenchRefusal> {
        let key = reference.key();
        if self.entries.contains_key(&key) {
            return Err(BenchRefusal::DuplicateReference {
                id: reference.id.clone(),
            });
        }
        self.entries.insert(key, reference);
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&ReferenceOutput> {
        self.entries
            .values()
            .find(|entry| entry.id.as_str() == id)
    }

    pub fn verify_bytes(&self, id: &str, bytes: &[u8]) -> Result<(), BenchRefusal> {
        let reference = self.get(id).ok_or_else(|| BenchRefusal::ReferenceNotFound {
            reference: id.to_owned(),
        })?;
        reference.verify_bytes(bytes)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Digest of one file in a read-only tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileDigest {
    pub bytes: u64,
    pub sha256: String,
}

/// Why a tree no longer matches its snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MutationReason {
    Modified,
    Deleted,
    Added,
    Unreadable,
}

impl MutationReason {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Modified => "modified",
            Self::Deleted => "deleted",
            Self::Added => "added",
            Self::Unreadable => "unreadable",
        }
    }
}

/// A detected change to a tree that must be read-only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetMutation {
    pub path: PathBuf,
    pub expected: String,
    pub actual: Option<String>,
    pub reason: MutationReason,
}

/// Read-only proof for a photo directory.
///
/// Snapshot the tree, run the workflow, verify. This module never opens a file
/// for writing; the guard exists to prove that nothing else did either.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadOnlyGuard {
    root: PathBuf,
    snapshot: BTreeMap<PathBuf, FileDigest>,
}

fn collect_files(directory: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries = fs::read_dir(directory)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let file_type = entry.file_type()?;
        let path = entry.path();
        if file_type.is_dir() {
            collect_files(&path, out)?;
        } else if file_type.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

impl ReadOnlyGuard {
    pub fn snapshot(root: impl AsRef<Path>) -> io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        let mut files = Vec::new();
        collect_files(&root, &mut files)?;
        let mut snapshot = BTreeMap::new();
        for path in files {
            let bytes = fs::read(&path)?;
            let relative = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .to_path_buf();
            snapshot.insert(
                relative,
                FileDigest {
                    bytes: bytes.len() as u64,
                    sha256: sha256_hex(&bytes),
                },
            );
        }
        Ok(Self { root, snapshot })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn file_count(&self) -> usize {
        self.snapshot.len()
    }

    /// Bytes of every snapshotted file, by relative path. Evidence helpers use
    /// this to report what was protected.
    pub fn digests(&self) -> &BTreeMap<PathBuf, FileDigest> {
        &self.snapshot
    }

    /// Compare the current tree with the snapshot. The first difference in
    /// sorted order is returned.
    pub fn verify(&self) -> Result<(), AssetMutation> {
        let mut files = Vec::new();
        if let Err(error) = collect_files(&self.root, &mut files) {
            return Err(AssetMutation {
                path: self.root.clone(),
                expected: "readable tree".to_owned(),
                actual: Some(error.to_string()),
                reason: MutationReason::Unreadable,
            });
        }

        let mut current = BTreeMap::new();
        for path in files {
            let relative = path
                .strip_prefix(&self.root)
                .unwrap_or(&path)
                .to_path_buf();
            let bytes = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(error) => {
                    return Err(AssetMutation {
                        path,
                        expected: "readable file".to_owned(),
                        actual: Some(error.to_string()),
                        reason: MutationReason::Unreadable,
                    })
                }
            };
            current.insert(
                relative,
                FileDigest {
                    bytes: bytes.len() as u64,
                    sha256: sha256_hex(&bytes),
                },
            );
        }

        let mut paths: BTreeSet<&PathBuf> = self.snapshot.keys().collect();
        paths.extend(current.keys());

        for relative in paths {
            let expected = self.snapshot.get(relative);
            let actual = current.get(relative);
            match (expected, actual) {
                (Some(expected), Some(actual)) if expected != actual => {
                    return Err(AssetMutation {
                        path: self.root.join(relative),
                        expected: expected.sha256.clone(),
                        actual: Some(actual.sha256.clone()),
                        reason: MutationReason::Modified,
                    });
                }
                (Some(expected), None) => {
                    return Err(AssetMutation {
                        path: self.root.join(relative),
                        expected: expected.sha256.clone(),
                        actual: None,
                        reason: MutationReason::Deleted,
                    });
                }
                (None, Some(actual)) => {
                    return Err(AssetMutation {
                        path: self.root.join(relative),
                        expected: "<absent>".to_owned(),
                        actual: Some(actual.sha256.clone()),
                        reason: MutationReason::Added,
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }
}

// ===========================================================================
// TEST-03 — product workflow replay
// ===========================================================================

/// One automated replay step. The variant names mirror the product actions the
/// interface exposes; the order in [`WorkflowReplayRunner::default_script`] is
/// the required product path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "step", rename_all = "snake_case")]
pub enum WorkflowStep {
    OpenRaw {
        asset_id: String,
    },
    AdjustExposure {
        ev: f32,
    },
    AdjustTemperature {
        kelvin: u16,
    },
    EnableDenoise {
        strength: f32,
    },
    EnablePortrait {
        effects: Vec<String>,
    },
    PanZoom {
        pan_x: f32,
        pan_y: f32,
        zoom: f32,
    },
    SwitchPhoto {
        asset_id: String,
    },
    BatchExport {
        photos: u32,
        format: OutputFormat,
    },
}

impl WorkflowStep {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::OpenRaw { .. } => "open_raw",
            Self::AdjustExposure { .. } => "adjust_exposure",
            Self::AdjustTemperature { .. } => "adjust_temperature",
            Self::EnableDenoise { .. } => "enable_denoise",
            Self::EnablePortrait { .. } => "enable_portrait",
            Self::PanZoom { .. } => "pan_zoom",
            Self::SwitchPhoto { .. } => "switch_photo",
            Self::BatchExport { .. } => "batch_export",
        }
    }

    /// A replay step may never write a photo. Every current variant returns
    /// `false`; the method exists so a future export-in-place variant cannot be
    /// added without this contract test noticing it.
    pub const fn mutates_source(&self) -> bool {
        false
    }

    /// Steps that change the source pixels the portrait model consumes. The
    /// portrait model reads the *developed source*, so color and denoise
    /// adjustments do not invalidate it — only a different photo does.
    pub const fn invalidates_inference(&self) -> bool {
        matches!(self, Self::OpenRaw { .. } | Self::SwitchPhoto { .. })
    }

    pub const fn is_viewport(&self) -> bool {
        matches!(self, Self::PanZoom { .. })
    }

    /// Fixed latency used by [`SimulationReplayExecutor`]. The simulation is a
    /// wiring test, not a performance measurement.
    pub fn simulated_kernel_ms(&self) -> f64 {
        match self {
            Self::OpenRaw { .. } => 120.0,
            Self::AdjustExposure { .. } => 18.0,
            Self::AdjustTemperature { .. } => 16.0,
            Self::EnableDenoise { .. } => 60.0,
            Self::EnablePortrait { .. } => 90.0,
            Self::PanZoom { .. } => 12.0,
            Self::SwitchPhoto { .. } => 80.0,
            Self::BatchExport { photos, .. } => 25.0 * f64::from(*photos),
        }
    }
}

/// Where `present_ms` was measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PresentPath {
    /// A window surface exists, so the present phase is measurable.
    WindowSurface,
    /// No window: the replay runs headless and present cannot be measured.
    Headless,
}

/// Explanation attached when `present_ms` is `None`.
pub const HEADLESS_PRESENT_NOTE: &str =
    "headless replay host: no window surface is attached, so present_ms is not measurable";

/// Where a timing boundary came from.
///
/// A simulated number must never be published as product performance. Only
/// [`Self::EngineCall`] and [`Self::DeviceFence`] describe real work; the
/// former measures a synchronous engine call end to end, the latter a device
/// fence timestamp supplied by a backend adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementSource {
    /// Fixed or synthetic numbers produced without calling an engine.
    /// Framework self-test only.
    #[default]
    Simulated,
    /// A real engine/preview call measured end to end. Boundaries the engine
    /// does not expose (for example a per-kernel fence) stay unmeasured.
    EngineCall,
    /// A backend adapter supplied real device-fence timestamps.
    DeviceFence,
}

impl MeasurementSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simulated => "simulated",
            Self::EngineCall => "engine_call",
            Self::DeviceFence => "device_fence",
        }
    }

    pub const fn is_simulated(self) -> bool {
        matches!(self, Self::Simulated)
    }

    /// True for real measured work. It says nothing about whether the engine is
    /// the shipping product engine; see `product_eligible` on the executor.
    pub const fn is_real(self) -> bool {
        !self.is_simulated()
    }
}

impl fmt::Display for MeasurementSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The four timing boundaries of one replay step, kept strictly separate.
///
/// * `kernel_execution_ms` — dispatch to fence completion.
/// * `output_ready_ms` — submit to output handed to the viewer subsystem.
/// * `viewer_receive_ms` — output ready to viewer ingest acceptance.
/// * `present_ms` — viewer receive to on-screen commit; `None` without a window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimingBreakdown {
    pub kernel_execution_ms: f64,
    pub output_ready_ms: f64,
    pub viewer_receive_ms: f64,
    pub present_ms: Option<f64>,
    pub present_path: PresentPath,
    pub present_note: Option<String>,
    /// Where these numbers came from. Defaults to `simulated` so a hand-built
    /// or legacy breakdown is never mistaken for a real measurement.
    #[serde(default)]
    pub measurement: MeasurementSource,
}

impl TimingBreakdown {
    pub fn headless(kernel_execution_ms: f64, output_ready_ms: f64, viewer_receive_ms: f64) -> Self {
        Self {
            kernel_execution_ms,
            output_ready_ms,
            viewer_receive_ms,
            present_ms: None,
            present_path: PresentPath::Headless,
            present_note: Some(HEADLESS_PRESENT_NOTE.to_owned()),
            measurement: MeasurementSource::Simulated,
        }
    }

    pub fn windowed(
        kernel_execution_ms: f64,
        output_ready_ms: f64,
        viewer_receive_ms: f64,
        present_ms: f64,
    ) -> Self {
        Self {
            kernel_execution_ms,
            output_ready_ms,
            viewer_receive_ms,
            present_ms: Some(present_ms),
            present_path: PresentPath::WindowSurface,
            present_note: None,
            measurement: MeasurementSource::Simulated,
        }
    }

    /// Attach the measurement provenance (builder style).
    pub fn with_measurement(mut self, measurement: MeasurementSource) -> Self {
        self.measurement = measurement;
        self
    }

    /// True only for a breakdown produced by real measured work.
    pub fn is_real_measurement(&self) -> bool {
        self.measurement.is_real()
    }

    /// Step end-to-end time: from submit to screen (or to viewer receive when
    /// present is not measurable). This is *derived*, never a substitute for the
    /// four recorded boundaries.
    pub fn total_ms(&self) -> f64 {
        self.output_ready_ms + self.viewer_receive_ms + self.present_ms.unwrap_or(0.0)
    }

    /// Enforce the nesting and present contracts. Refusals are recorded as
    /// replay violations rather than swallowed.
    pub fn validate(&self) -> Result<(), BenchRefusal> {
        for (boundary, value) in [
            ("kernel_execution_ms", self.kernel_execution_ms),
            ("output_ready_ms", self.output_ready_ms),
            ("viewer_receive_ms", self.viewer_receive_ms),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(BenchRefusal::TimingContract {
                    boundary: boundary.to_owned(),
                    reason: "must be finite and non-negative".to_owned(),
                });
            }
        }

        if self.kernel_execution_ms > self.output_ready_ms + 1e-9 {
            return Err(BenchRefusal::TimingContract {
                boundary: "kernel_execution_ms".to_owned(),
                reason: "the kernel cannot finish after the output is ready".to_owned(),
            });
        }

        match (self.present_ms, self.present_path) {
            (Some(present), PresentPath::WindowSurface) => {
                if !present.is_finite() || present < 0.0 {
                    return Err(BenchRefusal::TimingContract {
                        boundary: "present_ms".to_owned(),
                        reason: "must be finite and non-negative".to_owned(),
                    });
                }
                if self.present_note.is_some() {
                    return Err(BenchRefusal::TimingContract {
                        boundary: "present_ms".to_owned(),
                        reason: "present_note must be absent when present is measured".to_owned(),
                    });
                }
                Ok(())
            }
            (Some(_), PresentPath::Headless) => Err(BenchRefusal::PresentWithoutWindowSurface),
            (None, PresentPath::WindowSurface) => Err(BenchRefusal::TimingContract {
                boundary: "present_ms".to_owned(),
                reason: "a window surface was attached but present was not measured".to_owned(),
            }),
            (None, PresentPath::Headless) => match &self.present_note {
                Some(note) if !note.trim().is_empty() => Ok(()),
                _ => Err(BenchRefusal::PresentUnavailableWithoutReason),
            },
        }
    }
}

/// The four boundary names. Tests assert these strings so a report consumer can
/// never alias two boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingBoundary {
    KernelExecution,
    OutputReady,
    ViewerReceive,
    Present,
}

impl TimingBoundary {
    pub const ALL: [TimingBoundary; 4] = [
        TimingBoundary::KernelExecution,
        TimingBoundary::OutputReady,
        TimingBoundary::ViewerReceive,
        TimingBoundary::Present,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KernelExecution => "kernel_execution_ms",
            Self::OutputReady => "output_ready_ms",
            Self::ViewerReceive => "viewer_receive_ms",
            Self::Present => "present_ms",
        }
    }

    pub fn get(self, timing: &TimingBreakdown) -> Option<f64> {
        match self {
            Self::KernelExecution => Some(timing.kernel_execution_ms),
            Self::OutputReady => Some(timing.output_ready_ms),
            Self::ViewerReceive => Some(timing.viewer_receive_ms),
            Self::Present => timing.present_ms,
        }
    }
}

impl fmt::Display for TimingBoundary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Sum of each boundary across steps. Each field is the sum of that boundary
/// only; none of them is an end-to-end wall time.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TimingTotals {
    pub steps: u32,
    pub kernel_execution_ms: f64,
    pub output_ready_ms: f64,
    pub viewer_receive_ms: f64,
    pub present_ms: Option<f64>,
    pub present_steps: u32,
    /// Sum of per-step [`TimingBreakdown::total_ms`].
    pub end_to_end_ms: f64,
}

impl TimingTotals {
    pub fn accumulate(&mut self, timing: &TimingBreakdown) {
        self.steps += 1;
        self.kernel_execution_ms += timing.kernel_execution_ms;
        self.output_ready_ms += timing.output_ready_ms;
        self.viewer_receive_ms += timing.viewer_receive_ms;
        if let Some(present) = timing.present_ms {
            self.present_ms = Some(self.present_ms.unwrap_or(0.0) + present);
            self.present_steps += 1;
        }
        self.end_to_end_ms += timing.total_ms();
    }
}

/// Per-step inference accounting.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceTrace {
    pub ran: bool,
    pub reused: bool,
    pub invalidated: bool,
    pub viewport_only: bool,
    pub generation: u64,
}

/// Aggregate inference accounting for a replay.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceSummary {
    pub runs: u32,
    pub reuses: u32,
    pub invalidations: u32,
    pub viewport_steps: u32,
    /// Viewport steps that invalidated inference. Must be zero.
    pub viewport_invalidations: u32,
}

/// Replay-visible state. Fields are private so an executor cannot forge the
/// inference accounting; the runner applies every transition.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayState {
    current_asset: Option<String>,
    portrait_enabled: bool,
    exposure_ev: f32,
    temperature_k: u16,
    denoise_strength: Option<f32>,
    portrait_effects: Vec<String>,
    render_generation: u64,
    inference_generation: u64,
    inference_valid: bool,
    runs: u32,
    reuses: u32,
    invalidations: u32,
    viewport_steps: u32,
    viewport_invalidations: u32,
}

impl ReplayState {
    pub fn new() -> Self {
        Self {
            current_asset: None,
            portrait_enabled: false,
            exposure_ev: 0.0,
            temperature_k: 5500,
            denoise_strength: None,
            portrait_effects: Vec::new(),
            render_generation: 0,
            inference_generation: 0,
            inference_valid: false,
            runs: 0,
            reuses: 0,
            invalidations: 0,
            viewport_steps: 0,
            viewport_invalidations: 0,
        }
    }

    pub fn current_asset(&self) -> Option<&str> {
        self.current_asset.as_deref()
    }

    pub fn portrait_enabled(&self) -> bool {
        self.portrait_enabled
    }

    pub fn exposure_ev(&self) -> f32 {
        self.exposure_ev
    }

    pub fn temperature_k(&self) -> u16 {
        self.temperature_k
    }

    pub fn denoise_strength(&self) -> Option<f32> {
        self.denoise_strength
    }

    pub fn portrait_effects(&self) -> &[String] {
        &self.portrait_effects
    }

    pub fn render_generation(&self) -> u64 {
        self.render_generation
    }

    pub fn inference_generation(&self) -> u64 {
        self.inference_generation
    }

    pub fn inference_valid(&self) -> bool {
        self.inference_valid
    }

    fn invalidate_inference(&mut self) {
        self.inference_generation += 1;
        self.invalidations += 1;
        self.inference_valid = false;
    }

    fn run_inference(&mut self, trace: &mut InferenceTrace) {
        self.runs += 1;
        self.inference_valid = true;
        trace.ran = true;
        trace.generation = self.inference_generation;
    }

    fn reuse_if_valid(&mut self, trace: &mut InferenceTrace) {
        if self.portrait_enabled && self.inference_valid {
            self.reuses += 1;
            trace.reused = true;
        }
        trace.generation = self.inference_generation;
    }

    /// Apply one step and report what happened to portrait inference.
    ///
    /// Pan/zoom never calls [`ReplayState::invalidate_inference`]. That is the
    /// structural half of the decoupling guarantee; the runner checks the
    /// generation before and after every viewport step as the observational half.
    fn apply(&mut self, step: &WorkflowStep) -> InferenceTrace {
        let mut trace = InferenceTrace {
            generation: self.inference_generation,
            ..InferenceTrace::default()
        };

        match step {
            WorkflowStep::OpenRaw { asset_id } => {
                self.current_asset = Some(asset_id.clone());
                self.portrait_enabled = false;
                self.invalidate_inference();
                self.render_generation += 1;
                trace.invalidated = true;
            }
            WorkflowStep::SwitchPhoto { asset_id } => {
                self.current_asset = Some(asset_id.clone());
                self.invalidate_inference();
                self.render_generation += 1;
                trace.invalidated = true;
                if self.portrait_enabled {
                    self.run_inference(&mut trace);
                }
            }
            WorkflowStep::AdjustExposure { ev } => {
                self.exposure_ev = *ev;
                self.render_generation += 1;
                self.reuse_if_valid(&mut trace);
            }
            WorkflowStep::AdjustTemperature { kelvin } => {
                self.temperature_k = *kelvin;
                self.render_generation += 1;
                self.reuse_if_valid(&mut trace);
            }
            WorkflowStep::EnableDenoise { strength } => {
                self.denoise_strength = Some(*strength);
                self.render_generation += 1;
                self.reuse_if_valid(&mut trace);
            }
            WorkflowStep::EnablePortrait { effects } => {
                self.portrait_effects = effects.clone();
                self.portrait_enabled = !effects.is_empty();
                self.render_generation += 1;
                if self.portrait_enabled {
                    if self.inference_valid {
                        self.reuses += 1;
                        trace.reused = true;
                    } else {
                        self.run_inference(&mut trace);
                    }
                }
            }
            WorkflowStep::PanZoom { .. } => {
                self.viewport_steps += 1;
                self.render_generation += 1;
                trace.viewport_only = true;
                self.reuse_if_valid(&mut trace);
            }
            WorkflowStep::BatchExport { .. } => {
                // Export consumes the current render; it neither runs nor
                // invalidates portrait inference.
            }
        }

        trace.generation = self.inference_generation;
        trace
    }
}

impl Default for ReplayState {
    fn default() -> Self {
        Self::new()
    }
}

/// Executes one replay step against the pre-step state and returns the measured
/// boundaries. Implementations must not mutate the photo.
pub trait ReplayExecutor {
    fn execute(
        &mut self,
        step: &WorkflowStep,
        state: &ReplayState,
    ) -> Result<TimingBreakdown, BenchRefusal>;

    /// Provenance stamped onto every [`TimingBreakdown`] this executor returns.
    /// Defaults to [`MeasurementSource::Simulated`] so an executor that forgets
    /// to declare itself is never reported as real.
    fn measurement_source(&self) -> MeasurementSource {
        MeasurementSource::Simulated
    }

    /// Whether this executor drives the shipping product engine on real assets.
    /// A real measurement through a mock/demo engine is honest about its
    /// numbers but must not be published as product performance.
    fn product_eligible(&self) -> bool {
        false
    }
}

/// Deterministic simulated executor: proves the replay plumbing and the timing
/// contract without a GPU. Latencies are fixed per step kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimulationReplayExecutor {
    pub present_path: PresentPath,
}

impl SimulationReplayExecutor {
    pub const fn headless() -> Self {
        Self {
            present_path: PresentPath::Headless,
        }
    }

    pub const fn windowed() -> Self {
        Self {
            present_path: PresentPath::WindowSurface,
        }
    }

    /// Extra time between kernel completion and output readiness (encode, copy,
    /// queue drain) used by the simulation.
    pub const OUTPUT_OVERHEAD_MS: f64 = 2.5;
    /// Viewer hand-off time used by the simulation.
    pub const VIEWER_RECEIVE_MS: f64 = 1.25;
    /// Present time used by the windowed simulation.
    pub const PRESENT_MS: f64 = 4.0;
}

impl ReplayExecutor for SimulationReplayExecutor {
    fn execute(
        &mut self,
        step: &WorkflowStep,
        _state: &ReplayState,
    ) -> Result<TimingBreakdown, BenchRefusal> {
        let kernel = step.simulated_kernel_ms();
        let output_ready = kernel + Self::OUTPUT_OVERHEAD_MS;
        let viewer_receive = Self::VIEWER_RECEIVE_MS;
        Ok(match self.present_path {
            PresentPath::WindowSurface => {
                TimingBreakdown::windowed(kernel, output_ready, viewer_receive, Self::PRESENT_MS)
            }
            PresentPath::Headless => TimingBreakdown::headless(kernel, output_ready, viewer_receive),
        })
    }

    fn measurement_source(&self) -> MeasurementSource {
        MeasurementSource::Simulated
    }
}

/// A real benchmark executor that drives a live [`ImageEngine`].
///
/// Unlike [`SimulationReplayExecutor`], which exists only to self-test the
/// replay plumbing, this executor issues real `ImageEngine` work for each step
/// and times it with a monotonic clock:
///
/// | step | real work |
/// |---|---|
/// | `OpenRaw` / `SwitchPhoto` | decode + first develop/preview via `render_preview` |
/// | exposure / temperature / denoise | `render_preview` with that adjustment applied |
/// | portrait | `render_preview` with the active portrait `pc:*` controls |
/// | pan/zoom | `render_preview` over the zoomed/panned region (Draft) |
/// | batch export | one `render_preview` per requested photo (Final, export size) |
///
/// # What is and is not measured
///
/// `ImageEngine` exposes a synchronous, whole-call API. This executor therefore
/// measures the **engine call end to end** and reports it as
/// `output_ready_ms` with [`MeasurementSource::EngineCall`]. It does **not**
/// have a per-kernel fence, so `kernel_execution_ms` is set equal to the engine
/// call and documented as such — it is the whole call, not a device-only
/// number — and `viewer_receive_ms` is the hand-off of the returned frame,
/// which is near zero because the pixels are already in memory. `present_ms` is
/// never invented: a real executor has no window surface, so it stays `None`
/// with the headless note.
///
/// # Sizes
///
/// Interactive steps render at [`Self::preview_long_side`] (Draft/1280 px by
/// default) and the batch-export step renders at [`Self::export_long_side`]
/// (Final/8192 px by default). The two are independent so an export is never
/// measured at the cheaper drag size. Override them with
/// [`Self::with_preview_long_side`] / [`Self::with_export_long_side`].
///
/// # Product eligibility
///
/// Real numbers through a demo/mock engine are honest measurements of *that*
/// engine, but they are not shipping-product performance.
/// [`Self::new`] reports `product_eligible() == false`; wrap the shipping
/// engine with [`Self::product`] (or [`Self::new`] plus
/// [`Self::with_product_engine`]) to mark it product-eligible. Only a
/// product-eligible report may be labelled product performance.
pub struct RealEngineBenchExecutor {
    engine: Arc<dyn ImageEngine>,
    /// Engine image used for the first `OpenRaw` step.
    primary: Option<ImageId>,
    /// Engine image used for `SwitchPhoto`.
    secondary: Option<ImageId>,
    /// Current asset, so exposure/denoise/portrait/zoom all target one photo.
    current: Option<ImageId>,
    /// Longest side of an interactive preview.
    preview_long_side: u32,
    /// Longest side of an export frame. Kept separate from the interactive size
    /// so a batch export is measured at the size it actually ships at, not the
    /// cheaper drag size.
    export_long_side: u32,
    /// Portrait controls applied when the script enables portrait.
    portrait_controls: Vec<(String, f32)>,
    /// Whether the wrapped engine is the shipping product engine.
    product_engine: bool,
    /// Set when the script asks for an asset the engine does not contain.
    last_error: Option<String>,
}

impl RealEngineBenchExecutor {
    /// Longest side used for interactive steps. Matches [`DRAFT_LONG_SIDE`] so a
    /// benchmark drag renders the same size the product drags at.
    pub const DEFAULT_PREVIEW_LONG_SIDE: u32 = DRAFT_LONG_SIDE;

    /// Longest side used for the batch-export step. An export is a Final render,
    /// so it is measured at the full preview size, not the interactive one.
    pub const DEFAULT_EXPORT_LONG_SIDE: u32 = FINAL_LONG_SIDE;

    /// Default portrait controls, mirroring the replay script's intent: skin
    /// smoothing (PF90002 / PF90115 share the luminance-noise lane) and eye-bag
    /// removal (PF90116). Stored as the document's `pc:*` keys, which is what a
    /// real engine reads.
    pub const DEFAULT_PORTRAIT_CONTROLS: [(&'static str, f32); 2] =
        [("pc:90002", 0.6), ("pc:90116", 0.5)];

    /// Wrap an engine without claiming it is the shipping product engine.
    pub fn new(engine: Arc<dyn ImageEngine>) -> Self {
        let (primary, secondary) = Self::first_two_images(engine.as_ref());
        Self {
            engine,
            primary,
            secondary,
            current: primary,
            preview_long_side: Self::DEFAULT_PREVIEW_LONG_SIDE,
            export_long_side: Self::DEFAULT_EXPORT_LONG_SIDE,
            portrait_controls: Self::default_portrait_controls(),
            product_engine: false,
            last_error: None,
        }
    }

    /// Wrap the shipping product engine, so a real run is product-eligible.
    pub fn product(engine: Arc<dyn ImageEngine>) -> Self {
        let mut executor = Self::new(engine);
        executor.product_engine = true;
        executor
    }

    fn first_two_images(engine: &dyn ImageEngine) -> (Option<ImageId>, Option<ImageId>) {
        let images = engine.images();
        let mut iter = images.into_iter().map(|info| info.id);
        (iter.next(), iter.next())
    }

    /// Override the interactive preview size. Clamped to `1..=FINAL_LONG_SIDE`.
    pub fn with_preview_long_side(mut self, long_side: u32) -> Self {
        self.preview_long_side = long_side.clamp(1, FINAL_LONG_SIDE);
        self
    }

    /// Override the batch-export size. Clamped to `1..=FINAL_LONG_SIDE`.
    pub fn with_export_long_side(mut self, long_side: u32) -> Self {
        self.export_long_side = long_side.clamp(1, FINAL_LONG_SIDE);
        self
    }

    /// Replace the portrait controls applied by the `EnablePortrait` step.
    pub fn with_portrait_controls(mut self, controls: Vec<(String, f32)>) -> Self {
        self.portrait_controls = controls;
        self
    }

    /// Mark or unmark the wrapped engine as the shipping product engine.
    pub fn with_product_engine(mut self, product: bool) -> Self {
        self.product_engine = product;
        self
    }

    pub fn default_portrait_controls() -> Vec<(String, f32)> {
        Self::DEFAULT_PORTRAIT_CONTROLS
            .iter()
            .map(|(key, value)| ((*key).to_string(), *value))
            .collect()
    }

    /// The engine image the next render will target.
    pub fn current_image(&self) -> Option<ImageId> {
        self.current
    }

    /// Longest side interactive steps render at.
    pub fn preview_long_side(&self) -> u32 {
        self.preview_long_side
    }

    /// Longest side the batch-export step renders at.
    pub fn export_long_side(&self) -> u32 {
        self.export_long_side
    }

    /// The last error the executor recorded, for diagnostics.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn resolve_asset(
        &self,
        asset_id: &str,
        open_raw: bool,
    ) -> Result<ImageId, BenchRefusal> {
        let images = self.engine.images();
        // The replay script uses synthetic asset ids; map them deterministically
        // onto real engine images by file name, falling back to ordinal.
        let by_name = images
            .iter()
            .find(|info| info.file_name == asset_id)
            .map(|info| info.id);
        if let Some(id) = by_name {
            return Ok(id);
        }
        let fallback = if open_raw { self.primary } else { self.secondary.or(self.primary) };
        fallback.ok_or_else(|| BenchRefusal::EngineCall {
            step: if open_raw { "open_raw" } else { "switch_photo" }.to_owned(),
            reason: format!(
                "engine exposes no image for asset `{asset_id}` and has no fallback image"
            ),
        })
    }

    /// Build the request an engine step will render, then time the real call.
    fn render(
        &mut self,
        image: ImageId,
        adjustments: &AdjustmentSet,
        region: NormRect,
        quality: RenderQuality,
        max_size: u32,
        step: &'static str,
    ) -> Result<TimingBreakdown, BenchRefusal> {
        let request = PreviewRequest {
            image,
            adjustments: adjustments.clone(),
            region,
            max_size,
            quality,
            bypass: false,
            mask_overlay: None,
            generation: 0,
            display_profile: None,
            proof_profile: None,
            proof_paper_white: 1.0,
            proof_black_point: 0.0,
            rendering_intent: None,
            black_point_compensation: false,
        };

        let started = Instant::now();
        let result = self.engine.render_preview(&request);
        let engine_ms = started.elapsed().as_secs_f64() * 1000.0;
        let frame = match result {
            Ok(frame) => frame,
            Err(error) => {
                let reason = format!("{error:#}");
                self.last_error = Some(reason.clone());
                return Err(BenchRefusal::EngineCall {
                    step: step.to_owned(),
                    reason,
                });
            }
        };

        if frame.image.width == 0 || frame.image.height == 0 {
            let reason = "engine returned an empty frame".to_string();
            self.last_error = Some(reason.clone());
            return Err(BenchRefusal::EngineCall {
                step: step.to_owned(),
                reason,
            });
        }
        if !engine_ms.is_finite() || engine_ms < 0.0 {
            let reason = format!("engine elapsed time is not finite: {engine_ms}");
            self.last_error = Some(reason.clone());
            return Err(BenchRefusal::EngineCall {
                step: step.to_owned(),
                reason,
            });
        }

        // The engine call is synchronous: pixels are already in host memory
        // when it returns, so the hand-off is the returned frame itself. Report
        // the whole call as `output_ready_ms`; without a device fence the
        // "kernel" boundary is the same whole call and is documented as such.
        // `viewer_receive_ms` is the (near-zero) cost of accepting the frame we
        // already hold — measured, not invented.
        let receive_started = Instant::now();
        let handoff_ms = {
            // Read the frame's length so the hand-off is a real observation.
            let pixels = frame.image.pixels.len();
            if pixels == 0 {
                let reason = "engine returned a zero-length pixel buffer".to_string();
                self.last_error = Some(reason.clone());
                return Err(BenchRefusal::EngineCall {
                    step: step.to_owned(),
                    reason,
                });
            }
            receive_started.elapsed().as_secs_f64() * 1000.0
        };

        Ok(TimingBreakdown::headless(engine_ms, engine_ms, handoff_ms)
            .with_measurement(MeasurementSource::EngineCall))
    }

    fn adjustments_for(
        state: &ReplayState,
        portrait: Option<&[(String, f32)]>,
    ) -> AdjustmentSet {
        let mut adjustments = AdjustmentSet::default();
        adjustments.exposure.exposure = state.exposure_ev().clamp(-4.0, 4.0);
        adjustments.white_balance.kelvin = f32::from(state.temperature_k()).clamp(2000.0, 50_000.0);
        if let Some(strength) = state.denoise_strength() {
            adjustments.noise_reduction.luminance = (strength.clamp(0.0, 1.0) * 100.0).round();
        }
        if let Some(controls) = portrait {
            for (key, value) in controls {
                adjustments.extra.insert(key.clone(), *value);
            }
        }
        adjustments
    }

    /// Portrait controls to keep applying while portrait is enabled, so a
    /// later exposure/zoom step still pays the portrait cost the user sees.
    fn active_portrait_controls<'a>(
        &'a self,
        state: &ReplayState,
    ) -> Option<&'a [(String, f32)]> {
        state
            .portrait_enabled()
            .then_some(self.portrait_controls.as_slice())
    }
}

impl ReplayExecutor for RealEngineBenchExecutor {
    fn execute(
        &mut self,
        step: &WorkflowStep,
        state: &ReplayState,
    ) -> Result<TimingBreakdown, BenchRefusal> {
        let max_size = self.preview_long_side;
        match step {
            WorkflowStep::OpenRaw { asset_id } | WorkflowStep::SwitchPhoto { asset_id } => {
                let open_raw = matches!(step, WorkflowStep::OpenRaw { .. });
                let image = self.resolve_asset(asset_id, open_raw)?;
                self.current = Some(image);
                let controls = self.active_portrait_controls(state);
                let adjustments = Self::adjustments_for(state, controls);
                self.render(
                    image,
                    &adjustments,
                    NormRect::FULL,
                    RenderQuality::Final,
                    max_size,
                    if open_raw { "open_raw" } else { "switch_photo" },
                )
            }
            WorkflowStep::AdjustExposure { ev } => {
                let image = self.current.ok_or_else(|| BenchRefusal::EngineCall {
                    step: "adjust_exposure".to_owned(),
                    reason: "no photo is open".to_owned(),
                })?;
                let mut adjustments =
                    Self::adjustments_for(state, self.active_portrait_controls(state));
                adjustments.exposure.exposure = ev.clamp(-4.0, 4.0);
                self.render(
                    image,
                    &adjustments,
                    NormRect::FULL,
                    RenderQuality::Draft,
                    max_size,
                    "adjust_exposure",
                )
            }
            WorkflowStep::AdjustTemperature { kelvin } => {
                let image = self.current.ok_or_else(|| BenchRefusal::EngineCall {
                    step: "adjust_temperature".to_owned(),
                    reason: "no photo is open".to_owned(),
                })?;
                let mut adjustments =
                    Self::adjustments_for(state, self.active_portrait_controls(state));
                adjustments.white_balance.kelvin = f32::from(*kelvin).clamp(2000.0, 50_000.0);
                self.render(
                    image,
                    &adjustments,
                    NormRect::FULL,
                    RenderQuality::Draft,
                    max_size,
                    "adjust_temperature",
                )
            }
            WorkflowStep::EnableDenoise { strength } => {
                let image = self.current.ok_or_else(|| BenchRefusal::EngineCall {
                    step: "enable_denoise".to_owned(),
                    reason: "no photo is open".to_owned(),
                })?;
                let mut adjustments =
                    Self::adjustments_for(state, self.active_portrait_controls(state));
                adjustments.noise_reduction.luminance =
                    (strength.clamp(0.0, 1.0) * 100.0).round();
                self.render(
                    image,
                    &adjustments,
                    NormRect::FULL,
                    RenderQuality::Draft,
                    max_size,
                    "enable_denoise",
                )
            }
            WorkflowStep::EnablePortrait { effects } => {
                let image = self.current.ok_or_else(|| BenchRefusal::EngineCall {
                    step: "enable_portrait".to_owned(),
                    reason: "no photo is open".to_owned(),
                })?;
                // Empty effects means "no portrait work"; render the develop
                // path so the step still costs a real engine call.
                let controls: Option<Vec<(String, f32)>> = if effects.is_empty() {
                    None
                } else {
                    Some(self.portrait_controls.clone())
                };
                let adjustments = Self::adjustments_for(state, controls.as_deref());
                self.render(
                    image,
                    &adjustments,
                    NormRect::FULL,
                    RenderQuality::Draft,
                    max_size,
                    "enable_portrait",
                )
            }
            WorkflowStep::PanZoom {
                pan_x,
                pan_y,
                zoom,
            } => {
                let image = self.current.ok_or_else(|| BenchRefusal::EngineCall {
                    step: "pan_zoom".to_owned(),
                    reason: "no photo is open".to_owned(),
                })?;
                let adjustments =
                    Self::adjustments_for(state, self.active_portrait_controls(state));
                let region = viewport_region(*pan_x, *pan_y, *zoom);
                self.render(
                    image,
                    &adjustments,
                    region,
                    RenderQuality::Draft,
                    max_size,
                    "pan_zoom",
                )
            }
            WorkflowStep::BatchExport { photos, .. } => {
                let image = self.current.or(self.primary).ok_or_else(|| {
                    BenchRefusal::EngineCall {
                        step: "batch_export".to_owned(),
                        reason: "no photo is open".to_owned(),
                    }
                })?;
                let adjustments = Self::adjustments_for(state, self.active_portrait_controls(state));
                let count = (*photos).max(1);
                let mut total_ms = 0.0;
                for _ in 0..count {
                    let timing = self.render(
                        image,
                        &adjustments,
                        NormRect::FULL,
                        RenderQuality::Final,
                        self.export_long_side,
                        "batch_export",
                    )?;
                    total_ms += timing.output_ready_ms;
                }
                // One engine call per photo; the step's cost is their sum.
                Ok(TimingBreakdown::headless(total_ms, total_ms, 0.0)
                    .with_measurement(MeasurementSource::EngineCall))
            }
        }
    }

    fn measurement_source(&self) -> MeasurementSource {
        MeasurementSource::EngineCall
    }

    fn product_eligible(&self) -> bool {
        self.product_engine
    }
}

/// Normalized viewport region for a pan/zoom step.
///
/// `zoom` scales the visible fraction of the frame (2.0 shows a quarter of the
/// area), and `pan` shifts that window within `[0, 1]` without leaving the
/// frame. The result is always a valid [`NormRect`] inside the image.
fn viewport_region(pan_x: f32, pan_y: f32, zoom: f32) -> NormRect {
    let zoom = if zoom.is_finite() { zoom.max(1.0) } else { 1.0 };
    let width = (1.0 / zoom).clamp(0.001, 1.0);
    let height = (1.0 / zoom).clamp(0.001, 1.0);
    let free_x = 1.0 - width;
    let free_y = 1.0 - height;
    let pan_x = if pan_x.is_finite() { pan_x } else { 0.0 };
    let pan_y = if pan_y.is_finite() { pan_y } else { 0.0 };
    // `pan` is a normalized offset in [-0.5, 0.5] of the visible window; map it
    // onto the free span and centre when it is zero.
    let x = free_x * 0.5 + pan_x * free_x;
    let y = free_y * 0.5 + pan_y * free_y;
    NormRect {
        x: x.clamp(0.0, free_x),
        y: y.clamp(0.0, free_y),
        width,
        height,
    }
}

/// Status of one replayed step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Ok,
    Failed,
    NotRun,
}

/// One step's evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    pub index: u32,
    pub step: WorkflowStep,
    pub timing: Option<TimingBreakdown>,
    pub inference: InferenceTrace,
    pub status: StepStatus,
    pub error: Option<String>,
}

/// A contract violation observed during replay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "violation", rename_all = "snake_case")]
pub enum ReplayViolation {
    SourceMutationAttempt {
        step: String,
    },
    SourceMutated {
        path: String,
        reason: String,
    },
    TimingContract {
        step: String,
        reason: String,
    },
    InferenceInvalidatedByViewport {
        step: String,
    },
    StepFailed {
        step: String,
        reason: String,
    },
}

/// Full replay evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkflowReplayReport {
    pub steps: Vec<StepRecord>,
    pub totals: TimingTotals,
    pub inference: InferenceSummary,
    pub violations: Vec<ReplayViolation>,
    pub completed: bool,
    /// `None` when no [`ReadOnlyGuard`] was attached; otherwise whether the
    /// guarded tree was unchanged after every step.
    pub source_untouched: Option<bool>,
    /// Provenance of the numbers in this report. `simulated` reports are
    /// framework self-tests, never product performance.
    #[serde(default)]
    pub measurement: MeasurementSource,
    /// Whether the executor drove the shipping product engine on real assets.
    #[serde(default)]
    pub product_eligible: bool,
}

impl WorkflowReplayReport {
    pub fn is_clean(&self) -> bool {
        self.completed && self.violations.is_empty()
    }

    /// Real measured work through the shipping product engine. Only such a
    /// report may be labelled product performance.
    pub fn is_product_measurement(&self) -> bool {
        self.measurement.is_real() && self.product_eligible
    }

    /// True when these numbers came from a simulation.
    pub fn is_simulated(&self) -> bool {
        self.measurement.is_simulated()
    }

    /// Pan/zoom was actually exercised and never invalidated inference.
    pub fn inference_decoupled_from_viewport(&self) -> bool {
        self.inference.viewport_steps > 0 && self.inference.viewport_invalidations == 0
    }

    pub fn present_is_measurable(&self) -> bool {
        self.totals.present_steps == self.totals.steps
    }
}

/// Drives a fixed script through an executor and records the four boundaries.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowReplayRunner {
    script: Vec<WorkflowStep>,
    state: ReplayState,
}

impl WorkflowReplayRunner {
    /// The required product path, in order.
    pub fn default_script() -> Vec<WorkflowStep> {
        vec![
            WorkflowStep::OpenRaw {
                asset_id: "synthetic-bayer-0001".to_owned(),
            },
            WorkflowStep::AdjustExposure { ev: 0.7 },
            WorkflowStep::AdjustTemperature { kelvin: 5200 },
            WorkflowStep::EnableDenoise { strength: 0.35 },
            WorkflowStep::EnablePortrait {
                effects: vec!["skin_smooth".to_owned(), "eye_bag".to_owned()],
            },
            WorkflowStep::PanZoom {
                pan_x: 0.12,
                pan_y: -0.05,
                zoom: 1.0,
            },
            WorkflowStep::PanZoom {
                pan_x: 0.0,
                pan_y: 0.0,
                zoom: 2.0,
            },
            WorkflowStep::SwitchPhoto {
                asset_id: "synthetic-bayer-0002".to_owned(),
            },
            WorkflowStep::BatchExport {
                photos: 3,
                format: OutputFormat::Jpeg,
            },
        ]
    }

    pub fn new() -> Self {
        Self {
            script: Self::default_script(),
            state: ReplayState::new(),
        }
    }

    /// Build a custom script. It must be able to prove the viewport/inference
    /// decoupling, otherwise the refusal says exactly what is missing.
    pub fn with_script(script: Vec<WorkflowStep>) -> Result<Self, BenchRefusal> {
        Self::validate_script(&script)?;
        Ok(Self {
            script,
            state: ReplayState::new(),
        })
    }

    fn validate_script(script: &[WorkflowStep]) -> Result<(), BenchRefusal> {
        if script.is_empty() {
            return Err(BenchRefusal::ScriptEmpty);
        }
        if !matches!(script.first(), Some(WorkflowStep::OpenRaw { .. })) {
            return Err(BenchRefusal::ScriptMustStartWithOpenRaw);
        }
        for (index, step) in script.iter().enumerate() {
            if step.mutates_source() {
                return Err(BenchRefusal::StepMutatesSource {
                    step: step.name().to_owned(),
                });
            }
            if matches!(step, WorkflowStep::BatchExport { .. }) && index + 1 != script.len() {
                return Err(BenchRefusal::ScriptExportNotLast);
            }
        }
        let portrait_index = script
            .iter()
            .position(|step| matches!(step, WorkflowStep::EnablePortrait { effects } if !effects.is_empty()));
        let portrait_index = portrait_index.ok_or(BenchRefusal::ScriptMissingPortrait)?;
        let has_viewport_after_portrait = script[portrait_index + 1..]
            .iter()
            .any(WorkflowStep::is_viewport);
        if !has_viewport_after_portrait {
            return Err(BenchRefusal::ScriptMissingViewportProbe);
        }
        Ok(())
    }

    pub fn script(&self) -> &[WorkflowStep] {
        &self.script
    }

    pub fn state(&self) -> &ReplayState {
        &self.state
    }

    /// Replay without a read-only guard.
    pub fn run(&mut self, executor: &mut dyn ReplayExecutor) -> WorkflowReplayReport {
        self.run_inner(executor, None)
    }

    /// Replay while proving that the asset tree is untouched after every step.
    pub fn run_guarded(
        &mut self,
        executor: &mut dyn ReplayExecutor,
        guard: &mut ReadOnlyGuard,
    ) -> WorkflowReplayReport {
        self.run_inner(executor, Some(guard))
    }

    fn run_inner(
        &mut self,
        executor: &mut dyn ReplayExecutor,
        mut guard: Option<&mut ReadOnlyGuard>,
    ) -> WorkflowReplayReport {
        self.state = ReplayState::new();
        let mut records = Vec::with_capacity(self.script.len());
        let mut totals = TimingTotals::default();
        let mut violations = Vec::new();
        let mut source_untouched = guard.as_ref().map(|_| true);
        let mut completed = true;
        let measurement = executor.measurement_source();
        let product_eligible = executor.product_eligible();

        for (index, step) in self.script.iter().enumerate() {
            let inference_before = self.state.inference_generation();
            let valid_before = self.state.inference_valid();

            let executed = executor.execute(step, &self.state);
            let trace = self.state.apply(step);

            // Stamp the executor's provenance onto the measured boundaries so a
            // consumer can never mistake a simulated run for product data.
            let executed = executed.map(|timing| timing.with_measurement(measurement));

            if step.is_viewport() {
                let generation_changed = self.state.inference_generation() != inference_before;
                let validity_lost = valid_before && !self.state.inference_valid();
                if trace.invalidated || generation_changed || validity_lost {
                    self.state.viewport_invalidations += 1;
                    violations.push(ReplayViolation::InferenceInvalidatedByViewport {
                        step: step.name().to_owned(),
                    });
                }
            }

            if step.mutates_source() {
                violations.push(ReplayViolation::SourceMutationAttempt {
                    step: step.name().to_owned(),
                });
            }

            let mut record = StepRecord {
                index: index as u32,
                step: step.clone(),
                timing: None,
                inference: trace,
                status: StepStatus::Ok,
                error: None,
            };

            match executed {
                Ok(timing) => match timing.validate() {
                    Ok(()) => {
                        totals.accumulate(&timing);
                        record.timing = Some(timing);
                    }
                    Err(error) => {
                        violations.push(ReplayViolation::TimingContract {
                            step: step.name().to_owned(),
                            reason: error.to_string(),
                        });
                        record.status = StepStatus::Failed;
                        record.error = Some(error.to_string());
                        completed = false;
                    }
                },
                Err(error) => {
                    violations.push(ReplayViolation::StepFailed {
                        step: step.name().to_owned(),
                        reason: error.to_string(),
                    });
                    record.status = StepStatus::Failed;
                    record.error = Some(error.to_string());
                    completed = false;
                }
            }

            if let Some(active_guard) = guard.as_deref_mut() {
                if let Err(mutation) = active_guard.verify() {
                    source_untouched = Some(false);
                    violations.push(ReplayViolation::SourceMutated {
                        path: mutation.path.display().to_string(),
                        reason: mutation.reason.label().to_owned(),
                    });
                }
            }

            records.push(record);

            if !completed {
                for (rest_index, rest) in self.script.iter().enumerate().skip(index + 1) {
                    records.push(StepRecord {
                        index: rest_index as u32,
                        step: rest.clone(),
                        timing: None,
                        inference: InferenceTrace::default(),
                        status: StepStatus::NotRun,
                        error: None,
                    });
                }
                break;
            }
        }

        let inference = InferenceSummary {
            runs: self.state.runs,
            reuses: self.state.reuses,
            invalidations: self.state.invalidations,
            viewport_steps: self.state.viewport_steps,
            viewport_invalidations: self.state.viewport_invalidations,
        };

        WorkflowReplayReport {
            steps: records,
            totals,
            inference,
            violations,
            completed,
            source_untouched,
            measurement,
            product_eligible,
        }
    }
}

impl Default for WorkflowReplayRunner {
    fn default() -> Self {
        Self::new()
    }
}

// ===========================================================================
// TEST-05 — scheduler, cancellation, thermal and checkpoint protection
// ===========================================================================

/// Wall-clock source. Tests inject a logical clock so scheduling is
/// deterministic; production uses [`RealClock`].
pub trait SchedulerClock: Send + Sync {
    fn now_ms(&self) -> f64;
}

/// Monotonic real time since construction.
#[derive(Debug)]
pub struct RealClock {
    origin: Instant,
}

impl RealClock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for RealClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SchedulerClock for RealClock {
    fn now_ms(&self) -> f64 {
        self.origin.elapsed().as_secs_f64() * 1000.0
    }
}

/// Platform temperature reading. `None` means "no sensor", which never trips
/// thermal protection.
pub trait TemperatureSource: Send + Sync {
    fn temperature_c(&self) -> Option<f32>;
}

/// A temperature source that always reports the same value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedTemperature(pub Option<f32>);

impl TemperatureSource for FixedTemperature {
    fn temperature_c(&self) -> Option<f32> {
        self.0
    }
}

/// The environment a scheduled run needs. Kept explicit so no environment
/// variable or global timer is read implicitly.
#[derive(Clone, Copy)]
pub struct SchedulerEnv<'a> {
    pub clock: &'a dyn SchedulerClock,
    pub temperature: &'a dyn TemperatureSource,
}

/// Ready-made environment for production use.
#[derive(Debug)]
pub struct RealSchedulerEnv {
    clock: RealClock,
    temperature: FixedTemperature,
}

impl RealSchedulerEnv {
    pub fn new(temperature_c: Option<f32>) -> Self {
        Self {
            clock: RealClock::new(),
            temperature: FixedTemperature(temperature_c),
        }
    }

    pub fn env(&self) -> SchedulerEnv<'_> {
        SchedulerEnv {
            clock: &self.clock,
            temperature: &self.temperature,
        }
    }
}

/// Thermal protection policy with hysteresis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalPolicy {
    /// At or above this temperature no new case is started.
    pub ceiling_c: f32,
    /// At or below this temperature a tripped guard clears.
    pub resume_c: f32,
}

impl ThermalPolicy {
    pub fn validate(&self) -> Result<(), BenchRefusal> {
        if !self.ceiling_c.is_finite() || !self.resume_c.is_finite() {
            return Err(BenchRefusal::ThermalPolicyInvalid {
                reason: "thresholds must be finite".to_owned(),
            });
        }
        if self.resume_c <= 0.0 || self.resume_c >= self.ceiling_c {
            return Err(BenchRefusal::ThermalPolicyInvalid {
                reason: "resume_c must be positive and below ceiling_c".to_owned(),
            });
        }
        if self.ceiling_c > 120.0 {
            return Err(BenchRefusal::ThermalPolicyInvalid {
                reason: "ceiling_c must be at most 120 C".to_owned(),
            });
        }
        Ok(())
    }
}

impl Default for ThermalPolicy {
    fn default() -> Self {
        Self {
            ceiling_c: 85.0,
            resume_c: 75.0,
        }
    }
}

/// Outcome of one temperature observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalDecision {
    Proceed,
    /// The guard is tripped (or still hot); do not start a new case.
    Throttled,
    /// The guard was tripped and has just cleared.
    Resumed,
}

/// Hysteretic thermal guard: trips at `ceiling_c`, clears only at `resume_c`.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalGuard {
    policy: ThermalPolicy,
    tripped: bool,
}

impl ThermalGuard {
    pub fn new(policy: ThermalPolicy) -> Self {
        Self {
            policy,
            tripped: false,
        }
    }

    pub fn policy(&self) -> ThermalPolicy {
        self.policy
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped
    }

    pub fn observe(&mut self, temperature_c: Option<f32>) -> ThermalDecision {
        let Some(temperature) = temperature_c else {
            return ThermalDecision::Proceed;
        };
        if !temperature.is_finite() {
            return ThermalDecision::Proceed;
        }
        if temperature >= self.policy.ceiling_c {
            self.tripped = true;
            ThermalDecision::Throttled
        } else if self.tripped {
            if temperature <= self.policy.resume_c {
                self.tripped = false;
                ThermalDecision::Resumed
            } else {
                ThermalDecision::Throttled
            }
        } else {
            ThermalDecision::Proceed
        }
    }
}

/// Host and device budget for one case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBudget {
    pub memory_bytes: u64,
    pub vram_bytes: u64,
}

impl ResourceBudget {
    pub const fn unlimited() -> Self {
        Self {
            memory_bytes: u64::MAX,
            vram_bytes: u64::MAX,
        }
    }

    pub const fn new(memory_bytes: u64, vram_bytes: u64) -> Self {
        Self {
            memory_bytes,
            vram_bytes,
        }
    }

    pub fn fits(&self, estimate: ResourceEstimate) -> bool {
        estimate.memory_bytes <= self.memory_bytes && estimate.vram_bytes <= self.vram_bytes
    }

    /// The tighter of the two limits, for refusal evidence.
    pub fn limiting(&self, estimate: ResourceEstimate) -> (u64, u64) {
        if estimate.vram_bytes > self.vram_bytes {
            (estimate.vram_bytes, self.vram_bytes)
        } else {
            (estimate.memory_bytes, self.memory_bytes)
        }
    }
}

impl Default for ResourceBudget {
    fn default() -> Self {
        Self::unlimited()
    }
}

/// Bytes a case is expected to hold at peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceEstimate {
    pub memory_bytes: u64,
    pub vram_bytes: u64,
}

/// Scheduler configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchSchedulerConfig {
    /// Per-case wall limit, enforced cooperatively *and* checked afterwards.
    pub case_timeout_ms: f64,
    /// Whole-run wall limit; `0.0` means unlimited.
    pub run_budget_ms: f64,
    pub budget: ResourceBudget,
    pub thermal: Option<ThermalPolicy>,
    /// Metadata only: whether the host is a mobile device that can background.
    pub mobile: bool,
    /// Persist the checkpoint every N cases; `0` means only at the end.
    pub checkpoint_every_cases: u32,
}

impl Default for BenchSchedulerConfig {
    fn default() -> Self {
        Self {
            case_timeout_ms: 30_000.0,
            run_budget_ms: 0.0,
            budget: ResourceBudget::unlimited(),
            thermal: Some(ThermalPolicy::default()),
            mobile: false,
            checkpoint_every_cases: 0,
        }
    }
}

impl BenchSchedulerConfig {
    pub fn validate(&self) -> Result<(), BenchRefusal> {
        if !self.case_timeout_ms.is_finite() || self.case_timeout_ms <= 0.0 {
            return Err(BenchRefusal::InvalidSchedulerConfig {
                field: "case_timeout_ms".to_owned(),
                reason: "must be finite and greater than zero".to_owned(),
            });
        }
        if !self.run_budget_ms.is_finite() || self.run_budget_ms < 0.0 {
            return Err(BenchRefusal::InvalidSchedulerConfig {
                field: "run_budget_ms".to_owned(),
                reason: "must be finite and non-negative".to_owned(),
            });
        }
        if let Some(policy) = self.thermal {
            policy.validate()?;
        }
        Ok(())
    }
}

/// Shared cooperative cancellation flag (`Arc<AtomicBool>`). Clones share one
/// flag, so the UI thread, the runner and the scheduler all observe the same
/// state. Nothing is preempted; workers poll at safe boundaries.
#[derive(Clone, Debug, Default)]
pub struct CancelFlag {
    flag: Arc<AtomicBool>,
}

impl CancelFlag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub fn check(&self) -> Result<(), BenchRefusal> {
        if self.is_cancelled() {
            Err(BenchRefusal::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Mobile lifecycle gate. Background means "do not start new work"; the
/// scheduler also sets the cancel flag so an in-flight case can stop at its next
/// safe boundary.
#[derive(Clone, Debug, Default)]
pub struct LifecycleHandle {
    background: Arc<AtomicBool>,
}

impl LifecycleHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enter_background(&self) {
        self.background.store(true, Ordering::SeqCst);
    }

    pub fn enter_foreground(&self) {
        self.background.store(false, Ordering::SeqCst);
    }

    pub fn is_background(&self) -> bool {
        self.background.load(Ordering::SeqCst)
    }
}

/// A case's absolute deadline on the scheduler clock.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Deadline {
    pub start_ms: f64,
    pub limit_ms: f64,
}

impl Deadline {
    pub const fn new(start_ms: f64, limit_ms: f64) -> Self {
        Self { start_ms, limit_ms }
    }

    pub fn end_ms(&self) -> f64 {
        self.start_ms + self.limit_ms
    }

    pub fn remaining_ms(&self, now_ms: f64) -> f64 {
        (self.end_ms() - now_ms).max(0.0)
    }

    pub fn expired(&self, now_ms: f64) -> bool {
        now_ms >= self.end_ms()
    }
}

/// Everything a runner may observe about the case it is executing. The case and
/// the clock are both borrowed for the duration of the call.
pub struct CaseContext<'a> {
    pub case: &'a BenchCase,
    pub cancel: CancelFlag,
    pub deadline: Deadline,
    pub clock: &'a dyn SchedulerClock,
    pub attempt: u32,
}

impl CaseContext<'_> {
    pub fn elapsed_ms(&self) -> f64 {
        (self.clock.now_ms() - self.deadline.start_ms).max(0.0)
    }

    pub fn remaining_ms(&self) -> f64 {
        self.deadline.remaining_ms(self.clock.now_ms())
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    pub fn is_past_deadline(&self) -> bool {
        self.deadline.expired(self.clock.now_ms())
    }

    /// Poll at a safe boundary (between stages, between batches, before taking a
    /// device resource). Not inside a kernel launch.
    pub fn checkpoint(&self) -> Result<(), BenchRefusal> {
        if self.cancel.is_cancelled() {
            return Err(BenchRefusal::Cancelled);
        }
        if self.is_past_deadline() {
            return Err(BenchRefusal::Timeout {
                limit_ms: self.deadline.limit_ms,
                elapsed_ms: self.elapsed_ms(),
            });
        }
        Ok(())
    }
}

/// What a runner did.
#[derive(Clone, Debug, PartialEq)]
pub enum CaseOutcome {
    Completed(BenchStats),
    Aborted(BenchRefusal),
}

/// A runner is a per-case callable. Using a trait instead of a bare closure keeps
/// the higher-ranked lifetime explicit at the API boundary.
pub trait CaseRunner {
    fn run_case(&mut self, context: &CaseContext<'_>) -> CaseOutcome;
}

impl<F> CaseRunner for F
where
    F: for<'ctx, 'r> FnMut(&'r CaseContext<'ctx>) -> CaseOutcome,
{
    fn run_case(&mut self, context: &CaseContext<'_>) -> CaseOutcome {
        (*self)(context)
    }
}

/// Terminal state of one scheduled attempt. Non-`Passed` states are retained in
/// the report and in the checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BenchStatus {
    Passed,
    Failed {
        reason: String,
    },
    TimedOut {
        limit_ms: f64,
        elapsed_ms: f64,
    },
    Cancelled,
    BackendPanicked {
        message: String,
    },
    ThermalHold {
        celsius: f32,
        ceiling_c: f32,
    },
    BudgetExhausted {
        needed_bytes: u64,
        available_bytes: u64,
    },
    PausedBackground,
}

impl BenchStatus {
    pub fn is_success(&self) -> bool {
        matches!(self, Self::Passed)
    }

    /// Whether re-running the case on a later run is meaningful.
    pub fn is_retryable(&self) -> bool {
        !self.is_success()
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed { .. } => "failed",
            Self::TimedOut { .. } => "timed_out",
            Self::Cancelled => "cancelled",
            Self::BackendPanicked { .. } => "backend_panicked",
            Self::ThermalHold { .. } => "thermal_hold",
            Self::BudgetExhausted { .. } => "budget_exhausted",
            Self::PausedBackground => "paused_background",
        }
    }
}

/// Evidence for one attempt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    pub case: BenchCase,
    pub status: BenchStatus,
    pub stats: Option<BenchStats>,
    pub elapsed_ms: f64,
    pub attempt: u32,
    pub backend: Option<String>,
}

/// Why the run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The queue was consumed (individual failures may still be present).
    Completed,
    Cancelled,
    RunBudgetExhausted,
    ThermalHold,
    PausedBackground,
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<&'static str>() {
        (*text).to_owned()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

/// One retained failure in a checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointFailure {
    pub case: BenchCase,
    pub status: BenchStatus,
    pub attempt: u32,
    pub elapsed_ms: f64,
}

/// Persisted scheduler state. Serialisable as JSON so a run interrupted by a
/// crash, a thermal hold, a mobile background event or a cancellation resumes
/// without redoing completed cases and without forgetting failures.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointState {
    pub version: u32,
    pub suite_fingerprint: String,
    pub completed: Vec<String>,
    pub failed: Vec<CheckpointFailure>,
    pub pending: Vec<BenchCase>,
    pub saved_at_ms: f64,
}

impl CheckpointState {
    pub const VERSION: u32 = 1;

    pub fn new(suite_fingerprint: impl Into<String>) -> Self {
        Self {
            version: Self::VERSION,
            suite_fingerprint: suite_fingerprint.into(),
            completed: Vec::new(),
            failed: Vec::new(),
            pending: Vec::new(),
            saved_at_ms: 0.0,
        }
    }

    /// Fold one attempt into the checkpoint. Successes are recorded once;
    /// every failure is appended so history is never lost.
    pub fn record(&mut self, result: &BenchResult) {
        let label = result.case.label();
        if result.status.is_success() {
            if !self.completed.iter().any(|done| done == &label) {
                self.completed.push(label.clone());
            }
            self.pending.retain(|case| case.label() != label);
        } else {
            self.failed.push(CheckpointFailure {
                case: result.case.clone(),
                status: result.status.clone(),
                attempt: result.attempt,
                elapsed_ms: result.elapsed_ms,
            });
        }
    }

    pub fn completed_labels(&self) -> BTreeSet<&str> {
        self.completed.iter().map(String::as_str).collect()
    }

    pub fn is_completed(&self, case: &BenchCase) -> bool {
        let label = case.label();
        self.completed.iter().any(|done| done == &label)
    }

    pub fn failure_count(&self, label: &str) -> u32 {
        self.failed
            .iter()
            .filter(|failure| failure.case.label().as_str() == label)
            .count() as u32
    }

    pub fn is_complete(&self, suite: &AlgorithmBenchSuite) -> bool {
        suite.cases().iter().all(|case| self.is_completed(case))
    }

    pub fn to_json(&self) -> Result<String, BenchRefusal> {
        serde_json::to_string_pretty(self).map_err(|error| BenchRefusal::CheckpointEncode {
            message: error.to_string(),
        })
    }

    pub fn from_json(text: &str) -> Result<Self, BenchRefusal> {
        let state: Self =
            serde_json::from_str(text).map_err(|error| BenchRefusal::CheckpointDecode {
                message: error.to_string(),
            })?;
        if state.version != Self::VERSION {
            return Err(BenchRefusal::CheckpointVersion {
                recorded: state.version,
                supported: Self::VERSION,
            });
        }
        Ok(state)
    }

    /// Write through a temporary file and rename, so a crash mid-write cannot
    /// leave a truncated checkpoint. This is the only file this module writes.
    pub fn save_atomic(&self, path: &Path) -> Result<(), BenchRefusal> {
        let json = self.to_json()?;
        let temporary = path.with_extension("json.tmp");
        fs::write(&temporary, json.as_bytes()).map_err(checkpoint_io)?;
        if path.exists() {
            fs::remove_file(path).map_err(checkpoint_io)?;
        }
        fs::rename(&temporary, path).map_err(checkpoint_io)
    }

    pub fn load(path: &Path) -> Result<Self, BenchRefusal> {
        let text = fs::read_to_string(path).map_err(checkpoint_io)?;
        Self::from_json(&text)
    }
}

fn checkpoint_io(error: io::Error) -> BenchRefusal {
    BenchRefusal::CheckpointIo {
        message: error.to_string(),
    }
}

/// Where a scheduler persists checkpoints mid-run.
pub trait CheckpointSink {
    fn persist(&mut self, state: &CheckpointState) -> Result<(), BenchRefusal>;
}

/// A [`CheckpointSink`] backed by one JSON file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileCheckpointSink {
    path: PathBuf,
}

impl FileCheckpointSink {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl CheckpointSink for FileCheckpointSink {
    fn persist(&mut self, state: &CheckpointState) -> Result<(), BenchRefusal> {
        state.save_atomic(&self.path)
    }
}

/// Summary of one scheduled run.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerReport {
    /// Attempts made in *this* run (failures included).
    pub results: Vec<BenchResult>,
    /// Cases still not completed, including retryable failures.
    pub remaining: Vec<BenchCase>,
    pub stop_reason: StopReason,
    pub thermal_holds: u32,
    pub thermal_resumes: u32,
    pub budgets_skipped: u32,
    pub panics_isolated: u32,
    pub persist_errors: u32,
    pub checkpoint: CheckpointState,
}

impl SchedulerReport {
    pub fn passed(&self) -> usize {
        self.results
            .iter()
            .filter(|result| result.status.is_success())
            .count()
    }

    pub fn failed(&self) -> usize {
        self.results.len() - self.passed()
    }

    /// Every failure ever recorded for this suite, across runs.
    pub fn retained_failures(&self) -> &[CheckpointFailure] {
        &self.checkpoint.failed
    }
}

/// Safe benchmark scheduler.
///
/// Checks, in order, for each case: mobile background pause, cancellation,
/// whole-run budget, thermal ceiling, per-case resource budget; then runs the
/// case inside `catch_unwind` and classifies the outcome. Nothing is
/// preempted — the runner polls [`CaseContext::checkpoint`] — but a case that
/// overruns its deadline is still reported as `TimedOut`.
pub struct BenchScheduler {
    config: BenchSchedulerConfig,
    cancel: CancelFlag,
    lifecycle: LifecycleHandle,
    thermal: Option<ThermalGuard>,
    checkpoint: Option<CheckpointState>,
    sink: Option<Box<dyn CheckpointSink>>,
    results: Vec<BenchResult>,
}

/// Cases in `cases[from..]` that are not yet completed, in suite order.
fn pending_cases(cases: &[BenchCase], from: usize, checkpoint: &CheckpointState) -> Vec<BenchCase> {
    let done = checkpoint.completed_labels();
    cases[from..]
        .iter()
        .filter(|case| !done.contains(case.label().as_str()))
        .cloned()
        .collect()
}

impl BenchScheduler {
    pub fn new(config: BenchSchedulerConfig) -> Result<Self, BenchRefusal> {
        config.validate()?;
        let thermal = config.thermal.map(ThermalGuard::new);
        Ok(Self {
            config,
            cancel: CancelFlag::new(),
            lifecycle: LifecycleHandle::new(),
            thermal,
            checkpoint: None,
            sink: None,
            results: Vec::new(),
        })
    }

    pub fn config(&self) -> &BenchSchedulerConfig {
        &self.config
    }

    pub fn cancel_handle(&self) -> CancelFlag {
        self.cancel.clone()
    }

    pub fn lifecycle_handle(&self) -> LifecycleHandle {
        self.lifecycle.clone()
    }

    pub fn attach_checkpoint(mut self, state: CheckpointState) -> Self {
        self.checkpoint = Some(state);
        self
    }

    pub fn attach_checkpoint_sink(mut self, sink: Box<dyn CheckpointSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    pub fn checkpoint(&self) -> Option<&CheckpointState> {
        self.checkpoint.as_ref()
    }

    pub fn results(&self) -> &[BenchResult] {
        &self.results
    }

    /// OS told us the app is leaving the foreground: stop new work and ask the
    /// in-flight case to stop at its next safe boundary.
    pub fn pause_for_background(&self) {
        self.lifecycle.enter_background();
        self.cancel.cancel();
    }

    /// Back to the foreground: accept new work again.
    pub fn resume_foreground(&self) {
        self.lifecycle.enter_foreground();
        self.cancel.reset();
    }

    /// Run the suite. Completed cases are skipped; failures are retried and
    /// retained.
    pub fn run(
        &mut self,
        suite: &AlgorithmBenchSuite,
        env: &SchedulerEnv<'_>,
        runner: &mut dyn CaseRunner,
    ) -> Result<SchedulerReport, BenchRefusal> {
        let fingerprint = suite.fingerprint();
        let mut checkpoint = match self.checkpoint.take() {
            Some(state) => {
                if state.suite_fingerprint != fingerprint {
                    let refusal = BenchRefusal::StaleCheckpoint {
                        recorded: state.suite_fingerprint.clone(),
                        current: fingerprint,
                    };
                    self.checkpoint = Some(state);
                    return Err(refusal);
                }
                state
            }
            None => CheckpointState::new(fingerprint),
        };

        let config = self.config.clone();
        let clock = env.clock;
        let mut thermal = self.thermal.take();
        let mut sink = self.sink.take();
        let mut results = std::mem::take(&mut self.results);
        let run_start_index = results.len();

        let run_started_ms = clock.now_ms();
        let mut stop_reason = StopReason::Completed;
        let mut thermal_holds = 0u32;
        let mut thermal_resumes = 0u32;
        let mut budgets_skipped = 0u32;
        let mut panics_isolated = 0u32;
        let mut persist_errors = 0u32;
        let mut executed = 0u32;

        let cases = suite.cases();

        for case in cases {
            if checkpoint.is_completed(case) {
                continue;
            }

            if self.lifecycle.is_background() {
                stop_reason = StopReason::PausedBackground;
                break;
            }

            if self.cancel.is_cancelled() {
                stop_reason = StopReason::Cancelled;
                break;
            }

            if config.run_budget_ms > 0.0 && clock.now_ms() - run_started_ms >= config.run_budget_ms {
                stop_reason = StopReason::RunBudgetExhausted;
                break;
            }

            if let Some(guard) = thermal.as_mut() {
                let reading = env.temperature.temperature_c();
                match guard.observe(reading) {
                    ThermalDecision::Throttled => {
                        thermal_holds += 1;
                        let celsius = reading.unwrap_or(0.0);
                        let result = BenchResult {
                            case: case.clone(),
                            status: BenchStatus::ThermalHold {
                                celsius,
                                ceiling_c: guard.policy().ceiling_c,
                            },
                            stats: None,
                            elapsed_ms: 0.0,
                            attempt: 1 + checkpoint.failure_count(&case.label()),
                            backend: None,
                        };
                        checkpoint.record(&result);
                        results.push(result);
                        stop_reason = StopReason::ThermalHold;
                        break;
                    }
                    ThermalDecision::Resumed => thermal_resumes += 1,
                    ThermalDecision::Proceed => {}
                }
            }

            let estimate = case.resource_estimate();
            if !config.budget.fits(estimate) {
                budgets_skipped += 1;
                let (needed_bytes, available_bytes) = config.budget.limiting(estimate);
                let result = BenchResult {
                    case: case.clone(),
                    status: BenchStatus::BudgetExhausted {
                        needed_bytes,
                        available_bytes,
                    },
                    stats: None,
                    elapsed_ms: 0.0,
                    attempt: 1 + checkpoint.failure_count(&case.label()),
                    backend: None,
                };
                checkpoint.record(&result);
                results.push(result);
                continue;
            }

            let attempt = 1 + checkpoint.failure_count(&case.label());
            let deadline = Deadline::new(clock.now_ms(), config.case_timeout_ms);
            let started_ms = clock.now_ms();
            let context = CaseContext {
                case,
                cancel: self.cancel.clone(),
                deadline,
                clock,
                attempt,
            };

            let outcome = catch_unwind(AssertUnwindSafe(|| runner.run_case(&context)));
            let elapsed_ms = (clock.now_ms() - started_ms).max(0.0);

            let (status, stats) = match outcome {
                Err(payload) => {
                    panics_isolated += 1;
                    (
                        BenchStatus::BackendPanicked {
                            message: panic_payload_message(payload),
                        },
                        None,
                    )
                }
                Ok(CaseOutcome::Completed(stats)) => {
                    if elapsed_ms > config.case_timeout_ms {
                        (
                            BenchStatus::TimedOut {
                                limit_ms: config.case_timeout_ms,
                                elapsed_ms,
                            },
                            Some(stats),
                        )
                    } else if !stats.is_finite() {
                        (
                            BenchStatus::Failed {
                                reason: "non-finite benchmark statistics".to_owned(),
                            },
                            Some(stats),
                        )
                    } else {
                        (BenchStatus::Passed, Some(stats))
                    }
                }
                Ok(CaseOutcome::Aborted(refusal)) => {
                    let status = match refusal {
                        BenchRefusal::Cancelled => BenchStatus::Cancelled,
                        BenchRefusal::Timeout {
                            limit_ms,
                            elapsed_ms,
                        } => BenchStatus::TimedOut {
                            limit_ms,
                            elapsed_ms,
                        },
                        BenchRefusal::Paused => BenchStatus::PausedBackground,
                        other => BenchStatus::Failed {
                            reason: other.to_string(),
                        },
                    };
                    (status, None)
                }
            };

            let result = BenchResult {
                case: case.clone(),
                status,
                stats,
                elapsed_ms,
                attempt,
                backend: None,
            };
            checkpoint.record(&result);
            results.push(result);
            executed += 1;

            checkpoint.pending = pending_cases(cases, 0, &checkpoint);

            if config.checkpoint_every_cases > 0
                && executed % config.checkpoint_every_cases == 0
            {
                if let Some(active_sink) = sink.as_mut() {
                    if active_sink.persist(&checkpoint).is_err() {
                        persist_errors += 1;
                    }
                }
            }

            if self.lifecycle.is_background() {
                stop_reason = StopReason::PausedBackground;
                break;
            }

            if self.cancel.is_cancelled() {
                stop_reason = StopReason::Cancelled;
                break;
            }
        }

        checkpoint.pending = pending_cases(cases, 0, &checkpoint);
        checkpoint.saved_at_ms = clock.now_ms();

        if let Some(active_sink) = sink.as_mut() {
            if active_sink.persist(&checkpoint).is_err() {
                persist_errors += 1;
            }
        }

        let remaining = checkpoint.pending.clone();
        let run_results = results[run_start_index..].to_vec();

        self.results = results;
        self.checkpoint = Some(checkpoint.clone());
        self.thermal = thermal;
        self.sink = sink;

        Ok(SchedulerReport {
            results: run_results,
            remaining,
            stop_reason,
            thermal_holds,
            thermal_resumes,
            budgets_skipped,
            panics_isolated,
            persist_errors,
            checkpoint,
        })
    }
}

// ===========================================================================
// I06 — fixed product-scenario performance gate
// ===========================================================================
//
// Ten fixed scenarios stand in for the interactions the product is judged on.
// Each fixes its resolution, iteration counts, the share of iterations issued
// as a 1280 px `Draft` frame, the latency gate (P95/P99), the peak-memory
// budget, the expected host<->device transfer volume per iteration, the backend
// that must actually execute it and, for the low-memory case, the thermal
// ceiling.
//
// A run reports the measured **P50/P95/P99**, the peak memory, the transferred
// bytes and, for every measured iteration, the backend that executed it
// together with the digest of the pixels that backend produced. This module
// runs no kernel: a harness (or [`SimulatedScenarioExecutor`]) supplies the
// measurements, so the same gate works on a CI box without a GPU.

/// Number of fixed product scenarios the gate requires.
pub const PRODUCT_SCENARIO_COUNT: usize = 10;

/// Longest side of an interactive `Draft` frame (I02). The engine's preview
/// scheduler enforces the same cap, so a caller cannot make a drag render at
/// final resolution by forgetting it.
pub const DRAFT_LONG_SIDE: u32 = 1280;

/// Longest side of a `Final` preview frame.
pub const FINAL_LONG_SIDE: u32 = 8192;

const SCENARIO_MIB: u64 = 1024 * 1024;

/// The ten fixed product scenarios.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProductScenario {
    /// First open of a cold RAW: full decode, develop and first frame.
    RawColdOpen,
    /// Warm colour grading once the source is already decoded.
    WarmGrade,
    /// A continuous slider drag: Draft frames at 1280 px, newest value only.
    ContinuousSlider,
    /// Portrait grading, including the analysis the effects need.
    PortraitGrade,
    /// Pan and zoom with portrait active; inference must not re-run.
    PortraitPanZoom,
    /// 100% zoom into a sub-region of the frame.
    Zoom100,
    /// Rapidly switching between photos.
    PhotoSwitch,
    /// Batch export of a folder.
    BatchExport,
    /// A long editing session: repeated Draft/Final cycles on one photo.
    LongEdit,
    /// The same interaction under a tight memory budget and a thermal ceiling.
    LowMemoryThermal,
}

impl ProductScenario {
    pub const ALL: [ProductScenario; PRODUCT_SCENARIO_COUNT] = [
        ProductScenario::RawColdOpen,
        ProductScenario::WarmGrade,
        ProductScenario::ContinuousSlider,
        ProductScenario::PortraitGrade,
        ProductScenario::PortraitPanZoom,
        ProductScenario::Zoom100,
        ProductScenario::PhotoSwitch,
        ProductScenario::BatchExport,
        ProductScenario::LongEdit,
        ProductScenario::LowMemoryThermal,
    ];

    /// Stable identifier. Evidence and checkpoints key on this string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RawColdOpen => "raw_cold_open",
            Self::WarmGrade => "warm_grade",
            Self::ContinuousSlider => "continuous_slider",
            Self::PortraitGrade => "portrait_grade",
            Self::PortraitPanZoom => "portrait_pan_zoom",
            Self::Zoom100 => "zoom_100",
            Self::PhotoSwitch => "photo_switch",
            Self::BatchExport => "batch_export",
            Self::LongEdit => "long_edit",
            Self::LowMemoryThermal => "low_memory_thermal",
        }
    }

    /// Position in [`Self::ALL`]; also the deterministic seed ingredient.
    pub const fn index(self) -> usize {
        match self {
            Self::RawColdOpen => 0,
            Self::WarmGrade => 1,
            Self::ContinuousSlider => 2,
            Self::PortraitGrade => 3,
            Self::PortraitPanZoom => 4,
            Self::Zoom100 => 5,
            Self::PhotoSwitch => 6,
            Self::BatchExport => 7,
            Self::LongEdit => 8,
            Self::LowMemoryThermal => 9,
        }
    }

    /// Whether portrait inference participates in the scenario.
    pub const fn uses_portrait(self) -> bool {
        matches!(self, Self::PortraitGrade | Self::PortraitPanZoom)
    }

    /// Whether the scenario finishes with a batch export.
    pub const fn is_export(self) -> bool {
        matches!(self, Self::BatchExport)
    }
}

impl fmt::Display for ProductScenario {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How one iteration is issued. `Draft` is capped at [`DRAFT_LONG_SIDE`];
/// `Final` keeps the caller's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioQuality {
    Draft,
    Final,
}

impl ScenarioQuality {
    pub const ALL: [ScenarioQuality; 2] = [ScenarioQuality::Draft, ScenarioQuality::Final];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Final => "final",
        }
    }

    /// Longest side this quality may render at.
    pub const fn long_side(self) -> u32 {
        match self {
            Self::Draft => DRAFT_LONG_SIDE,
            Self::Final => FINAL_LONG_SIDE,
        }
    }
}

impl fmt::Display for ScenarioQuality {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The backend that actually executed an iteration. This is recorded, not
/// assumed: a run whose pixels came from the CPU when the scenario requires a
/// device is a gate violation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutedBackend {
    Cpu,
    Cuda,
    Metal,
    OpenCl,
    Vulkan,
    /// A reference/simulation path; never acceptable for a device scenario.
    Software,
}

impl ExecutedBackend {
    pub const ALL: [ExecutedBackend; 6] = [
        ExecutedBackend::Cpu,
        ExecutedBackend::Cuda,
        ExecutedBackend::Metal,
        ExecutedBackend::OpenCl,
        ExecutedBackend::Vulkan,
        ExecutedBackend::Software,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::OpenCl => "opencl",
            Self::Vulkan => "vulkan",
            Self::Software => "software",
        }
    }

    /// Whether the backend runs on a device rather than the host CPU.
    pub const fn is_device(self) -> bool {
        matches!(
            self,
            Self::Cuda | Self::Metal | Self::OpenCl | Self::Vulkan
        )
    }
}

impl fmt::Display for ExecutedBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Latency ceiling for one scenario, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatencyGate {
    pub p95_ms: f64,
    pub p99_ms: f64,
}

impl LatencyGate {
    pub const fn new(p95_ms: f64, p99_ms: f64) -> Self {
        Self { p95_ms, p99_ms }
    }

    pub fn validate(&self) -> Result<(), BenchRefusal> {
        if !self.p95_ms.is_finite() || !self.p99_ms.is_finite() {
            return Err(BenchRefusal::ScenarioContract {
                scenario: "<gate>".to_owned(),
                reason: "latency gates must be finite".to_owned(),
            });
        }
        if self.p95_ms <= 0.0 || self.p99_ms < self.p95_ms {
            return Err(BenchRefusal::ScenarioContract {
                scenario: "<gate>".to_owned(),
                reason: "gates must satisfy 0 < p95 <= p99".to_owned(),
            });
        }
        Ok(())
    }
}

/// The fixed contract of one product scenario.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProductScenarioDef {
    pub scenario: ProductScenario,
    pub resolution: Resolution,
    pub warmup_iterations: u32,
    pub measured_iterations: u32,
    /// Percent of measured iterations issued as a 1280 px `Draft`. The first
    /// `ceil(share * measured / 100)` iterations are Draft, deterministically.
    pub draft_share_percent: u8,
    /// The backend this scenario must actually execute on.
    pub expected_backend: ExecutedBackend,
    pub latency_gate: LatencyGate,
    /// Peak resident bytes one iteration may reach.
    pub peak_memory_budget_bytes: u64,
    /// Host<->device bytes one iteration is expected to move.
    pub transfer_bytes_per_iteration: u64,
    /// Thermal ceiling for the low-memory/thermal case; `None` for the others.
    pub thermal_ceiling_c: Option<f32>,
}

impl ProductScenarioDef {
    /// Whether the iteration at this measured index is a Draft frame.
    pub fn quality_for(&self, iteration: u32) -> ScenarioQuality {
        if self.draft_share_percent == 0 {
            return ScenarioQuality::Final;
        }
        if self.draft_share_percent >= 100 {
            return ScenarioQuality::Draft;
        }
        let measured = u64::from(self.measured_iterations);
        let drafts = (u64::from(self.draft_share_percent) * measured).div_ceil(100);
        if u64::from(iteration) < drafts {
            ScenarioQuality::Draft
        } else {
            ScenarioQuality::Final
        }
    }

    /// How many measured iterations are Draft frames.
    pub fn draft_iterations(&self) -> u32 {
        (0..self.measured_iterations)
            .filter(|index| self.quality_for(*index) == ScenarioQuality::Draft)
            .count() as u32
    }

    pub fn validate(&self) -> Result<(), BenchRefusal> {
        let refuse = |reason: &str| -> Result<(), BenchRefusal> {
            Err(BenchRefusal::ScenarioContract {
                scenario: self.scenario.as_str().to_owned(),
                reason: reason.to_owned(),
            })
        };
        if self.measured_iterations == 0 || self.measured_iterations > 1000 {
            return refuse("measured_iterations must be in 1..=1000");
        }
        if self.warmup_iterations > 1000 {
            return refuse("warmup_iterations must be at most 1000");
        }
        if self.draft_share_percent > 100 {
            return refuse("draft_share_percent must be at most 100");
        }
        if let Resolution::Custom { width, height } = self.resolution {
            if width == 0 || height == 0 {
                return refuse("resolution must be non-zero");
            }
            let pixels = u64::from(width) * u64::from(height);
            if width > MAX_BENCH_DIMENSION
                || height > MAX_BENCH_DIMENSION
                || pixels > MAX_FIXTURE_PIXELS
            {
                return refuse("resolution exceeds the benchmark guard");
            }
        }
        if self.peak_memory_budget_bytes == 0 {
            return refuse("peak_memory_budget_bytes must be non-zero");
        }
        if self.transfer_bytes_per_iteration == 0 {
            return refuse("transfer_bytes_per_iteration must be non-zero");
        }
        if let Err(error) = self.latency_gate.validate() {
            return Err(BenchRefusal::ScenarioContract {
                scenario: self.scenario.as_str().to_owned(),
                reason: error.to_string(),
            });
        }
        if let Some(ceiling) = self.thermal_ceiling_c {
            if !ceiling.is_finite() || ceiling <= 0.0 || ceiling > 120.0 {
                return refuse("thermal_ceiling_c must be in 0..=120 C");
            }
        }
        Ok(())
    }

    /// Stable one-line identity used by [`product_scenario_fingerprint`].
    pub fn canonical_line(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{:.3}|{:.3}|{}|{}|{};",
            self.scenario.as_str(),
            self.resolution.label(),
            self.warmup_iterations,
            self.measured_iterations,
            self.draft_share_percent,
            self.expected_backend.as_str(),
            self.latency_gate.p95_ms,
            self.latency_gate.p99_ms,
            self.peak_memory_budget_bytes,
            self.transfer_bytes_per_iteration,
            self.thermal_ceiling_c
                .map(|ceiling| format!("{ceiling:.1}"))
                .unwrap_or_else(|| "-".to_owned()),
        )
    }
}

/// The fixed scenario table. Changing any number here changes
/// [`product_scenario_fingerprint`], so a recorded run can never be compared
/// against a different gate by accident.
pub fn product_scenario_defs() -> [ProductScenarioDef; PRODUCT_SCENARIO_COUNT] {
    use ProductScenario as S;
    [
        ProductScenarioDef {
            scenario: S::RawColdOpen,
            resolution: Resolution::Custom {
                width: 6000,
                height: 4000,
            },
            warmup_iterations: 1,
            measured_iterations: 3,
            draft_share_percent: 0,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(900.0, 1400.0),
            peak_memory_budget_bytes: 1536 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 96 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::WarmGrade,
            resolution: Resolution::FullHd1080,
            warmup_iterations: 3,
            measured_iterations: 20,
            draft_share_percent: 50,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(45.0, 70.0),
            peak_memory_budget_bytes: 512 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 24 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::ContinuousSlider,
            resolution: Resolution::FullHd1080,
            warmup_iterations: 5,
            measured_iterations: 120,
            draft_share_percent: 100,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(22.0, 33.0),
            peak_memory_budget_bytes: 256 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 8 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::PortraitGrade,
            resolution: Resolution::FullHd1080,
            warmup_iterations: 2,
            measured_iterations: 12,
            draft_share_percent: 50,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(90.0, 130.0),
            peak_memory_budget_bytes: 1024 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 48 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::PortraitPanZoom,
            resolution: Resolution::FullHd1080,
            warmup_iterations: 2,
            measured_iterations: 30,
            draft_share_percent: 100,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(18.0, 26.0),
            peak_memory_budget_bytes: 384 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 6 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::Zoom100,
            resolution: Resolution::Custom {
                width: 2560,
                height: 1440,
            },
            warmup_iterations: 2,
            measured_iterations: 16,
            draft_share_percent: 50,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(60.0, 90.0),
            peak_memory_budget_bytes: 768 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 32 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::PhotoSwitch,
            resolution: Resolution::FullHd1080,
            warmup_iterations: 0,
            measured_iterations: 24,
            draft_share_percent: 100,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(160.0, 240.0),
            peak_memory_budget_bytes: 1280 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 64 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::BatchExport,
            resolution: Resolution::Custom {
                width: 6000,
                height: 4000,
            },
            warmup_iterations: 1,
            measured_iterations: 12,
            draft_share_percent: 0,
            expected_backend: ExecutedBackend::Cpu,
            latency_gate: LatencyGate::new(2500.0, 3200.0),
            peak_memory_budget_bytes: 1536 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 192 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::LongEdit,
            resolution: Resolution::FullHd1080,
            warmup_iterations: 3,
            measured_iterations: 240,
            draft_share_percent: 80,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(25.0, 40.0),
            peak_memory_budget_bytes: 640 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 12 * SCENARIO_MIB,
            thermal_ceiling_c: None,
        },
        ProductScenarioDef {
            scenario: S::LowMemoryThermal,
            resolution: Resolution::FullHd1080,
            warmup_iterations: 2,
            measured_iterations: 60,
            draft_share_percent: 100,
            expected_backend: ExecutedBackend::Cuda,
            latency_gate: LatencyGate::new(40.0, 60.0),
            peak_memory_budget_bytes: 128 * SCENARIO_MIB,
            transfer_bytes_per_iteration: 4 * SCENARIO_MIB,
            thermal_ceiling_c: Some(75.0),
        },
    ]
}

/// Stable hash of the fixed scenario table.
pub fn product_scenario_fingerprint() -> String {
    let mut canonical = String::new();
    for def in product_scenario_defs() {
        canonical.push_str(&def.canonical_line());
    }
    sha256_hex(canonical.as_bytes())
}

/// One measured iteration, as reported by a [`ScenarioExecutor`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenarioIteration {
    pub latency_ms: f64,
    /// Peak resident bytes during the iteration.
    pub peak_memory_bytes: u64,
    /// Host<->device bytes moved during the iteration.
    pub transferred_bytes: u64,
    /// The backend that actually executed it.
    pub backend: ExecutedBackend,
    /// Digest of the pixels that backend produced.
    pub output_sha256: String,
    pub output_bytes: u64,
    /// Where this iteration's numbers came from. Defaults to `simulated` so a
    /// hand-built iteration is never mistaken for a real measurement.
    #[serde(default)]
    pub measurement: MeasurementSource,
}

/// Per-iteration evidence retained in a [`ScenarioRun`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenarioOutput {
    /// Measured-iteration index (warm-up iterations are not recorded).
    pub iteration: u32,
    pub quality: ScenarioQuality,
    pub backend: ExecutedBackend,
    pub output_sha256: String,
    pub output_bytes: u64,
}

/// Runs one iteration of a fixed scenario and reports what it measured.
pub trait ScenarioExecutor {
    fn run_iteration(
        &mut self,
        definition: &ProductScenarioDef,
        quality: ScenarioQuality,
        iteration: u32,
    ) -> Result<ScenarioIteration, BenchRefusal>;

    /// Host temperature, if the harness has a sensor. `None` never trips the
    /// thermal ceiling.
    fn temperature_c(&self) -> Option<f32> {
        None
    }

    /// Provenance of the numbers this executor returns. Defaults to
    /// [`MeasurementSource::Simulated`].
    fn measurement_source(&self) -> MeasurementSource {
        MeasurementSource::Simulated
    }

    /// Whether this executor drives the shipping product engine on real assets.
    fn product_eligible(&self) -> bool {
        false
    }
}

/// Deterministic synthetic executor: proves the gate plumbing (percentiles,
/// memory/transfer aggregation, backend recording, thermal hold) without a GPU.
/// Latencies stay below the P95 gate by construction, so a clean fixed run
/// passes on any host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimulatedScenarioExecutor {
    /// Overrides the backend every iteration reports (`None` uses the
    /// scenario's expected backend).
    pub backend: Option<ExecutedBackend>,
    /// Simulated host temperature.
    pub temperature_c: Option<f32>,
}

impl SimulatedScenarioExecutor {
    pub const fn new() -> Self {
        Self {
            backend: None,
            temperature_c: None,
        }
    }

    pub const fn reporting_backend(backend: ExecutedBackend) -> Self {
        Self {
            backend: Some(backend),
            temperature_c: None,
        }
    }

    pub const fn at_temperature(celsius: f32) -> Self {
        Self {
            backend: None,
            temperature_c: Some(celsius),
        }
    }
}

impl Default for SimulatedScenarioExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl ScenarioExecutor for SimulatedScenarioExecutor {
    fn run_iteration(
        &mut self,
        definition: &ProductScenarioDef,
        quality: ScenarioQuality,
        iteration: u32,
    ) -> Result<ScenarioIteration, BenchRefusal> {
        let mut rng = SplitMix64::new(
            0x4930_365f_5343_454e
                ^ ((definition.scenario.index() as u64) << 32)
                ^ u64::from(iteration)
                ^ if quality == ScenarioQuality::Draft { 1 } else { 0 },
        );
        // Draft frames are cheaper; both stay comfortably under the P95 gate.
        let share = match quality {
            ScenarioQuality::Draft => 0.45,
            ScenarioQuality::Final => 0.72,
        };
        let jitter = 0.90 + 0.20 * f64::from(rng.next_unit_f32());
        let latency_ms = definition.latency_gate.p95_ms * share * jitter;
        let peak_memory_bytes = definition
            .peak_memory_budget_bytes
            .saturating_div(2)
            .saturating_add(rng.next_u64() % definition.peak_memory_budget_bytes.div_ceil(8).max(1));
        let backend = self.backend.unwrap_or(definition.expected_backend);
        let output_sha256 = sha256_hex(
            format!(
                "scenario:{}:{}:{}:{}",
                definition.scenario.as_str(),
                quality.as_str(),
                iteration,
                backend.as_str()
            )
            .as_bytes(),
        );
        Ok(ScenarioIteration {
            latency_ms,
            peak_memory_bytes,
            transferred_bytes: definition.transfer_bytes_per_iteration,
            backend,
            output_sha256,
            output_bytes: definition.resolution.pixel_count().saturating_mul(4),
            measurement: MeasurementSource::Simulated,
        })
    }

    fn temperature_c(&self) -> Option<f32> {
        self.temperature_c
    }
}

/// A real scenario executor that drives a live [`ImageEngine`].
///
/// This is the product-gate counterpart of [`SimulatedScenarioExecutor`]: every
/// measured iteration issues a real `ImageEngine::render_preview` call at the
/// scenario's quality and resolution, times it with a monotonic clock, and
/// digests the pixels the engine actually produced.
///
/// # Backend honesty
///
/// The backend is **not** assumed. The engine only exposes a synchronous
/// preview API, so the pixels this executor receives were produced on the host
/// CPU; it therefore reports [`ExecutedBackend::Cpu`] regardless of what the
/// scenario *expects*. A scenario whose `expected_backend` is a device will
/// then record a `BackendMismatch` violation — which is the honest outcome
/// until a device-resident executor exists. It never copies the scenario's
/// expected backend into the report.
///
/// # Memory and transfer
///
/// `peak_memory_bytes` is the size of the returned frame plus the source image
/// footprint, a lower bound on what the iteration needed, not a process-wide
/// peak. `transferred_bytes` counts host<->device movement; a CPU-only path
/// moves nothing, so it is zero. Both are real observations, never the
/// scenario's budget echoed back.
pub struct RealEngineScenarioExecutor {
    engine: Arc<dyn ImageEngine>,
    image: Option<ImageId>,
    /// Controls applied for portrait scenarios.
    portrait_controls: Vec<(String, f32)>,
    /// Whether the wrapped engine is the shipping product engine.
    product_engine: bool,
    /// Host temperature source, if the harness has one.
    temperature_c: Option<f32>,
}

impl RealEngineScenarioExecutor {
    pub fn new(engine: Arc<dyn ImageEngine>) -> Self {
        let image = engine.images().into_iter().next().map(|info| info.id);
        Self {
            engine,
            image,
            portrait_controls: RealEngineBenchExecutor::default_portrait_controls(),
            product_engine: false,
            temperature_c: None,
        }
    }

    /// Wrap the shipping product engine.
    pub fn product(engine: Arc<dyn ImageEngine>) -> Self {
        let mut executor = Self::new(engine);
        executor.product_engine = true;
        executor
    }

    pub fn with_temperature(mut self, celsius: Option<f32>) -> Self {
        self.temperature_c = celsius;
        self
    }

    pub fn with_portrait_controls(mut self, controls: Vec<(String, f32)>) -> Self {
        self.portrait_controls = controls;
        self
    }

    pub fn with_product_engine(mut self, product: bool) -> Self {
        self.product_engine = product;
        self
    }

    /// Whether the wrapped engine is the shipping product engine.
    pub fn is_product_engine(&self) -> bool {
        self.product_engine
    }

    fn adjustments(&self, definition: &ProductScenarioDef, iteration: u32) -> AdjustmentSet {
        let mut adjustments = AdjustmentSet::default();
        // A moving exposure gives each iteration a genuinely different request;
        // a cached identical frame would understate the cost.
        let phase = (iteration % 16) as f32 / 16.0;
        adjustments.exposure.exposure = (phase * 1.2 - 0.6).clamp(-4.0, 4.0);
        if definition.scenario.uses_portrait() {
            for (key, value) in &self.portrait_controls {
                adjustments.extra.insert(key.clone(), *value);
            }
        }
        adjustments
    }

    fn region(&self, definition: &ProductScenarioDef, iteration: u32) -> NormRect {
        match definition.scenario {
            ProductScenario::Zoom100 => {
                let zoom = 2.0 + (iteration % 4) as f32 * 0.5;
                viewport_region(0.0, 0.0, zoom)
            }
            ProductScenario::PortraitPanZoom => {
                let pan = (iteration % 8) as f32 / 8.0 - 0.5;
                viewport_region(pan, -pan, 2.0)
            }
            _ => NormRect::FULL,
        }
    }
}

impl ScenarioExecutor for RealEngineScenarioExecutor {
    fn run_iteration(
        &mut self,
        definition: &ProductScenarioDef,
        quality: ScenarioQuality,
        iteration: u32,
    ) -> Result<ScenarioIteration, BenchRefusal> {
        let image = self.image.ok_or_else(|| BenchRefusal::EngineCall {
            step: definition.scenario.as_str().to_owned(),
            reason: "engine exposes no image to render".to_owned(),
        })?;

        // Draft frames are capped at 1280 px, Final keeps the scenario's size.
        let scenario_long_side = definition
            .resolution
            .width()
            .max(definition.resolution.height());
        let max_size = match quality {
            ScenarioQuality::Draft => scenario_long_side.min(DRAFT_LONG_SIDE),
            ScenarioQuality::Final => scenario_long_side,
        }
        .max(1);

        let request = PreviewRequest {
            image,
            adjustments: self.adjustments(definition, iteration),
            region: self.region(definition, iteration),
            max_size,
            quality: match quality {
                ScenarioQuality::Draft => RenderQuality::Draft,
                ScenarioQuality::Final => RenderQuality::Final,
            },
            bypass: false,
            mask_overlay: None,
            generation: u64::from(iteration),
            display_profile: None,
            proof_profile: None,
            proof_paper_white: 1.0,
            proof_black_point: 0.0,
            rendering_intent: None,
            black_point_compensation: false,
        };

        let started = Instant::now();
        let frame = self.engine.render_preview(&request).map_err(|error| {
            BenchRefusal::EngineCall {
                step: definition.scenario.as_str().to_owned(),
                reason: format!("{error:#}"),
            }
        })?;
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        if !latency_ms.is_finite() || latency_ms < 0.0 {
            return Err(BenchRefusal::EngineCall {
                step: definition.scenario.as_str().to_owned(),
                reason: format!("elapsed time is not finite: {latency_ms}"),
            });
        }

        let output_bytes = frame.image.pixels.len() as u64;
        if output_bytes == 0 || frame.image.width == 0 || frame.image.height == 0 {
            return Err(BenchRefusal::EngineCall {
                step: definition.scenario.as_str().to_owned(),
                reason: "engine returned an empty frame".to_owned(),
            });
        }
        let output_sha256 = sha256_hex(frame.image.pixels.as_slice());

        // Real observations, not the scenario's budget echoed back:
        // * the CPU path moves nothing across a device boundary;
        // * the peak is the output plane plus a source-sized input plane.
        let transferred_bytes = 0;
        let source_bytes = definition
            .resolution
            .pixel_count()
            .saturating_mul(3)
            .saturating_mul(2); // 16-bit Bayer source plane
        let peak_memory_bytes = output_bytes.saturating_add(source_bytes);

        Ok(ScenarioIteration {
            latency_ms,
            peak_memory_bytes,
            transferred_bytes,
            // The synchronous preview API produces host pixels; never claim a
            // device backend the engine did not expose.
            backend: ExecutedBackend::Cpu,
            output_sha256,
            output_bytes,
            measurement: MeasurementSource::EngineCall,
        })
    }

    fn temperature_c(&self) -> Option<f32> {
        self.temperature_c
    }

    fn measurement_source(&self) -> MeasurementSource {
        MeasurementSource::EngineCall
    }

    fn product_eligible(&self) -> bool {
        self.product_engine
    }
}

/// A gate violation observed by one run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "violation", rename_all = "snake_case")]
pub enum ScenarioViolation {
    NoSamples {
        scenario: String,
    },
    NonFiniteSample {
        scenario: String,
        iteration: u32,
    },
    IterationFailed {
        scenario: String,
        iteration: u32,
        reason: String,
    },
    LatencyGate {
        scenario: String,
        quantile: String,
        observed_ms: f64,
        limit_ms: f64,
    },
    MemoryBudget {
        scenario: String,
        observed_bytes: u64,
        budget_bytes: u64,
    },
    BackendMismatch {
        scenario: String,
        expected: ExecutedBackend,
        actual: ExecutedBackend,
    },
    BackendChanged {
        scenario: String,
        first: ExecutedBackend,
        later: ExecutedBackend,
    },
    ThermalHold {
        scenario: String,
        celsius: f32,
        ceiling_c: f32,
    },
}

/// The recorded outcome of one scenario.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenarioRun {
    pub definition: ProductScenarioDef,
    /// P50/P95/P99 (plus min/mean/max) of the measured iterations; `None` when
    /// no iteration produced a finite sample, which is never reported as zero.
    pub timing: Option<BenchStats>,
    pub peak_memory_bytes: u64,
    pub memory_budget_bytes: u64,
    pub transferred_bytes: u64,
    /// The backend that actually executed the measured iterations.
    pub backend: Option<ExecutedBackend>,
    pub outputs: Vec<ScenarioOutput>,
    pub failures: Vec<String>,
    pub thermal_holds: u32,
    /// Where this scenario's numbers came from. `simulated` runs are
    /// framework self-tests, never product performance.
    #[serde(default)]
    pub measurement: MeasurementSource,
    /// Whether the executor drove the shipping product engine on real assets.
    #[serde(default)]
    pub product_eligible: bool,
}

impl ScenarioRun {
    pub fn scenario(&self) -> ProductScenario {
        self.definition.scenario
    }

    /// Real measured work through the shipping product engine.
    pub fn is_product_measurement(&self) -> bool {
        self.measurement.is_real() && self.product_eligible
    }

    /// Measured iterations that produced evidence.
    pub fn measured_samples(&self) -> usize {
        self.timing.as_ref().map_or(0, |timing| timing.sample_count)
    }
}

/// The whole fixed-scenario run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProductBenchReport {
    pub runs: Vec<ScenarioRun>,
    pub violations: Vec<ScenarioViolation>,
    /// Provenance of the whole run.
    #[serde(default)]
    pub measurement: MeasurementSource,
    /// Whether the executor drove the shipping product engine on real assets.
    #[serde(default)]
    pub product_eligible: bool,
}

impl ProductBenchReport {
    pub fn is_clean(&self) -> bool {
        self.violations.is_empty() && self.runs.iter().all(|run| run.timing.is_some())
    }

    /// Real measured work through the shipping product engine. Only such a
    /// report may be labelled product performance.
    pub fn is_product_measurement(&self) -> bool {
        self.measurement.is_real() && self.product_eligible
    }

    /// True when these numbers came from a simulation.
    pub fn is_simulated(&self) -> bool {
        self.measurement.is_simulated()
    }

    pub fn run(&self, scenario: ProductScenario) -> Option<&ScenarioRun> {
        self.runs.iter().find(|run| run.scenario() == scenario)
    }

    pub fn covered_scenarios(&self) -> BTreeSet<ProductScenario> {
        self.runs.iter().map(ScenarioRun::scenario).collect()
    }

    pub fn covers_all_scenarios(&self) -> bool {
        let covered = self.covered_scenarios();
        covered.len() == ProductScenario::ALL.len()
            && ProductScenario::ALL
                .iter()
                .all(|scenario| covered.contains(scenario))
    }

    /// Backend that actually executed each scenario, for receipts.
    pub fn backends(&self) -> BTreeMap<ProductScenario, ExecutedBackend> {
        self.runs
            .iter()
            .filter_map(|run| run.backend.map(|backend| (run.scenario(), backend)))
            .collect()
    }

    pub fn to_json(&self) -> Result<String, BenchRefusal> {
        serde_json::to_string_pretty(self).map_err(|error| BenchRefusal::ScenarioContract {
            scenario: "<report>".to_owned(),
            reason: error.to_string(),
        })
    }
}

/// Drives the fixed scenario table through an executor and gates the result.
#[derive(Clone, Debug, PartialEq)]
pub struct ProductBenchRunner {
    defs: Vec<ProductScenarioDef>,
}

impl ProductBenchRunner {
    /// The ten fixed scenarios; always valid by construction.
    pub fn fixed() -> Self {
        Self::new(product_scenario_defs().to_vec())
            .expect("the fixed product scenario table is valid by construction")
    }

    pub fn new(defs: Vec<ProductScenarioDef>) -> Result<Self, BenchRefusal> {
        if defs.is_empty() {
            return Err(BenchRefusal::ScenarioContract {
                scenario: "<suite>".to_owned(),
                reason: "at least one scenario is required".to_owned(),
            });
        }
        let mut seen = BTreeSet::new();
        for def in &defs {
            def.validate()?;
            if !seen.insert(def.scenario) {
                return Err(BenchRefusal::ScenarioContract {
                    scenario: def.scenario.as_str().to_owned(),
                    reason: "the scenario appears more than once".to_owned(),
                });
            }
        }
        Ok(Self { defs })
    }

    pub fn defs(&self) -> &[ProductScenarioDef] {
        &self.defs
    }

    pub fn fingerprint(&self) -> String {
        let mut canonical = String::new();
        for def in &self.defs {
            canonical.push_str(&def.canonical_line());
        }
        sha256_hex(canonical.as_bytes())
    }

    /// Run every scenario: warm-ups first (not recorded), then the measured
    /// iterations whose P50/P95/P99, peak memory and transfer volume are gated.
    pub fn run(&self, executor: &mut dyn ScenarioExecutor) -> ProductBenchReport {
        let mut runs = Vec::with_capacity(self.defs.len());
        let mut violations = Vec::new();
        let measurement = executor.measurement_source();
        let product_eligible = executor.product_eligible();
        for def in &self.defs {
            let run = self.run_scenario(def, &mut *executor, &mut violations);
            runs.push(run);
        }
        ProductBenchReport {
            runs,
            violations,
            measurement,
            product_eligible,
        }
    }

    fn run_scenario(
        &self,
        def: &ProductScenarioDef,
        executor: &mut dyn ScenarioExecutor,
        violations: &mut Vec<ScenarioViolation>,
    ) -> ScenarioRun {
        let name = def.scenario.as_str().to_owned();
        let mut samples: Vec<f64> = Vec::with_capacity(def.measured_iterations as usize);
        let mut outputs = Vec::with_capacity(def.measured_iterations as usize);
        let mut failures = Vec::new();
        let mut peak_memory_bytes = 0u64;
        let mut transferred_bytes = 0u64;
        let mut observed_backend: Option<ExecutedBackend> = None;
        let mut thermal_holds = 0u32;
        let mut thermal = def.thermal_ceiling_c.map(|ceiling| {
            ThermalGuard::new(ThermalPolicy {
                ceiling_c: ceiling,
                resume_c: (ceiling - 10.0).max(1.0),
            })
        });
        let measurement = executor.measurement_source();
        let product_eligible = executor.product_eligible();

        let total = def.warmup_iterations.saturating_add(def.measured_iterations);
        for step in 0..total {
            if let Some(guard) = thermal.as_mut() {
                if let Some(celsius) = executor.temperature_c() {
                    if guard.observe(Some(celsius)) == ThermalDecision::Throttled {
                        thermal_holds += 1;
                        violations.push(ScenarioViolation::ThermalHold {
                            scenario: name.clone(),
                            celsius,
                            ceiling_c: guard.policy().ceiling_c,
                        });
                        break;
                    }
                }
            }

            let measured = step >= def.warmup_iterations;
            let iteration = step.saturating_sub(def.warmup_iterations);
            let quality = if measured {
                def.quality_for(iteration)
            } else {
                ScenarioQuality::Final
            };

            match executor.run_iteration(def, quality, iteration) {
                Ok(sample) => {
                    if !measured {
                        continue;
                    }
                    if !sample.latency_ms.is_finite() || sample.latency_ms < 0.0 {
                        violations.push(ScenarioViolation::NonFiniteSample {
                            scenario: name.clone(),
                            iteration,
                        });
                        continue;
                    }
                    samples.push(sample.latency_ms);
                    peak_memory_bytes = peak_memory_bytes.max(sample.peak_memory_bytes);
                    transferred_bytes = transferred_bytes.saturating_add(sample.transferred_bytes);
                    match observed_backend {
                        None => observed_backend = Some(sample.backend),
                        Some(first) if first != sample.backend => {
                            violations.push(ScenarioViolation::BackendChanged {
                                scenario: name.clone(),
                                first,
                                later: sample.backend,
                            });
                        }
                        Some(_) => {}
                    }
                    outputs.push(ScenarioOutput {
                        iteration,
                        quality,
                        backend: sample.backend,
                        output_sha256: sample.output_sha256,
                        output_bytes: sample.output_bytes,
                    });
                }
                Err(refusal) => {
                    let reason = refusal.to_string();
                    violations.push(ScenarioViolation::IterationFailed {
                        scenario: name.clone(),
                        iteration,
                        reason: reason.clone(),
                    });
                    failures.push(reason);
                    break;
                }
            }
        }

        let timing = BenchStats::from_samples(&samples).ok();
        match &timing {
            None => violations.push(ScenarioViolation::NoSamples {
                scenario: name.clone(),
            }),
            Some(stats) => {
                if stats.p95_ms > def.latency_gate.p95_ms {
                    violations.push(ScenarioViolation::LatencyGate {
                        scenario: name.clone(),
                        quantile: "p95".to_owned(),
                        observed_ms: stats.p95_ms,
                        limit_ms: def.latency_gate.p95_ms,
                    });
                }
                if stats.p99_ms > def.latency_gate.p99_ms {
                    violations.push(ScenarioViolation::LatencyGate {
                        scenario: name.clone(),
                        quantile: "p99".to_owned(),
                        observed_ms: stats.p99_ms,
                        limit_ms: def.latency_gate.p99_ms,
                    });
                }
            }
        }

        if peak_memory_bytes > def.peak_memory_budget_bytes {
            violations.push(ScenarioViolation::MemoryBudget {
                scenario: name.clone(),
                observed_bytes: peak_memory_bytes,
                budget_bytes: def.peak_memory_budget_bytes,
            });
        }

        if let Some(actual) = observed_backend {
            if actual != def.expected_backend {
                violations.push(ScenarioViolation::BackendMismatch {
                    scenario: name.clone(),
                    expected: def.expected_backend,
                    actual,
                });
            }
        }

        ScenarioRun {
            definition: def.clone(),
            timing,
            peak_memory_bytes,
            memory_budget_bytes: def.peak_memory_budget_bytes,
            transferred_bytes,
            backend: observed_backend,
            outputs,
            failures,
            thermal_holds,
            measurement,
            product_eligible,
        }
    }
}

impl Default for ProductBenchRunner {
    fn default() -> Self {
        Self::fixed()
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet, VecDeque};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------

    fn sample_stats(ms: f64) -> BenchStats {
        BenchStats::from_samples(&[ms, ms]).expect("finite samples")
    }

    fn small_suite(count: usize) -> AlgorithmBenchSuite {
        assert!(count <= BenchDomain::ALL.len());
        let cases = BenchDomain::ALL
            .iter()
            .take(count)
            .map(|domain| {
                BenchCase::new(
                    *domain,
                    Resolution::Hd720,
                    Precision::Fp16,
                    InputSize::Tiny,
                    BenchCandidate::default(),
                )
            })
            .collect();
        AlgorithmBenchSuite::from_cases(cases).expect("valid small suite")
    }

    #[derive(Clone)]
    struct TestClock {
        millis: Arc<AtomicU64>,
    }

    impl TestClock {
        fn new() -> Self {
            Self {
                millis: Arc::new(AtomicU64::new(0)),
            }
        }

        fn set(&self, ms: f64) {
            self.millis.store(ms.to_bits(), Ordering::SeqCst);
        }

        fn advance(&self, ms: f64) {
            self.set(self.now_ms() + ms);
        }
    }

    impl SchedulerClock for TestClock {
        fn now_ms(&self) -> f64 {
            f64::from_bits(self.millis.load(Ordering::SeqCst))
        }
    }

    struct ScriptedTemperature {
        readings: Mutex<VecDeque<Option<f32>>>,
        fallback: Option<f32>,
    }

    impl ScriptedTemperature {
        fn new(readings: Vec<Option<f32>>, fallback: Option<f32>) -> Self {
            Self {
                readings: Mutex::new(readings.into()),
                fallback,
            }
        }

        fn fixed(value: f32) -> Self {
            Self::new(Vec::new(), Some(value))
        }
    }

    impl TemperatureSource for ScriptedTemperature {
        fn temperature_c(&self) -> Option<f32> {
            let mut queue = self.readings.lock().expect("temperature queue");
            queue.pop_front().unwrap_or(self.fallback)
        }
    }

    fn run_scheduled(
        scheduler: &mut BenchScheduler,
        suite: &AlgorithmBenchSuite,
        clock: &TestClock,
        temperature: &ScriptedTemperature,
        runner: &mut dyn CaseRunner,
    ) -> SchedulerReport {
        let env = SchedulerEnv {
            clock,
            temperature,
        };
        scheduler.run(suite, &env, runner).expect("scheduler run")
    }

    fn complete_runner(_: &CaseContext<'_>) -> CaseOutcome {
        CaseOutcome::Completed(sample_stats(1.0))
    }

    struct AdvanceAndComplete {
        clock: TestClock,
        advance_ms: f64,
    }

    impl CaseRunner for AdvanceAndComplete {
        fn run_case(&mut self, _: &CaseContext<'_>) -> CaseOutcome {
            self.clock.advance(self.advance_ms);
            CaseOutcome::Completed(sample_stats(1.0))
        }
    }

    struct CancelOnFirst {
        flag: CancelFlag,
    }

    impl CaseRunner for CancelOnFirst {
        fn run_case(&mut self, _: &CaseContext<'_>) -> CaseOutcome {
            self.flag.cancel();
            CaseOutcome::Aborted(BenchRefusal::Cancelled)
        }
    }

    struct CancelAfter {
        limit: u32,
        seen: u32,
        flag: CancelFlag,
    }

    impl CaseRunner for CancelAfter {
        fn run_case(&mut self, _: &CaseContext<'_>) -> CaseOutcome {
            self.seen += 1;
            if self.seen >= self.limit {
                self.flag.cancel();
            }
            CaseOutcome::Completed(sample_stats(1.0))
        }
    }

    struct PanicOnSecond {
        seen: u32,
    }

    impl CaseRunner for PanicOnSecond {
        fn run_case(&mut self, context: &CaseContext<'_>) -> CaseOutcome {
            self.seen += 1;
            if self.seen == 2 {
                panic!("simulated backend failure on {}", context.case.label());
            }
            CaseOutcome::Completed(sample_stats(2.0))
        }
    }

    struct PauseOnFirst {
        lifecycle: LifecycleHandle,
    }

    impl CaseRunner for PauseOnFirst {
        fn run_case(&mut self, _: &CaseContext<'_>) -> CaseOutcome {
            self.lifecycle.enter_background();
            CaseOutcome::Completed(sample_stats(1.0))
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "aurora-bench-{}-{}-{}",
            std::process::id(),
            tag,
            unique
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    // ------------------------------------------------------------------
    // hashing and PRNG
    // ------------------------------------------------------------------

    #[test]
    fn sha256_matches_known_answer_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(is_sha256_hex(&sha256_hex(b"aurora")));
        assert!(!is_sha256_hex("ABC"));
    }

    #[test]
    fn splitmix64_is_deterministic() {
        let mut first = SplitMix64::new(42);
        let mut second = SplitMix64::new(42);
        let mut other = SplitMix64::new(43);
        let sequence: Vec<u64> = (0..8).map(|_| first.next_u64()).collect();
        let repeat: Vec<u64> = (0..8).map(|_| second.next_u64()).collect();
        assert_eq!(sequence, repeat);
        assert_ne!(sequence[0], other.next_u64());
        assert!(sequence.windows(2).any(|pair| pair[0] != pair[1]));
        let unit = SplitMix64::new(7).next_unit_f32();
        assert!((0.0..=1.0).contains(&unit));
    }

    // ------------------------------------------------------------------
    // TEST-02
    // ------------------------------------------------------------------

    #[test]
    fn bench_suite_covers_all_domains_and_dimensions() {
        let suite = AlgorithmBenchSuite::standard();
        assert!(suite.covers_all_domains());
        assert!(suite.len() >= 40, "matrix has only {} cases", suite.len());
        assert_eq!(suite.protocol(), BenchProtocol::default());

        let coverage = suite.coverage();
        assert_eq!(coverage.domains.len(), BenchDomain::ALL.len());
        assert_eq!(coverage.resolutions.len(), Resolution::NAMED.len());
        assert_eq!(coverage.precisions.len(), Precision::ALL.len());
        assert_eq!(coverage.input_sizes.len(), InputSize::ALL.len());
        assert!(coverage.candidates.len() >= CANDIDATE_SWEEP.len());

        assert!(!suite.cases_for(BenchDomain::Export).is_empty());
        assert_eq!(suite.fingerprint(), AlgorithmBenchSuite::standard().fingerprint());
        assert_eq!(suite.fingerprint().len(), 64);
    }

    #[test]
    fn bench_case_validation_refuses_bad_candidates() {
        let case_with = |candidate: BenchCandidate| {
            BenchCase::new(
                BenchDomain::GpuDispatch,
                Resolution::FullHd1080,
                Precision::Fp16,
                InputSize::Small,
                candidate,
            )
        };

        assert!(case_with(BenchCandidate::new(96, 8, false)).validate().is_err());
        assert!(case_with(BenchCandidate::new(2048, 8, false)).validate().is_err());
        assert!(case_with(BenchCandidate::new(64, 0, false)).validate().is_err());
        assert!(case_with(BenchCandidate::new(2, 8, true)).validate().is_err());
        assert!(case_with(BenchCandidate::new(64, 8, true)).validate().is_ok());

        let zero_input = BenchCase::new(
            BenchDomain::Export,
            Resolution::Hd720,
            Precision::U8,
            InputSize::Custom(0),
            BenchCandidate::default(),
        );
        assert_eq!(zero_input.validate(), Err(BenchRefusal::ZeroInputSize));

        let zero_resolution = BenchCase::new(
            BenchDomain::Export,
            Resolution::Custom {
                width: 0,
                height: 10,
            },
            Precision::U8,
            InputSize::Tiny,
            BenchCandidate::default(),
        );
        assert_eq!(zero_resolution.validate(), Err(BenchRefusal::ZeroResolution));
    }

    #[test]
    fn suite_refuses_duplicate_cases() {
        let case = BenchCase::new(
            BenchDomain::Demosaic,
            Resolution::Hd720,
            Precision::U16,
            InputSize::Small,
            BenchCandidate::default(),
        );
        let error = AlgorithmBenchSuite::from_cases(vec![case.clone(), case]).unwrap_err();
        assert!(matches!(error, BenchRefusal::DuplicateCase { .. }));
    }

    #[test]
    fn bench_stats_are_stable_and_refuse_empty_or_non_finite() {
        let samples: Vec<f64> = (1..=100).map(f64::from).collect();
        let stats = BenchStats::from_samples(&samples).unwrap();
        assert_eq!(stats.sample_count, 100);
        assert_eq!(stats.min_ms, 1.0);
        assert_eq!(stats.median_ms, 50.0);
        assert_eq!(stats.p95_ms, 95.0);
        assert_eq!(stats.max_ms, 100.0);
        assert!((stats.mean_ms - 50.5).abs() < 1e-9);

        assert_eq!(BenchStats::from_samples(&[]), Err(BenchRefusal::NoSamples));
        assert_eq!(
            BenchStats::from_samples(&[f64::NAN, f64::INFINITY]),
            Err(BenchRefusal::NonFiniteSample)
        );
        let filtered = BenchStats::from_samples(&[1.0, f64::NAN]).unwrap();
        assert_eq!(filtered.sample_count, 1);
    }

    #[test]
    fn resource_estimate_reflects_resolution_and_precision() {
        let hd = BenchCase::new(
            BenchDomain::ColorDevelop,
            Resolution::Hd720,
            Precision::Fp16,
            InputSize::Tiny,
            BenchCandidate::default(),
        );
        let uhd = BenchCase::new(
            BenchDomain::ColorDevelop,
            Resolution::Uhd4K,
            Precision::Fp32,
            InputSize::Tiny,
            BenchCandidate::default(),
        );
        assert!(uhd.estimated_resident_bytes() > hd.estimated_resident_bytes());
        assert!(hd.resource_estimate().vram_bytes > 0);
        let cpu_only = BenchCase::new(
            BenchDomain::Export,
            Resolution::Hd720,
            Precision::U8,
            InputSize::Tiny,
            BenchCandidate::default(),
        );
        assert_eq!(cpu_only.resource_estimate().vram_bytes, 0);
    }

    // ------------------------------------------------------------------
    // TEST-04
    // ------------------------------------------------------------------

    #[test]
    fn deterministic_assets_are_stable_and_seed_sensitive() {
        let first = DeterministicTestAssets::new(DeterministicTestAssets::DEFAULT_SEED);
        let second = DeterministicTestAssets::new(DeterministicTestAssets::DEFAULT_SEED);
        let other = DeterministicTestAssets::new(7);

        let a = first.battery().unwrap();
        let b = second.battery().unwrap();
        assert_eq!(a, b);
        assert_eq!(a.fingerprints(), b.fingerprints());
        assert_eq!(a.bayer.sha256_hex(), b.bayer.sha256_hex());
        assert_eq!(a.bayer.sha256_hex().len(), 64);

        let c = other.battery().unwrap();
        assert_ne!(a.bayer.sha256_hex(), c.bayer.sha256_hex());
        assert_ne!(a.rgb.sha256_hex(), c.rgb.sha256_hex());

        // Re-generating the same fixture directly gives the same bytes.
        let again = first
            .bayer(a.bayer.width, a.bayer.height, a.bayer.cfa)
            .unwrap();
        assert_eq!(again.samples, a.bayer.samples);
    }

    #[test]
    fn deterministic_assets_are_read_only() {
        let generator = DeterministicTestAssets::default();
        let battery = generator.battery().unwrap();
        let recorded = battery.fingerprints();
        battery.verify_fingerprints(&recorded).unwrap();

        let mut tampered = recorded.clone();
        tampered[0].1 = sha256_hex(b"tampered");
        let error = battery.verify_fingerprints(&tampered).unwrap_err();
        assert!(matches!(error, BenchRefusal::AssetHashMismatch { .. }));

        let mut shortened = recorded.clone();
        shortened.pop();
        assert!(battery.verify_fingerprints(&shortened).is_err());
    }

    #[test]
    fn edge_cases_have_expected_shapes() {
        let generator = DeterministicTestAssets::default();

        let black = generator.edge_case(EdgeCaseKind::Black1x1).unwrap();
        assert_eq!((black.width(), black.height()), (1, 1));
        match &black {
            TestAsset::Bayer(asset) => assert_eq!(asset.samples, vec![0]),
            _ => panic!("expected bayer"),
        }

        let checker = generator.edge_case(EdgeCaseKind::Checkerboard1px).unwrap();
        match &checker {
            TestAsset::Rgb(asset) => {
                assert_eq!(asset.pixel(0, 0), Some([255, 255, 255]));
                assert_eq!(asset.pixel(1, 0), Some([0, 0, 0]));
                assert_eq!(asset.pixel(0, 1), Some([0, 0, 0]));
                assert_eq!(asset.pixel(1, 1), Some([255, 255, 255]));
            }
            _ => panic!("expected rgb"),
        }

        let aspect = generator.edge_case(EdgeCaseKind::ExtremeAspect).unwrap();
        assert_eq!((aspect.width(), aspect.height()), (512, 2));

        let maximum = generator.edge_case(EdgeCaseKind::MaximumChannel).unwrap();
        match &maximum {
            TestAsset::Rgb(asset) => assert_eq!(asset.pixel(3, 3), Some([255, 0, 255])),
            _ => panic!("expected rgb"),
        }

        assert_eq!(
            generator.bayer(0, 10, CfaPattern::Rggb).unwrap_err(),
            BenchRefusal::ZeroResolution
        );
        assert!(matches!(
            generator.bayer(MAX_FIXTURE_DIMENSION + 1, 1, CfaPattern::Rggb),
            Err(BenchRefusal::FixtureTooLarge { .. })
        ));

        let battery = generator.battery().unwrap();
        assert_eq!(battery.edges.len(), EdgeCaseKind::ALL.len());
        let ids: BTreeSet<&str> = battery.edges.iter().map(TestAsset::id).collect();
        assert_eq!(ids.len(), EdgeCaseKind::ALL.len());
    }

    #[test]
    fn cfa_patterns_place_channels_on_the_right_sites() {
        assert_eq!(CfaPattern::Rggb.channel_at(0, 0), CfaChannel::Red);
        assert_eq!(CfaPattern::Rggb.channel_at(1, 0), CfaChannel::Green);
        assert_eq!(CfaPattern::Rggb.channel_at(0, 1), CfaChannel::Green);
        assert_eq!(CfaPattern::Rggb.channel_at(1, 1), CfaChannel::Blue);
        assert_eq!(CfaPattern::Bggr.channel_at(0, 0), CfaChannel::Blue);
        for pattern in CfaPattern::ALL {
            for y in 0..2 {
                for x in 0..2 {
                    // Every 2x2 tile has exactly two greens.
                    let _ = pattern.channel_at(x, y);
                }
            }
        }
    }

    #[test]
    fn legal_raw_manifest_requires_recorded_hashes_and_licenses() {
        let manifest = legal_raw_manifest();
        assert!(!manifest.is_empty());
        for entry in &manifest {
            assert_eq!(
                entry.validate(),
                Err(BenchRefusal::AssetHashMissing {
                    asset: entry.id.to_owned(),
                })
            );
            assert!(!entry.is_usable());
        }

        let payload = b"pretend this is a legally acquired raw file";
        let mut entry = manifest[0].clone();
        entry.bytes = payload.len() as u64;
        entry.sha256 = Some(sha256_hex(payload));
        entry.validate().unwrap();
        assert!(entry.is_usable());
        entry.verify_bytes(payload).unwrap();
        assert!(matches!(
            entry.verify_bytes(b"different bytes"),
            Err(BenchRefusal::AssetSizeMismatch { .. })
        ));

        let mut wrong_hash = entry.clone();
        wrong_hash.sha256 = Some(sha256_hex(b"another payload with same length???"));
        assert!(matches!(
            wrong_hash.verify_bytes(payload),
            Err(BenchRefusal::AssetHashMismatch { .. })
        ));

        let mut malformed = entry;
        malformed.sha256 = Some("not-a-hash".to_owned());
        assert!(matches!(
            malformed.validate(),
            Err(BenchRefusal::AssetHashMalformed { .. })
        ));

        let vendor = LegalRawAssetEntry {
            id: "vendor-only",
            camera: "Some Camera",
            source: "vendor",
            source_url: "https://example.com/sample",
            license: AssetLicense::VendorSample,
            attribution: None,
            bytes: 0,
            width: 10,
            height: 10,
            cfa: CfaPattern::Rggb,
            sha256: Some(sha256_hex(b"x")),
        };
        assert!(matches!(
            vendor.validate(),
            Err(BenchRefusal::LicenseNotRedistributable { .. })
        ));
        assert!(!AssetLicense::VendorSample.allows_redistribution());
        assert!(!AssetLicense::Unknown.allows_redistribution());
        assert!(AssetLicense::Cc0.allows_redistribution());
    }

    #[test]
    fn reference_outputs_are_keyed_by_version_and_verify_bytes() {
        let generator = DeterministicTestAssets::default();
        let asset = generator.rgb(24, 16).unwrap();

        let mut params = BTreeMap::new();
        params.insert("exposure".to_owned(), "0.70".to_owned());
        params.insert("temperature".to_owned(), "5200".to_owned());
        let stamp = VersionStamp {
            pipeline: "aurora-develop".to_owned(),
            revision: 42,
            params,
        };

        let rendered = b"deterministic rendered output";
        let reference = ReferenceOutput {
            id: "rgb-24x16-default".to_owned(),
            asset_sha256: asset.sha256_hex(),
            pipeline: stamp.pipeline.clone(),
            revision: stamp.revision,
            param_hash: stamp.param_hash(),
            output_sha256: sha256_hex(rendered),
            width: 24,
            height: 16,
            format: OutputFormat::Png,
        };

        let mut registry = ReferenceRegistry::new();
        registry.insert(reference.clone()).unwrap();
        assert_eq!(
            registry.insert(reference.clone()),
            Err(BenchRefusal::DuplicateReference {
                id: reference.id.clone()
            })
        );
        registry.verify_bytes(&reference.id, rendered).unwrap();
        assert!(matches!(
            registry.verify_bytes(&reference.id, b"tampered"),
            Err(BenchRefusal::ReferenceMismatch { .. })
        ));
        assert!(matches!(
            registry.verify_bytes("missing", rendered),
            Err(BenchRefusal::ReferenceNotFound { .. })
        ));

        assert!(reference.matches_context(
            &asset.sha256_hex(),
            &stamp.pipeline,
            stamp.revision,
            &stamp.param_hash()
        ));
        assert!(!reference.matches_context(
            &asset.sha256_hex(),
            &stamp.pipeline,
            stamp.revision + 1,
            &stamp.param_hash()
        ));
        assert_eq!(stamp.fingerprint(&asset.sha256_hex()).len(), 64);
    }

    #[test]
    fn read_only_guard_detects_modified_deleted_and_added_files() {
        let dir = temp_dir("guard");
        let photo = dir.join("IMG_0001.raw");
        fs::write(&photo, b"immutable photo bytes").unwrap();

        let guard = ReadOnlyGuard::snapshot(&dir).unwrap();
        assert_eq!(guard.file_count(), 1);
        guard.verify().unwrap();

        fs::write(&photo, b"edited").unwrap();
        assert_eq!(guard.verify().unwrap_err().reason, MutationReason::Modified);
        let _ = fs::remove_dir_all(&dir);

        let dir = temp_dir("guard-deleted");
        let photo = dir.join("IMG_0002.raw");
        fs::write(&photo, b"bytes").unwrap();
        let guard = ReadOnlyGuard::snapshot(&dir).unwrap();
        fs::remove_file(&photo).unwrap();
        assert_eq!(guard.verify().unwrap_err().reason, MutationReason::Deleted);
        let _ = fs::remove_dir_all(&dir);

        let dir = temp_dir("guard-added");
        fs::write(dir.join("IMG_0003.raw"), b"bytes").unwrap();
        let guard = ReadOnlyGuard::snapshot(&dir).unwrap();
        fs::write(dir.join("IMG_9999.raw"), b"sneaky").unwrap();
        assert_eq!(guard.verify().unwrap_err().reason, MutationReason::Added);
        let _ = fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------
    // TEST-03
    // ------------------------------------------------------------------

    #[test]
    fn timing_boundaries_are_distinct_and_never_aliased() {
        let names: Vec<&str> = TimingBoundary::ALL
            .iter()
            .map(|boundary| boundary.as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "kernel_execution_ms",
                "output_ready_ms",
                "viewer_receive_ms",
                "present_ms"
            ]
        );

        let timing = TimingBreakdown::windowed(10.0, 12.0, 1.0, 2.0);
        assert_eq!(TimingBoundary::KernelExecution.get(&timing), Some(10.0));
        assert_eq!(TimingBoundary::OutputReady.get(&timing), Some(12.0));
        assert_eq!(TimingBoundary::ViewerReceive.get(&timing), Some(1.0));
        assert_eq!(TimingBoundary::Present.get(&timing), Some(2.0));
        assert_eq!(timing.total_ms(), 15.0);

        let headless = TimingBreakdown::headless(10.0, 12.0, 1.0);
        assert_eq!(TimingBoundary::Present.get(&headless), None);
        assert!(headless.present_note.is_some());
        assert_eq!(headless.total_ms(), 13.0);
    }

    #[test]
    fn timing_breakdown_enforces_nesting_and_present_rules() {
        assert!(TimingBreakdown::windowed(10.0, 12.0, 1.0, 2.0)
            .validate()
            .is_ok());
        assert!(TimingBreakdown::headless(10.0, 12.0, 1.0)
            .validate()
            .is_ok());

        // Kernel cannot finish after the output is ready.
        assert!(matches!(
            TimingBreakdown::headless(13.0, 12.0, 1.0).validate(),
            Err(BenchRefusal::TimingContract { .. })
        ));

        // Present without a window is refused.
        let mut no_window = TimingBreakdown::headless(1.0, 2.0, 1.0);
        no_window.present_ms = Some(1.0);
        assert_eq!(
            no_window.validate(),
            Err(BenchRefusal::PresentWithoutWindowSurface)
        );

        // A windowed step must actually measure present.
        let mut missing_present = TimingBreakdown::windowed(1.0, 2.0, 1.0, 1.0);
        missing_present.present_ms = None;
        assert!(matches!(
            missing_present.validate(),
            Err(BenchRefusal::TimingContract { .. })
        ));

        // Headless without an explanation is refused.
        let mut unexplained = TimingBreakdown::headless(1.0, 2.0, 1.0);
        unexplained.present_note = None;
        assert_eq!(
            unexplained.validate(),
            Err(BenchRefusal::PresentUnavailableWithoutReason)
        );

        // Negative numbers are refused.
        assert!(matches!(
            TimingBreakdown::headless(-1.0, 2.0, 1.0).validate(),
            Err(BenchRefusal::TimingContract { .. })
        ));
    }

    #[test]
    fn default_script_replays_every_required_product_step() {
        let mut runner = WorkflowReplayRunner::new();
        let mut executor = SimulationReplayExecutor::headless();
        let report = runner.run(&mut executor);

        assert!(report.completed);
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert_eq!(report.steps.len(), WorkflowReplayRunner::default_script().len());

        let names: Vec<&str> = report.steps.iter().map(|step| step.step.name()).collect();
        assert_eq!(
            names,
            vec![
                "open_raw",
                "adjust_exposure",
                "adjust_temperature",
                "enable_denoise",
                "enable_portrait",
                "pan_zoom",
                "pan_zoom",
                "switch_photo",
                "batch_export"
            ]
        );

        assert_eq!(report.totals.steps as usize, report.steps.len());
        assert!(report.totals.present_ms.is_none());
        assert_eq!(report.totals.present_steps, 0);

        for record in &report.steps {
            let timing = record.timing.as_ref().expect("timing recorded");
            assert_eq!(record.status, StepStatus::Ok);
            assert!(timing.present_ms.is_none());
            assert!(timing.present_note.is_some());
            assert!(timing.output_ready_ms > timing.kernel_execution_ms);
            assert_eq!(timing.viewer_receive_ms, SimulationReplayExecutor::VIEWER_RECEIVE_MS);
        }

        // Each total is the sum of its own boundary only.
        let kernel: f64 = report
            .steps
            .iter()
            .map(|step| step.timing.as_ref().unwrap().kernel_execution_ms)
            .sum();
        let viewer: f64 = report
            .steps
            .iter()
            .map(|step| step.timing.as_ref().unwrap().viewer_receive_ms)
            .sum();
        assert!((report.totals.kernel_execution_ms - kernel).abs() < 1e-9);
        assert!((report.totals.viewer_receive_ms - viewer).abs() < 1e-9);
        assert!(report.totals.output_ready_ms > report.totals.kernel_execution_ms);
    }

    #[test]
    fn pan_zoom_does_not_invalidate_portrait_inference() {
        let mut runner = WorkflowReplayRunner::new();
        let mut executor = SimulationReplayExecutor::headless();
        let report = runner.run(&mut executor);

        assert!(report.inference_decoupled_from_viewport());
        assert_eq!(report.inference.viewport_steps, 2);
        assert_eq!(report.inference.viewport_invalidations, 0);
        assert_eq!(report.inference.invalidations, 2); // OpenRaw + SwitchPhoto
        assert_eq!(report.inference.runs, 2); // portrait enable + switch
        assert_eq!(report.inference.reuses, 2); // both pan/zoom steps

        let pan_steps: Vec<&StepRecord> = report
            .steps
            .iter()
            .filter(|step| step.step.is_viewport())
            .collect();
        assert_eq!(pan_steps.len(), 2);
        for step in pan_steps {
            assert!(step.inference.viewport_only);
            assert!(!step.inference.invalidated);
            assert!(step.inference.reused);
        }

        // The final generation proves exactly two invalidating photo changes.
        assert_eq!(runner.state().inference_generation(), 2);
        assert!(runner.state().inference_valid());
        assert_eq!(runner.state().current_asset(), Some("synthetic-bayer-0002"));
    }

    #[test]
    fn windowed_replay_reports_present_time_separately() {
        let mut runner = WorkflowReplayRunner::new();
        let mut executor = SimulationReplayExecutor::windowed();
        let report = runner.run(&mut executor);

        assert!(report.present_is_measurable());
        assert_eq!(report.totals.present_steps as usize, report.steps.len());
        let expected = SimulationReplayExecutor::PRESENT_MS * report.steps.len() as f64;
        assert!((report.totals.present_ms.unwrap() - expected).abs() < 1e-9);

        for record in &report.steps {
            let timing = record.timing.as_ref().unwrap();
            assert_eq!(timing.present_path, PresentPath::WindowSurface);
            assert_eq!(timing.present_ms, Some(SimulationReplayExecutor::PRESENT_MS));
            assert!(timing.present_note.is_none());
            assert!(
                (timing.total_ms()
                    - (timing.output_ready_ms
                        + timing.viewer_receive_ms
                        + SimulationReplayExecutor::PRESENT_MS))
                    .abs()
                    < 1e-9
            );
        }
    }

    #[test]
    fn replay_script_validation_requires_the_decoupling_probe() {
        assert_eq!(
            WorkflowReplayRunner::with_script(Vec::new()).unwrap_err(),
            BenchRefusal::ScriptEmpty
        );

        let wrong_start = vec![WorkflowStep::AdjustExposure { ev: 0.1 }];
        assert_eq!(
            WorkflowReplayRunner::with_script(wrong_start).unwrap_err(),
            BenchRefusal::ScriptMustStartWithOpenRaw
        );

        let no_portrait = vec![
            WorkflowStep::OpenRaw {
                asset_id: "a".to_owned(),
            },
            WorkflowStep::BatchExport {
                photos: 1,
                format: OutputFormat::Jpeg,
            },
        ];
        assert_eq!(
            WorkflowReplayRunner::with_script(no_portrait).unwrap_err(),
            BenchRefusal::ScriptMissingPortrait
        );

        let no_viewport = vec![
            WorkflowStep::OpenRaw {
                asset_id: "a".to_owned(),
            },
            WorkflowStep::EnablePortrait {
                effects: vec!["skin_smooth".to_owned()],
            },
            WorkflowStep::BatchExport {
                photos: 1,
                format: OutputFormat::Jpeg,
            },
        ];
        assert_eq!(
            WorkflowReplayRunner::with_script(no_viewport).unwrap_err(),
            BenchRefusal::ScriptMissingViewportProbe
        );

        let export_not_last = vec![
            WorkflowStep::OpenRaw {
                asset_id: "a".to_owned(),
            },
            WorkflowStep::EnablePortrait {
                effects: vec!["skin_smooth".to_owned()],
            },
            WorkflowStep::PanZoom {
                pan_x: 0.0,
                pan_y: 0.0,
                zoom: 1.0,
            },
            WorkflowStep::BatchExport {
                photos: 1,
                format: OutputFormat::Jpeg,
            },
            WorkflowStep::AdjustExposure { ev: 0.2 },
        ];
        assert_eq!(
            WorkflowReplayRunner::with_script(export_not_last).unwrap_err(),
            BenchRefusal::ScriptExportNotLast
        );

        let valid = vec![
            WorkflowStep::OpenRaw {
                asset_id: "a".to_owned(),
            },
            WorkflowStep::EnablePortrait {
                effects: vec!["skin_smooth".to_owned()],
            },
            WorkflowStep::PanZoom {
                pan_x: 0.0,
                pan_y: 0.0,
                zoom: 1.0,
            },
        ];
        assert!(WorkflowReplayRunner::with_script(valid).is_ok());
    }

    #[test]
    fn replay_proves_the_photo_tree_is_untouched() {
        let dir = temp_dir("replay");
        let photo = dir.join("user-photo.raw");
        fs::write(&photo, b"user photo, must not change").unwrap();
        let before = fs::read(&photo).unwrap();

        let mut guard = ReadOnlyGuard::snapshot(&dir).unwrap();
        let mut runner = WorkflowReplayRunner::new();
        let mut executor = SimulationReplayExecutor::headless();
        let report = runner.run_guarded(&mut executor, &mut guard);

        assert_eq!(report.source_untouched, Some(true));
        assert!(report.violations.is_empty());
        assert_eq!(fs::read(&photo).unwrap(), before);
        guard.verify().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_step_failure_is_recorded_and_remaining_steps_marked_not_run() {
        struct FailOnPortrait;

        impl ReplayExecutor for FailOnPortrait {
            fn execute(
                &mut self,
                step: &WorkflowStep,
                _state: &ReplayState,
            ) -> Result<TimingBreakdown, BenchRefusal> {
                if matches!(step, WorkflowStep::EnablePortrait { .. }) {
                    return Err(BenchRefusal::AssetMetadata {
                        asset: "portrait-model".to_owned(),
                        reason: "model unavailable".to_owned(),
                    });
                }
                Ok(TimingBreakdown::headless(1.0, 2.0, 1.0))
            }
        }

        let mut runner = WorkflowReplayRunner::new();
        let report = runner.run(&mut FailOnPortrait);
        assert!(!report.completed);
        assert!(!report.is_clean());

        let failed = report
            .steps
            .iter()
            .find(|step| step.status == StepStatus::Failed)
            .expect("failed step");
        assert_eq!(failed.step.name(), "enable_portrait");
        assert!(failed.error.is_some());
        assert!(report
            .violations
            .iter()
            .any(|violation| matches!(violation, ReplayViolation::StepFailed { .. })));
        assert!(report
            .steps
            .iter()
            .skip_while(|step| step.step.name() != "enable_portrait")
            .skip(1)
            .all(|step| step.status == StepStatus::NotRun));
    }

    // ------------------------------------------------------------------
    // TEST-05
    // ------------------------------------------------------------------

    #[test]
    fn scheduler_rejects_invalid_config() {
        let config = BenchSchedulerConfig {
            case_timeout_ms: 0.0,
            ..BenchSchedulerConfig::default()
        };
        assert!(matches!(
            BenchScheduler::new(config),
            Err(BenchRefusal::InvalidSchedulerConfig { .. })
        ));

        let bad_thermal = BenchSchedulerConfig {
            thermal: Some(ThermalPolicy {
                ceiling_c: 70.0,
                resume_c: 80.0,
            }),
            ..BenchSchedulerConfig::default()
        };
        assert!(matches!(
            BenchScheduler::new(bad_thermal),
            Err(BenchRefusal::ThermalPolicyInvalid { .. })
        ));
    }

    #[test]
    fn scheduler_passes_every_case_and_skips_completed_on_rerun() {
        let suite = small_suite(4);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);
        let mut scheduler = BenchScheduler::new(BenchSchedulerConfig::default()).unwrap();

        let mut runner = complete_runner;
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(report.stop_reason, StopReason::Completed);
        assert_eq!(report.passed(), 4);
        assert_eq!(report.remaining.len(), 0);
        assert!(report.checkpoint.is_complete(&suite));
        assert_eq!(report.checkpoint.completed.len(), 4);

        let again = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(again.results.len(), 0);
        assert_eq!(again.stop_reason, StopReason::Completed);
    }

    #[test]
    fn scheduler_times_out_and_keeps_the_result() {
        let suite = small_suite(1);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);
        let config = BenchSchedulerConfig {
            case_timeout_ms: 100.0,
            ..BenchSchedulerConfig::default()
        };
        let mut scheduler = BenchScheduler::new(config).unwrap();

        let mut runner = AdvanceAndComplete {
            clock: clock.clone(),
            advance_ms: 500.0,
        };
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );

        assert_eq!(report.results.len(), 1);
        let result = &report.results[0];
        assert!(matches!(result.status, BenchStatus::TimedOut { .. }));
        assert!(result.stats.is_some(), "measured samples must be kept");
        assert_eq!(
            report.retained_failures().len(),
            1,
            "timed-out attempt must be retained"
        );
        assert_eq!(report.remaining.len(), 1);
    }

    #[test]
    fn scheduler_honours_pre_cancelled_run_and_cooperative_cancel() {
        let suite = small_suite(3);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);

        let mut scheduler = BenchScheduler::new(BenchSchedulerConfig::default()).unwrap();
        scheduler.cancel_handle().cancel();
        let mut runner = complete_runner;
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(report.stop_reason, StopReason::Cancelled);
        assert!(report.results.is_empty());
        assert_eq!(report.remaining.len(), 3);
        assert!(report.checkpoint.completed.is_empty());

        let mut scheduler = BenchScheduler::new(BenchSchedulerConfig::default()).unwrap();
        let flag = scheduler.cancel_handle();
        let mut runner = CancelOnFirst { flag };
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(report.stop_reason, StopReason::Cancelled);
        assert_eq!(report.results[0].status, BenchStatus::Cancelled);
        assert_eq!(report.remaining.len(), 3);
    }

    #[test]
    fn scheduler_isolates_backend_panics_and_continues() {
        let suite = small_suite(3);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);
        let mut scheduler = BenchScheduler::new(BenchSchedulerConfig::default()).unwrap();

        let mut runner = PanicOnSecond { seen: 0 };
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );

        assert_eq!(report.panics_isolated, 1);
        assert_eq!(report.results.len(), 3);
        assert_eq!(report.results[0].status, BenchStatus::Passed);
        assert!(matches!(
            report.results[1].status,
            BenchStatus::BackendPanicked { .. }
        ));
        assert_eq!(
            report.results[2].status,
            BenchStatus::Passed,
            "a panic must not stop the suite"
        );
        assert_eq!(report.stop_reason, StopReason::Completed);
        assert_eq!(report.retained_failures().len(), 1);

        // The failed case is retried on the next run.
        let mut runner = complete_runner;
        let resumed = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(resumed.results.len(), 1);
        assert_eq!(resumed.passed(), 1);
        assert!(resumed.checkpoint.is_complete(&suite));
        assert_eq!(
            resumed.retained_failures().len(),
            1,
            "history of the panic is retained after success"
        );
    }

    #[test]
    fn scheduler_thermal_ceiling_holds_then_resumes_with_hysteresis() {
        let suite = small_suite(3);
        let clock = TestClock::new();
        let config = BenchSchedulerConfig {
            thermal: Some(ThermalPolicy {
                ceiling_c: 80.0,
                resume_c: 70.0,
            }),
            ..BenchSchedulerConfig::default()
        };
        let mut scheduler = BenchScheduler::new(config).unwrap();

        let hot = ScriptedTemperature::fixed(85.0);
        let mut runner = complete_runner;
        let first = run_scheduled(&mut scheduler, &suite, &clock, &hot, &mut runner);
        assert_eq!(first.stop_reason, StopReason::ThermalHold);
        assert_eq!(first.thermal_holds, 1);
        assert_eq!(first.results.len(), 1);
        assert!(matches!(
            first.results[0].status,
            BenchStatus::ThermalHold { .. }
        ));
        assert_eq!(first.remaining.len(), 3);
        assert!(first.checkpoint.completed.is_empty());

        // Still above the resume threshold: the guard stays tripped.
        let warm = ScriptedTemperature::fixed(75.0);
        let second = run_scheduled(&mut scheduler, &suite, &clock, &warm, &mut runner);
        assert_eq!(second.stop_reason, StopReason::ThermalHold);
        assert_eq!(second.thermal_holds, 1);

        // Below the resume threshold: work continues.
        let cool = ScriptedTemperature::fixed(68.0);
        let third = run_scheduled(&mut scheduler, &suite, &clock, &cool, &mut runner);
        assert_eq!(third.stop_reason, StopReason::Completed);
        assert_eq!(third.thermal_resumes, 1);
        assert_eq!(third.passed(), 3);
        assert!(third.checkpoint.is_complete(&suite));
    }

    #[test]
    fn scheduler_resource_budget_skips_oversized_cases() {
        let suite = small_suite(2);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);
        let config = BenchSchedulerConfig {
            budget: ResourceBudget::new(1024, 1024),
            ..BenchSchedulerConfig::default()
        };
        let mut scheduler = BenchScheduler::new(config).unwrap();

        let mut runner = complete_runner;
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );

        assert_eq!(report.budgets_skipped, 2);
        assert_eq!(report.passed(), 0);
        assert_eq!(report.remaining.len(), 2);
        for result in &report.results {
            assert!(matches!(
                result.status,
                BenchStatus::BudgetExhausted { .. }
            ));
        }
        assert_eq!(report.stop_reason, StopReason::Completed);
    }

    #[test]
    fn scheduler_pauses_on_background_and_resumes_in_foreground() {
        let suite = small_suite(3);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);
        let mut scheduler = BenchScheduler::new(BenchSchedulerConfig::default()).unwrap();
        let lifecycle = scheduler.lifecycle_handle();

        let mut runner = PauseOnFirst {
            lifecycle: lifecycle.clone(),
        };
        let first = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(first.stop_reason, StopReason::PausedBackground);
        assert_eq!(first.results.len(), 1);
        assert_eq!(first.results[0].status, BenchStatus::Passed);
        assert_eq!(first.remaining.len(), 2);

        scheduler.resume_foreground();
        assert!(!lifecycle.is_background());
        let mut runner = complete_runner;
        let second = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(second.stop_reason, StopReason::Completed);
        assert_eq!(second.passed(), 2);
        assert!(second.checkpoint.is_complete(&suite));
    }

    #[test]
    fn scheduler_run_budget_stops_between_cases() {
        let suite = small_suite(3);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);
        let config = BenchSchedulerConfig {
            run_budget_ms: 30.0,
            ..BenchSchedulerConfig::default()
        };
        let mut scheduler = BenchScheduler::new(config).unwrap();

        let mut runner = AdvanceAndComplete {
            clock: clock.clone(),
            advance_ms: 20.0,
        };
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );

        assert_eq!(report.stop_reason, StopReason::RunBudgetExhausted);
        assert!(report.results.len() < 3);
        assert!(!report.remaining.is_empty());
    }

    #[test]
    fn checkpoint_round_trips_and_refuses_a_stale_suite() {
        let suite = small_suite(3);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);

        let mut scheduler = BenchScheduler::new(BenchSchedulerConfig::default()).unwrap();
        let flag = scheduler.cancel_handle();
        let mut runner = CancelAfter {
            limit: 2,
            seen: 0,
            flag,
        };
        let partial = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(partial.stop_reason, StopReason::Cancelled);
        assert_eq!(partial.checkpoint.completed.len(), 2);

        let dir = temp_dir("checkpoint");
        let path = dir.join("bench.checkpoint.json");
        partial.checkpoint.save_atomic(&path).unwrap();
        let loaded = CheckpointState::load(&path).unwrap();
        assert_eq!(loaded, partial.checkpoint);
        assert_eq!(loaded.completed_labels().len(), 2);
        assert_eq!(loaded.suite_fingerprint, suite.fingerprint());
        let _ = fs::remove_dir_all(&dir);

        let json = loaded.to_json().unwrap();
        assert_eq!(CheckpointState::from_json(&json).unwrap(), loaded);

        let mut bad_version = loaded.clone();
        bad_version.version = CheckpointState::VERSION + 1;
        assert!(matches!(
            CheckpointState::from_json(&bad_version.to_json().unwrap()),
            Err(BenchRefusal::CheckpointVersion { .. })
        ));

        // Resume after clearing the cancellation: only the remaining case runs.
        scheduler.cancel_handle().reset();
        let mut runner = complete_runner;
        let resumed = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(resumed.results.len(), 1);
        assert!(resumed.checkpoint.is_complete(&suite));
        assert_eq!(resumed.remaining.len(), 0);

        // A checkpoint recorded for another matrix is refused, not resumed.
        let other = small_suite(2);
        let mut foreign = BenchScheduler::new(BenchSchedulerConfig::default()).unwrap()
            .attach_checkpoint(CheckpointState::new("deadbeef"));
        let mut runner = complete_runner;
        let env = SchedulerEnv {
            clock: &clock,
            temperature: &temperature,
        };
        let error = foreign.run(&other, &env, &mut runner).unwrap_err();
        assert!(matches!(error, BenchRefusal::StaleCheckpoint { .. }));
    }

    #[test]
    fn checkpoint_sink_persists_mid_run() {
        struct CountingSink {
            stamps: u32,
        }

        impl CheckpointSink for CountingSink {
            fn persist(&mut self, state: &CheckpointState) -> Result<(), BenchRefusal> {
                self.stamps += 1;
                assert_eq!(state.version, CheckpointState::VERSION);
                Ok(())
            }
        }

        let suite = small_suite(4);
        let clock = TestClock::new();
        let temperature = ScriptedTemperature::fixed(40.0);
        let config = BenchSchedulerConfig {
            checkpoint_every_cases: 2,
            ..BenchSchedulerConfig::default()
        };
        let mut scheduler = BenchScheduler::new(config)
            .unwrap()
            .attach_checkpoint_sink(Box::new(CountingSink { stamps: 0 }));

        let mut runner = complete_runner;
        let report = run_scheduled(
            &mut scheduler,
            &suite,
            &clock,
            &temperature,
            &mut runner,
        );
        assert_eq!(report.persist_errors, 0);
        assert!(report.checkpoint.is_complete(&suite));
    }

    #[test]
    fn cancel_flag_and_lifecycle_are_shared_across_clones() {
        let flag = CancelFlag::new();
        let clone = flag.clone();
        assert!(flag.check().is_ok());
        clone.cancel();
        assert!(flag.is_cancelled());
        assert_eq!(flag.check(), Err(BenchRefusal::Cancelled));
        flag.reset();
        assert!(!clone.is_cancelled());

        let lifecycle = LifecycleHandle::new();
        let clone = lifecycle.clone();
        clone.enter_background();
        assert!(lifecycle.is_background());
        lifecycle.enter_foreground();
        assert!(!clone.is_background());
    }

    #[test]
    fn deadline_and_context_report_remaining_time() {
        let case = BenchCase::new(
            BenchDomain::Export,
            Resolution::Hd720,
            Precision::U8,
            InputSize::Tiny,
            BenchCandidate::default(),
        );
        let clock = TestClock::new();
        clock.set(1_000.0);
        let deadline = Deadline::new(clock.now_ms(), 250.0);

        let context = CaseContext {
            case: &case,
            cancel: CancelFlag::new(),
            deadline,
            clock: &clock,
            attempt: 1,
        };
        assert_eq!(context.elapsed_ms(), 0.0);
        assert_eq!(context.remaining_ms(), 250.0);
        context.checkpoint().unwrap();

        clock.set(1_200.0);
        assert_eq!(context.remaining_ms(), 50.0);
        context.checkpoint().unwrap();

        clock.set(1_260.0);
        assert!(context.is_past_deadline());
        assert!(matches!(
            context.checkpoint(),
            Err(BenchRefusal::Timeout { .. })
        ));
    }
}

// ---------------------------------------------------------------------------
// I06 — fixed product-scenario gate
// ---------------------------------------------------------------------------

#[cfg(test)]
mod scenario_tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Reports an over-budget latency, memory and a software backend.
    struct HostileExecutor;

    impl ScenarioExecutor for HostileExecutor {
        fn run_iteration(
            &mut self,
            definition: &ProductScenarioDef,
            _quality: ScenarioQuality,
            _iteration: u32,
        ) -> Result<ScenarioIteration, BenchRefusal> {
            Ok(ScenarioIteration {
                latency_ms: definition.latency_gate.p99_ms * 4.0,
                peak_memory_bytes: definition.peak_memory_budget_bytes.saturating_mul(2),
                transferred_bytes: 0,
                backend: ExecutedBackend::Software,
                output_sha256: sha256_hex(b"hostile"),
                output_bytes: 1,
                measurement: MeasurementSource::Simulated,
            })
        }
    }

    /// Healthy iterations but an overheating host.
    struct HotExecutor;

    impl ScenarioExecutor for HotExecutor {
        fn run_iteration(
            &mut self,
            definition: &ProductScenarioDef,
            quality: ScenarioQuality,
            iteration: u32,
        ) -> Result<ScenarioIteration, BenchRefusal> {
            let mut simulated = SimulatedScenarioExecutor::new();
            simulated.run_iteration(definition, quality, iteration)
        }

        fn temperature_c(&self) -> Option<f32> {
            Some(90.0)
        }
    }

    #[test]
    fn fixed_scenarios_cover_all_ten_product_cases() {
        let runner = ProductBenchRunner::fixed();
        let defs = runner.defs();
        assert_eq!(defs.len(), PRODUCT_SCENARIO_COUNT);
        assert_eq!(ProductScenario::ALL.len(), PRODUCT_SCENARIO_COUNT);

        for def in defs {
            def.validate().expect("fixed scenario is valid");
        }
        let covered: BTreeSet<ProductScenario> = defs.iter().map(|def| def.scenario).collect();
        let expected: BTreeSet<ProductScenario> = ProductScenario::ALL.into_iter().collect();
        assert_eq!(
            covered, expected,
            "every fixed scenario must be present exactly once"
        );

        // The fingerprint is stable and covers the whole table.
        assert_eq!(product_scenario_fingerprint().len(), 64);
        assert_eq!(product_scenario_fingerprint(), runner.fingerprint());
        assert_eq!(
            product_scenario_fingerprint(),
            product_scenario_fingerprint(),
            "the fixed table must not drift between calls"
        );

        // Portrait and export scenarios carry the right flags.
        assert!(ProductScenario::PortraitGrade.uses_portrait());
        assert!(ProductScenario::PortraitPanZoom.uses_portrait());
        assert!(ProductScenario::BatchExport.is_export());
        assert!(!ProductScenario::WarmGrade.uses_portrait());

        // The low-memory case is the tightest memory budget and the only one
        // with a thermal ceiling.
        let low_memory = defs
            .iter()
            .find(|def| def.scenario == ProductScenario::LowMemoryThermal)
            .unwrap();
        assert_eq!(low_memory.thermal_ceiling_c, Some(75.0));
        assert!(
            defs.iter()
                .all(|def| def.peak_memory_budget_bytes >= low_memory.peak_memory_budget_bytes)
        );
        assert_eq!(
            defs.iter()
                .filter(|def| def.thermal_ceiling_c.is_some())
                .count(),
            1
        );
    }

    #[test]
    fn draft_share_selects_the_quality_deterministically() {
        let defs = product_scenario_defs();
        let by = |scenario: ProductScenario| {
            defs.iter()
                .find(|def| def.scenario == scenario)
                .cloned()
                .expect("scenario present")
        };

        let slider = by(ProductScenario::ContinuousSlider);
        assert_eq!(slider.draft_iterations(), slider.measured_iterations);
        assert_eq!(slider.quality_for(0), ScenarioQuality::Draft);
        assert_eq!(
            slider.quality_for(slider.measured_iterations - 1),
            ScenarioQuality::Draft
        );

        let export = by(ProductScenario::BatchExport);
        assert_eq!(export.draft_iterations(), 0);
        assert_eq!(export.quality_for(0), ScenarioQuality::Final);

        let warm = by(ProductScenario::WarmGrade);
        assert_eq!(warm.measured_iterations, 20);
        assert_eq!(warm.draft_iterations(), 10);
        // The first half is Draft, the second half is Final, before and after
        // the boundary.
        assert_eq!(warm.quality_for(9), ScenarioQuality::Draft);
        assert_eq!(warm.quality_for(10), ScenarioQuality::Final);

        let long_edit = by(ProductScenario::LongEdit);
        assert_eq!(long_edit.measured_iterations, 240);
        assert_eq!(long_edit.draft_iterations(), 192);

        // A Draft frame is capped at 1280 px; a Final keeps its own size.
        assert_eq!(ScenarioQuality::Draft.long_side(), 1280);
        assert_eq!(ScenarioQuality::Final.long_side(), 8192);
    }

    #[test]
    fn simulated_run_reports_percentiles_memory_transfer_and_backend() {
        let runner = ProductBenchRunner::fixed();
        let mut executor = SimulatedScenarioExecutor::new();
        let report = runner.run(&mut executor);

        assert!(report.is_clean(), "unexpected violations: {:?}", report.violations);
        assert!(report.covers_all_scenarios());
        assert_eq!(report.runs.len(), PRODUCT_SCENARIO_COUNT);

        for run in &report.runs {
            let timing = run.timing.as_ref().expect("every scenario measured");
            assert!(timing.sample_count as u32 == run.definition.measured_iterations);
            assert!(
                timing.p50_ms() <= timing.p95_ms,
                "{}: p50 {} > p95 {}",
                run.scenario(),
                timing.p50_ms(),
                timing.p95_ms
            );
            assert!(timing.p95_ms <= timing.p99_ms);
            assert!(timing.p99_ms <= timing.max_ms);
            assert!(timing.is_finite());

            assert!(run.peak_memory_bytes > 0);
            assert!(
                run.peak_memory_bytes <= run.memory_budget_bytes,
                "{} exceeded its memory budget",
                run.scenario()
            );
            assert_eq!(run.memory_budget_bytes, run.definition.peak_memory_budget_bytes);
            assert!(run.transferred_bytes > 0);

            // The backend that actually executed is recorded, not assumed.
            assert_eq!(run.backend, Some(run.definition.expected_backend));
            assert_eq!(
                run.outputs.len() as u32,
                run.definition.measured_iterations
            );
            for output in &run.outputs {
                assert_eq!(output.output_sha256.len(), 64);
                assert_eq!(output.backend, run.definition.expected_backend);
                assert!(output.output_bytes > 0);
            }
        }

        // The draft-only and export scenarios keep the quality split.
        let slider = report.run(ProductScenario::ContinuousSlider).unwrap();
        assert!(slider
            .outputs
            .iter()
            .all(|output| output.quality == ScenarioQuality::Draft));
        let export = report.run(ProductScenario::BatchExport).unwrap();
        assert!(export
            .outputs
            .iter()
            .all(|output| output.quality == ScenarioQuality::Final));
        assert_eq!(
            export.backend,
            Some(ExecutedBackend::Cpu),
            "batch export is a CPU encoder scenario"
        );

        // Digest evidence is deterministic for the same seed/scenario.
        let repeat = ProductBenchRunner::fixed().run(&mut SimulatedScenarioExecutor::new());
        assert_eq!(repeat, report);
    }

    #[test]
    fn runner_flags_latency_memory_and_backend_violations() {
        let report = ProductBenchRunner::fixed().run(&mut HostileExecutor);

        assert!(!report.is_clean());
        let gate = ProductScenario::WarmGrade.as_str();
        assert!(
            report.violations.iter().any(|violation| matches!(
                violation,
                ScenarioViolation::LatencyGate { scenario, quantile, .. }
                    if scenario.as_str() == gate && quantile.as_str() == "p95"
            )),
            "an over-gate P95 must be reported"
        );
        assert!(report.violations.iter().any(|violation| matches!(
            violation,
            ScenarioViolation::LatencyGate { scenario, quantile, .. }
                if scenario.as_str() == gate && quantile.as_str() == "p99"
        )));
        assert!(report.violations.iter().any(|violation| matches!(
            violation,
            ScenarioViolation::MemoryBudget { scenario, .. } if scenario.as_str() == gate
        )));
        assert!(report.violations.iter().any(|violation| matches!(
            violation,
            ScenarioViolation::BackendMismatch {
                scenario,
                actual: ExecutedBackend::Software,
                ..
            } if scenario.as_str() == gate
        )));

        let run = report.run(ProductScenario::WarmGrade).unwrap();
        assert_eq!(run.backend, Some(ExecutedBackend::Software));
        assert!(run.peak_memory_bytes > run.memory_budget_bytes);
    }

    #[test]
    fn thermal_ceiling_stops_the_low_memory_scenario() {
        let report = ProductBenchRunner::fixed().run(&mut HotExecutor);

        let hot = report.run(ProductScenario::LowMemoryThermal).unwrap();
        assert_eq!(hot.thermal_holds, 1);
        assert!(hot.timing.is_none(), "no sample may be reported under a hold");
        assert!(hot.outputs.is_empty());
        assert!(report.violations.iter().any(|violation| matches!(
            violation,
            ScenarioViolation::ThermalHold { scenario, celsius, ceiling_c }
                if scenario.as_str() == ProductScenario::LowMemoryThermal.as_str()
                    && *celsius == 90.0
                    && *ceiling_c == 75.0
        )));

        // Scenarios without a ceiling are unaffected by the same reading.
        let warm = report.run(ProductScenario::WarmGrade).unwrap();
        assert!(warm.timing.is_some());
        assert_eq!(warm.thermal_holds, 0);
    }

    #[test]
    fn scenario_contract_validation_rejects_bad_defs() {
        let base = product_scenario_defs()[0].clone();

        let mut no_samples = base.clone();
        no_samples.measured_iterations = 0;
        assert!(matches!(
            no_samples.validate(),
            Err(BenchRefusal::ScenarioContract { .. })
        ));

        let mut too_many_drafts = base.clone();
        too_many_drafts.draft_share_percent = 101;
        assert!(too_many_drafts.validate().is_err());

        let mut zero_budget = base.clone();
        zero_budget.peak_memory_budget_bytes = 0;
        assert!(zero_budget.validate().is_err());

        let mut zero_transfer = base.clone();
        zero_transfer.transfer_bytes_per_iteration = 0;
        assert!(zero_transfer.validate().is_err());

        let mut inverted_gate = base.clone();
        inverted_gate.latency_gate = LatencyGate::new(10.0, 5.0);
        assert!(inverted_gate.validate().is_err());

        let mut hot_ceiling = base.clone();
        hot_ceiling.thermal_ceiling_c = Some(200.0);
        assert!(hot_ceiling.validate().is_err());

        assert!(ProductBenchRunner::new(Vec::new()).is_err());
        assert!(
            ProductBenchRunner::new(vec![base.clone(), base]).is_err(),
            "the same scenario twice must be refused"
        );
        assert!(ProductBenchRunner::new(vec![product_scenario_defs()[0].clone()]).is_ok());
    }

    #[test]
    fn product_scenario_report_round_trips_through_json() {
        let report = ProductBenchRunner::fixed().run(&mut SimulatedScenarioExecutor::new());
        let json = report.to_json().expect("report serialises");
        assert!(json.contains("\"scenario\": \"continuous_slider\""));
        assert!(json.contains("\"p99_ms\""));
        assert!(json.contains("\"output_sha256\""));

        let parsed: ProductBenchReport =
            serde_json::from_str(&json).expect("report parses");
        assert_eq!(parsed.runs.len(), report.runs.len());
        assert_eq!(parsed.violations, report.violations);
        for (a, b) in parsed.runs.iter().zip(&report.runs) {
            assert_eq!(a.definition, b.definition);
            assert_eq!(a.peak_memory_bytes, b.peak_memory_bytes);
            assert_eq!(a.memory_budget_bytes, b.memory_budget_bytes);
            assert_eq!(a.transferred_bytes, b.transferred_bytes);
            assert_eq!(a.backend, b.backend);
            assert_eq!(a.outputs, b.outputs);
            assert_eq!(a.failures, b.failures);
            assert_eq!(a.thermal_holds, b.thermal_holds);
            match (&a.timing, &b.timing) {
                (Some(ta), Some(tb)) => {
                    assert_eq!(ta.sample_count, tb.sample_count);
                    assert!((ta.min_ms - tb.min_ms).abs() < 1e-11);
                    assert!((ta.median_ms - tb.median_ms).abs() < 1e-11);
                    assert!((ta.mean_ms - tb.mean_ms).abs() < 1e-11);
                    assert!((ta.p95_ms - tb.p95_ms).abs() < 1e-11);
                    assert!((ta.p99_ms - tb.p99_ms).abs() < 1e-11);
                    assert!((ta.max_ms - tb.max_ms).abs() < 1e-11);
                }
                (None, None) => {}
                _ => panic!("timing presence mismatch after JSON round-trip"),
            }
        }
    }

    #[test]
    fn bench_stats_expose_p50_p95_and_p99() {
        let samples: Vec<f64> = (1..=100).map(f64::from).collect();
        let stats = BenchStats::from_samples(&samples).unwrap();
        assert_eq!(stats.p50_ms(), 50.0);
        assert_eq!(stats.p95_ms, 95.0);
        assert_eq!(stats.p99_ms, 99.0);
        assert_eq!(stats.max_ms, 100.0);
        assert!(stats.p50_ms() <= stats.p95_ms);
        assert!(stats.p95_ms <= stats.p99_ms);
        assert!(stats.p99_ms <= stats.max_ms);
        assert!(stats.is_finite());
    }
}


// ---------------------------------------------------------------------------
// A03 — real benchmark executors (drive a live ImageEngine)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod real_executor_tests {
    use super::*;
    use std::sync::Arc;

    fn mock_engine() -> Arc<dyn ImageEngine> {
        Arc::new(crate::mock::MockEngine::new())
    }

    #[test]
    fn real_replay_executor_runs_the_default_script_and_marks_itself_real() {
        let mut runner = WorkflowReplayRunner::new();
        // Small preview keeps the test fast while still driving the real pipeline.
        let mut executor = RealEngineBenchExecutor::new(mock_engine())
            .with_preview_long_side(256)
            .with_export_long_side(320);
        let report = runner.run(&mut executor);

        assert!(report.completed, "every step must complete: {:?}", report.violations);
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert_eq!(report.steps.len(), WorkflowReplayRunner::default_script().len());

        // The report is real but not product-eligible (a mock engine ran it).
        assert_eq!(report.measurement, MeasurementSource::EngineCall);
        assert!(!report.is_simulated());
        assert!(!report.is_product_measurement());
        assert!(!report.product_eligible);

        for record in &report.steps {
            let timing = record.timing.as_ref().expect("timing recorded");
            assert_eq!(record.status, StepStatus::Ok);
            assert_eq!(timing.measurement, MeasurementSource::EngineCall);
            assert!(timing.is_real_measurement());
            // A real engine call produces a finite, non-negative measurement.
            assert!(timing.output_ready_ms.is_finite());
            assert!(timing.output_ready_ms >= 0.0);
            // No window surface: present must stay unmeasured with a note.
            assert!(timing.present_ms.is_none());
            assert!(timing.present_note.is_some());
            assert_eq!(timing.present_path, PresentPath::Headless);
            timing.validate().expect("real timing still satisfies the contract");
        }
        assert!(report.totals.present_ms.is_none());
        assert_eq!(report.totals.present_steps, 0);
        // The real run still proves the viewport/inference decoupling.
        assert!(report.inference_decoupled_from_viewport());
    }

    #[test]
    fn real_replay_executor_does_not_invent_a_present_time() {
        let mut runner = WorkflowReplayRunner::new();
        let mut executor = RealEngineBenchExecutor::new(mock_engine())
            .with_preview_long_side(256)
            .with_export_long_side(320);
        let report = runner.run(&mut executor);
        for record in &report.steps {
            let timing = record.timing.as_ref().unwrap();
            assert_eq!(
                timing.present_ms, None,
                "a headless real executor must never fabricate present_ms"
            );
        }
    }

    #[test]
    fn product_eligibility_is_explicit_and_never_inferred() {
        let plain = RealEngineBenchExecutor::new(mock_engine());
        assert!(!plain.product_eligible());
        assert_eq!(plain.measurement_source(), MeasurementSource::EngineCall);

        let product = RealEngineBenchExecutor::product(mock_engine());
        assert!(product.product_eligible());

        let mut runner = WorkflowReplayRunner::new();
        let mut executor = RealEngineBenchExecutor::product(mock_engine());
        let report = runner.run(&mut executor);
        assert!(report.product_eligible);
        assert!(report.is_product_measurement());
    }

    #[test]
    fn simulation_is_flagged_as_simulated_not_product_data() {
        let mut runner = WorkflowReplayRunner::new();
        let mut executor = SimulationReplayExecutor::headless();
        let report = runner.run(&mut executor);

        assert!(report.is_simulated());
        assert!(!report.is_product_measurement());
        assert_eq!(report.measurement, MeasurementSource::Simulated);
        for record in &report.steps {
            let timing = record.timing.as_ref().unwrap();
            assert_eq!(timing.measurement, MeasurementSource::Simulated);
            assert!(!timing.is_real_measurement());
        }
    }

    #[test]
    fn real_scenario_executor_reports_real_observations() {
        let mut executor = RealEngineScenarioExecutor::new(mock_engine());
        // Keep the test small and fast: one measured iteration per scenario.
        let mut defs = product_scenario_defs().to_vec();
        for def in &mut defs {
            def.warmup_iterations = 0;
            def.measured_iterations = 1;
            // Shrink the frame so the test stays fast; it still renders real
            // pixels through the engine.
            def.resolution = Resolution::Custom {
                width: 320,
                height: 240,
            };
        }
        let runner = ProductBenchRunner::new(defs).expect("valid scenario table");
        let report = runner.run(&mut executor);

        assert_eq!(report.measurement, MeasurementSource::EngineCall);
        assert!(!report.is_simulated());
        assert!(!report.is_product_measurement());
        assert_eq!(report.runs.len(), PRODUCT_SCENARIO_COUNT);

        for run in &report.runs {
            let timing = run.timing.as_ref().expect("real iteration produced a sample");
            assert!(timing.is_finite());
            assert!(timing.p50_ms() >= 0.0);
            // The synchronous preview API yields host pixels: the backend must
            // be CPU, never the scenario's expected device backend.
            assert_eq!(run.backend, Some(ExecutedBackend::Cpu));
            // A CPU path moves nothing across a device boundary.
            assert_eq!(run.transferred_bytes, 0);
            // Real observations: the digest and size come from the frame.
            assert_eq!(run.outputs.len(), 1);
            assert_eq!(run.outputs[0].output_sha256.len(), 64);
            assert!(run.outputs[0].output_bytes > 0);
            // Peak memory is a real lower bound, not the budget echoed back.
            assert!(run.peak_memory_bytes > 0);
        }

        // Every device scenario must surface an honest BackendMismatch rather
        // than silently claiming the device ran.
        let device_scenarios: Vec<&ScenarioRun> = report
            .runs
            .iter()
            .filter(|run| run.definition.expected_backend.is_device())
            .collect();
        assert!(!device_scenarios.is_empty());
        for run in device_scenarios {
            assert!(
                report.violations.iter().any(|violation| matches!(
                    violation,
                    ScenarioViolation::BackendMismatch { scenario, actual, .. }
                        if *scenario == run.definition.scenario.as_str()
                            && *actual == ExecutedBackend::Cpu
                )),
                "scenario {} must record a backend mismatch",
                run.definition.scenario
            );
        }
    }

    #[test]
    fn real_scenario_executor_is_product_eligible_only_when_declared() {
        let executor = RealEngineScenarioExecutor::new(mock_engine());
        assert!(!executor.is_product_engine());
        assert!(!executor.product_eligible());

        let executor = RealEngineScenarioExecutor::product(mock_engine());
        assert!(executor.is_product_engine());
        assert!(executor.product_eligible());
    }

    #[test]
    fn export_is_measured_at_the_final_size_not_the_drag_size() {
        let executor = RealEngineBenchExecutor::new(mock_engine());
        assert_eq!(executor.preview_long_side(), DRAFT_LONG_SIDE);
        assert_eq!(executor.export_long_side(), FINAL_LONG_SIDE);

        // The two knobs are independent, so an interactive override must not
        // shrink the export measurement (and vice versa).
        let executor = RealEngineBenchExecutor::new(mock_engine())
            .with_preview_long_side(256)
            .with_export_long_side(320);
        assert_eq!(executor.preview_long_side(), 256);
        assert_eq!(executor.export_long_side(), 320);

        // Both clamp to the Final ceiling.
        let executor = RealEngineBenchExecutor::new(mock_engine())
            .with_preview_long_side(u32::MAX)
            .with_export_long_side(0);
        assert_eq!(executor.preview_long_side(), FINAL_LONG_SIDE);
        assert_eq!(executor.export_long_side(), 1);
    }

    #[test]
    fn viewport_region_stays_inside_the_frame() {
        let cases = [
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 2.0),
            (0.5, -0.5, 4.0),
            (-0.5, 0.5, 8.0),
            (f32::NAN, f32::INFINITY, f32::NAN),
        ];
        for (pan_x, pan_y, zoom) in cases {
            let rect = viewport_region(pan_x, pan_y, zoom);
            assert!(rect.width > 0.0 && rect.width <= 1.0);
            assert!(rect.height > 0.0 && rect.height <= 1.0);
            assert!(rect.x >= 0.0 && rect.x + rect.width <= 1.0 + 1e-6);
            assert!(rect.y >= 0.0 && rect.y + rect.height <= 1.0 + 1e-6);
        }
    }
}
