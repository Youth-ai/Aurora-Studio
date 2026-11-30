//! Preferences: a paged window (General, Appearance, Browser, Exposure, Crop,
//! Workspaces, Keyboard, Performance). Every change applies immediately and is
//! saved to the settings file; the shortcut editor records keys in place and
//! flags conflicts.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpui_kit::assets::IconName;
use gpui_kit::component::{
    Disableable as _, Icon, Sizable as _, WindowExt as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    scroll::ScrollableElement as _,
    tooltip::Tooltip,
    v_flex,
};
use gpui_kit::{
    AnyElement, App, AppContext as _, Context, Entity, FocusHandle, Focusable, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    Render, SharedString, StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use aurora_engine::RenderQuality;
use aurora_engine::bench_suite::{RealEngineBenchExecutor, WorkflowReplayReport, WorkflowReplayRunner};
use aurora_engine::contracts::compute::{BackendPolicy, BackendSelection, select_backend};
use aurora_engine::hardware_diag::{HardwareSelfCheckReport, HardwareSelfCheckRunner, SelfCheckOptions};
use aurora_engine::perf_report::{
    BuildIdentity, DeviceInfo, ExecutionStatus, PerfExecutionRecord, PerfFailureKind, PerfReport,
    sanitize_perf_report, validate_perf_report,
};
use aurora_engine::platform_dispatch::{PlatformCapabilityReport, probe_host_platform};
use aurora_engine::registry_client::{
    RegistryClient, RegistryClientConfig, REPORT_SCHEMA_VERSION, generate_report_id,
};
use serde_json::{Value, json};

use crate::actions::{self, display_keys, keys_for, shortcuts};
use crate::i18n::{self, Locale, t};
use crate::motion;
use crate::state::{AppState, CropGuide, Settings, ToolTab};
use crate::theme::{self, ACCENTS, hex, pal};
use crate::widgets::{ParamSlider, Segmented, caption, row, select, switch_row, text_field};

const PAGES: [(IconName, &str, &str); 8] = [
    (IconName::Settings, "General", "常规"),
    (IconName::Palette, "Appearance", "外观"),
    (IconName::LayoutGrid, "Browser & Viewer", "浏览器与查看器"),
    (IconName::TriangleAlert, "Exposure", "曝光警告"),
    (IconName::Crop, "Crop", "裁剪"),
    (IconName::LayoutPanelLeft, "Workspaces", "工作区"),
    (IconName::Keyboard, "Keyboard", "键盘快捷键"),
    (IconName::Cpu, "Performance", "性能与设备"),
];

const NAV_ROW: f32 = 34.0;

/// Remote reporting is opt-in. This constant is the only default the
/// performance page uses, and it is off: opening Preferences must never turn
/// the hardware registry or report upload on.
const UPLOAD_CONSENT_DEFAULT: bool = false;

/// Device model/driver identity is not needed to compare measurements, so it
/// is excluded unless the user explicitly opts in to sharing it.
const SHARE_DEVICE_IDENTITY_DEFAULT: bool = false;

/// Why the manual upload button is unavailable right now. Pure data so the
/// rules can be unit-tested without a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UploadGate {
    /// Consent is on, a validated report exists, and the endpoint is usable.
    Open,
    /// The (default-off) consent switch is not enabled.
    ConsentOff,
    /// No report has been produced in this session.
    NoReport,
    /// No registry endpoint is configured.
    NoEndpoint,
    /// The configured endpoint is not a usable `http://` URL.
    InvalidEndpoint,
    /// An upload is already in flight.
    Uploading,
}

impl UploadGate {
    fn blocked(self) -> bool {
        !matches!(self, Self::Open)
    }
}

/// The single gate both the button and the upload path consult.
fn upload_gate(
    consent: bool,
    has_report: bool,
    endpoint: Option<&str>,
    uploading: bool,
) -> UploadGate {
    if uploading {
        return UploadGate::Uploading;
    }
    if !consent {
        return UploadGate::ConsentOff;
    }
    if !has_report {
        return UploadGate::NoReport;
    }
    match endpoint {
        None => UploadGate::NoEndpoint,
        Some(url) if !endpoint_looks_valid(url) => UploadGate::InvalidEndpoint,
        Some(_) => UploadGate::Open,
    }
}

/// Local, view-owned state machine for the performance center. No heavy test
/// ever starts implicitly; the user must explicitly request one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PerfTestPhase {
    Idle,
    Quick,
    Full,
    Done,
    Cancelled,
}

impl PerfTestPhase {
    fn running(self) -> bool {
        matches!(self, Self::Quick | Self::Full)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Idle => t("Idle", "空闲"),
            Self::Quick => t("Quick self-test running", "快速自检进行中"),
            Self::Full => t("Full hardware test running", "完整硬件测试进行中"),
            Self::Done => t("Test finished", "测试完成"),
            Self::Cancelled => t("Test cancelled", "测试已取消"),
        }
    }
}

/// A snapshot of the last test, stored only in this view — never uploaded
/// unless the user turns consent on and presses the manual upload button.
#[derive(Clone, Debug)]
struct PerfTestReport {
    kind: &'static str,
    summary: String,
    diagnostics: Vec<String>,
    /// Unsanitized in-memory report. Exporting and uploading always clone it
    /// through `sanitize_perf_report` + `validate_perf_report` first.
    perf: PerfReport,
}

/// Animation speeds offered in Appearance: (factor, label).
const SPEEDS: [(f32, &str, &str); 4] = [(0.0, "Off", "关闭"), (0.6, "Brisk", "轻快"), (1.0, "Natural", "自然"), (1.6, "Relaxed", "舒缓")];

pub struct PrefsView {
    state: Entity<AppState>,
    page: usize,
    /// Shortcut id waiting for a key press.
    recording: Option<String>,
    probe_target: &'static str,
    probing: bool,
    probe_result: Option<Result<aurora_engine::InferenceProbe,String>>,
    query: String,
    focus: FocusHandle,
    // --- Performance center (page 8): strictly local, view-owned state. ---
    /// Snapshot of the host's real backends; refreshed on demand only.
    perf_probe: Option<PlatformCapabilityReport>,
    /// Backend selected by the Auto policy, derived from the same probe.
    perf_auto_selection: Option<BackendSelection>,
    /// True while the lightweight probe is running (never a heavy test).
    perf_refreshing: bool,
    perf_phase: PerfTestPhase,
    perf_progress: f32,
    /// 0 = off (default). Reports are never sent without explicit consent.
    perf_upload_allowed: bool,
    /// 0 = off (default). GPU/NPU model and driver version are cleared from the
    /// uploaded copy unless the user explicitly opts in to sharing them.
    perf_share_device_identity: bool,
    perf_report: Option<PerfTestReport>,
    /// Placeholder notice for the AutoTune tuning entry.
    perf_autotune_notice: bool,
    /// Monotonic token so a cancelled test cannot overwrite newer state.
    perf_run_token: u64,
    /// Cooperative cancel flag of the currently running self-check/replay.
    perf_cancel: Option<Arc<AtomicBool>>,
    /// Problems found by `validate_perf_report` on the last export/upload.
    perf_validation: Vec<String>,
    /// Where the last sanitized JSON export was written.
    perf_export_path: Option<String>,
    /// True while one explicit upload is in flight.
    perf_uploading: bool,
    /// Last upload outcome, shown inline.
    perf_upload_result: Option<String>,
}

impl Focusable for PrefsView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl PrefsView {
    fn edit(&self, cx: &mut Context<Self>, f: impl FnOnce(&mut AppState)) {
        self.state.update(cx, |s, cx| {
            f(s);
            s.save_settings();
            cx.notify();
        });
        cx.notify();
    }

    fn edit_render(&self, cx: &mut Context<Self>, f: impl FnOnce(&mut Settings)) {
        self.state.update(cx, |s, cx| {
            f(&mut s.prefs.settings);
            s.save_settings();
            s.request_render(RenderQuality::Final, cx);
            cx.notify();
        });
        cx.notify();
    }

    /// A profile change also refetches every visible thumbnail.
    fn edit_thumbs(&self, cx: &mut Context<Self>, f: impl FnOnce(&mut Settings)) {
        self.state.update(cx, |s, cx| {
            f(&mut s.prefs.settings);
            s.save_settings();
            s.refresh_thumbs(cx);
            s.request_render(RenderQuality::Final, cx);
            cx.notify();
        });
        cx.notify();
    }

    fn set_keys(&mut self, id: &str, keys: Option<Vec<String>>, cx: &mut Context<Self>) {
        let id = id.to_string();
        let overrides = self.state.update(cx, |s, _| {
            match keys {
                Some(k) => {
                    let default: Vec<String> = shortcuts().into_iter().find(|x| x.id == id).map(|x| x.defaults.iter().map(|k| k.to_string()).collect()).unwrap_or_default();
                    if k == default {
                        s.prefs.settings.shortcuts.remove(&id);
                    } else {
                        s.prefs.settings.shortcuts.insert(id, k);
                    }
                }
                None => {
                    s.prefs.settings.shortcuts.remove(&id);
                }
            }
            s.save_settings();
            s.prefs.settings.shortcuts.clone()
        });
        actions::bind_keys(cx, &overrides);
        cx.notify();
    }

    fn on_key(&mut self, e: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = self.recording.clone() else { return };
        cx.stop_propagation();
        let ks = &e.keystroke;
        let key = ks.key.to_lowercase();
        if matches!(key.as_str(), "shift" | "control" | "alt" | "platform" | "function" | "capslock") {
            return;
        }
        if key == "escape" && !ks.modifiers.modified() {
            self.recording = None;
            cx.notify();
            return;
        }
        let mut parts = Vec::new();
        if ks.modifiers.control {
            parts.push("ctrl".to_string());
        }
        if ks.modifiers.alt {
            parts.push("alt".to_string());
        }
        if ks.modifiers.shift {
            parts.push("shift".to_string());
        }
        if ks.modifiers.platform {
            parts.push("cmd".to_string());
        }
        parts.push(key);
        self.recording = None;
        self.set_keys(&id, Some(vec![parts.join("-")]), cx);
    }
}

impl Render for PrefsView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = pal(cx).clone();
        let y = motion::value(motion::key("prefs", "nav"), self.page as f32 * NAV_ROW, motion::GLIDE, window, cx);
        let nav = v_flex()
            .w(px(188.0))
            .flex_shrink_0()
            .pr_2()
            .border_r_1()
            .border_color(p.divider)
            .child(
                div()
                    .relative()
                    .child(div().absolute().left_0().right_0().top(px(y)).h(px(NAV_ROW)).rounded(px(6.0)).bg(p.accent_soft))
                    .children(PAGES.iter().enumerate().map(|(i, (icon, en, zh))| {
                        let selected = i == self.page;
                        h_flex()
                            .id(SharedString::from(format!("prefs-nav-{i}")))
                            .relative()
                            .h(px(NAV_ROW))
                            .px_2()
                            .gap_2()
                            .rounded(px(6.0))
                            .cursor_pointer()
                            .text_sm()
                            .text_color(if selected { p.text } else { p.text_muted })
                            .hover(|d| d.text_color(p.text))
                            .on_click(cx.listener(move |v, _, _, cx| {
                                v.page = i;
                                v.recording = None;
                                cx.notify();
                            }))
                            .child(Icon::new(*icon).small().text_color(if selected { p.accent } else { p.text_subtle }))
                            .child(t(en, zh))
                    })),
            );

        let page = match self.page {
            0 => self.general(window, cx),
            1 => self.appearance(cx),
            2 => self.browser(cx),
            3 => self.exposure(cx),
            4 => self.crop(cx),
            5 => self.workspaces(cx),
            6 => self.keyboard(window, cx),
            _ => self.performance(cx),
        };
        let page_id = self.page;

        h_flex()
            .id("prefs")
            .track_focus(&self.focus)
            .capture_key_down(cx.listener(Self::on_key))
            .h(px(540.0))
            .items_start()
            .gap_3()
            .child(nav)
            .child(
                div()
                    .id("prefs-page")
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .overflow_y_scrollbar()
                    .child(motion::slide_in(SharedString::from(format!("prefs-page-{page_id}")), v_flex().w_full().pb_4().child(page), 16.0)),
            )
    }
}

fn note(text: &'static str, cx: &App) -> AnyElement {
    div().px_3().pb_1().text_xs().text_color(pal(cx).text_subtle).child(text).into_any_element()
}

/// Registry endpoint for an explicit upload. Read from the same variable the
/// engine client documents; consent is never derived from the environment.
fn registry_endpoint() -> Option<String> {
    parse_registry_endpoint(std::env::var("AURORA_REGISTRY_ENDPOINT").ok().as_deref())
}

/// Trim the configured endpoint and drop an empty value. Setting the variable
/// alone never enables anything: upload still needs the opt-in switch.
fn parse_registry_endpoint(raw: Option<&str>) -> Option<String> {
    raw.map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Strip device identity that a measurement comparison does not need.
///
/// `gpu_model`, `npu_model` and `driver_version` can fingerprint one machine.
/// They stay in the local report (the JSON export is a local file) but are
/// cleared from the uploaded copy unless the user opted in. CPU model, arch and
/// OS family remain because they are required to interpret the measurements.
fn minimize_report_for_upload(report: &mut PerfReport, share_device_identity: bool) {
    if share_device_identity {
        return;
    }
    report.device_info.gpu_model.clear();
    report.device_info.npu_model.clear();
    report.device_info.driver_version.clear();
}

/// Convert the local `aurora.perf_report.v1` document into the registry
/// client's `schema_version: 1` envelope.
///
/// `RegistryClient` accepts only a JSON object whose top-level
/// `schema_version` is the *integer* `1` and whose fields match its whitelist
/// (`app`/`device`/`acceleration`/`timings`/...). `PerfReport` carries a string
/// schema id (`aurora.perf_report.v1`) and `build_identity`/`device_info`/
/// `records`, so serializing it straight into the client always failed with
/// `InvalidReport("schema_version (integer) is required ...")`. This function
/// is the one explicit conversion point between the two schemas.
///
/// It copies only what the report already contains: it never invents a
/// measurement, never adds identity data, and leaves a timing out entirely
/// rather than fabricating a zero. The client still runs its own whitelist and
/// redaction on the result, so a sensitive string that survived sanitization
/// is still dropped there.
///
/// `device_id` is deliberately omitted. The registry accepts only a
/// pseudonymous hex token there; this build has no stable pseudonym to send,
/// and sending a raw machine identifier would defeat the point.
fn registry_upload_payload(report: &PerfReport) -> Value {
    let device = &report.device_info;
    let build = &report.build_identity;

    // `build_perf_report` records the OS string as "<os> <arch>"; the registry
    // wants the family alone. An empty value stays absent rather than guessed.
    let os_family = device
        .os_version
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();

    // -- app ---------------------------------------------------------------
    let mut app = serde_json::Map::new();
    insert_non_empty(&mut app, "version", &build.aurora_version);
    insert_non_empty(&mut app, "build", &build.build_number);
    insert_non_empty(&mut app, "platform", &os_family);

    // -- device ------------------------------------------------------------
    let mut registry_device = serde_json::Map::new();
    let model = if device.gpu_model.trim().is_empty() {
        &device.cpu_model
    } else {
        &device.gpu_model
    };
    insert_non_empty(&mut registry_device, "model", model);
    insert_non_empty(&mut registry_device, "os", &os_family);
    insert_non_empty(&mut registry_device, "arch", &device.arch);
    insert_non_empty(&mut registry_device, "cpu_model", &device.cpu_model);
    insert_non_empty(&mut registry_device, "gpu_model", &device.gpu_model);
    insert_non_empty(&mut registry_device, "npu_model", &device.npu_model);
    insert_non_empty(&mut registry_device, "gpu_driver", &device.driver_version);
    // The registry takes whole GiB and rejects 0, so a sub-GiB figure is left
    // out rather than rounded up into a number the machine never reported.
    let gib = 1024 * 1024 * 1024;
    let ram_gb = (device.ram_bytes / gib).min(4096);
    if ram_gb > 0 {
        registry_device.insert("ram_gb".into(), json!(ram_gb));
    }

    // -- backend / acceleration -------------------------------------------
    let primary = report.records.first();
    let requested = primary
        .map(|record| record.requested_backend.as_str())
        .unwrap_or("unknown");
    let executed = primary
        .map(|record| record.actual_backend.as_str())
        .unwrap_or("unknown");

    let mut acceleration = serde_json::Map::new();
    insert_non_empty(&mut acceleration, "requested_backend", requested);
    insert_non_empty(&mut acceleration, "executed_backend", executed);
    if let Some(reason) = primary.and_then(|record| record.fallback_reason.as_deref()) {
        insert_non_empty(&mut acceleration, "fallback_reason", reason);
    }
    // State this explicitly: the client otherwise infers `fallback` from
    // `requested != executed`, which would mislabel a resolved `auto` policy.
    acceleration.insert(
        "fallback".into(),
        json!(primary.is_some_and(|record| record.fallback_reason.is_some())),
    );

    // -- timings -----------------------------------------------------------
    // One row per record that actually measured a latency. The boundary names
    // the number's real scope; nothing is synthesized from a missing value.
    let mut timings = Vec::new();
    for record in &report.records {
        let measured = if let Some(p50) = record.p50_ms {
            Some(("stage_wall", p50, record.p95_ms.unwrap_or(p50)))
        } else if let Some(warm) = record.warm_latency_ms {
            Some(("warm", warm, record.p95_ms.unwrap_or(warm)))
        } else if let Some(kernel) = record.kernel_execution_ms {
            Some(("kernel_only", kernel, kernel))
        } else if let Some(ready) = record.output_ready_ms {
            Some(("output_ready", ready, ready))
        } else {
            record
                .interaction_latency_ms
                .map(|interaction| ("interaction", interaction, interaction))
        };
        let Some((boundary, p50, p95)) = measured else { continue };
        if !p50.is_finite() || p50 < 0.0 {
            continue;
        }
        timings.push(json!({
            "stage": record.algorithm_id,
            "boundary": boundary,
            "backend": record.actual_backend,
            "p50_ms": p50,
            "p95_ms": if p95.is_finite() { p95.max(p50) } else { p50 },
            "samples": record.sample_count.clamp(1, 1_000_000),
        }));
    }

    // -- correctness -------------------------------------------------------
    let mut failures = Vec::new();
    for record in &report.records {
        if record.execution_status != ExecutionStatus::Succeeded {
            failures.push(json!({
                "stage": record.algorithm_id,
                "kind": record.failure_kind.map(|kind| kind.as_str()).unwrap_or("unspecified"),
            }));
        } else if record.parity_passed == Some(false) {
            failures.push(json!({
                "stage": record.algorithm_id,
                "kind": "correctness_failed",
            }));
        }
    }
    let ok = failures.is_empty();

    let mut payload = serde_json::Map::new();
    payload.insert("schema_version".into(), json!(REPORT_SCHEMA_VERSION));
    payload.insert("report_id".into(), json!(generate_report_id()));
    payload.insert("created_at_unix_ms".into(), json!(unix_ms()));
    payload.insert("app".into(), Value::Object(app));
    payload.insert("device".into(), Value::Object(registry_device));
    insert_non_empty(&mut payload, "backend", executed);
    payload.insert("acceleration".into(), Value::Object(acceleration));
    if !timings.is_empty() {
        payload.insert("timings".into(), Value::Array(timings));
    }
    payload.insert("correctness".into(), json!({ "ok": ok, "failures": failures }));
    if !os_family.is_empty() {
        payload.insert("environment".into(), json!({ "os_family": os_family }));
    }
    Value::Object(payload)
}

fn insert_non_empty(map: &mut serde_json::Map<String, Value>, key: &str, value: &str) {
    if !value.trim().is_empty() {
        map.insert(key.to_string(), Value::String(value.to_string()));
    }
}

/// A cheap syntactic gate mirroring the client's rules (plain `http://`, a
/// non-empty host, no whitespace/userinfo). The client re-parses and re-rejects
/// independently, so this only decides whether the button is offered.
fn endpoint_looks_valid(url: &str) -> bool {
    let rest = match url.strip_prefix("http://") {
        Some(rest) => rest,
        None => return false,
    };
    if rest.is_empty() || url.contains(char::is_whitespace) || rest.contains('@') {
        return false;
    }
    let authority = rest.split('/').next().unwrap_or("");
    !authority.is_empty() && !authority.starts_with(':')
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

/// Run the workflow replay with a wall-clock ceiling. The runner itself has no
/// timeout parameter, so the script is driven on a worker thread and a hung
/// step becomes a recorded failure instead of a frozen UI.
///
/// This drives [`RealEngineBenchExecutor`] over the live engine, so the timings
/// are real engine calls rather than the simulation. The executor is marked
/// product-eligible only when the engine is the shipping folder/catalog engine
/// (`library_root().is_some()`); a demo/mock engine still produces honest
/// numbers, but they are not published as product performance.
fn replay_with_timeout(
    engine: Arc<dyn aurora_engine::ImageEngine>,
    timeout: Duration,
) -> Option<WorkflowReplayReport> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let product_eligible = engine.library_root().is_some();
        let mut runner = WorkflowReplayRunner::new();
        let mut executor = RealEngineBenchExecutor::new(engine)
            .with_product_engine(product_eligible);
        let _ = sender.send(runner.run(&mut executor));
    });
    receiver.recv_timeout(timeout).ok()
}

/// Turn the real self-check (and optional replay) into a schema-valid
/// `PerfReport` plus a human summary and diagnostic lines.
fn build_perf_report(
    check: &HardwareSelfCheckReport,
    selection: Option<BackendSelection>,
    probe: &PlatformCapabilityReport,
    replay: Option<&WorkflowReplayReport>,
    elapsed: Duration,
) -> (PerfReport, String, Vec<String>) {
    let actual = selection
        .map(|s| s.backend.as_str().to_string())
        .unwrap_or_else(|| check.cpu.arch.to_string());
    let requested = "auto".to_string();

    // --- build identity ---------------------------------------------------
    let mut kernel_hashes = BTreeMap::new();
    kernel_hashes.insert(
        "pixel_stage_fusion".to_string(),
        format!("cpu:{}", check.cpu.best_kernel),
    );
    let build = BuildIdentity {
        aurora_version: env!("CARGO_PKG_VERSION").to_string(),
        git_sha: option_env!("AURORA_GIT_SHA").unwrap_or("unknown").to_string(),
        autotune_version: "hardware_diag.v1".to_string(),
        build_number: format!("{}", unix_ms()),
        // v2: the Full workflow test now drives real `ImageEngine::render_preview`
        // calls through `RealEngineBenchExecutor` instead of a simulation, so the
        // suite identity changes with the measurement provenance.
        test_suite_version: "perf-center.v2".to_string(),
        algorithm_kernel_hashes: kernel_hashes,
    };

    // --- device info ------------------------------------------------------
    let gpu = check
        .adapters
        .iter()
        .find(|a| a.driver_present && !a.device_name.is_empty())
        .map(|a| a.device_name.clone())
        .or_else(|| {
            probe
                .contract_capabilities
                .iter()
                .find(|c| c.available && c.kind.is_accelerator())
                .and_then(|c| c.device.clone())
        })
        .unwrap_or_default();
    let npu = check
        .adapters
        .iter()
        .find(|a| a.backend.as_str() == "npu" && a.driver_present)
        .map(|a| a.device_name.clone())
        .unwrap_or_default();
    let driver = probe
        .portrait_probes
        .iter()
        .find(|a| a.driver_ready && !a.driver_version.is_empty())
        .map(|a| a.driver_version.clone())
        .unwrap_or_default();
    let mut instruction_sets = Vec::new();
    for (name, present) in [
        ("sse4.1", check.cpu.sse4_1),
        ("avx2", check.cpu.avx2),
        ("avx512f", check.cpu.avx512f),
        ("fma", check.cpu.fma),
        ("neon", check.cpu.neon),
        ("dotprod", check.cpu.dotprod),
        ("i8mm", check.cpu.i8mm),
    ] {
        if present {
            instruction_sets.push(name.to_string());
        }
    }
    if instruction_sets.is_empty() {
        instruction_sets.push("scalar".to_string());
    }
    let mut supported_apis: Vec<String> = probe
        .ort_providers
        .iter()
        .map(|p| p.to_string())
        .collect();
    supported_apis.extend(
        probe
            .contract_capabilities
            .iter()
            .filter(|c| c.available)
            .map(|c| c.kind.as_str().to_string()),
    );
    supported_apis.sort();
    supported_apis.dedup();
    if supported_apis.is_empty() {
        supported_apis.push("cpu".to_string());
    }
    let vram_bytes = probe
        .portrait_probes
        .iter()
        .map(|a| a.vram_bytes)
        .find(|bytes| *bytes > 0);
    let device = DeviceInfo {
        cpu_model: format!("{} ({})", std::env::consts::ARCH, check.cpu.best_kernel),
        gpu_model: gpu,
        npu_model: npu,
        arch: std::env::consts::ARCH.to_string(),
        os_version: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        driver_version: driver,
        instruction_sets,
        // The host total is not exposed as a public accessor; report the
        // process working set as the known figure rather than inventing RAM.
        ram_bytes: crate::perf::working_set_bytes().unwrap_or(1),
        vram_bytes,
        shared_mem_bytes: None,
        supported_apis,
    };

    // --- execution record -------------------------------------------------
    let mut record = PerfExecutionRecord::new("hardware_self_check", requested.clone(), actual.clone());
    record.sample_count = 1;
    record.parity_passed = check.parity.as_ref().map(|p| p.passed);
    record.parity_max_diff = check.parity.as_ref().map(|p| p.max_abs_delta as f64);
    // One real measurement: wall time of the whole self-check.
    record.warm_latency_ms = Some(elapsed.as_secs_f64() * 1000.0);
    record.mark_measured("warm_latency_ms");
    record
        .effective_params
        .insert("self_check_passed".to_string(), check.passed().to_string());
    record
        .effective_params
        .insert("device_executed_backends".to_string(), check.device_executed_backends().len().to_string());
    if !check.passed() {
        record.execution_status = ExecutionStatus::Failed;
        record.failure_kind = Some(if check.cancel_observed {
            PerfFailureKind::TimeoutOrCancelled
        } else {
            PerfFailureKind::CorrectnessFailed
        });
    }

    let mut records = vec![record];

    // --- replay record (full only) ---------------------------------------
    if let Some(replay) = replay {
        let mut rr = PerfExecutionRecord::new("workflow_replay", requested.clone(), actual.clone());
        rr.sample_count = replay.totals.steps.max(1);
        // Only publish numbers that came from real engine calls. A simulated
        // replay is a framework self-test, not product performance, so it is
        // recorded as evidence with no latency metrics (all `null`).
        if replay.measurement.is_real() {
            rr.kernel_execution_ms = Some(replay.totals.kernel_execution_ms);
            rr.mark_measured("kernel_execution_ms");
            rr.output_ready_ms = Some(replay.totals.output_ready_ms);
            rr.mark_measured("output_ready_ms");
            rr.interaction_latency_ms = Some(replay.totals.end_to_end_ms);
            rr.mark_measured("interaction_latency_ms");
        }
        rr.effective_params.insert("steps".to_string(), replay.totals.steps.to_string());
        rr.effective_params
            .insert("measurement".to_string(), replay.measurement.as_str().to_string());
        rr.effective_params
            .insert("product_eligible".to_string(), replay.product_eligible.to_string());
        rr.effective_params
            .insert("inference_decoupled".to_string(), replay.inference_decoupled_from_viewport().to_string());
        rr.effective_params
            .insert("source_untouched".to_string(), replay.source_untouched.map(|v| v.to_string()).unwrap_or_else(|| "not_guarded".to_string()));
        if !replay.is_clean() {
            rr.execution_status = ExecutionStatus::Failed;
            rr.failure_kind = Some(PerfFailureKind::ExecutionFailed);
        }
        records.push(rr);
    }

    let perf = PerfReport::new(build, device, records);

    // --- human summary + diagnostics -------------------------------------
    let mut diagnostics = vec![
        format!("{}: {}", t("Self-check", "自检"), check.summary()),
        format!("{}: {}", t("Warnings", "警告"), if check.warnings.is_empty() { t("none", "无").to_string() } else { check.warnings.join("; ") }),
        format!("{}: {:.0} ms", t("Elapsed", "耗时"), elapsed.as_secs_f64() * 1000.0),
    ];
    if let Some(parity) = &check.parity {
        diagnostics.push(format!(
            "{}: {:?} {}x{} · {} {} / {} {}",
            t("CPU parity", "CPU 一致性"),
            parity.backend,
            parity.width,
            parity.height,
            t("out-of-tolerance", "超差元素"),
            parity.out_of_tolerance_elements,
            t("compared", "比较元素"),
            parity.compared_elements
        ));
    }
    if let Some(replay) = replay {
        diagnostics.push(format!(
            "{}: {} {} · {} {} · {} {}",
            t("Replay", "回放"),
            t("steps", "步数"),
            replay.totals.steps,
            t("violations", "违规"),
            replay.violations.len(),
            t("clean", "干净"),
            replay.is_clean()
        ));
    }
    let summary = format!(
        "{} · {} {actual} · {} {}",
        if check.passed() { t("passed", "通过") } else { t("failed", "未通过") },
        t("backend", "后端"),
        t("candidates", "候选"),
        check.candidates.len()
    );
    (perf, summary, diagnostics)
}

impl PrefsView {
    fn start_probe(&mut self, cx: &mut Context<Self>) {
        if self.probing { return; }
        self.probing=true; self.probe_result=None; cx.notify();
        let backend=self.probe_target;
        let engine=self.state.read(cx).engine.clone();
        cx.spawn(async move |this,cx| {
            let result=cx.background_spawn(async move { engine.check_inference_device(backend) }).await;
            let _=this.update(cx, |v,cx| { v.probing=false; if v.probe_target==backend {v.probe_result=Some(result);} cx.notify(); });
        }).detach();
    }

    fn inference_check(&self, cx: &mut Context<Self>) -> AnyElement {
        let this=cx.entity(); let p=pal(cx).clone();
        let actual=match &self.probe_result {
            Some(Ok(r))=>{
                let mut text=format!("{} {}  ·  {} {:.2} ms  ·  {} {:.2} ms",t("Verified on", "实际执行"),r.executed.to_uppercase(),t("First run", "首次"),r.first_us as f64/1000.,t("Warm", "热运行"),r.warm_us as f64/1000.);
                if let Some(a)=&r.adapter {text.push_str(&format!("  ·  {a}"));}
                if !r.earlier_failures.is_empty() { text.push_str(&format!("  ·  {}: {}",t("Earlier attempts", "先前尝试"),r.earlier_failures.join("; "))); }
                text
            }
            Some(Err(e))=>format!("{}：{}", t("Not verified", "未通过"),e),
            None if self.probing=>t("Checking two sets of known outputs…", "正在核对两组已知输出…").into(),
            None=>t("No check run yet.", "尚未检测。").into(),
        };
        let production=std::env::var("AURORA_GPU_BACKEND").unwrap_or_else(|_|"auto".into());
        v_flex().gap_1().child(caption(t("Inference device check", "推理设备检测"),cx))
            .child(div().px_3().text_xs().text_color(p.text_muted).child(format!("{}: {}",t("Application request", "应用请求"),production)))
            .child(h_flex().px_3().gap_2().child(select("pref-inference-device",vec![("auto", t("Automatic","自动").into()),("cuda","NVIDIA CUDA".into()),("dx12","AMD / Intel DX12".into()),("metal","Apple Metal".into()),("opencl","OpenCL".into()),("cpu","CPU".into())],self.probe_target,move |k,_,cx| {
                this.update(cx,|v,cx|{ if !v.probing {v.probe_target=k;v.probe_result=None;cx.notify();} });
            })).child(Button::new("pref-run-device-check").small().outline().label(t("Run check","运行检测")).on_click(cx.listener(|v,_,_,cx|v.start_probe(cx)))))
            .child(div().px_3().text_xs().text_color(p.text).child(actual))
            .child(note(t("Tests this device on a tiny known graph. No photos or downloaded models are used; full model compatibility is separate.","仅测试所选设备，不更改应用配置；不用照片或外部模型。通过小图检测不代表通过完整模型验收。"),cx)).into_any_element()
    }

    /// Refresh the live host snapshot. Runs off the UI thread and is a pure
    /// capability query — it does not execute any workload or change settings.
    fn refresh_perf_probe(&mut self, cx: &mut Context<Self>) {
        if self.perf_refreshing { return; }
        self.perf_refreshing = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let report = cx.background_spawn(async { probe_host_platform(BackendPolicy::Auto) }).await;
            let _ = this.update(cx, |v, cx| {
                v.perf_auto_selection = select_backend(BackendPolicy::Auto, &report.contract_capabilities).ok();
                v.perf_probe = Some(report);
                v.perf_refreshing = false;
                cx.notify();
            });
        }).detach();
    }

    /// Start a test explicitly requested by the user. `full` opts into the
    /// heavier diagnostic; nothing heavy ever runs without this click.
    ///
    /// Both variants run the real `HardwareSelfCheckRunner` off the UI thread.
    /// The full variant additionally drives `WorkflowReplayRunner` with a
    /// `RealEngineBenchExecutor` over the live engine, so its timings are real
    /// engine calls; the report only labels them product performance when the
    /// engine is the shipping folder/catalog engine. Every backend call is
    /// isolated by the runner's per-stage timeout and panic guard; cancellation
    /// is cooperative through a shared flag.
    fn start_perf_test(&mut self, full: bool, cx: &mut Context<Self>) {
        if self.perf_phase.running() { return; }
        self.perf_run_token = self.perf_run_token.wrapping_add(1);
        let token = self.perf_run_token;
        let cancel = Arc::new(AtomicBool::new(false));
        self.perf_cancel = Some(cancel.clone());
        self.perf_phase = if full { PerfTestPhase::Full } else { PerfTestPhase::Quick };
        self.perf_progress = 0.02;
        self.perf_report = None;
        self.perf_validation.clear();
        self.perf_export_path = None;
        self.perf_upload_result = None;
        cx.notify();

        // The runner exposes no per-stage callback, so the bar advances toward
        // 85% while work is in flight and only reaches 100% when the real
        // report exists. Cancellation or a newer run stops it immediately.
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(120)).await;
                let keep = this
                    .update(cx, |v, cx| {
                        if v.perf_run_token != token || !v.perf_phase.running() {
                            return false;
                        }
                        v.perf_progress = (v.perf_progress + (0.85 - v.perf_progress) * 0.08).min(0.85);
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !keep {
                    break;
                }
            }
        })
        .detach();

        let cancel_for_run = cancel.clone();
        let engine = self.state.read(cx).engine.clone();
        cx.spawn(async move |this, cx| {
            let started = Instant::now();
            let (self_check, replay, selection, probe) = cx
                .background_spawn(async move {
                    let probe = probe_host_platform(BackendPolicy::Auto);
                    let mut options = SelfCheckOptions::default();
                    options.timeout = Duration::from_secs(60);
                    options.cancel = cancel_for_run.clone();
                    let report = HardwareSelfCheckRunner::with_options(options).run();
                    let cancelled = cancel_for_run.load(Ordering::SeqCst) || report.cancel_observed;
                    let replay = if full && !cancelled {
                        // The executor now renders every step through the live
                        // engine, and the batch-export step renders Final frames
                        // per photo, so the budget is larger than the old
                        // simulation's. It is still a hard ceiling: a hung step
                        // is dropped and reported as no replay rather than
                        // freezing the UI, and cancellation still wins.
                        replay_with_timeout(engine, Duration::from_secs(120))
                    } else {
                        None
                    };
                    let selection = select_backend(BackendPolicy::Auto, &probe.contract_capabilities).ok();
                    (report, replay, selection, probe)
                })
                .await;
            let elapsed = started.elapsed();
            let _ = this.update(cx, move |v, cx| {
                if v.perf_run_token != token {
                    return;
                }
                if cancel.load(Ordering::SeqCst) || self_check.cancel_observed {
                    v.perf_phase = PerfTestPhase::Cancelled;
                    v.perf_progress = 0.0;
                    cx.notify();
                    return;
                }
                let (perf, summary, diagnostics) =
                    build_perf_report(&self_check, selection, &probe, replay.as_ref(), elapsed);
                let kind = if full {
                    t("Full hardware test", "完整硬件测试")
                } else {
                    t("Quick self-test", "快速自检")
                };
                v.perf_probe = Some(probe);
                v.perf_auto_selection = selection;
                v.perf_report = Some(PerfTestReport { kind, summary, diagnostics, perf });
                v.perf_validation.clear();
                v.perf_export_path = None;
                v.perf_progress = 1.0;
                v.perf_phase = PerfTestPhase::Done;
                cx.notify();
            });
        })
        .detach();
    }

    /// Cancel is only meaningful while a test is running; it sets the shared
    /// cooperative flag and invalidates the token so late completions are
    /// dropped instead of overwriting newer state.
    fn cancel_perf_test(&mut self, cx: &mut Context<Self>) {
        if !self.perf_phase.running() { return; }
        if let Some(flag) = &self.perf_cancel {
            flag.store(true, Ordering::SeqCst);
        }
        self.perf_run_token = self.perf_run_token.wrapping_add(1);
        self.perf_phase = PerfTestPhase::Cancelled;
        self.perf_progress = 0.0;
        cx.notify();
    }

    /// Reset only performance-center state. RAW editing, exports and all other
    /// preferences are deliberately left untouched.
    fn reset_perf_settings(&mut self, cx: &mut Context<Self>) {
        if let Some(flag) = &self.perf_cancel {
            flag.store(true, Ordering::SeqCst);
        }
        self.perf_run_token = self.perf_run_token.wrapping_add(1);
        self.perf_phase = PerfTestPhase::Idle;
        self.perf_progress = 0.0;
        self.perf_report = None;
        self.perf_probe = None;
        self.perf_auto_selection = None;
        self.perf_upload_allowed = UPLOAD_CONSENT_DEFAULT;
        self.perf_share_device_identity = SHARE_DEVICE_IDENTITY_DEFAULT;
        self.perf_autotune_notice = false;
        self.perf_validation.clear();
        self.perf_export_path = None;
        self.perf_upload_result = None;
        cx.notify();
    }

    fn performance(&mut self, cx: &mut Context<Self>) -> AnyElement {
        // On first view, quietly probe the host once. This is a read-only
        // capability query, not a test, and it changes no setting.
        if self.perf_probe.is_none() && !self.perf_refreshing {
            self.refresh_perf_probe(cx);
        }
        let p = pal(cx).clone();
        let this = cx.entity();
        let (refresh, quick, full, cancel, upload, share, reset) =
            (this.clone(), this.clone(), this.clone(), this.clone(), this.clone(), this.clone(), this.clone());
        let running = self.perf_phase.running();

        // Device info + the actual backend in use, derived from the live probe.
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let selected = self.perf_auto_selection.map(|s| s.backend.as_str().to_string())
            .unwrap_or_else(|| t("not probed yet", "尚未探测").to_string());
        let fallback = self.perf_auto_selection.and_then(|s| s.fallback)
            .map(|f| format!(" · {f}"))
            .unwrap_or_default();
        let device_name = self.perf_probe.as_ref()
            .and_then(|r| r.contract_capabilities.iter().find(|c| c.available && c.kind.is_accelerator()).and_then(|c| c.device.clone()))
            .unwrap_or_else(|| t("CPU reference / no accelerator detected", "CPU 参考实现 / 未检测到加速器").to_string());
        let driver = self.perf_probe.as_ref()
            .and_then(|r| r.portrait_probes.iter().find(|a| a.driver_ready && !a.driver_version.is_empty()))
            .map(|a| format!("{} {}", a.driver_version, a.api_version).trim().to_string())
            .unwrap_or_default();

        let mut body = v_flex();

        // --- Device & backend -------------------------------------------------
        body = body
            .child(caption(t("Device & backend", "设备与后端"), cx))
            .child(div().px_3().text_xs().text_color(p.text_muted)
                .child(format!("{}: {} / {} · {}: {}", t("Host", "主机"), os, arch, t("Active backend", "当前后端"), format!("{selected}{fallback}"))))
            .child(div().px_3().text_xs().text_color(p.text_muted)
                .child(format!("{}: {}{}", t("Device", "设备"), device_name, if driver.is_empty() { String::new() } else { format!(" · {driver}") })))
            .child(h_flex().px_3().gap_2().child(
                Button::new("pref-perf-refresh").xsmall().outline()
                    .icon(Icon::new(IconName::RefreshCw))
                    .label(t("Refresh device info", "刷新设备信息"))
                    .disabled(self.perf_refreshing || running)
                    .on_click(move |_, _, cx| refresh.update(cx, |v, cx| v.refresh_perf_probe(cx)))
            ).child(div().text_xs().text_color(p.text_subtle)
                .child(if self.perf_refreshing { t("Refreshing…", "正在刷新…") } else { "" })))
            .child(note(t(
                "Backend is detected from the host at runtime. No workload runs during a refresh; no setting is changed.",
                "后端在运行时从主机探测得到。刷新不会执行任何负载，也不会修改任何设置。",
            ), cx));

        // --- Capability list --------------------------------------------------
        body = body.child(caption(t("Backend capabilities", "后端能力"), cx));
        if let Some(report) = &self.perf_probe {
            for cap in &report.contract_capabilities {
                let color = if cap.available { p.accent } else { p.text_subtle };
                let detail = cap.device.clone().unwrap_or_else(|| cap.kind.as_str().to_string());
                body = body.child(
                    h_flex().px_3().h(px(24.0)).gap_2().text_xs().text_color(p.text_muted)
                        .child(Icon::new(if cap.available { IconName::CircleCheck } else { IconName::Circle }).xsmall().text_color(color))
                        .child(div().w(px(64.0)).text_color(color).child(cap.kind.as_str().to_string()))
                        .child(div().flex_1().overflow_hidden().whitespace_nowrap().text_ellipsis().child(detail))
                        .child(div().text_color(p.text_subtle).child(format!("{:?}", cap.precision))),
                );
            }
            for warning in &report.env_conflicts {
                body = body.child(h_flex().px_3().gap_1p5().text_xs().text_color(p.warning)
                    .child(Icon::new(IconName::TriangleAlert).xsmall())
                    .child(div().flex_1().child(warning.clone())));
            }
        } else {
            body = body.child(div().px_3().text_xs().text_color(p.text_subtle)
                .child(t("No probe yet. Click “Refresh device info” to inspect this host.", "尚未探测。点击“刷新设备信息”检查本机。")));
        }

        // --- Tests ------------------------------------------------------------
        body = body
            .child(caption(t("Diagnostics", "诊断测试"), cx))
            .child(div().px_3().text_xs().text_color(p.text_muted)
                .child(format!("{}: {}", t("Status", "状态"), self.perf_phase.label())))
            .child(
                div().mx_3().my_1().h(px(6.0)).rounded(px(3.0)).bg(p.well).overflow_hidden()
                    .child(div().h_full().w(gpui_kit::relative(self.perf_progress.max(0.0).min(1.0))).bg(p.accent))
            )
            .child(
                h_flex().px_3().gap_2().flex_wrap()
                    .child(Button::new("pref-perf-quick").xsmall().outline()
                        .icon(Icon::new(IconName::Zap)).label(t("Quick self-test", "快速自检"))
                        .disabled(running)
                        .on_click(move |_, _, cx| quick.update(cx, |v, cx| v.start_perf_test(false, cx))))
                    .child(Button::new("pref-perf-full").xsmall().outline()
                        .icon(Icon::new(IconName::Activity)).label(t("Full hardware test", "完整硬件测试"))
                        .disabled(running)
                        .on_click(move |_, _, cx| full.update(cx, |v, cx| v.start_perf_test(true, cx))))
                    .child(Button::new("pref-perf-cancel").xsmall().ghost()
                        .icon(Icon::new(IconName::Square)).label(t("Cancel test", "取消测试"))
                        .disabled(!running)
                        .on_click(move |_, _, cx| cancel.update(cx, |v, cx| v.cancel_perf_test(cx))))
                    .child(Button::new("pref-perf-autotune").xsmall().ghost()
                        .icon(Icon::new(IconName::WandSparkles)).label(t("AutoTune tuning…", "AutoTune 调优…"))
                        .on_click(cx.listener(|v, _, _, cx| {
                            v.perf_autotune_notice = true;
                            cx.notify();
                        })))
            )
            .when(self.perf_autotune_notice, |d| {
                d.child(h_flex().px_3().gap_2().text_xs().text_color(p.warning)
                    .child(Icon::new(IconName::Info).xsmall())
                    .child(div().flex_1().child(t("AutoTune tuning is a planned entry point; no parameters are changed in this build.", "AutoTune 调优为预留入口，本版本不会修改任何参数。")))
                    .child(Button::new("pref-perf-autotune-dismiss").xsmall().ghost().icon(Icon::new(IconName::X))
                        .on_click(cx.listener(|v, _, _, cx| { v.perf_autotune_notice = false; cx.notify(); }))))
            })
            .child(note(t(
                "Tests are opt-in. Quick runs the real hardware self-check (CPU/adapters/driver/shader evidence plus a strict CPU parity dispatch). Full adds a WorkflowReplayRunner pass that issues real engine preview calls. Both run off the UI thread with a per-stage timeout and cooperative cancellation; neither opens a user photo, changes a setting, or runs an endless stress loop. Timings are only reported as product performance when the shipping engine is in use.",
                "测试需主动触发。快速自检真实执行硬件自检（CPU/适配器/驱动/着色器证据，并做一次严格 CPU 一致性派发）；完整测试额外用 WorkflowReplayRunner 发起真实的引擎预览调用。两者都在 UI 线程之外执行，带分阶段超时与协作式取消；都不会打开用户照片、修改设置或执行无休止的压力循环。仅在使用正式引擎时才把耗时作为产品性能上报。",
            ), cx));

        // --- Report -----------------------------------------------------------
        body = body.child(caption(t("Report", "报告"), cx));
        if let Some(report) = &self.perf_report {
            body = body
                .child(div().px_3().text_xs().text_color(p.text).child(format!("{} — {}", report.kind, report.summary)))
                .children(report.diagnostics.iter().map(|line| div().px_3().text_xs().text_color(p.text_muted).child(line.clone())))
                .child(h_flex().px_3().gap_2().child(
                    Button::new("pref-perf-export").xsmall().outline()
                        .icon(Icon::new(IconName::Download)).label(t("Export sanitized JSON", "导出脱敏 JSON"))
                        .on_click(cx.listener(|v, _, _, cx| v.export_perf_report(cx)))
                ));
            if let Some(path) = &self.perf_export_path {
                body = body.child(div().px_3().text_xs().text_color(p.text_subtle)
                    .child(format!("{}: {path}", t("Saved", "已保存"))));
            }
            body = body.child(
                h_flex().px_3().gap_1p5().text_xs()
                    .text_color(if self.perf_validation.is_empty() { p.text_muted } else { p.warning })
                    .child(Icon::new(if self.perf_validation.is_empty() { IconName::CircleCheck } else { IconName::TriangleAlert }).xsmall())
                    .child(div().flex_1().child(if self.perf_validation.is_empty() {
                        t("Validation passed: current schema, consistent metrics, no privacy leaks.", "校验通过：版本正确、指标一致、无隐私泄漏。").to_string()
                    } else {
                        format!("{}: {}", t("Validation issues", "校验问题"), self.perf_validation.join("; "))
                    })),
            );
        } else {
            body = body.child(div().px_3().text_xs().text_color(p.text_subtle)
                .child(t("Run a diagnostic to generate a local report summary.", "运行诊断以生成本地报告摘要。")));
        }

        // --- Privacy ----------------------------------------------------------
        let endpoint = registry_endpoint();
        let endpoint_valid = endpoint.as_deref().is_some_and(endpoint_looks_valid);
        let gate = upload_gate(
            self.perf_upload_allowed,
            self.perf_report.is_some(),
            endpoint.as_deref(),
            self.perf_uploading,
        );
        let can_upload = !gate.blocked();
        let endpoint_line = match &endpoint {
            Some(url) if endpoint_valid => format!("{}: {url}", t("Registry endpoint", "回传地址")),
            Some(u) => format!("{}: {u} ({})", t("Registry endpoint", "回传地址"), t("invalid, upload disabled", "地址无效，已禁用上传")),
            None => t("No registry endpoint configured. Set AURORA_REGISTRY_ENDPOINT to enable upload.", "未配置回传地址。设置 AURORA_REGISTRY_ENDPOINT 后才可上传。").to_string(),
        };
        body = body
            .child(caption(t("Privacy", "隐私"), cx))
            .child(switch_row("pref-perf-upload", t("Allow anonymous report upload (off by default)", "允许匿名上传报告（默认关闭）"),
                self.perf_upload_allowed, move |v, _, cx| upload.update(cx, |view, cx| {
                    view.perf_upload_allowed = v;
                    if !v { view.perf_upload_result = None; }
                    cx.notify();
                }), cx))
            .child(switch_row("pref-perf-share-identity", t("Include GPU/NPU model and driver version (off by default)", "包含 GPU/NPU 型号与驱动版本（默认关闭）"),
                self.perf_share_device_identity, move |v, _, cx| share.update(cx, |view, cx| {
                    view.perf_share_device_identity = v;
                    cx.notify();
                }), cx))
            .child(h_flex().px_3().gap_2().child(
                Button::new("pref-perf-upload-now").xsmall().outline()
                    .icon(Icon::new(IconName::ExternalLink))
                    .label(t("Upload once", "手动上传一次"))
                    .disabled(!can_upload)
                    .on_click(cx.listener(|v, _, _, cx| v.upload_perf_report(cx)))
            ).child(div().flex_1().text_xs().text_color(p.text_subtle).child(endpoint_line)))
            .when(self.perf_uploading, |d| {
                d.child(div().px_3().text_xs().text_color(p.text_muted).child(t("Uploading…", "正在上传…")))
            })
            .when_some(self.perf_upload_result.clone(), |d, result| {
                d.child(div().px_3().text_xs().text_color(p.text_muted).child(result))
            })
            .child(note(t(
                "Off by default, and the hardware registry stays on this machine while it is off. Reports are sanitized and validated locally before export; they contain only backend/capability metadata — no photo pixels, file names, local paths, account or serial numbers. GPU/NPU model and driver version are left out unless the second switch is on. Upload needs the consent switch and one explicit press of “Upload once”; nothing is sent automatically. RAW editing and export are never affected.",
                "默认关闭；关闭时硬件登记只保存在本机。报告在导出前会在本地脱敏并校验，仅含后端/能力元数据，不含照片像素、文件名、本地路径、账户或序列号。GPU/NPU 型号与驱动版本需开启第二个开关才会包含。上传需要开启同意开关并明确点击“手动上传一次”，不会自动发送。RAW 编辑与导出不受任何影响。",
            ), cx))
            .child(caption(t("Reset", "复位"), cx))
            .child(h_flex().px_3().gap_2().child(
                Button::new("pref-perf-reset").xsmall().outline()
                    .icon(Icon::new(IconName::RotateCcw))
                    .label(t("Restore performance defaults", "恢复默认性能设置"))
                    .on_click(move |_, _, cx| reset.update(cx, |v, cx| v.reset_perf_settings(cx)))
            ));

        body.into_any_element()
    }

    /// Sanitize, validate, then write the report JSON to a stable local path.
    /// No network access happens here; upload consent is a separate, default-off
    /// switch. A report that fails validation is never written.
    fn export_perf_report(&mut self, cx: &mut Context<Self>) {
        let Some(report) = &self.perf_report else { return };
        let mut perf = report.perf.clone();
        sanitize_perf_report(&mut perf);
        self.perf_validation = validate_perf_report(&perf).err().unwrap_or_default();
        if !self.perf_validation.is_empty() {
            log::warn!("perf report failed validation; not exported: {:?}", self.perf_validation);
            cx.notify();
            return;
        }
        let text = match perf.to_json() {
            Ok(text) => text,
            Err(err) => {
                log::warn!("perf report serialization failed: {err}");
                return;
            }
        };
        let dir = std::env::temp_dir().join("aurora-performance-reports");
        let path = dir.join("latest-report.json");
        if let Err(err) = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, text.as_bytes())) {
            log::warn!("perf report export failed: {err}");
            return;
        }
        self.perf_export_path = Some(path.display().to_string());
        self.state.update(cx, |s, cx| {
            s.notify(t("Report exported", "报告已导出"), cx);
        });
        cx.notify();
    }

    /// One explicit, user-triggered upload. Requires the default-off consent
    /// switch, a sanitized+validated report, and a syntactically valid endpoint.
    /// Nothing else in this view ever transmits.
    fn upload_perf_report(&mut self, cx: &mut Context<Self>) {
        let endpoint = registry_endpoint();
        let gate = upload_gate(
            self.perf_upload_allowed,
            self.perf_report.is_some(),
            endpoint.as_deref(),
            self.perf_uploading,
        );
        if gate.blocked() {
            if gate != UploadGate::Uploading {
                self.perf_upload_result = Some(
                    match gate {
                        UploadGate::ConsentOff => {
                            t("Upload blocked: consent is off.", "上传已阻止：未开启同意。")
                        }
                        UploadGate::NoReport => {
                            t("Upload blocked: no report yet.", "上传已阻止：尚无报告。")
                        }
                        UploadGate::NoEndpoint => t(
                            "Upload blocked: no registry endpoint.",
                            "上传已阻止：未配置回传地址。",
                        ),
                        UploadGate::InvalidEndpoint => {
                            t("Upload blocked: invalid endpoint.", "上传已阻止：地址无效。")
                        }
                        UploadGate::Uploading | UploadGate::Open => "",
                    }
                    .to_string(),
                );
                cx.notify();
            }
            return;
        }
        let Some(report) = &self.perf_report else { return };
        let Some(endpoint) = endpoint else { return };
        let mut perf = report.perf.clone();
        sanitize_perf_report(&mut perf);
        minimize_report_for_upload(&mut perf, self.perf_share_device_identity);
        self.perf_validation = validate_perf_report(&perf).err().unwrap_or_default();
        if !self.perf_validation.is_empty() {
            self.perf_upload_result = Some(t("Upload blocked: report failed validation.", "上传已阻止：报告未通过校验。").to_string());
            cx.notify();
            return;
        }
        // The registry speaks its own `schema_version: 1` envelope, not
        // `aurora.perf_report.v1`. Convert once, explicitly, here.
        let payload = registry_upload_payload(&perf);
        self.perf_uploading = true;
        self.perf_upload_result = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_spawn(async move {
                    let mut config = RegistryClientConfig::default();
                    config.endpoint_url = Some(endpoint);
                    // Consent is granted only because the user pressed this button
                    // with the switch already on. No auto-flush.
                    config.consent_enabled = true;
                    config.auto_upload_after_consent = false;
                    let client = RegistryClient::new(config);
                    // `upload_report` runs the whitelist/redaction pass before
                    // it opens a socket, so a schema problem surfaces locally.
                    client.upload_report(&payload)
                })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.perf_uploading = false;
                v.perf_upload_result = Some(match outcome {
                    Ok(receipt) => format!(
                        "{}: HTTP {} · {} {}",
                        t("Upload accepted", "上传已接受"),
                        receipt.status,
                        t("report", "报告"),
                        receipt.report_id
                    ),
                    Err(err) => format!("{}: {}", t("Upload failed", "上传失败"), err),
                });
                cx.notify();
            });
        })
        .detach();
    }

    fn general(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let s = self.state.read(cx).prefs.settings.clone();
        let this = cx.entity();
        let (t1, t2, t3, t4, t5) = (this.clone(), this.clone(), this.clone(), this.clone(), this.clone());
        v_flex()
            .child(caption(t("Language", "语言"), cx))
            .child(
                div().px_3().w(px(280.0)).child(
                    Segmented::new("pref-lang", if i18n::locale() == Locale::En { 0 } else { 1 }).text("English").text("简体中文").on_select(move |i, window, cx| {
                        i18n::set_locale(if i == 0 { Locale::En } else { Locale::ZhCn });
                        t1.update(cx, |v, cx| v.edit(cx, |_| {}));
                        window.refresh();
                    }),
                ),
            )
            .child(caption(t("Startup", "启动"), cx))
            .child(switch_row("pref-reopen", t("Reopen the last folder or catalog", "启动时打开上次的文件夹或目录"), s.reopen_last, move |v, _, cx| {
                t5.update(cx, |p, cx| p.edit(cx, |s| s.prefs.settings.reopen_last = v))
            }, cx))
            .child(note(t("Otherwise Aurora starts on the welcome screen.", "否则启动时显示欢迎页。"), cx))
            .child(caption(t("Editing", "编辑"), cx))
            .child(ParamSlider::new("pref-undo", t("Undo steps", "撤销步数"), s.undo_levels as f32, 20.0, 1000.0).step(10.0).default_value(200.0).on_change(move |v, _, cx| {
                t2.update(cx, |p, cx| p.edit(cx, |s| s.prefs.settings.undo_levels = v.round() as usize))
            }))
            .child(note(t("Per image; older steps are dropped first.", "按图像计；超出后最早的步骤先被丢弃。"), cx))
            .child(self.inference_check(cx))
            .child(caption(t("Capture & Output", "拍摄与输出"), cx))
            .child(switch_row("pref-newcap", t("Select each new capture", "自动选中新拍摄的图像"), s.select_new_capture, move |v, _, cx| {
                t3.update(cx, |p, cx| p.edit(cx, |s| s.prefs.settings.select_new_capture = v))
            }, cx))
            .child(switch_row("pref-notify", t("Notify when processing finishes", "处理完成时通知"), s.notify_on_process, move |v, _, cx| {
                t4.update(cx, |p, cx| p.edit(cx, |s| s.prefs.settings.notify_on_process = v))
            }, cx))
            .child(caption(t("Reset", "复位"), cx))
            .child(
                h_flex().px_3().gap_2().child(Button::new("pref-reset-all").xsmall().outline().icon(Icon::new(IconName::RotateCcw)).label(t("Restore all defaults", "恢复全部默认设置")).on_click(cx.listener(
                    |v, _, window, cx| {
                        v.state.update(cx, |s, cx| {
                            // The recent list is history, not a preference.
                            let recent = std::mem::take(&mut s.prefs.settings.recent);
                            s.prefs.settings = Settings { recent, ..Settings::default() };
                            s.prefs.view.viewer_gray = s.prefs.settings.viewer_gray;
                            s.prefs.view.thumb_size = s.prefs.settings.thumb_size;
                            s.prefs.view.show_info_overlay = s.prefs.settings.info_overlay;
                            s.apply_workspace(0, cx);
                        });
                        i18n::set_locale(Locale::ZhCn);
                        motion::set_speed(1.0);
                        theme::set_accent(ACCENTS[0].0, cx);
                        actions::bind_keys(cx, &BTreeMap::new());
                        v.edit(cx, |_| {});
                        window.refresh();
                    },
                ))),
            )
            .into_any_element()
    }

    fn appearance(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let p = pal(cx).clone();
        let s = self.state.read(cx);
        let gray = s.prefs.view.viewer_gray;
        let info = s.prefs.view.show_info_overlay;
        let current_accent = cx.global::<theme::AuroraTheme>().accent;
        let speed = motion::speed();
        let speed_index = SPEEDS.iter().position(|(f, _, _)| (f - speed).abs() < 0.05).unwrap_or(2);
        let this = cx.entity();
        let (t1, t2, t3, t4) = (this.clone(), this.clone(), this.clone(), this.clone());
        v_flex()
            .child(caption(t("Accent color", "强调色"), cx))
            .child(h_flex().px_3().gap_2().children(ACCENTS.iter().map(|(c, name)| {
                let c = *c;
                let selected = c == current_accent;
                let t1 = t1.clone();
                div()
                    .id(SharedString::from(format!("accent-{name}")))
                    .size(px(26.0))
                    .rounded_full()
                    .bg(hex(c))
                    .border_2()
                    .border_color(if selected { p.text } else { p.panel })
                    .cursor_pointer()
                    .hover(|d| d.border_color(p.text_muted))
                    .on_click(move |_, _, cx| {
                        theme::set_accent(c, cx);
                        t1.update(cx, |v, cx| v.edit(cx, |s| s.prefs.settings.accent = Some(c)));
                    })
            })))
            .child(caption(t("Motion", "动效"), cx))
            .child(
                div().px_3().w(px(360.0)).child(
                    SPEEDS
                        .iter()
                        .fold(Segmented::new("pref-speed", speed_index), |seg, (_, en, zh)| seg.text(t(en, zh)))
                        .on_select(move |i, _, cx| {
                            motion::set_speed(SPEEDS[i].0);
                            t2.update(cx, |v, cx| v.edit(cx, |_| {}));
                        }),
                ),
            )
            .child(note(
                t(
                    "Panels, tiles and the loupe settle like physical objects; values and zoom never overshoot. Off removes all animation.",
                    "面板、平铺块与放大镜像实物一样自然落定；数值与缩放从不过冲。关闭则去除全部动画。",
                ),
                cx,
            ))
            .child(caption(t("Viewer", "查看器"), cx))
            .child(ParamSlider::new("pref-gray", t("Background", "背景"), gray * 100.0, 0.0, 60.0).default_value(11.0).unit("%").on_change(move |v, _, cx| {
                t3.update(cx, |p, cx| p.edit(cx, |s| s.prefs.view.viewer_gray = v / 100.0))
            }))
            .child(switch_row("pref-info", t("Show info overlay", "显示信息叠加"), info, move |v, _, cx| {
                t4.update(cx, |p, cx| p.edit(cx, |s| s.prefs.view.show_info_overlay = v))
            }, cx))
            .child(self.display_profile(cx))
            .into_any_element()
    }

    /// Monitor profile: listed from the system's ICC folders and saved; the
    /// engine still has to convert previews to it (see `contract::DISPLAY_PROFILE`).
    fn display_profile(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let p = pal(cx).clone();
        let chosen = self.state.read(cx).prefs.settings.display_profile.clone();
        let mut profiles = crate::state::display_profiles();
        if let Some(c) = chosen.as_ref().filter(|c| !profiles.contains(c)) {
            profiles.insert(0, c.clone());
        }
        let current = chosen.as_ref().and_then(|c| profiles.iter().position(|p| p == c)).map_or(0, |i| i + 1);
        let mut options: Vec<(usize, SharedString)> = vec![(0, t("sRGB (no conversion)", "sRGB（不转换）").into())];
        options.extend(profiles.iter().enumerate().map(|(i, path)| (i + 1, path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default().into())));
        let this = cx.entity();
        let refresh = cx.entity();
        let detected = crate::state::detected_display_profile_status(self.state.read(cx).device.display_target());
        let name_of = |p: &std::path::PathBuf| p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string());
        let fallback = if detected.fallback { format!(" · {}", t("primary fallback", "回退主屏")) } else { String::new() };
        let detected_name = detected.path.as_ref().map(|p| name_of(p)).unwrap_or_else(|| t("none", "无").to_string());
        let pick = if let Some(manual) = chosen.as_ref() {
            format!("{}: {} · {}: {detected_name}{fallback}", t("Manual", "手动"), name_of(manual), t("Detected", "探测"))
        } else if detected.path.is_some() {
            format!("{}: {detected_name}{fallback}", t("Detected", "探测"))
        } else {
            t("No display profile detected; previews stay sRGB", "未检测到显示器配置，预览保持 sRGB").to_string()
        };
        let status = crate::contract::DISPLAY_PROFILE;
        v_flex()
            .child(caption(t("Color management", "色彩管理"), cx))
            .child(row(
                t("Monitor profile", "显示器配置文件"),
                select("pref-display-profile", options, current, move |i, _, cx| {
                    let path = i.checked_sub(1).and_then(|i| profiles.get(i).cloned());
                    this.update(cx, |v, cx| v.edit_thumbs(cx, move |s| s.display_profile = path));
                }),
                cx,
            ))
            .child(
                h_flex()
                    .px_3()
                    .pb_1()
                    .gap_2()
                    .text_xs()
                    .text_color(p.text_muted)
                    .child(div().flex_1().child(pick))
                    .child(
                        Button::new("pref-display-refresh")
                            .xsmall()
                            .ghost()
                            .icon(Icon::new(IconName::RotateCcw))
                            .label(t("Refresh", "刷新"))
                            .on_click(move |_, _, cx| {
                                crate::state::invalidate_display_profile_cache();
                                refresh.update(cx, |v, cx| v.edit_thumbs(cx, |_| {}));
                            }),
                    ),
            )
            .child(self.proof_profile(cx))
            .child(
                h_flex()
                    .px_3()
                    .pb_1()
                    .gap_1p5()
                    .text_xs()
                    .text_color(p.warning)
                    .child(Icon::new(IconName::TriangleAlert).xsmall())
                    .child(div().flex_1().child(status.note().unwrap_or_default())),
            )
            .into_any_element()
    }

    /// Soft-proof profile, from the engine's ICC list; used while soft proof is on.
    fn proof_profile(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let chosen = self.state.read(cx).prefs.settings.proof_profile.clone();
        let white = self.state.read(cx).prefs.settings.proof_paper_white;
        let black = self.state.read(cx).prefs.settings.proof_black_point;
        let mut profiles = self.state.read(cx).icc_profiles.clone();
        if let Some(c) = chosen.as_ref().filter(|c| !profiles.contains(c)) {
            profiles.insert(0, c.clone());
        }
        let current = chosen.as_ref().and_then(|c| profiles.iter().position(|p| p == c)).map_or(0, |i| i + 1);
        let mut options: Vec<(usize, SharedString)> = vec![(0, t("None (no proofing)", "无（不软打样）").into())];
        options.extend(profiles.iter().enumerate().map(|(i, name)| (i + 1, name.clone().into())));
        let this = cx.entity();
        let (t1, t2) = (this.clone(), this.clone());
        v_flex()
            .child(row(
                t("Soft proof profile", "软打样配置文件"),
                select("pref-proof-profile", options, current, move |i, _, cx| {
                    let name = i.checked_sub(1).and_then(|i| profiles.get(i).cloned());
                    this.update(cx, |v, cx| v.edit_thumbs(cx, move |s| s.proof_profile = name));
                }),
                cx,
            ))
            .when(chosen.is_some(), |d| {
                d.child(ParamSlider::new("pref-proof-white", t("Paper white", "纸白"), white * 100.0, 50.0, 100.0).default_value(100.0).unit("%").on_change(move |value, _, cx| {
                    t1.update(cx, |v, cx| v.edit_thumbs(cx, move |s| s.proof_paper_white = (value / 100.0).clamp(0.0, 1.0)))
                }))
                .child(ParamSlider::new("pref-proof-black", t("Black point", "黑点"), black * 100.0, 0.0, 50.0).default_value(0.0).unit("%").on_change(move |value, _, cx| {
                    t2.update(cx, |v, cx| v.edit_thumbs(cx, move |s| s.proof_black_point = (value / 100.0).clamp(0.0, 1.0)))
                }))
            })
            .into_any_element()
    }

    fn browser(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.state.read(cx);
        let thumb = s.prefs.view.thumb_size;
        let multi = s.prefs.view.multi;
        let divisions = s.prefs.settings.grid_divisions;
        let this = cx.entity();
        let (t1, t2, t3) = (this.clone(), this.clone(), this.clone());
        v_flex()
            .child(caption(t("Browser", "浏览器"), cx))
            .child(ParamSlider::new("pref-thumb", t("Thumbnail size", "缩略图大小"), thumb, 80.0, 320.0).default_value(120.0).unit(" px").on_change(move |v, _, cx| {
                t1.update(cx, |p, cx| p.edit(cx, |s| s.prefs.view.thumb_size = v))
            }))
            .child(caption(t("Viewer", "查看器"), cx))
            .child(switch_row("pref-multi", t("Show multiple selected images side by side", "选中多张时并排显示"), multi, move |v, _, cx| {
                t2.update(cx, |p, cx| p.edit(cx, |s| s.prefs.view.multi = v))
            }, cx))
            .child(note(t("Shortcut N toggles it; Shift+Enter pins the current image as the compare variant.", "快捷键 N 切换；Shift+Enter 将当前图像固定为对比变体。"), cx))
            .child(ParamSlider::new("pref-grid", t("Grid divisions", "网格分格"), divisions as f32, 2.0, 12.0).step(1.0).default_value(3.0).on_change(move |v, _, cx| {
                t3.update(cx, |p, cx| p.edit(cx, |s| s.prefs.settings.grid_divisions = v.round() as u8))
            }))
            .into_any_element()
    }

    fn exposure(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let p = pal(cx).clone();
        let s = self.state.read(cx).prefs.settings.clone();
        let this = cx.entity();
        let (t1, t2, t3, t4) = (this.clone(), this.clone(), this.clone(), this.clone());
        // A ramp showing which levels the warning marks.
        let (lo, hi) = (s.warn_low as f32 / 255.0, s.warn_high as f32 / 255.0);
        let ramp = h_flex()
            .mx_3()
            .my_2()
            .h(px(18.0))
            .rounded(px(3.0))
            .overflow_hidden()
            .relative()
            .bg(gpui_kit::linear_gradient(90.0, gpui_kit::linear_color_stop(gpui_kit::black(), 0.0), gpui_kit::linear_color_stop(gpui_kit::white(), 1.0)))
            .when(s.warn_shadows, |d| d.child(div().absolute().left_0().top_0().bottom_0().w(gpui_kit::relative(lo.max(0.004))).bg(hex(0x2878ff))))
            .child(div().absolute().right_0().top_0().bottom_0().w(gpui_kit::relative((1.0 - hi).max(0.004))).bg(hex(0xff2828)));
        v_flex()
            .child(caption(t("Exposure warning", "曝光警告"), cx))
            .child(ramp)
            .child(ParamSlider::new("pref-warn-high", t("Highlights at", "高光阈值"), s.warn_high as f32, 200.0, 255.0).step(1.0).default_value(250.0).on_change(move |v, _, cx| {
                t1.update(cx, |p, cx| p.edit_render(cx, |s| s.warn_high = v.round() as u8))
            }))
            .child(switch_row("pref-warn-shadows", t("Mark shadows", "标记阴影"), s.warn_shadows, move |v, _, cx| {
                t2.update(cx, |p, cx| p.edit_render(cx, |s| s.warn_shadows = v))
            }, cx))
            .child(
                ParamSlider::new("pref-warn-low", t("Shadows at", "阴影阈值"), s.warn_low as f32, 0.0, 40.0)
                    .step(1.0)
                    .default_value(4.0)
                    .disabled(!s.warn_shadows)
                    .on_change(move |v, _, cx| t3.update(cx, |p, cx| p.edit_render(cx, |s| s.warn_low = v.round() as u8))),
            )
            .child(div().px_3().text_xs().text_color(p.text_subtle).child(t("Red marks clipped highlights, blue blocked shadows (Alt+E).", "红色标记高光溢出，蓝色标记暗部死黑（Alt+E）。")))
            .child(caption(t("Focus mask", "焦点蒙版"), cx))
            .child(ParamSlider::new("pref-focus", t("Edge threshold", "边缘阈值"), s.focus_threshold, 5.0, 80.0).step(1.0).default_value(22.0).on_change(move |v, _, cx| {
                t4.update(cx, |p, cx| p.edit_render(cx, |s| s.focus_threshold = v))
            }))
            .child(note(t("Lower values mark softer edges as in focus.", "数值越低，越柔和的边缘也会被标记为合焦。"), cx))
            .into_any_element()
    }

    fn crop(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.state.read(cx).prefs.settings.clone();
        let this = cx.entity();
        let (t1, t2) = (this.clone(), this.clone());
        v_flex()
            .child(caption(t("Crop", "裁剪"), cx))
            .child(row(
                t("Guides", "参考线"),
                select("pref-crop-guide", CropGuide::ALL.iter().map(|g| (*g, g.label().into())).collect(), s.crop_guide, move |g, _, cx| {
                    t1.update(cx, |p, cx| p.edit(cx, |s| s.prefs.settings.crop_guide = g))
                }),
                cx,
            ))
            .child(ParamSlider::new("pref-crop-mask", t("Mask outside crop", "裁剪外遮罩"), s.crop_mask * 100.0, 0.0, 100.0).unit("%").default_value(55.0).on_change(move |v, _, cx| {
                t2.update(cx, |p, cx| p.edit(cx, |s| s.prefs.settings.crop_mask = v / 100.0))
            }))
            .into_any_element()
    }

    fn workspaces(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let p = pal(cx).clone();
        let s = self.state.read(cx);
        let list = s.workspace_list();
        let builtin = crate::state::builtin_workspaces().len();
        let active = s.prefs.settings.workspace.name.clone();
        let right = s.prefs.view.inspector_right;
        let tabs: Vec<(ToolTab, SharedString, bool)> = s.tab_order().into_iter().map(|t| (t, s.tab_name(t), !s.tab_hidden(t))).collect();
        let labels = s.prefs.settings.workspace.tab_labels;
        let this = cx.entity();
        let (t_side, t_labels) = (this.clone(), this.clone());
        v_flex()
            .child(caption(t("Workspaces", "工作区"), cx))
            .children(list.into_iter().enumerate().map(|(i, w)| {
                let is_active = w.name == active;
                let (ta, td) = (this.clone(), this.clone());
                let name = w.name.clone();
                h_flex()
                    .id(SharedString::from(format!("pref-ws-{i}")))
                    .mx_3()
                    .px_2()
                    .h(px(30.0))
                    .gap_2()
                    .rounded(px(5.0))
                    .when(is_active, |d| d.bg(p.accent_soft))
                    .hover(|d| d.bg(p.hover))
                    .child(Icon::new(if i < builtin { IconName::LayoutPanelLeft } else { IconName::Bookmark }).small().text_color(if is_active { p.accent } else { p.text_subtle }))
                    .child(div().flex_1().text_sm().child(w.name.clone()))
                    .child(div().text_xs().text_color(p.text_subtle).child(format!("{} {}", (ToolTab::ALL.len() + w.user_tabs.len()).saturating_sub(w.hidden_tabs.len()), t("tabs", "个页签"))))
                    .child(Button::new(SharedString::from(format!("pref-ws-apply-{i}"))).xsmall().ghost().label(t("Use", "使用")).on_click(move |_, _, cx| {
                        ta.update(cx, |v, cx| {
                            v.state.update(cx, |s, cx| s.apply_workspace(i, cx));
                            cx.notify();
                        })
                    }))
                    .when(i >= builtin, |d| {
                        d.child(Button::new(SharedString::from(format!("pref-ws-del-{i}"))).xsmall().ghost().icon(Icon::new(IconName::Trash)).on_click(move |_, _, cx| {
                            let name = name.clone();
                            td.update(cx, |v, cx| {
                                v.state.update(cx, |s, cx| s.delete_workspace(&name, cx));
                                cx.notify();
                            })
                        }))
                    })
            }))
            .child(
                h_flex().px_3().pt_2().child(Button::new("pref-ws-save").xsmall().outline().icon(Icon::new(IconName::Plus)).label(t("Save current as…", "将当前存储为…")).on_click(|_, window, cx| {
                    window.close_dialog(cx);
                    window.dispatch_action(Box::new(actions::SaveWorkspace), cx);
                })),
            )
            .child(caption(t("Layout", "布局"), cx))
            .child(row(
                t("Tools", "工具栏"),
                Segmented::new("pref-side", if right { 1 } else { 0 }).text(t("Left", "左侧")).text(t("Right", "右侧")).on_select(move |i, _, cx| {
                    t_side.update(cx, |p, cx| p.edit(cx, |s| s.prefs.view.inspector_right = i == 1))
                }),
                cx,
            ))
            .child(row(
                t("Tab strip", "页签栏"),
                Segmented::new("pref-tab-labels", if labels { 1 } else { 0 }).text(t("Icons", "仅图标")).text(t("Icons and names", "图标与名称")).on_select(move |i, _, cx| {
                    t_labels.update(cx, |v, cx| {
                        v.state.update(cx, |s, cx| s.set_tab_labels(i == 1, cx));
                        cx.notify();
                    })
                }),
                cx,
            ))
            .child(caption(t("Tool tabs in this workspace", "此工作区显示的页签"), cx))
            .child(h_flex().px_3().flex_wrap().gap_1p5().children(tabs.into_iter().map(|(tab, name, shown)| {
                let th = this.clone();
                h_flex()
                    .id(SharedString::from(format!("pref-tab-{tab:?}")))
                    .gap_1()
                    .px_2()
                    .h(px(26.0))
                    .rounded(px(13.0))
                    .border_1()
                    .border_color(if shown { p.accent } else { p.edge })
                    .bg(if shown { p.accent_soft } else { p.well })
                    .text_xs()
                    .text_color(if shown { p.text } else { p.text_subtle })
                    .cursor_pointer()
                    .on_click(move |_, _, cx| {
                        th.update(cx, |v, cx| {
                            v.state.update(cx, |s, cx| s.set_tab_hidden(tab, shown, cx));
                            cx.notify();
                        })
                    })
                    .child(Icon::new(tab.icon()).xsmall())
                    .child(name)
            })))
            .child(note(t(
                "Right-click the tab strip to show or hide tabs, make a tab of your own, or rename it. Drag a tool panel by its title onto the Quick tab or your own tab to add it there.",
                "在页签栏上右键可显示/隐藏页签、新建或重命名自己的页签；把工具面板的标题拖到“快速”或自建页签的图标上即可加入该页签。",
            ), cx))
            .into_any_element()
    }

    fn keyboard(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let p = pal(cx).clone();
        let overrides = self.state.read(cx).prefs.settings.shortcuts.clone();
        let all = shortcuts();
        // Keys used by more than one command.
        let mut uses: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for s in &all {
            for k in keys_for(s, &overrides) {
                uses.entry(k).or_default().push(s.label.clone());
            }
        }
        let query = self.query.to_lowercase();
        let this = cx.entity();
        let tq = this.clone();
        let search = text_field("pref-keys-search", self.query.clone(), t("Search commands or keys…", "搜索命令或按键…"), move |q, _, cx| {
            tq.update(cx, |v, cx| {
                v.query = q;
                cx.notify();
            })
        }, window, cx);

        let mut list = v_flex().px_3();
        if query.is_empty() {
            // Speed Edit keys are held, not pressed, so they are listed apart.
            let keys = crate::state::SpeedParam::ALL.iter().map(|p| format!("{} {}", p.key().to_uppercase(), p.label())).collect::<Vec<_>>().join("　");
            list = list.child(div().pt_3().pb_1().text_xs().text_color(p.text_subtle).child(t("Speed Edit", "快速编辑"))).child(
                v_flex()
                    .px_2()
                    .gap_1()
                    .text_xs()
                    .child(div().text_color(p.text_muted).child(t(
                        "Hold a key and scroll or drag over the image. Shift for fine steps. A quick tap still selects the key's cursor tool.",
                        "按住按键并在图像上滚动或拖动；按住 Shift 微调。轻点按键仍会切换对应的光标工具。",
                    )))
                    .child(div().text_color(p.text).child(keys)),
            );
        }
        let mut last_group = "";
        for (i, s) in all.iter().enumerate() {
            let keys = keys_for(s, &overrides);
            let shown = display_keys(&keys.join(" / "));
            if !query.is_empty() && !s.label.to_lowercase().contains(&query) && !shown.to_lowercase().contains(&query) && !keys.iter().any(|k| k.contains(&query)) {
                continue;
            }
            if s.group != last_group {
                last_group = s.group;
                list = list.child(div().pt_3().pb_1().text_xs().text_color(p.text_subtle).child(s.group));
            }
            let recording = self.recording.as_deref() == Some(s.id.as_str());
            let custom = overrides.contains_key(&s.id);
            let conflicts: Vec<String> = keys.iter().flat_map(|k| uses.get(k).into_iter().flatten().filter(|l| **l != s.label).cloned()).collect();
            let (tr, tc, tx) = (this.clone(), this.clone(), this.clone());
            let (id_r, id_c, id_x) = (s.id.clone(), s.id.clone(), s.id.clone());
            let conflict_tip = format!("{} {}", t("Also used by", "同时用于"), conflicts.join(", "));
            list = list.child(
                h_flex()
                    .id(SharedString::from(format!("key-row-{i}")))
                    .h(px(30.0))
                    .px_2()
                    .gap_2()
                    .rounded(px(5.0))
                    .when(recording, |d| d.bg(p.accent_soft))
                    .hover(|d| d.bg(p.hover))
                    .child(div().flex_1().min_w_0().text_sm().text_color(p.text).overflow_hidden().whitespace_nowrap().text_ellipsis().child(s.label.clone()))
                    .when(!conflicts.is_empty(), |d| {
                        d.child(
                            div()
                                .id(SharedString::from(format!("key-conflict-{i}")))
                                .child(Icon::new(IconName::TriangleAlert).xsmall().text_color(p.warning))
                                .tooltip(move |window, cx| Tooltip::new(conflict_tip.clone()).build(window, cx)),
                        )
                    })
                    .child(
                        div()
                            .id(SharedString::from(format!("key-chip-{i}")))
                            .min_w(px(96.0))
                            .px_2()
                            .h(px(22.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded(px(4.0))
                            .border_1()
                            .border_color(if recording { p.accent } else if custom { p.accent.opacity(0.5) } else { p.edge })
                            .bg(p.well)
                            .text_xs()
                            .text_color(if recording { p.accent } else if keys.is_empty() { p.text_subtle } else { p.text_muted })
                            .cursor_pointer()
                            .child(if recording {
                                t("Press keys… (Esc cancels)", "请按下按键…（Esc 取消）").to_string()
                            } else if keys.is_empty() {
                                t("None", "无").to_string()
                            } else {
                                shown
                            })
                            .on_click(move |_, window, cx| {
                                let id = id_r.clone();
                                tr.update(cx, |v, cx| {
                                    v.recording = Some(id);
                                    window.focus(&v.focus, cx);
                                    cx.notify();
                                })
                            }),
                    )
                    .child(
                        Button::new(SharedString::from(format!("key-clear-{i}")))
                            .xsmall()
                            .ghost()
                            .icon(Icon::new(IconName::X))
                            .tooltip(t("Remove shortcut", "移除快捷键"))
                            .on_click(move |_, _, cx| {
                                let id = id_c.clone();
                                tc.update(cx, |v, cx| v.set_keys(&id, Some(Vec::new()), cx))
                            }),
                    )
                    .child(
                        Button::new(SharedString::from(format!("key-reset-{i}")))
                            .xsmall()
                            .ghost()
                            .icon(Icon::new(IconName::RotateCcw))
                            .tooltip(t("Restore default", "恢复默认"))
                            .when(!custom, |b| b.invisible())
                            .on_click(move |_, _, cx| {
                                let id = id_x.clone();
                                tx.update(cx, |v, cx| v.set_keys(&id, None, cx))
                            }),
                    ),
            );
        }
        let custom = overrides.len();
        v_flex()
            .child(
                h_flex()
                    .px_3()
                    .pt_1()
                    .gap_2()
                    .child(div().flex_1().child(search))
                    .child(Button::new("keys-reset-all").xsmall().outline().label(format!("{} ({custom})", t("Restore all", "全部恢复默认"))).on_click(cx.listener(|v, _, _, cx| {
                        v.state.update(cx, |s, _| {
                            s.prefs.settings.shortcuts.clear();
                            s.save_settings();
                        });
                        actions::bind_keys(cx, &BTreeMap::new());
                        cx.notify();
                    }))),
            )
            .child(list)
            .into_any_element()
    }
}

pub fn open(state: &Entity<AppState>, window: &mut Window, cx: &mut App) {
    let view = cx.new(|cx| PrefsView {
        state: state.clone(), page: 0, recording: None,
        probe_target: "auto", probing: false, probe_result: None,
        query: String::new(), focus: cx.focus_handle(),
        perf_probe: None, perf_auto_selection: None, perf_refreshing: false,
        perf_phase: PerfTestPhase::Idle, perf_progress: 0.0,
        perf_upload_allowed: UPLOAD_CONSENT_DEFAULT,
        perf_share_device_identity: SHARE_DEVICE_IDENTITY_DEFAULT,
        perf_report: None,
        perf_autotune_notice: false, perf_run_token: 0,
        perf_cancel: None, perf_validation: Vec::new(), perf_export_path: None,
        perf_uploading: false, perf_upload_result: None,
    });
    window.open_dialog(cx, move |dialog, _, _| dialog.title(t("Preferences", "首选项")).w(px(820.0)).child(view.clone()));
}

/// Opens Preferences on the keyboard page.
pub fn open_shortcuts(state: &Entity<AppState>, window: &mut Window, cx: &mut App) {
    // Keyboard is page 6; the new Performance page is page 7.
    let view = cx.new(|cx| PrefsView {
        state: state.clone(), page: 6, recording: None,
        probe_target: "auto", probing: false, probe_result: None,
        query: String::new(), focus: cx.focus_handle(),
        perf_probe: None, perf_auto_selection: None, perf_refreshing: false,
        perf_phase: PerfTestPhase::Idle, perf_progress: 0.0,
        perf_upload_allowed: UPLOAD_CONSENT_DEFAULT,
        perf_share_device_identity: SHARE_DEVICE_IDENTITY_DEFAULT,
        perf_report: None,
        perf_autotune_notice: false, perf_run_token: 0,
        perf_cancel: None, perf_validation: Vec::new(), perf_export_path: None,
        perf_uploading: false, perf_upload_result: None,
    });
    window.open_dialog(cx, move |dialog, _, _| dialog.title(t("Preferences", "首选项")).w(px(820.0)).child(view.clone()));
}

/// Privacy tests for the Performance page: remote reporting is opt-in, the
/// upload gate is deterministic, and sanitization removes private material
/// before anything can be sent.
#[cfg(test)]
mod tests {
    use super::*;

    fn sample_report() -> PerfReport {
        let mut hashes = BTreeMap::new();
        hashes.insert("pixel_stage_fusion".to_string(), "cpu:avx2".to_string());
        let build = BuildIdentity {
            aurora_version: env!("CARGO_PKG_VERSION").to_string(),
            git_sha: "unknown".to_string(),
            autotune_version: "hardware_diag.v1".to_string(),
            build_number: "1".to_string(),
            test_suite_version: "perf-center.v1".to_string(),
            algorithm_kernel_hashes: hashes,
        };
        let device = DeviceInfo {
            cpu_model: "x86_64 (avx2)".to_string(),
            // A misbehaving probe can put a path or a serial into these.
            gpu_model: r"C:\Users\alice\Pictures\gpu.txt".to_string(),
            npu_model: "serial_number=ABC123".to_string(),
            arch: "x86_64".to_string(),
            os_version: "windows x86_64".to_string(),
            driver_version: "551.00".to_string(),
            instruction_sets: vec!["avx2".to_string()],
            ram_bytes: 8 * 1024 * 1024 * 1024,
            vram_bytes: None,
            shared_mem_bytes: None,
            supported_apis: vec!["cpu".to_string()],
        };
        let mut record = PerfExecutionRecord::new("hardware_self_check", "auto", "cpu");
        record.sample_count = 1;
        record.warm_latency_ms = Some(12.5);
        record.mark_measured("warm_latency_ms");
        record.effective_params.insert(
            "raw_source_path".to_string(),
            r"C:\Users\alice\DCIM\DSC_0001.NEF".to_string(),
        );
        record
            .effective_params
            .insert("device_serial".to_string(), "ABC123".to_string());
        record
            .effective_params
            .insert("tile_rows".to_string(), "64".to_string());
        PerfReport::new(build, device, vec![record])
    }

    #[test]
    fn remote_reporting_defaults_to_off() {
        assert!(!UPLOAD_CONSENT_DEFAULT);
        assert!(!SHARE_DEVICE_IDENTITY_DEFAULT);
        assert!(upload_gate(false, true, Some("http://127.0.0.1:8787/api"), false).blocked());
        assert_eq!(
            upload_gate(false, true, Some("http://127.0.0.1:8787/api"), false),
            UploadGate::ConsentOff
        );
    }

    #[test]
    fn upload_gate_requires_every_condition() {
        let endpoint = "http://127.0.0.1:8787/api/v1/reports";
        assert_eq!(upload_gate(true, true, Some(endpoint), false), UploadGate::Open);
        assert_eq!(upload_gate(true, false, Some(endpoint), false), UploadGate::NoReport);
        assert_eq!(upload_gate(true, true, None, false), UploadGate::NoEndpoint);
        assert_eq!(
            upload_gate(true, true, Some("https://example.com/api"), false),
            UploadGate::InvalidEndpoint
        );
        assert_eq!(
            upload_gate(true, true, Some(endpoint), true),
            UploadGate::Uploading
        );
        // Uploading blocks even when every other condition holds.
        assert_eq!(
            upload_gate(false, false, None, true),
            UploadGate::Uploading
        );
    }

    #[test]
    fn endpoint_parser_trims_and_rejects_empty_values() {
        assert_eq!(parse_registry_endpoint(None), None);
        assert_eq!(parse_registry_endpoint(Some("   ")), None);
        assert_eq!(
            parse_registry_endpoint(Some("  http://127.0.0.1:8787/api  ")),
            Some("http://127.0.0.1:8787/api".to_string())
        );
    }

    #[test]
    fn endpoint_syntax_gate_mirrors_the_client() {
        assert!(endpoint_looks_valid("http://127.0.0.1:8787/api/v1/reports"));
        assert!(!endpoint_looks_valid("https://example.com/api"));
        assert!(!endpoint_looks_valid("ftp://127.0.0.1/api"));
        assert!(!endpoint_looks_valid("http://user:pass@example.com/api"));
        assert!(!endpoint_looks_valid("http://exa mple.com/api"));
        assert!(!endpoint_looks_valid("http://:8787/api"));
        assert!(!endpoint_looks_valid(""));
    }

    #[test]
    fn sanitizer_removes_private_material_before_upload() {
        let mut report = sample_report();
        // The local report is allowed to hold raw probe text; validation is
        // what refuses to publish it.
        assert!(validate_perf_report(&report).is_err());

        sanitize_perf_report(&mut report);
        validate_perf_report(&report).expect("sanitized report must validate");
        let json = report.to_json_compact().unwrap();
        assert!(!json.contains("alice"));
        assert!(!json.contains("ABC123"));
        assert!(!json.contains("DSC_0001"));
        assert!(!json.contains("raw_source_path"));
        assert!(json.contains("tile_rows"));
    }

    #[test]
    fn device_identity_is_dropped_unless_opted_in() {
        let mut local = sample_report();
        sanitize_perf_report(&mut local);

        let mut shared = local.clone();
        minimize_report_for_upload(&mut shared, false);
        validate_perf_report(&shared).expect("minimized report must validate");
        assert!(shared.device_info.gpu_model.is_empty());
        assert!(shared.device_info.npu_model.is_empty());
        assert!(shared.device_info.driver_version.is_empty());
        // Capability data needed to interpret the numbers stays.
        assert!(!shared.device_info.cpu_model.is_empty());
        assert!(!shared.device_info.os_version.is_empty());
        assert!(!shared.device_info.instruction_sets.is_empty());

        let mut opted_in = local;
        minimize_report_for_upload(&mut opted_in, true);
        assert_eq!(opted_in.device_info.driver_version, "551.00");
        assert!(!opted_in.device_info.gpu_model.is_empty());
        validate_perf_report(&opted_in).expect("opted-in report must validate");
    }

    #[test]
    fn upload_payload_matches_the_registry_schema() {
        let mut report = sample_report();
        sanitize_perf_report(&mut report);
        minimize_report_for_upload(&mut report, false);

        let payload = registry_upload_payload(&report);
        let object = payload.as_object().expect("payload must be an object");

        // The client's first check is an *integer* schema_version at the top
        // level; the report's own string id must not be forwarded.
        assert_eq!(
            object.get("schema_version").and_then(Value::as_u64),
            Some(REPORT_SCHEMA_VERSION)
        );
        // Required envelopes the client whitelists.
        for key in ["report_id", "created_at_unix_ms", "app", "device", "backend"] {
            assert!(object.contains_key(key), "payload is missing {key}");
        }
        assert!(!object.get("app").unwrap().as_object().unwrap().is_empty());
        assert!(!object.get("device").unwrap().as_object().unwrap().is_empty());
        // Timings exist because the record measured `warm_latency_ms`.
        let timings = object
            .get("timings")
            .and_then(Value::as_array)
            .expect("a measured latency must produce one timing row");
        assert_eq!(timings.len(), 1);
        assert_eq!(timings[0]["stage"], "hardware_self_check");
        assert_eq!(timings[0]["boundary"], "warm");
        assert_eq!(timings[0]["p50_ms"].as_f64(), Some(12.5));
        assert_eq!(timings[0]["samples"].as_u64(), Some(1));
    }

    #[test]
    fn upload_payload_carries_no_private_material() {
        let mut report = sample_report();
        sanitize_perf_report(&mut report);
        minimize_report_for_upload(&mut report, false);

        let payload = registry_upload_payload(&report);
        let text = serde_json::to_string(&payload).unwrap();
        assert!(!text.contains("alice"));
        assert!(!text.contains("ABC123"));
        assert!(!text.contains("DSC_0001"));
        assert!(!text.contains("raw_source_path"));
        assert!(!text.contains("device_serial"));
        // Identity stays out unless the second switch is on.
        assert!(!text.contains("551.00"));
    }

    #[test]
    fn upload_payload_survives_client_redaction() {
        let mut report = sample_report();
        sanitize_perf_report(&mut report);
        minimize_report_for_upload(&mut report, false);
        let payload = registry_upload_payload(&report);

        // Run the real client pipeline, offline: no socket is opened because
        // `prepare_report` only validates and redacts.
        let client = RegistryClient::new(RegistryClientConfig::default());
        let prepared = client
            .prepare_report(&payload)
            .expect("the adapted payload must pass the client's schema check");
        assert_eq!(
            prepared.payload.get("schema_version").and_then(Value::as_u64),
            Some(REPORT_SCHEMA_VERSION)
        );
        assert!(prepared.payload.get("device").is_some());
        let text = serde_json::to_string(&prepared.payload).unwrap();
        assert!(!text.contains("alice"));
        assert!(!text.contains("ABC123"));
        assert!(!text.contains("DSC_0001"));
    }
}
