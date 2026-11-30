#!/usr/bin/env bash
# Collects and gates interactive latency on the macOS Apple M2 machine.
#
# This is the macOS half of the A06 dual-machine profiling gate. It is the
# counterpart of scripts/profile_rtx4070ti.ps1 and enforces the same contract:
#
#   * wall-clock warm samples must be >= 100 (--warm-samples);
#   * P99 needs >= 300 warm samples (--p99-samples); between 100 and 299 the
#     run is CONDITIONAL and p99Sufficient is false, never silently PASS;
#   * input_events, queued_requests, coalesced_inputs, cancelled_requests,
#     dropped_results and recorded_frames are mandatory;
#   * recorded + cancelled + dropped must equal queued (unaccounted = 0);
#   * any cancelled or dropped request makes the run CONDITIONAL at best, and
#     FAIL under --strict-no-drops;
#   * presentation latency requires a measured present; proxy frames are
#     summarised separately and can only produce CONDITIONAL.
#
# Capture is optional. With --harness the script records an xctrace trace and
# launches the harness; the harness must write the frame evidence itself. The
# trace is supporting evidence and is never the source of the latency numbers.
# This script never invents timings.
#
# A harness that exits non-zero, exceeds --harness-timeout, or exits 0 without
# refreshing the samples file is a FAIL: a stale evidence file from an earlier
# run is never accepted as this run. The xctrace branch enforces the same
# timeout and exit rule; when xctrace swallows the harness status the run is
# CONDITIONAL with capture.status 'harness-exit-unobserved', never PASS.
#
# The analysis runs in an isolated Python 3 process (python3 -I) so it cannot
# import modules from the current directory. If no working python3 exists the
# run is BLOCKED rather than silently producing a number.
#
# Exit codes: 0 PASS, 1 FAIL, 2 BLOCKED, 3 CONDITIONAL.
#
# Usage:
#   ./scripts/profile_apple_m2.sh --samples target/profiles/m2/frames.json --strict-no-drops
#   ./scripts/profile_apple_m2.sh --harness target/release/examples/profile_harness \
#       --harness-args "--frames 400 --out target/profiles/m2/frames.json" \
#       --samples target/profiles/m2/frames.json --harness-timeout 900
#
# Evidence shapes: see scripts/profile_rtx4070ti.ps1 (frames+counters,
# latency_ms+counters, or an aurora.interaction_frame.v1 summary).

set -u

fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

warn() {
    printf 'warning: %s\n' "$*" >&2
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
LC_ALL=C
export LC_ALL

SAMPLES=''
HARNESS=''
HARNESS_ARGS=''
OUT_DIR=''
WARM_SAMPLES=100
P99_SAMPLES=300
WARMUP_FRAMES=10
MAX_P95_MS=0
MAX_P99_MS=0
BASELINE=''
MAX_REGRESSION_PERCENT=10
STRICT_NO_DROPS=0
ASSUME_MEASURED=0
SKIP_DEVICE_CHECK=0
TRACE_TEMPLATE=''
TRACE_SECONDS=300
XCTRACE_BIN=''
HARNESS_TIMEOUT_SECONDS=900

while [ "$#" -gt 0 ]; do
    case "$1" in
        --samples)             [ "$#" -ge 2 ] || fail '--samples needs a value'; SAMPLES="$2"; shift 2 ;;
        --harness)             [ "$#" -ge 2 ] || fail '--harness needs a value'; HARNESS="$2"; shift 2 ;;
        --harness-args)        [ "$#" -ge 2 ] || fail '--harness-args needs a value'; HARNESS_ARGS="$2"; shift 2 ;;
        --out-dir)             [ "$#" -ge 2 ] || fail '--out-dir needs a value'; OUT_DIR="$2"; shift 2 ;;
        --warm-samples)        [ "$#" -ge 2 ] || fail '--warm-samples needs a value'; WARM_SAMPLES="$2"; shift 2 ;;
        --p99-samples)         [ "$#" -ge 2 ] || fail '--p99-samples needs a value'; P99_SAMPLES="$2"; shift 2 ;;
        --warmup-frames)       [ "$#" -ge 2 ] || fail '--warmup-frames needs a value'; WARMUP_FRAMES="$2"; shift 2 ;;
        --max-p95-ms)          [ "$#" -ge 2 ] || fail '--max-p95-ms needs a value'; MAX_P95_MS="$2"; shift 2 ;;
        --max-p99-ms)          [ "$#" -ge 2 ] || fail '--max-p99-ms needs a value'; MAX_P99_MS="$2"; shift 2 ;;
        --baseline)            [ "$#" -ge 2 ] || fail '--baseline needs a value'; BASELINE="$2"; shift 2 ;;
        --max-regression-percent) [ "$#" -ge 2 ] || fail '--max-regression-percent needs a value'; MAX_REGRESSION_PERCENT="$2"; shift 2 ;;
        --strict-no-drops)     STRICT_NO_DROPS=1; shift ;;
        --assume-measured-present) ASSUME_MEASURED=1; shift ;;
        --skip-device-check)   SKIP_DEVICE_CHECK=1; shift ;;
        --template)            [ "$#" -ge 2 ] || fail '--template needs a value'; TRACE_TEMPLATE="$2"; shift 2 ;;
        --trace-seconds)       [ "$#" -ge 2 ] || fail '--trace-seconds needs a value'; TRACE_SECONDS="$2"; shift 2 ;;
        --harness-timeout)     [ "$#" -ge 2 ] || fail '--harness-timeout needs a value'; HARNESS_TIMEOUT_SECONDS="$2"; shift 2 ;;
        --xctrace)             [ "$#" -ge 2 ] || fail '--xctrace needs a value'; XCTRACE_BIN="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,44p' "$0"
            exit 0 ;;
        *) fail "unknown argument: $1 (try --help)" ;;
    esac
done

case "$WARM_SAMPLES" in ''|*[!0-9]*) fail '--warm-samples must be a non-negative integer' ;; esac
case "$P99_SAMPLES" in ''|*[!0-9]*) fail '--p99-samples must be a non-negative integer' ;; esac
case "$WARMUP_FRAMES" in ''|*[!0-9]*) fail '--warmup-frames must be a non-negative integer' ;; esac
[ "$WARM_SAMPLES" -ge 1 ] || fail '--warm-samples must be at least 1'
[ "$P99_SAMPLES" -ge "$WARM_SAMPLES" ] || fail '--p99-samples must be >= --warm-samples'
[ "$TRACE_SECONDS" -ge 1 ] 2>/dev/null || fail '--trace-seconds must be at least 1'
case "$HARNESS_TIMEOUT_SECONDS" in ''|*[!0-9]*) fail '--harness-timeout must be a non-negative integer' ;; esac
[ "$HARNESS_TIMEOUT_SECONDS" -ge 1 ] || fail '--harness-timeout must be at least 1'

[ -n "$OUT_DIR" ] || OUT_DIR="$ROOT/target/profiles/apple-m2"
mkdir -p -- "$OUT_DIR" || fail "cannot create output directory: $OUT_DIR"

JSON_PATH="$OUT_DIR/profile-apple-m2.json"
TXT_PATH="$OUT_DIR/profile-apple-m2.txt"

# --- host and device --------------------------------------------------------
HOST_OS="$(uname -s 2>/dev/null || printf 'unknown')"
HOST_ARCH="$(uname -m 2>/dev/null || printf 'unknown')"
BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
if [ -z "$BRAND" ]; then
    BRAND="$(sysctl -n hw.model 2>/dev/null || true)"
fi
DISPLAY_INFO="$(system_profiler SPDisplaysDataType 2>/dev/null || true)"
GPU_NAME="$(printf '%s\n' "$DISPLAY_INFO" | sed -n 's/.*Chipset Model: *//p' | head -n 1)"
[ -n "$GPU_NAME" ] || GPU_NAME="$BRAND"
OS_VERSION="$(sw_vers -productVersion 2>/dev/null || true)"
OS_BUILD="$(sw_vers -buildVersion 2>/dev/null || true)"
MEMORY_BYTES="$(sysctl -n hw.memsize 2>/dev/null || true)"

DEVICE_MATCH=0
if [ "$HOST_OS" = Darwin ] && printf '%s' "$BRAND" | grep -Eq 'Apple M2'; then
    DEVICE_MATCH=1
fi
if [ "$DEVICE_MATCH" -eq 0 ] && printf '%s' "$GPU_NAME" | grep -Eq 'Apple M2'; then
    DEVICE_MATCH=1
fi
DEVICE_BLOCKED=0
if [ "$SKIP_DEVICE_CHECK" -eq 0 ] && [ "$DEVICE_MATCH" -eq 0 ]; then
    DEVICE_BLOCKED=1
fi
DEVICE_DETAIL="host=$HOST_OS arch=$HOST_ARCH brand=$BRAND gpu=$GPU_NAME os=$OS_VERSION build=$OS_BUILD"

THERMAL="$(pmset -g therm 2>/dev/null | tr '\n' ' ' | tr -s ' ' || true)"
[ -n "$THERMAL" ] || THERMAL='not reported (powermetrics requires root and is not invoked)'

# --- xctrace ----------------------------------------------------------------
XCTRACE_VERSION=''
if [ -z "$XCTRACE_BIN" ]; then
    XCTRACE_BIN="$(xcrun -f xctrace 2>/dev/null || true)"
fi

# mtime as whole seconds, portable across BSD (stat -f %m) and GNU (stat -c %Y).
# GNU stat also accepts -f, so its output must be validated as digits before it
# is trusted; otherwise a filesystem dump would be read as a timestamp.
file_mtime() {
    _m="$(stat -f '%m' "$1" 2>/dev/null || true)"
    case "$_m" in ''|*[!0-9]*) _m='' ;; esac
    if [ -z "$_m" ]; then
        _m="$(stat -c '%Y' "$1" 2>/dev/null || true)"
        case "$_m" in ''|*[!0-9]*) _m='' ;; esac
    fi
    printf '%s' "$_m"
}

# Run a command (the harness, or xctrace wrapping it) with a bounded wait. A
# hung process must not block the gate forever. `wait "$pid"` returns the
# command's own status, so a real failure is still distinguishable from the 124
# this function returns on timeout. On timeout the direct children are signalled
# first (pkill -P, as on macOS) so an xctrace-launched harness does not outlive
# the wrapper; pkill is optional and its absence is not an error.
HARNESS_TIMED_OUT=0
run_bounded() {
    _label="$1"
    shift
    "$@" &
    _pid=$!
    _waited=0
    while kill -0 "$_pid" 2>/dev/null; do
        if [ "$_waited" -ge "$HARNESS_TIMEOUT_SECONDS" ]; then
            HARNESS_TIMED_OUT=1
            # pkill -P reaches a harness that xctrace launched as its child;
            # where pkill is unavailable the direct child is still signalled.
            pkill -TERM -P "$_pid" 2>/dev/null || true
            kill -TERM "$_pid" 2>/dev/null || true
            sleep 1
            pkill -KILL -P "$_pid" 2>/dev/null || true
            kill -KILL "$_pid" 2>/dev/null || true
            wait "$_pid" 2>/dev/null || true
            warn "$_label did not finish within ${HARNESS_TIMEOUT_SECONDS}s and was killed"
            return 124
        fi
        sleep 1
        _waited=$((_waited + 1))
    done
    wait "$_pid"
    return $?
}

run_harness() {
    run_bounded 'the harness' sh -c "exec \"\$0\" $HARNESS_ARGS" "$HARNESS"
}

TRACE_STATUS='not-requested'
TRACE_PATH=''
TRACE_TEMPLATE_USED=''
HARNESS_STATUS='not-requested'
HARNESS_EXIT=''
HARNESS_EXIT_UNOBSERVED=0
SAMPLES_STAMP_BEFORE=''
if [ -n "$XCTRACE_BIN" ] && [ -x "$XCTRACE_BIN" ]; then
    XCTRACE_VERSION="$("$XCTRACE_BIN" version 2>/dev/null | head -n 1 || true)"
fi
if [ -n "$HARNESS" ]; then
    [ -f "$HARNESS" ] || fail "--harness not found: $HARNESS"
    if [ -n "$SAMPLES" ] && [ -f "$SAMPLES" ]; then
        SAMPLES_STAMP_BEFORE="$(file_mtime "$SAMPLES")"
    fi
    if [ -z "$XCTRACE_BIN" ] || [ ! -x "$XCTRACE_BIN" ]; then
        TRACE_STATUS='unavailable'
        warn 'xcrun xctrace was not found; the harness still runs but no trace is captured'
        # Still run the harness below, without trace instrumentation.
        run_harness
        _rc=$?
        if [ "$_rc" -ne 0 ]; then
            if [ "$HARNESS_TIMED_OUT" -eq 1 ]; then HARNESS_EXIT='timeout'; else HARNESS_EXIT="$_rc"; warn "harness exited non-zero: $_rc"; fi
        fi
    else
        TEMPLATES="$("$XCTRACE_BIN" list templates 2>/dev/null | tr -d '\r' || true)"
        if [ -n "$TRACE_TEMPLATE" ]; then
            TRACE_TEMPLATE_USED="$TRACE_TEMPLATE"
        else
            for candidate in 'Game Performance' 'Metal System Trace' 'Time Profiler'; do
                if printf '%s\n' "$TEMPLATES" | grep -Fq "$candidate"; then
                    TRACE_TEMPLATE_USED="$candidate"
                    break
                fi
            done
        fi
        if [ -z "$TRACE_TEMPLATE_USED" ]; then
            TRACE_STATUS='no-template'
            warn 'no usable xctrace template was found; running the harness without a trace'
            run_harness
            _rc=$?
            if [ "$_rc" -ne 0 ]; then
                if [ "$HARNESS_TIMED_OUT" -eq 1 ]; then HARNESS_EXIT='timeout'; else HARNESS_EXIT="$_rc"; warn "harness exited non-zero: $_rc"; fi
            fi
        else
            TRACE_PATH="$OUT_DIR/apple-m2.trace"
            HARNESS_EXIT_PATH="$OUT_DIR/apple-m2.harness-exit"
            rm -f -- "$HARNESS_EXIT_PATH"
            printf 'capture: xctrace record --template "%s" --time-limit %ss -> %s\n' "$TRACE_TEMPLATE_USED" "$TRACE_SECONDS" "$TRACE_PATH"
            # HARNESS_ARGS is intentionally word-split; the caller controls it.
            # `xctrace record --launch` does not report the launched process's
            # exit status, so the target is a small /bin/sh shim that runs the
            # harness, forwards a termination signal to it, and writes the real
            # status to a sentinel file. The whole capture is bounded by
            # --harness-timeout by run_bounded.
            # shellcheck disable=SC2086
            run_bounded 'xctrace record' "$XCTRACE_BIN" record --template "$TRACE_TEMPLATE_USED" --time-limit "${TRACE_SECONDS}s" \
                --output "$TRACE_PATH" --no-prompt --launch -- /bin/sh -c \
                'exit_file=$1; shift; "$@" & child=$!; trap "kill -TERM $child 2>/dev/null" TERM INT; wait "$child"; rc=$?; printf "%s" "$rc" > "$exit_file"; exit "$rc"' \
                sh "$HARNESS_EXIT_PATH" "$HARNESS" $HARNESS_ARGS
            _xctrace_rc=$?
            _harness_rc=''
            if [ -f "$HARNESS_EXIT_PATH" ]; then
                _harness_rc="$(cat "$HARNESS_EXIT_PATH" 2>/dev/null || true)"
                case "$_harness_rc" in ''|*[!0-9]*) _harness_rc='' ;; esac
            fi
            if [ "$HARNESS_TIMED_OUT" -eq 1 ]; then
                TRACE_STATUS='timed-out'
                HARNESS_EXIT='timeout'
                warn "the harness capture did not finish within ${HARNESS_TIMEOUT_SECONDS}s; its evidence is not trusted"
            elif [ "$_xctrace_rc" -ne 0 ]; then
                TRACE_STATUS='failed'
                if [ -n "$_harness_rc" ] && [ "$_harness_rc" -ne 0 ]; then
                    HARNESS_EXIT="$_harness_rc"
                    warn "harness exited non-zero: $_harness_rc (xctrace record also returned $_xctrace_rc)"
                else
                    HARNESS_EXIT="$_xctrace_rc"
                    warn "xctrace record exited non-zero: $_xctrace_rc; its evidence is not trusted"
                fi
            else
                if [ -d "$TRACE_PATH" ]; then
                    TRACE_STATUS='recorded'
                else
                    TRACE_STATUS='missing-output'
                    warn "xctrace reported success but $TRACE_PATH is absent"
                fi
                if [ -z "$_harness_rc" ]; then
                    # xctrace returned success but the harness status was not
                    # written: that is not proof the harness succeeded.
                    HARNESS_EXIT_UNOBSERVED=1
                    warn 'the harness exit code was not observed; the run is CONDITIONAL at best'
                elif [ "$_harness_rc" -ne 0 ]; then
                    HARNESS_EXIT="$_harness_rc"
                    warn "harness exited non-zero: $_harness_rc"
                fi
            fi
            rm -f -- "$HARNESS_EXIT_PATH"
        fi
    fi
    if [ -n "$HARNESS_EXIT" ]; then
        HARNESS_STATUS='non-zero-exit'
    elif [ "$HARNESS_EXIT_UNOBSERVED" -eq 1 ]; then
        HARNESS_STATUS='ran-exit-unobserved'
    else
        HARNESS_STATUS='ran'
    fi
fi

# A harness that failed, or that exited 0 without refreshing the evidence, must
# not be papered over by a samples file left from an earlier run.
CAPTURE_STATUS='not-requested'
if [ -n "$HARNESS" ]; then
    if [ "$HARNESS_STATUS" = 'non-zero-exit' ]; then
        CAPTURE_STATUS="harness-exit-$HARNESS_EXIT"
    elif [ -n "$SAMPLES" ] && [ ! -f "$SAMPLES" ]; then
        CAPTURE_STATUS='samples-missing'
    elif [ -n "$SAMPLES_STAMP_BEFORE" ] && [ -f "$SAMPLES" ]; then
        AFTER="$(file_mtime "$SAMPLES")"
        if [ -n "$AFTER" ] && [ "$AFTER" -le "$SAMPLES_STAMP_BEFORE" ]; then
            CAPTURE_STATUS='samples-not-refreshed'
        elif [ "$HARNESS_EXIT_UNOBSERVED" -eq 1 ]; then
            CAPTURE_STATUS='harness-exit-unobserved'
        else
            CAPTURE_STATUS='ok'
        fi
    elif [ "$HARNESS_EXIT_UNOBSERVED" -eq 1 ]; then
        CAPTURE_STATUS='harness-exit-unobserved'
    else
        CAPTURE_STATUS='ok'
    fi
fi

# --- python probe -----------------------------------------------------------
PYTHON=''
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys' >/dev/null 2>&1; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    BLOCKED_JSON="$OUT_DIR/profile-apple-m2.blocked.json"
    printf '{\n  "schema": "aurora-studio-profile-run/1",\n  "machine": {"id": "macos-apple-m2", "deviceMatch": %s, "detail": "%s"},\n  "gate": {"status": "BLOCKED", "exitCode": 2, "checks": [{"id": "python3", "status": "FAIL", "detail": "no working python3/python found; analysis was not attempted"}]},\n  "notes": ["A BLOCKED run is not a performance result."]\n}\n' \
        "$(if [ "$DEVICE_MATCH" -eq 1 ]; then printf true; else printf false; fi)" \
        "$(printf '%s' "$DEVICE_DETAIL" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')" > "$BLOCKED_JSON"
    printf 'BLOCKED: no working python3; wrote %s\n' "$BLOCKED_JSON" >&2
    exit 2
fi

if [ -z "$SAMPLES" ]; then
    warn 'no --samples supplied; the gate will report the missing evidence'
fi

# --- analysis ---------------------------------------------------------------
# Args: samples out-json out-txt warm p99 warmup maxp95 maxp99 baseline maxreg
#       strict assume device-match device-name device-detail trace-status
#       trace-path template xctrace-version xctrace-bin thermal generated
GENERATED="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"

# shellcheck disable=SC2086
"$PYTHON" -I - "$SAMPLES" "$JSON_PATH" "$TXT_PATH" "$WARM_SAMPLES" "$P99_SAMPLES" "$WARMUP_FRAMES" \
    "$MAX_P95_MS" "$MAX_P99_MS" "$BASELINE" "$MAX_REGRESSION_PERCENT" "$STRICT_NO_DROPS" "$ASSUME_MEASURED" \
    "$DEVICE_MATCH" "$SKIP_DEVICE_CHECK" "$GPU_NAME" "$DEVICE_DETAIL" "$TRACE_STATUS" "$TRACE_PATH" \
    "$TRACE_TEMPLATE_USED" "$XCTRACE_VERSION" "$XCTRACE_BIN" "$THERMAL" "$GENERATED" \
    "$CAPTURE_STATUS" "$HARNESS_STATUS" <<'PY'
import json
import math
import os
import sys

REQUIRED_COUNTERS = [
    'input_events', 'queued_requests', 'coalesced_inputs',
    'cancelled_requests', 'dropped_results', 'recorded_frames',
]

(samples_path, json_path, txt_path, warm_min_s, p99_min_s, warmup_s,
 max_p95_s, max_p99_s, baseline_path, max_regression_s, strict_s, assume_s,
 device_match_s, device_skipped_s, gpu_name, device_detail, trace_status,
 trace_path, trace_template, xctrace_version, xctrace_bin, thermal, generated,
 capture_status, harness_status) = sys.argv[1:]

warm_min = int(warm_min_s)
p99_min = int(p99_min_s)
warmup = int(warmup_s)
max_p95 = float(max_p95_s)
max_p99 = float(max_p99_s)
max_regression = float(max_regression_s)
strict = strict_s == '1'
assume_measured = assume_s == '1'
device_match = device_match_s == '1'
device_skipped = device_skipped_s == '1'


def as_number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def as_count(value):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def nearest_rank(values, percent):
    if not values:
        return None
    ordered = sorted(values)
    rank = int(math.ceil((percent / 100.0) * len(ordered)))
    rank = max(1, min(rank, len(ordered)))
    return ordered[rank - 1]


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        'count': len(ordered),
        'minMs': ordered[0],
        'maxMs': ordered[-1],
        'meanMs': sum(ordered) / len(ordered),
        'p50Ms': nearest_rank(ordered, 50),
        'p95Ms': nearest_rank(ordered, 95),
        'p99Ms': nearest_rank(ordered, 99),
        'percentileMethod': 'nearest-rank: index = ceil(p/100 * n) - 1',
    }


checks = []
notes = []


def check(check_id, status, detail):
    checks.append({'id': check_id, 'status': status, 'detail': detail})


def load_json(path):
    with open(path, 'r', encoding='utf-8-sig') as handle:
        return json.load(handle)


evidence = None
evidence_error = ''
if samples_path:
    if not os.path.isfile(samples_path):
        evidence_error = 'evidence file not found: %s' % samples_path
    else:
        try:
            evidence = load_json(samples_path)
        except (OSError, ValueError) as error:
            evidence_error = 'evidence is not valid JSON: %s' % error
else:
    evidence_error = 'no --samples supplied'

shape = 'none'
frames = []
flat = []
summary = None
counters_obj = None
present_source = 'unspecified'
warmup_effective = warmup
counter_source = 'none'
warm_count_known = True
p99_from_all = False

if evidence is not None:
    if isinstance(evidence, list):
        shape = 'frames'
        frames = evidence
    elif isinstance(evidence, dict) and 'frames' in evidence:
        shape = 'frames+counters'
        frames = evidence.get('frames') or []
        counters_obj = evidence.get('counters')
    elif isinstance(evidence, dict) and 'summary' in evidence:
        shape = 'interaction-summary'
        summary = evidence.get('summary') or {}
        counters_obj = summary.get('counters')
    elif isinstance(evidence, dict) and 'latency_ms' in evidence:
        shape = 'flat'
        flat = evidence.get('latency_ms') or []
        counters_obj = evidence.get('counters')
        value = evidence.get('present_source', evidence.get('present'))
        if isinstance(value, str):
            present_source = value
        value = evidence.get('warmup_frames')
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            warmup_effective = value
    else:
        evidence_error = ('unrecognised evidence shape: expected frames+counters, '
                          'latency_ms+counters or an aurora.interaction_frame.v1 summary')

measured = []
proxy = []

if shape in ('frames', 'frames+counters'):
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        marks = frame.get('marks_nanos')
        if not isinstance(marks, list) or len(marks) < 10:
            continue
        kind = frame.get('present')
        if kind == 'measured':
            end_index = 9
        elif kind == 'present_proxy':
            end_index = 8
        else:
            continue
        start = as_number(marks[0])
        end = as_number(marks[end_index])
        if start is None or end is None or end < start:
            continue
        latency = (end - start) / 1000000.0
        if kind == 'measured':
            measured.append(latency)
        else:
            proxy.append(latency)
    present_source = 'measured'
    if proxy:
        present_source = 'measured+proxy'
    if not measured and proxy:
        present_source = 'proxy'
    if not measured and not proxy:
        present_source = 'none-observable'
    if counters_obj is None:
        derived = {
            'input_events': 0, 'queued_requests': 0, 'coalesced_inputs': 0,
            'cancelled_requests': 0, 'dropped_results': None, 'recorded_frames': len(frames),
        }
        for frame in frames:
            if not isinstance(frame, dict):
                continue
            request = frame.get('request')
            if not isinstance(request, dict):
                continue
            events = as_count(request.get('input_events'))
            cancelled_events = as_count(request.get('cancelled_input_events'))
            queue_entries = as_count(request.get('queue_entries'))
            cancelled = as_count(request.get('cancelled_requests'))
            coalesced = as_count(request.get('coalesced_inputs'))
            if events is not None:
                derived['input_events'] += events
            if cancelled_events is not None:
                derived['input_events'] += cancelled_events
            if queue_entries is not None:
                derived['queued_requests'] += queue_entries
            if cancelled is not None:
                derived['queued_requests'] += cancelled
                derived['cancelled_requests'] += cancelled
            if coalesced is not None:
                derived['coalesced_inputs'] += coalesced
        counters_obj = derived
        counter_source = 'derived-from-frames'
        notes.append('No top-level counters object was supplied. input/queued/coalesce/cancel were derived from per-frame records, but dropped_results cannot be derived, so the ledger is not attested.')
    else:
        counter_source = 'supplied'
elif shape == 'interaction-summary':
    present_source = 'measured'
    measured_count = as_count(summary.get('measured_present_frames')) or 0
    proxy_count = as_count(summary.get('present_proxy_frames')) or 0
    if proxy_count:
        present_source = 'measured+proxy'
    if measured_count == 0 and proxy_count:
        present_source = 'proxy'
    counter_source = 'supplied'
    warm_count_known = False
    p99_from_all = True
    notes.append('Summary-only evidence cannot prove how many samples were warm; the measured frame count is an upper bound. This is CONDITIONAL at best.')
elif shape == 'flat':
    for value in flat:
        number = as_number(value)
        if number is None or number < 0:
            continue
        if present_source == 'present_proxy':
            proxy.append(number)
        else:
            measured.append(number)
    if present_source == 'unspecified':
        if assume_measured:
            present_source = 'measured'
            notes.append('present_source was absent; --assume-measured-present treated the flat list as measured. This is an explicit assumption, not an observation.')
        else:
            notes.append('present_source was absent; the flat list is analysed but cannot be called presentation latency.')
    counter_source = 'supplied'

# --- counters ---------------------------------------------------------------
counters = None
counters_missing = []
if isinstance(counters_obj, dict):
    counters = {}
    for key in REQUIRED_COUNTERS:
        value = as_count(counters_obj.get(key))
        if value is None:
            counters_missing.append(key)
            counters[key] = None
        else:
            counters[key] = value

unaccounted = None
ledger_overflow = None
ledger_status = 'unknown'
if counters is not None and not counters_missing:
    accounted = counters['recorded_frames'] + counters['cancelled_requests'] + counters['dropped_results']
    unaccounted = max(0, counters['queued_requests'] - accounted)
    ledger_overflow = max(0, accounted - counters['queued_requests'])
    ledger_status = 'fully-accounted' if unaccounted == 0 and ledger_overflow == 0 else 'inconsistent'

cold = measured[:warmup_effective]
warm = measured[warmup_effective:]
warm_proxy = proxy[warmup_effective:]
warm_count = len(warm)
if not warm_count_known:
    upper = as_count(summary.get('measured_present_frames')) or 0
    warm_count = upper

warm_stats = stats(warm)
cold_stats = stats(cold)
proxy_stats = stats(warm_proxy)

if shape == 'interaction-summary':
    measured_summary = summary.get('perceived_measured_ms') or {}
    warm_stats = {
        'count': warm_count,
        'minMs': as_number(measured_summary.get('min_ms')),
        'maxMs': as_number(measured_summary.get('max_ms')),
        'meanMs': as_number(measured_summary.get('mean_ms')),
        'p50Ms': as_number(measured_summary.get('p50_ms')),
        'p95Ms': as_number(measured_summary.get('p95_ms')),
        'p99Ms': as_number(measured_summary.get('p99_ms')),
        'percentileMethod': 'nearest-rank from the harness summary (not recomputed; no raw samples were supplied)',
    }
    proxy_summary = summary.get('perceived_proxy_ms') or {}
    if proxy_summary:
        proxy_stats = {
            'count': as_count(summary.get('present_proxy_frames')),
            'p50Ms': as_number(proxy_summary.get('p50_ms')),
            'p95Ms': as_number(proxy_summary.get('p95_ms')),
            'p99Ms': as_number(proxy_summary.get('p99_ms')),
            'percentileMethod': 'nearest-rank from the harness summary',
        }

warm_sufficient = warm_count >= warm_min and warm_count_known
p99_sufficient = warm_count >= p99_min and warm_count_known

# --- checks -----------------------------------------------------------------
if evidence_error:
    check('evidence', 'FAIL', evidence_error)
else:
    check('evidence', 'PASS', 'shape=%s, measured=%d, proxy=%d' % (shape, len(measured), len(proxy)))

if capture_status != 'not-requested':
    if capture_status == 'ok':
        check('capture', 'PASS', 'the harness ran and refreshed the evidence')
    elif capture_status == 'samples-missing':
        check('capture', 'FAIL', 'the harness exited 0 but did not write %s' % samples_path)
    elif capture_status == 'samples-not-refreshed':
        check('capture', 'FAIL',
              'the harness exited 0 but %s was not rewritten; a stale file is not this run' % samples_path)
    elif capture_status == 'harness-exit-unobserved':
        check('capture', 'WARN',
              'xctrace returned 0 but the harness exit code was not observed; a zero capture status is not proof that the harness succeeded')
        notes.append('The xctrace capture path could not observe the harness exit code, so this run cannot be PASS.')
    else:
        check('capture', 'FAIL',
              'the harness failed (%s); its evidence is not trusted' % capture_status)

if counters is None:
    check('request-counters', 'FAIL', 'no counters object: input/coalesce/cancel/drop cannot be attested')
elif counters_missing:
    check('request-counters', 'FAIL', 'missing or invalid counters: %s' % ', '.join(counters_missing))
else:
    check('request-counters', 'PASS',
          'input=%d, queued=%d, coalesced=%d, cancelled=%d, dropped=%d, recorded=%d' % (
              counters['input_events'], counters['queued_requests'], counters['coalesced_inputs'],
              counters['cancelled_requests'], counters['dropped_results'], counters['recorded_frames']))

if counters is not None and not counters_missing:
    if counters['coalesced_inputs'] > counters['input_events']:
        check('ledger-coalesce', 'FAIL', 'coalesced_inputs exceeds input_events')
    else:
        check('ledger-coalesce', 'PASS', 'coalesced inputs are counted and do not exceed input events')
    if counters['recorded_frames'] > counters['queued_requests']:
        check('ledger-recorded', 'FAIL', 'recorded_frames exceeds queued_requests')
    else:
        check('ledger-recorded', 'PASS', 'recorded frames fit inside queued requests')
    if unaccounted:
        check('ledger-unaccounted', 'FAIL',
              '%d queued request(s) are neither recorded, cancelled nor dropped' % unaccounted)
    elif ledger_overflow:
        check('ledger-unaccounted', 'FAIL',
              'recorded+cancelled+dropped exceed queued_requests by %d' % ledger_overflow)
    else:
        check('ledger-unaccounted', 'PASS', 'every queued request is accounted for')
    if len(measured) > counters['recorded_frames']:
        check('ledger-samples', 'FAIL',
              '%d measured samples exceed %d recorded frames' % (len(measured), counters['recorded_frames']))
    else:
        check('ledger-samples', 'PASS', 'measured sample count is within the recorded frame count')
    discarded = counters['cancelled_requests'] + counters['dropped_results']
    if discarded > 0:
        if strict:
            check('discarded-requests', 'FAIL',
                  '%d request(s) were cancelled or dropped; --strict-no-drops forbids that' % discarded)
        else:
            check('discarded-requests', 'WARN',
                  '%d request(s) were cancelled or dropped; the counts are retained and the run is CONDITIONAL' % discarded)
        notes.append('Cancelled/dropped request counts are printed with the latency so a low percentile is never read without them.')
    else:
        check('discarded-requests', 'PASS', 'no request was cancelled or dropped')

if not warm_count_known:
    check('warm-samples', 'WARN',
          'warm sample count is not provable from a summary; measured frame upper bound is %d' % warm_count)
elif warm_count < warm_min:
    check('warm-samples', 'FAIL', '%d warm sample(s); need at least %d' % (warm_count, warm_min))
else:
    check('warm-samples', 'PASS', '%d warm sample(s) (minimum %d)' % (warm_count, warm_min))

if warm_count_known:
    if warm_count < p99_min:
        check('p99-samples', 'WARN',
              '%d warm sample(s); P99 needs at least %d and is marked insufficient' % (warm_count, p99_min))
    else:
        check('p99-samples', 'PASS',
              '%d warm sample(s) support P99 (minimum %d)' % (warm_count, p99_min))
else:
    check('p99-samples', 'WARN', 'P99 sample sufficiency cannot be proven from a summary')

if present_source in ('measured', 'measured+proxy'):
    check('present-source', 'PASS', 'present source: %s' % present_source)
elif present_source == 'proxy':
    check('present-source', 'WARN',
          'only proxy presentation is observable; proxy latency is not presentation latency')
else:
    check('present-source', 'WARN',
          "present source '%s' is not an observed measured present" % present_source)

if warm_stats and warm_stats.get('p95Ms') is not None and max_p95 > 0:
    if warm_stats['p95Ms'] > max_p95:
        check('ceiling-p95', 'FAIL',
              'warm P95 %.3f ms exceeds the %.3f ms ceiling' % (warm_stats['p95Ms'], max_p95))
    else:
        check('ceiling-p95', 'PASS',
              'warm P95 %.3f ms <= %.3f ms' % (warm_stats['p95Ms'], max_p95))
if warm_stats and warm_stats.get('p99Ms') is not None and max_p99 > 0:
    if warm_stats['p99Ms'] > max_p99:
        check('ceiling-p99', 'FAIL',
              'warm P99 %.3f ms exceeds the %.3f ms ceiling' % (warm_stats['p99Ms'], max_p99))
    else:
        check('ceiling-p99', 'PASS',
              'warm P99 %.3f ms <= %.3f ms' % (warm_stats['p99Ms'], max_p99))

baseline = None
if baseline_path:
    try:
        base = load_json(baseline_path)
        base_warm = ((base.get('latencyMs') or {}).get('warm') or {})
        base_p95 = as_number(base_warm.get('p95Ms'))
        base_p99 = as_number(base_warm.get('p99Ms'))
        cur_p95 = as_number((warm_stats or {}).get('p95Ms'))
        cur_p99 = as_number((warm_stats or {}).get('p99Ms'))
        p95_reg = None
        p99_reg = None
        if base_p95 is not None and cur_p95 is not None and base_p95 > 0:
            p95_reg = ((cur_p95 - base_p95) / base_p95) * 100.0
        if base_p99 is not None and cur_p99 is not None and base_p99 > 0:
            p99_reg = ((cur_p99 - base_p99) / base_p99) * 100.0
        baseline = {
            'path': baseline_path,
            'p95Ms': base_p95,
            'p99Ms': base_p99,
            'p95RegressionPercent': p95_reg,
            'p99RegressionPercent': p99_reg,
        }
        regressed = any(v is not None and v > max_regression for v in (p95_reg, p99_reg))
        if regressed:
            check('baseline-regression', 'FAIL',
                  'warm percentile regression exceeds %.1f%%' % max_regression)
        else:
            check('baseline-regression', 'PASS',
                  'warm percentile regression is within %.1f%%' % max_regression)
    except (OSError, ValueError) as error:
        check('baseline-regression', 'FAIL', 'baseline unreadable: %s' % error)

# --- verdict ----------------------------------------------------------------
fail_count = sum(1 for item in checks if item['status'] == 'FAIL')
warn_count = sum(1 for item in checks if item['status'] == 'WARN')
if not device_match and not device_skipped:
    gate_status = 'BLOCKED'
elif fail_count:
    gate_status = 'FAIL'
elif warn_count:
    gate_status = 'CONDITIONAL'
else:
    gate_status = 'PASS'

exit_code = {'PASS': 0, 'FAIL': 1, 'BLOCKED': 2, 'CONDITIONAL': 3}[gate_status]

result = {
    'schema': 'aurora-studio-profile-run/1',
    'generatedAt': generated,
    'machine': {
        'id': 'macos-apple-m2',
        'hostOs': 'macos',
        'expectedGpu': 'Apple M2',
        'gpuName': gpu_name,
        'gpuMatches': device_match,
        'attestationSkipped': device_skipped,
        'detail': device_detail,
        'thermal': thermal,
    },
    'tool': {
        'name': 'scripts/profile_apple_m2.sh',
        'xctrace': {
            'path': xctrace_bin,
            'version': xctrace_version,
            'template': trace_template,
            'tracePath': trace_path,
            'status': trace_status,
            'note': 'The trace is supporting evidence; the latency numbers come from the harness frame records, not from parsing the trace.',
        },
        'capture': {
            'status': capture_status,
            'harnessStatus': harness_status,
            'note': 'A harness that failed or did not refresh the evidence is a FAIL; a stale samples file is never accepted as this run.',
        },
    },
    'input': {
        'path': samples_path,
        'shape': shape,
        'presentSource': present_source,
        'warmupFrames': warmup_effective,
        'counterSource': counter_source,
        'error': evidence_error,
    },
    'requirements': {
        'warmSamplesMin': warm_min,
        'p99SamplesMin': p99_min,
        'percentileMethod': 'nearest-rank: index = ceil(p/100 * n) - 1',
        'requiredCounters': REQUIRED_COUNTERS,
        'strictNoDrops': strict,
    },
    'samples': {
        'measured': len(measured),
        'proxy': len(proxy),
        'cold': len(cold),
        'warm': warm_count,
        'warmCountKnown': warm_count_known,
        'warmSufficient': warm_sufficient,
        'p99SampleCount': warm_count,
        'p99Sufficient': p99_sufficient,
        'p99ComputedFromAllFrames': p99_from_all,
    },
    'latencyMs': {
        'cold': cold_stats,
        'warm': warm_stats,
        'warmProxy': proxy_stats,
    },
    'counters': counters,
    'ledger': {
        'status': ledger_status,
        'unaccountedRequests': unaccounted,
        'accountedOverflow': ledger_overflow,
        'cancelledOrDropped': (counters['cancelled_requests'] + counters['dropped_results']) if counters and not counters_missing else None,
        'notes': notes,
    },
    'antiCheat': {
        'countersMandatory': True,
        'coalesceIsCountedNotDropped': True,
        'dropsMustBeDisclosed': True,
        'strictModeFailsOnDrops': strict,
        'measuredSamplesWithinRecordedFrames': (len(measured) <= counters['recorded_frames']) if counters and not counters_missing else None,
        'lowLatencyWithDiscardedRequestsIsNotPASS': True,
    },
    'baseline': baseline,
    'gate': {
        'status': gate_status,
        'exitCode': exit_code,
        'metric': 'perceived user-input-to-present latency (ms)',
        'checks': checks,
        'notes': notes,
    },
    'notes': [
        'The gate never launches the product under test by itself; --harness is an explicit opt-in.',
        'An xctrace record is supporting evidence and is not the source of the latency numbers.',
        'A summary-only report cannot prove warm-sample sufficiency, so it is CONDITIONAL at best.',
        'No P99 is claimed when fewer than the required warm samples exist; p99Sufficient records that explicitly.',
    ],
}

with open(json_path, 'w', encoding='utf-8') as handle:
    json.dump(result, handle, indent=2, ensure_ascii=True)
    handle.write('\n')


def fmt(value):
    return 'n/a' if value is None else ('%.3f' % value)


lines = [
    'Aurora Studio - Apple M2 profiling gate',
    '',
    'gate        : %s (exit %d)' % (gate_status, exit_code),
    'device      : %s (match: %s)' % (gpu_name, device_match),
    'evidence    : %s (%s)' % (samples_path, shape),
    'samples     : measured %d, cold %d, warm %d (min %d), P99 needs %d -> sufficient: %s' % (
        len(measured), len(cold), warm_count, warm_min, p99_min, p99_sufficient),
    'warm latency: P50 %s ms, P95 %s ms, P99 %s ms' % (
        fmt(warm_stats.get('p50Ms') if warm_stats else None),
        fmt(warm_stats.get('p95Ms') if warm_stats else None),
        fmt(warm_stats.get('p99Ms') if warm_stats else None)),
    'xctrace     : %s (template %s)' % (trace_status, trace_template or 'n/a'),
    'counters    :',
]
if counters is not None:
    for key in REQUIRED_COUNTERS:
        lines.append('  %-20s %s' % (key, counters[key]))
    lines.append('  %-20s %s' % ('unaccounted', unaccounted))
    if counters['cancelled_requests'] is None or counters['dropped_results'] is None:
        lines.append('  %-20s %s' % ('cancelled+dropped', 'unknown (counters incomplete)'))
    else:
        lines.append('  %-20s %s' % ('cancelled+dropped', counters['cancelled_requests'] + counters['dropped_results']))
else:
    lines.append('  absent: counters are mandatory')
lines.append('checks      :')
for item in checks:
    lines.append('  %-22s %-5s %s' % (item['id'], item['status'], item['detail']))
if notes:
    lines.append('notes       :')
    for note in notes:
        lines.append('  - %s' % note)
lines.append('')
lines.append('json        : %s' % json_path)
with open(txt_path, 'w', encoding='utf-8') as handle:
    handle.write('\n'.join(lines) + '\n')

print('')
print('Apple M2 profiling gate: %s (exit %d)' % (gate_status, exit_code))
print('  warm P50/P95/P99 : %s / %s / %s ms' % (
    fmt(warm_stats.get('p50Ms') if warm_stats else None),
    fmt(warm_stats.get('p95Ms') if warm_stats else None),
    fmt(warm_stats.get('p99Ms') if warm_stats else None)))
print('  warm samples     : %d (min %d); P99 needs %d; sufficient=%s' % (
    warm_count, warm_min, p99_min, p99_sufficient))
if counters is not None:
    print('  counters         : input=%s queued=%s coalesced=%s cancelled=%s dropped=%s recorded=%s unaccounted=%s' % (
        counters['input_events'], counters['queued_requests'], counters['coalesced_inputs'],
        counters['cancelled_requests'], counters['dropped_results'], counters['recorded_frames'], unaccounted))
print('  json             : %s' % json_path)
for item in checks:
    if item['status'] in ('FAIL', 'WARN'):
        print('  %-5s %s: %s' % (item['status'], item['id'], item['detail']))
raise SystemExit(exit_code)
PY

exit $?
