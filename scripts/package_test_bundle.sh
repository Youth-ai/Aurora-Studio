#!/usr/bin/env bash
# Assemble the Aurora Studio next-round test bundle for one target.
#
# This is the POSIX counterpart of scripts/package_test_bundle.ps1. Both scripts
# generate byte-identical synthetic assets and reserve the same component slots.
# See the PowerShell script's comment-based help for the full contract.
#
# Targets: windows-x64, windows-arm64, macos-arm64, linux-x64, linux-arm64,
# android-arm64, ios, ipados, harmonyos. ios and ipados share the
# aarch64-apple-ios static library; the target name labels the device family.
#
# Usage:
#   ./scripts/package_test_bundle.sh --dry-run
#   ./scripts/package_test_bundle.sh --target linux-x64 --bin-dir target/x86_64-unknown-linux-gnu/release
#   ./scripts/package_test_bundle.sh --target android-arm64 --candidates-source /path/to/candidates.json
#   ./scripts/package_test_bundle.sh --target ipados --allow-missing-binaries
#   ./scripts/package_test_bundle.sh --target windows-x64 --dot-aape-source /path/to/dot-aape.json
#
# The bundle-manifest.json records version, Git SHA, toolchain, the AAPE backend
# vocabulary, the SHA256 of every checked-in kernel source, the legal model
# allowlist, runtime dependencies, diagnostic tools, device entry points, the
# four test checklists, test assets, the privacy summary and the Dot AAPE slot
# state. Missing binaries are marked reserved or missing; this script never
# writes a stub executable or fake data, and it runs nothing on a device.
#
set -euo pipefail
umask 022

fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

warn() {
    printf 'warning: %s\n' "$*" >&2
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
BUNDLE_SCHEMA='aurora-studio-test-bundle/1'
ASSET_COMMENT='# Aurora Studio synthetic test asset - generated deterministically; no third-party or personal data.'
LC_ALL=C
export LC_ALL

TARGET=''
VERSION=''
GIT_SHA=''
BIN_DIR=''
OUT_DIR=''
CANDIDATES_SOURCE=''
DOT_AAPE_SOURCE=''
DRY_RUN=0
FORCE=0
ALLOW_MISSING=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --target)            [ "$#" -ge 2 ] || fail '--target needs a value'; TARGET="$2"; shift 2 ;;
        --version)           [ "$#" -ge 2 ] || fail '--version needs a value'; VERSION="$2"; shift 2 ;;
        --git-sha)           [ "$#" -ge 2 ] || fail '--git-sha needs a value'; GIT_SHA="$2"; shift 2 ;;
        --bin-dir)           [ "$#" -ge 2 ] || fail '--bin-dir needs a value'; BIN_DIR="$2"; shift 2 ;;
        --out-dir)           [ "$#" -ge 2 ] || fail '--out-dir needs a value'; OUT_DIR="$2"; shift 2 ;;
        --candidates-source) [ "$#" -ge 2 ] || fail '--candidates-source needs a value'; CANDIDATES_SOURCE="$2"; shift 2 ;;
        --dot-aape-source)   [ "$#" -ge 2 ] || fail '--dot-aape-source needs a value'; DOT_AAPE_SOURCE="$2"; shift 2 ;;
        --dry-run)           DRY_RUN=1; shift ;;
        --force)             FORCE=1; shift ;;
        --allow-missing-binaries) ALLOW_MISSING=1; shift ;;
        -h|--help)
            sed -n '2,24p' "$0"
            exit 0 ;;
        *) fail "unknown argument: $1 (try --help)" ;;
    esac
done

sha256_of_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        fail 'sha256sum or shasum is required to compute checksums'
    fi
}

sha256_of_stdin() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | awk '{print $1}'
    else
        fail 'sha256sum or shasum is required to compute checksums'
    fi
}

host_os() {
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*|Windows_NT) printf 'windows' ;;
        Darwin) printf 'macos' ;;
        Linux) printf 'linux' ;;
        *) printf 'unknown' ;;
    esac
}

host_arch() {
    case "$(uname -m)" in
        x86_64|amd64) printf 'x64' ;;
        arm64|aarch64) printf 'arm64' ;;
        *) uname -m | tr '[:upper:]' '[:lower:]' ;;
    esac
}

# --- target table ----------------------------------------------------------
# Fields: triple | platform | kind | main artifacts (space separated)
target_triple() {
    case "$1" in
        windows-x64)   printf 'x86_64-pc-windows-msvc' ;;
        windows-arm64) printf 'aarch64-pc-windows-msvc' ;;
        macos-arm64)   printf 'aarch64-apple-darwin' ;;
        linux-x64)     printf 'x86_64-unknown-linux-gnu' ;;
        linux-arm64)   printf 'aarch64-unknown-linux-gnu' ;;
        android-arm64) printf 'aarch64-linux-android' ;;
        ios)           printf 'aarch64-apple-ios' ;;
        ipados)        printf 'aarch64-apple-ios' ;;
        harmonyos)     printf 'aarch64-unknown-linux-ohos' ;;
        *) fail "unknown target: $1 (windows-x64, windows-arm64, macos-arm64, linux-x64, linux-arm64, android-arm64, ios, ipados, harmonyos)" ;;
    esac
}

target_platform() {
    case "$1" in
        windows-*) printf 'windows' ;;
        macos-*) printf 'macos' ;;
        linux-*) printf 'linux' ;;
        android-*) printf 'android' ;;
        ios) printf 'ios' ;;
        ipados) printf 'ipados' ;;
        harmonyos) printf 'harmonyos' ;;
    esac
}

target_kind() {
    case "$1" in
        windows-*|macos-*|linux-*) printf 'desktop' ;;
        *) printf 'mobile' ;;
    esac
}

target_main_artifacts() {
    case "$1" in
        windows-x64|windows-arm64) printf 'aurora-studio.exe' ;;
        macos-arm64|linux-x64|linux-arm64) printf 'aurora-studio' ;;
        android-arm64) printf 'libaurora_portrait_ffi.so libaurora_portrait.a' ;;
        ios|ipados) printf 'libaurora_portrait.a' ;;
        harmonyos) printf 'libaurora_portrait_ohos.so libaurora_portrait.a' ;;
    esac
}

default_target() {
    case "$(host_os)" in
        windows) printf 'windows-x64' ;;
        macos) printf 'macos-arm64' ;;
        linux) if [ "$(host_arch)" = arm64 ]; then printf 'linux-arm64'; else printf 'linux-x64'; fi ;;
        *) printf 'windows-x64' ;;
    esac
}

# --- manifest data collectors ----------------------------------------------
# Everything below reads on-disk repository state only. Values that cannot be
# determined are recorded as 'unknown'; nothing is launched.

collect_toolchain() {
    TOOLCHAIN_RUSTC='unknown'
    TOOLCHAIN_RUSTC_HOST='unknown'
    TOOLCHAIN_CARGO='unknown'
    TOOLCHAIN_MSVC='not used on this host'
    TOOLCHAIN_XCODE='not used on this host'
    if command -v rustc >/dev/null 2>&1; then
        value="$(rustc --version 2>/dev/null | awk '{print $2}' | head -n 1)"
        [ -n "$value" ] && TOOLCHAIN_RUSTC="$value"
        value="$(rustc --version --verbose 2>/dev/null | sed -n 's/^host: //p' | head -n 1)"
        [ -n "$value" ] && TOOLCHAIN_RUSTC_HOST="$value"
    fi
    if command -v cargo >/dev/null 2>&1; then
        value="$(cargo --version 2>/dev/null | head -n 1)"
        [ -n "$value" ] && TOOLCHAIN_CARGO="$value"
    fi
    case "$(host_os)" in
        windows)
            vswhere=''
            # MSYS/Git Bash exports Windows variables upper-cased; native shells
            # keep the documented mixed case. Try both spellings.
            pf86="$(printenv 'ProgramFiles(x86)' 2>/dev/null || true)"
            [ -n "$pf86" ] || pf86="$(printenv 'PROGRAMFILES(X86)' 2>/dev/null || true)"
            if [ -n "$pf86" ] && [ -f "$pf86/Microsoft Visual Studio/Installer/vswhere.exe" ]; then
                vswhere="$pf86/Microsoft Visual Studio/Installer/vswhere.exe"
            fi
            install=''
            if [ -n "$vswhere" ]; then
                install="$("$vswhere" -latest -products '*' -property installationPath 2>/dev/null | head -n 1 | tr -d '\r')"
            fi
            if [ -n "$install" ] && [ -d "$install" ]; then
                # Glob the versioned toolset path instead of walking the whole
                # MSVC tree; the tree is large and `find` over it is slow on
                # MSYS.
                cl_path=''
                for candidate in "$install"/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe; do
                    [ -f "$candidate" ] && cl_path="$candidate"
                done
                if [ -n "$cl_path" ]; then
                    version="$(printf '%s' "$cl_path" | sed -n 's|.*/MSVC/\([0-9][0-9.]*\)/.*|\1|p')"
                    if [ -n "$version" ]; then TOOLCHAIN_MSVC="MSVC $version"; else TOOLCHAIN_MSVC='MSVC cl.exe present (version not captured)'; fi
                fi
            fi
            if [ "$TOOLCHAIN_MSVC" = 'not used on this host' ] && command -v cl.exe >/dev/null 2>&1; then
                TOOLCHAIN_MSVC='MSVC cl.exe on PATH (version not captured)'
            fi
            ;;
        macos)
            if command -v xcrun >/dev/null 2>&1; then
                value="$(xcrun --version 2>/dev/null | head -n 1)"
                [ -n "$value" ] && TOOLCHAIN_XCODE="$value"
            fi
            ;;
    esac
}

# BackendId vocabulary from aurora-performance-contracts (serde snake_case),
# with a per-backend "kernel sources exist" flag. A listed backend is not
# evidence that it ran; packaging launches no binary.
BACKEND_IDS='cpu cuda metal vulkan dx12 hip sycl opencl npu unknown'

backend_has_sources() {
    case "$1" in
        cuda)   [ -d "$ROOT/crates/engine/native/cuda" ] || [ -d "$ROOT/crates/portrait/native/cuda" ] ;;
        metal)  [ -d "$ROOT/crates/engine/native/metal" ] || [ -d "$ROOT/crates/portrait/native/metal" ] ;;
        vulkan) [ -d "$ROOT/crates/engine/native/wgsl" ] || [ -d "$ROOT/crates/portrait/native/wgsl" ] || [ -d "$ROOT/crates/portrait/native/vulkan" ] ;;
        dx12)   [ -d "$ROOT/crates/portrait/native/hlsl" ] ;;
        hip)    [ -d "$ROOT/crates/engine/native/hip" ] || [ -d "$ROOT/crates/portrait/native/hip" ] ;;
        sycl)   [ -d "$ROOT/crates/engine/native/intel" ] || [ -d "$ROOT/crates/portrait/native/intel" ] ;;
        *) return 1 ;;
    esac
}

primary_backend() {
    case "$1" in
        windows) printf 'dx12' ;;
        macos|ios|ipados) printf 'metal' ;;
        android|harmonyos|linux) printf 'vulkan' ;;
        *) printf 'cpu' ;;
    esac
}

# Kernel hashes: every checked-in kernel source, grouped by backend.
# Arrays are parallel (Bash 3.2 has no associative arrays). Hashing runs in one
# sha256sum/wc process: on MSYS, one process per file costs about a second each.
KERNEL_BACKEND=()
KERNEL_PATH=()
KERNEL_BYTES=()
KERNEL_SHA=()

collect_kernel_hashes() {
    # Groups mirror Get-KernelHashes in package_test_bundle.ps1: per backend,
    # every file from every listed dir/extension, then sorted by full relative
    # path (LC_ALL=C). That is why vulkan/ sorts before wgsl/.
    kernel_group() {
        backend="$1"
        shift
        group_files=''
        for pair in "$@"; do
            dir="${pair%:*}"
            ext="${pair##*:}"
            [ -d "$ROOT/$dir" ] || continue
            while IFS= read -r file; do
                [ -n "$file" ] || continue
                group_files="$group_files$dir/$(basename -- "$file")
"
            done <<EOF
$(find "$ROOT/$dir" -maxdepth 1 -type f -name "*$ext" 2>/dev/null)
EOF
        done
        [ -n "$group_files" ] || return 0
        while IFS= read -r rel; do
            [ -n "$rel" ] || continue
            full_paths+=("$ROOT/$rel")
            KERNEL_BACKEND+=("$backend")
            KERNEL_PATH+=("$rel")
        done <<EOF
$(printf '%s' "$group_files" | LC_ALL=C sort -u)
EOF
    }

    full_paths=()
    kernel_group cuda 'crates/engine/native/cuda:.ptx' 'crates/portrait/native/cuda:.ptx'
    kernel_group metal 'crates/engine/native/metal:.metal' 'crates/portrait/native/metal:.metal'
    kernel_group vulkan 'crates/engine/native/wgsl:.wgsl' 'crates/portrait/native/wgsl:.wgsl' 'crates/portrait/native/vulkan:.comp'
    kernel_group hip 'crates/engine/native/hip:.hip' 'crates/portrait/native/hip:.hip'
    kernel_group sycl 'crates/engine/native/intel:.cl' 'crates/portrait/native/intel:.cl'
    kernel_group dx12 'crates/portrait/native/hlsl:.hlsl'

    KERNEL_COUNT="${#full_paths[@]}"
    [ "$KERNEL_COUNT" -gt 0 ] || return 0

    if command -v sha256sum >/dev/null 2>&1; then
        hash_output="$(sha256sum -- "${full_paths[@]}")"
    elif command -v shasum >/dev/null 2>&1; then
        hash_output="$(shasum -a 256 -- "${full_paths[@]}")"
    else
        fail 'sha256sum or shasum is required to compute checksums'
    fi
    if [ "$KERNEL_COUNT" -gt 1 ]; then
        size_output="$(wc -c -- "${full_paths[@]}" | sed '$d')"
    else
        size_output="$(wc -c -- "${full_paths[@]}")"
    fi

    while IFS= read -r line; do
        [ -n "$line" ] || continue
        KERNEL_SHA+=("${line%% *}")
    done <<EOF
$hash_output
EOF
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        trimmed="${line#"${line%%[![:space:]]*}"}"
        KERNEL_BYTES+=("${trimmed%% *}")
    done <<EOF
$size_output
EOF
}

# Legal model allowlist: only the model_candidates mapping block and the
# fp16_sibling fallbacks name real models. Test literals such as
# "not-a-model.onnx" are outside those blocks and stay out of the list.
MODEL_NAMES=()

collect_model_allowlist() {
    source="$ROOT/crates/engine/src/aimask/mod.rs"
    [ -f "$source" ] || { MODEL_COUNT=0; return 0; }
    extracted="$(awk '
        /fn[[:space:]]+model_candidates/ { inmapping=1 }
        /fn[[:space:]]+fp16_sibling/     { infp16=1 }
        (inmapping || infp16) {
            line=$0
            while (match(line, /"[A-Za-z0-9_.-]+\.onnx"/)) {
                token=substr(line, RSTART+1, RLENGTH-2)
                if (!(token in seen)) { seen[token]=1; print token }
                line=substr(line, RSTART+RLENGTH)
            }
        }
        inmapping && /^[[:space:]]*_[[:space:]]*=>[[:space:]]*"AIModels\/Common"/ { inmapping=0 }
        infp16 && /^}/ { infp16=0 }
    ' "$source")"
    if [ -n "$extracted" ]; then
        while IFS= read -r name; do
            [ -n "$name" ] && MODEL_NAMES+=("$name")
        done <<EOF
$extracted
EOF
    fi
    MODEL_COUNT="${#MODEL_NAMES[@]}"
}

# Diagnostic tools: real engine binaries, located in the same search dirs.
TOOL_NAMES=('aurora-hardware-registry' 'aurora_device_check' 'aimask_probe' 'demosaic_probe' 'eye_probe')
TOOL_DESC=(
    'Performance-report collector; serves the read-only Dot AutoTune export.'
    'Non-interactive backend/inference device probe.'
    'ONNX segmentation model availability and session probe.'
    'RAW demosaic stage probe.'
    'Closed-eye detection probe.'
)
TOOL_STATUS=()
TOOL_PATHS=()

collect_diagnostic_tools() {
    exe=''
    case "$TARGET" in windows-*) exe='.exe' ;; esac
    index=0
    while [ "$index" -lt "${#TOOL_NAMES[@]}" ]; do
        file="${TOOL_NAMES[$index]}$exe"
        if path="$(find_artifact "$file")"; then
            TOOL_STATUS+=('included')
            TOOL_PATHS+=("$path")
        else
            TOOL_STATUS+=('missing')
            TOOL_PATHS+=('')
        fi
        index=$((index + 1))
    done
    TOOL_COUNT="${#TOOL_STATUS[@]}"
    TOOL_INCLUDED=0
    for status in "${TOOL_STATUS[@]}"; do
        [ "$status" = included ] && TOOL_INCLUDED=$((TOOL_INCLUDED + 1))
    done
    return 0
}

contract_version() {
    source="$ROOT/crates/perf-contracts/src/lib.rs"
    if [ -f "$source" ]; then
        version="$(sed -n 's/.*CONTRACT_VERSION[[:space:]]*:[[:space:]]*&str[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$source" | head -n 1)"
        [ -n "$version" ] && { printf '%s' "$version"; return 0; }
    fi
    printf 'unknown'
}

# Runtime dependencies: load-time expectations of the built binary, never
# bundled. Emitted one per line as name|role|source.
collect_runtime_dependencies() {
    case "$PLATFORM" in
        windows)
            RUNTIME_DEPENDENCIES='onnxruntime|AI inference runtime|operator-supplied; loaded at run time from runtime/onnxruntime/ or the Capture One installation
libraw-25.dll|RAW decoding (plus its MSYS2 mingw64 runtime DLLs)|operator-supplied; built by scripts/build-libraw-windows.ps1 into vendor/libraw
d3d12.dll / dxgi.dll / d3dcompiler_47.dll|Direct3D 12 compute|ships with Windows 10/11
OpenCL.dll|optional OpenCL probe|ships with the GPU driver
Microsoft Visual C++ Redistributable|MSVC C/C++ runtime|required on the test machine'
            ;;
        macos|ios|ipados)
            RUNTIME_DEPENDENCIES='libonnxruntime*.dylib|AI inference runtime|operator-supplied; discovered via the libonnxruntime search list
Metal / Metal Performance Shaders|GPU compute|ships with macOS / iOS / iPadOS'
            ;;
        android)
            RUNTIME_DEPENDENCIES='libEGL.so / libGLESv3.so / Vulkan loader|GPU compute|ships with Android
libc++_static.a (NDK)|C++ runtime the JNI bridge is linked against|linked statically at build time by scripts/build_all_platforms.ps1 (-DANDROID_STL=c++_static); nothing to install on the device'
            ;;
        harmonyos)
            RUNTIME_DEPENDENCIES='Vulkan loader / NNRt|GPU compute and neural runtime|ships with HarmonyOS NEXT'
            ;;
        linux)
            RUNTIME_DEPENDENCIES='libonnxruntime.so|AI inference runtime|operator-supplied
Vulkan loader (libvulkan.so.1)|GPU compute|ships with the GPU driver'
            ;;
        *)
            RUNTIME_DEPENDENCIES=''
            ;;
    esac
}

# --- device entry points and test checklists (G06/J02) ----------------------
# The same C ABI surface is used by iOS/iPadOS, Android and HarmonyOS. The
# harness that drives it differs per platform; none of it is built or run here.
FFI_HEADER="$ROOT/crates/portrait/native/include/aurora_portrait_ffi.h"
FFI_HEADER_PRESENT=0
FFI_SYMBOL_COUNT=0
FFI_SYMBOLS=()
collect_ffi_symbols() {
    [ -f "$FFI_HEADER" ] || return 0
    FFI_HEADER_PRESENT=1
    # No \b: BSD grep (macOS) does not portably support it, and every symbol
    # starts with aurora_, so the prefix is the boundary.
    extracted="$(grep -oE 'aurora_[a-z0-9_]+[[:space:]]*\(' "$FFI_HEADER" 2>/dev/null | sed 's/[[:space:]]*($//' | LC_ALL=C sort -u)"
    if [ -n "$extracted" ]; then
        while IFS= read -r name; do
            [ -n "$name" ] && FFI_SYMBOLS+=("$name")
        done <<EOF
$extracted
EOF
    fi
    FFI_SYMBOL_COUNT="${#FFI_SYMBOLS[@]}"
}

# Device harness state. DEVICE_HARNESS_FILE is resolved after the target is.
DEVICE_HARNESS_STATUS='reserved'
DEVICE_HARNESS_PATH=''
collect_device_harness() {
    if path="$(find_artifact "$DEVICE_HARNESS_FILE")"; then
        DEVICE_HARNESS_STATUS='included'
        DEVICE_HARNESS_PATH="$path"
    fi
}

# Small label helpers, so no printf nests another printf in its arguments.
device_state_label() {
    if [ "$DEVICE_HARNESS_STATUS" = included ]; then printf 'INCLUDED'; else printf 'RESERVED'; fi
}
ffi_present_label() {
    if [ "$FFI_HEADER_PRESENT" -eq 1 ]; then printf 'present'; else printf 'missing'; fi
}
ffi_present_json() {
    if [ "$FFI_HEADER_PRESENT" -eq 1 ]; then printf 'true'; else printf 'false'; fi
}
device_included_json() {
    if [ "$DEVICE_HARNESS_STATUS" = included ]; then printf '3'; else printf '0'; fi
}

# One line per checklist item: id|driver|expect
# The four checklists mirror Get-TestChecklists in package_test_bundle.ps1.
CHECK_THERMAL=(
    'thermal-nominal|aurora_notify_thermal_state(Nominal)|dispatch_budget_percent = 100; accelerator backends allowed'
    'thermal-fair|aurora_notify_thermal_state(Fair)|budget = 80%; at most 2 in-flight dispatches'
    'thermal-serious|aurora_notify_thermal_state(Serious)|budget = 50%; GPU backends rejected (RejectedThermal); NPU still allowed'
    'thermal-critical|aurora_notify_thermal_state(Critical)|budget = 25%; every accelerator rejected; CPU reference keeps working'
    'thermal-recovery|aurora_notify_thermal_state(Nominal) after Critical|budget returns to 100%; the previous plan is not reused as evidence'
    'thermal-invalid|aurora_notify_thermal_state(99)|returns AURORA_STATUS_INVALID_ARGUMENT; state unchanged'
)
CHECK_LOW_MEMORY=(
    'memory-normal|aurora_notify_memory_pressure(Normal)|VRAM 100%, staging 100%'
    'memory-warning|aurora_notify_memory_pressure(Warning)|VRAM 35%, staging 25%, budget 60%'
    'memory-critical|aurora_notify_memory_pressure(Critical)|VRAM 10%, staging 5%, budget 25%; accelerators rejected (RejectedMemory)'
    'memory-tiled-fallback|aurora_process_rgba8 under Warning|receipt.tiled_fallback = 1; pixels still byte-exact against the CPU reference'
    'memory-combined|Fair + Warning|budget = 48% (80% * 60%), one in-flight dispatch'
    'memory-invalid|aurora_notify_memory_pressure(7)|returns AURORA_STATUS_INVALID_ARGUMENT; state unchanged'
)
CHECK_LONG_RUN=(
    'soak-session-churn|create/destroy sessions and cancel tokens in a loop|no handle leak (aurora_session_destroy of a stale handle returns InvalidHandle), no panic across the FFI'
    'soak-steady-render|repeat aurora_process_rgba8 at a fixed resolution for the soak window|RSS and VRAM plateau; no monotonic growth in receipt.memory_passes'
    'soak-thermal-cycle|cycle thermal states Nominal..Critical while rendering|each transition applies the documented budget; no torn frames'
    'soak-pressure-cycle|cycle memory pressure Normal..Critical while rendering|tiled fallback engages and releases; output stays byte-exact'
    'soak-long-run|run for the configured long-run duration|no crash, no watchdog kill, device temperature reported by the OS not inferred'
)
CHECK_CANCELLATION=(
    'cancel-before-dispatch|aurora_cancel_token_cancel then aurora_process_rgba8 with cancel_token|AURORA_STATUS_CANCELLED; destination buffer is not written'
    'cancel-idempotent|aurora_cancel_token_cancel twice|both calls return AURORA_STATUS_OK'
    'cancel-unknown-token|aurora_cancel_token_is_cancelled(u64::MAX)|AURORA_STATUS_INVALID_HANDLE; no pixels touched'
    'cancel-token-destroy|aurora_cancel_token_destroy twice|first OK, second INVALID_HANDLE'
    'cancel-mid-flight|cancel a token while a dispatch is in flight|the in-flight frame may finish; no later frame uses the cancelled token; pending keeps only the newest value'
    'cancel-strict-mode|cancel under ExecutionMode::Strict|cancellation is not reported as StrictRejected; status is CANCELLED'
)

# Escape the six JSON-significant ASCII characters; the payload is ASCII.
# Defined before the checklist writers so they do not depend on a later
# definition, and before the manifest that also uses it.
json_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/\t/\\t/g' -e 's/\r/\\r/g'
}

# Emit one checklist JSON file. $1 = file name stem, $2 = title, $3.. = items.
emit_checklist() {
    stem="$1"
    title="$2"
    shift 2
    {
        printf '{\n'
        printf '  "schema": "aurora-studio-test-checklist/1",\n'
        printf '  "name": "%s",\n' "$stem"
        printf '  "title": "%s",\n' "$title"
        printf '  "target": "%s",\n' "$TARGET"
        printf '  "targetTriple": "%s",\n' "$TRIPLE"
        printf '  "platform": "%s",\n' "$PLATFORM"
        printf '  "items": [\n'
        first=1
        for item in "$@"; do
            id="${item%%|*}"
            rest="${item#*|}"
            driver="${rest%%|*}"
            expect="${rest#*|}"
            [ "$first" -eq 1 ] || printf ',\n'
            printf '    {"id": "%s", "driver": "%s", "expect": "%s"}' "$id" "$(json_escape "$driver")" "$(json_escape "$expect")"
            first=0
        done
        printf '\n  ],\n'
        printf '  "executed": false,\n'
        printf '  "note": "Checklist only. The packager runs nothing on a device and marks no item passed."\n'
        printf '}\n'
    } > "$BUNDLE_DIR/test-checklists/$stem.json"
}

# --- other hardware platforms (F05) -----------------------------------------
# One line per platform, '|' separated, mirroring Get-HardwarePlatformFacts in
# package_test_bundle.ps1:
#   id|display|backend|status|reason|hardware|sdk|host|buildEntry|restore1;restore2|evidence1;evidence2
# The dual-machine round only has a Windows RTX 4070 Ti and a macOS Apple M2;
# every other platform is BLOCKED (no hardware) or UNVERIFIED (compiles, never
# ran on that hardware). A state here is never a pass.
HW_PLATFORMS=(
    'amd-hip-rocm|AMD HIP / ROCm|hip|BLOCKED|No AMD GPU and no ROCm/HIP runtime on either profiling machine.|AMD Radeon (RDNA2/RDNA3) GPU with a ROCm-supported Windows or Linux driver|ROCm/HIP SDK with hipcc and the matching runtime|Linux host (preferred) or Windows with the HIP SDK|scripts/build_hip_kernels.ps1 / scripts/build_hip_kernels.sh (kernel sources only)|Install ROCm/HIP and confirm hipcc --version reports the target GPU arch.;Build crates/engine/native/hip and crates/portrait/native/hip with build_hip_kernels.;Run the device-detection harness and confirm hip is declared, not inferred.;Run the correctness suite against the CPU reference, then the performance gate.|device-detection receipt showing backend=hip;correctness byte-exact vs CPU reference;warm P50/P95/P99 with request counters'
    'intel-level-zero|Intel Level Zero|sycl|BLOCKED|No Intel Arc GPU and no oneAPI Level Zero loader on either profiling machine.|Intel Arc / Data Center GPU with a Level Zero driver|oneAPI DPC++/Level Zero SDK (ze_loader, ze_intel_gpu)|Windows or Linux host with an Intel Arc GPU|scripts/build_intel_sycl.ps1 (SYCL kernel sources only)|Install the Intel GPU driver and oneAPI Level Zero runtime, then confirm zeinfo/ze_loader is loadable.;Build the intel kernel sources with build_intel_sycl.;Declare sycl through the device-detection harness, then confirm the loader selects the Arc device.;Run correctness against the CPU reference, then the performance gate.|device-detection receipt showing backend=sycl;correctness byte-exact vs CPU reference;warm P50/P95/P99 with request counters'
    'intel-openvino|Intel OpenVINO|npu|BLOCKED|No Intel NPU (Core Ultra / Meteor Lake+) and no OpenVINO runtime on either profiling machine.|Intel Core Ultra (Meteor Lake or newer) with an NPU, or an Intel GPU OpenVINO target|OpenVINO runtime with the NPU or GPU plugin|Windows or Linux host with an Intel NPU/GPU and OpenVINO|No dedicated build script in this repository; ONNX Runtime is the current inference path.|Install OpenVINO and confirm the NPU or GPU plugin enumerates.;Map the ONNX model set onto the OpenVINO plugin and record the device string.;Declare npu through the device-detection harness only when the plugin actually executes.;Record inference receipts distinguishing CPU/GPU/NPU execution.|device-detection receipt showing backend=npu;inference receipt with the executed device;correctness vs the CPU reference'
    'android-vulkan|Android Vulkan|vulkan|UNVERIFIED|The Vulkan compute path compiles, but no Android device with a Vulkan driver has run it.|Android device with a Vulkan 1.1+ driver (Adreno/Mali/Immortalis)|Android NDK for the build; the Vulkan loader ships with the device|Any host for the build; the device must be attached for the run|scripts/build_all_platforms.ps1 -Target android-arm64 (compiles libaurora_portrait_ffi.so)|Connect an Android device with a Vulkan driver, then confirm vulkaninfo reports the device.;Install the built libaurora_portrait_ffi.so through the JNI bridge.;Run the device-detection harness, then confirm vulkan is declared and a pipeline is created.;Run correctness against the CPU reference, then the performance gate with counters.|device-detection receipt showing backend=vulkan;correctness byte-exact vs CPU reference;warm P50/P95/P99 with request counters'
    'android-qnn|Qualcomm QNN / QAIRT|npu|BLOCKED|No Qualcomm Snapdragon device and no QNN SDK on either profiling machine.|Qualcomm Snapdragon device with an HTP/NPU|Qualcomm QNN / QAIRT SDK and a device-matched HTP library|Any host for the build; a Snapdragon device is required for the run|scripts/build_all_platforms.ps1 -Target android-arm64 (JNI bridge only)|Install the QNN SDK and stage the matching HTP libraries for the device.;Load and validate the quantized model through QNN, then record the quantization check.;Declare npu through the device-detection harness only when the HTP context executes.;Record inference receipts distinguishing CPU/GPU/NPU execution.|device-detection receipt showing backend=npu;QNN inference receipt with quantization result;correctness vs the CPU reference'
    'ios|iOS|metal|UNVERIFIED|The Metal compute path compiles for aarch64-apple-ios, but no iPhone has run it.|iPhone with an A-series/M-series chip on iOS 16+|Xcode with the iphoneos SDK; a signing identity for device install|macOS host with Xcode; an iPhone is required for the run|scripts/build_all_platforms.ps1 -Target ios (macOS host)|Build libaurora_portrait.a with the iphoneos SDK and link it through the SwiftPM bridge.;Install the XCTest bundle on a real iPhone, then confirm Metal device enumeration.;Run the device-detection harness, then confirm metal is declared, not assumed from the OS.;Run correctness against the CPU reference, then the performance gate with counters.|device-detection receipt showing backend=metal;correctness byte-exact vs CPU reference;warm P50/P95/P99 with request counters'
    'ipados|iPadOS|metal|UNVERIFIED|Shares the aarch64-apple-ios library; no iPad has run it.|iPad with an M-series or A-series chip on iPadOS 16+|Xcode with the iphoneos SDK; a signing identity for device install|macOS host with Xcode; an iPad is required for the run|scripts/build_all_platforms.ps1 -Target ipados (macOS host)|Build libaurora_portrait.a and link it through the SwiftPM bridge into a tablet app bundle.;Install the XCTest bundle on a real iPad, then confirm Metal device enumeration.;Run the device-detection harness, then confirm metal is declared and the tablet family is selected.;Run correctness against the CPU reference, then the performance gate with counters.|device-detection receipt showing backend=metal;correctness byte-exact vs CPU reference;warm P50/P95/P99 with request counters'
    'harmonyos|HarmonyOS|vulkan|UNVERIFIED|The OHOS Vulkan path compiles through scripts/build_ohos_native.ps1, but no HarmonyOS device has run it.|HarmonyOS NEXT device with a Vulkan driver|OHOS Native SDK (node_api.h) for the build; the Vulkan loader ships with the device|Windows/macOS/Linux host with the OHOS SDK; a HarmonyOS device is required for the run|scripts/build_ohos_native.ps1 (delegated by build_all_platforms.ps1 -Target harmonyos)|Build libaurora_portrait_ohos.so with the OHOS Native SDK.;Install the NAPI test page on a real HarmonyOS NEXT device.;Run the device-detection harness, then confirm vulkan is declared and the shader ABI is accepted.;Run correctness against the CPU reference, then the performance gate with counters.|device-detection receipt showing backend=vulkan;correctness byte-exact vs CPU reference;warm P50/P95/P99 with request counters'
)
HW_ON_HAND='windows-x64 (NVIDIA RTX 4070 Ti)|macos-arm64 (Apple M2)'
HW_BLOCKED_COUNT=0
HW_UNVERIFIED_COUNT=0
for entry in "${HW_PLATFORMS[@]}"; do
    case "${entry#*|*|*|}" in
        BLOCKED*) HW_BLOCKED_COUNT=$((HW_BLOCKED_COUNT + 1)) ;;
        UNVERIFIED*) HW_UNVERIFIED_COUNT=$((HW_UNVERIFIED_COUNT + 1)) ;;
    esac
done

# Emit a JSON array of strings from a ';'-separated list.
json_string_array() {
    printf '['
    first_item=1
    old_ifs="$IFS"
    IFS=';'
    for item in $1; do
        [ -n "$item" ] || continue
        [ "$first_item" -eq 1 ] || printf ', '
        printf '"%s"' "$(json_escape "$item")"
        first_item=0
    done
    IFS="$old_ifs"
    printf ']'
}

emit_hardware_platforms() {
    {
        printf '{\n'
        printf '  "schema": "aurora-studio-hardware-platforms/1",\n'
        printf '  "target": "%s",\n' "$TARGET"
        printf '  "targetTriple": "%s",\n' "$TRIPLE"
        printf '  "generatedBy": "scripts/package_test_bundle.sh",\n'
        printf '  "note": "Only windows-x64 (RTX 4070 Ti) and macos-arm64 (Apple M2) have hardware in this round. Every other platform is recorded as BLOCKED (no hardware) or UNVERIFIED (compiles, never ran on that hardware). A state here is never a pass.",\n'
        printf '  "hardwareOnHand": ['
        first_item=1
        old_ifs="$IFS"; IFS='|'
        for item in $HW_ON_HAND; do
            [ "$first_item" -eq 1 ] || printf ', '
            printf '"%s"' "$(json_escape "$item")"
            first_item=0
        done
        IFS="$old_ifs"
        printf '],\n'
        printf '  "statusVocabulary": {\n'
        printf '    "BLOCKED": "No hardware or runtime for this platform exists on the profiling machines. The platform cannot be tested until the required hardware is supplied.",\n'
        printf '    "UNVERIFIED": "The platform compiles, but no run on that hardware has produced evidence. Compilation is not device evidence.",\n'
        printf '    "DEVICE_OK": "A real device run produced a receipt. Never written by the packager."\n'
        printf '  },\n'
        printf '  "platforms": [\n'
        first_platform=1
        for entry in "${HW_PLATFORMS[@]}"; do
            old_ifs="$IFS"; IFS='|'
            # shellcheck disable=SC2086
            set -- $entry
            IFS="$old_ifs"
            p_id="$1"; p_display="$2"; p_backend="$3"; p_status="$4"; p_reason="$5"
            p_hardware="$6"; p_sdk="$7"; p_host="$8"; p_build="$9"; p_restore="${10}"; p_evidence="${11}"
            [ "$first_platform" -eq 1 ] || printf ',\n'
            printf '    {\n'
            printf '      "id": "%s",\n' "$(json_escape "$p_id")"
            printf '      "displayName": "%s",\n' "$(json_escape "$p_display")"
            printf '      "backend": "%s",\n' "$(json_escape "$p_backend")"
            printf '      "status": "%s",\n' "$p_status"
            printf '      "statusBasis": "This round has no hardware for this platform; the state is recorded, not observed.",\n'
            printf '      "blockingReason": "%s",\n' "$(json_escape "$p_reason")"
            printf '      "resume": {\n'
            printf '        "requiredHardware": "%s",\n' "$(json_escape "$p_hardware")"
            printf '        "requiredSdk": "%s",\n' "$(json_escape "$p_sdk")"
            printf '        "hostRequirement": "%s",\n' "$(json_escape "$p_host")"
            printf '        "buildEntry": "%s",\n' "$(json_escape "$p_build")"
            printf '        "restoreSteps": '
            json_string_array "$p_restore"
            printf ',\n'
            printf '        "evidenceToCollect": '
            json_string_array "$p_evidence"
            printf '\n      },\n'
            printf '      "claimedInThisBundle": false\n'
            printf '    }'
            first_platform=0
        done
        printf '\n  ]\n}\n'
    } > "$BUNDLE_DIR/hardware-platforms.json"

    {
        printf '# Other hardware platforms (F05)\n\n'
        printf 'This bundle is assembled on one of two machines: Windows + RTX 4070 Ti, or\n'
        printf 'macOS + Apple M2. Every other platform below is recorded with an explicit\n'
        printf 'state. The packager never writes a passing state.\n\n'
        printf '| Platform | Backend | Status | Resume when hardware exists |\n'
        printf '|---|---|---|---|\n'
        for entry in "${HW_PLATFORMS[@]}"; do
            old_ifs="$IFS"; IFS='|'
            # shellcheck disable=SC2086
            set -- $entry
            IFS="$old_ifs"
            printf '| %s | %s | %s | %s |\n' "$2" "$3" "$4" "$6"
        done
        printf '\n## Restore-to-test guide fields\n\n'
        printf 'Each platform in `hardware-platforms.json` carries a `resume` object:\n\n'
        printf -- '- `requiredHardware` - the device or GPU that must be present;\n'
        printf -- '- `requiredSdk` - the SDK/runtime to install;\n'
        printf -- '- `hostRequirement` - the host OS/architecture the build needs;\n'
        printf -- '- `buildEntry` - the checked-in build script for the platform;\n'
        printf -- '- `restoreSteps` - the ordered steps to bring the platform to a run;\n'
        printf -- '- `evidenceToCollect` - the receipts that would move it off BLOCKED/UNVERIFIED.\n\n'
        printf 'BLOCKED means no hardware exists. UNVERIFIED means it compiles but has\n'
        printf 'never run on that hardware. Neither is device, parity or performance\n'
        printf 'evidence; do not copy an expectation into a result.\n'
        printf '\n## Profiling gate for the two machines on hand\n\n'
        printf 'The dual-machine profiling gate (A06) is a separate step, not part of\n'
        printf 'packaging:\n\n'
        printf -- '- Windows RTX 4070 Ti: `scripts/profile_rtx4070ti.ps1 -SamplesPath <frames.json>`\n'
        printf -- '- macOS Apple M2: `scripts/profile_apple_m2.sh --samples <frames.json>`\n\n'
        printf 'Both require at least 100 warm samples for a PASS and 300 for a\n'
        printf 'stable P99. Missing input/coalesce/cancel/drop counters are a FAIL.\n'
        printf 'Cancelled or dropped requests keep the run CONDITIONAL at best, and\n'
        printf -- '-StrictNoDrops / --strict-no-drops turns them into a FAIL, so a low\n'
        printf 'latency cannot be produced by silently discarding requests.\n'
    } > "$BUNDLE_DIR/hardware-platforms.md"
}

# --- resolve plan -----------------------------------------------------------
[ -n "$TARGET" ] || TARGET="$(default_target)"
TRIPLE="$(target_triple "$TARGET")"
PLATFORM="$(target_platform "$TARGET")"
KIND="$(target_kind "$TARGET")"
MAIN_ARTIFACTS="$(target_main_artifacts "$TARGET")"

# The harness name and the checklist headers depend on TARGET/TRIPLE/PLATFORM,
# so they are resolved only after those are known (the arrays above are
# target-independent data). DEVICE_HARNESS keeps its default for desktop.
DEVICE_HARNESS='aurora-device-check'
case "$TARGET" in
    android-*) DEVICE_HARNESS='aurora-device-check-android' ;;
    ios)       DEVICE_HARNESS='aurora-device-check-ios' ;;
    ipados)    DEVICE_HARNESS='aurora-device-check-ipados' ;;
    harmonyos) DEVICE_HARNESS='aurora-device-check-ohos' ;;
esac
DEVICE_ENTRY_EXE=''
case "$TARGET" in windows-*) DEVICE_ENTRY_EXE='.exe' ;; esac
DEVICE_HARNESS_FILE="$DEVICE_HARNESS$DEVICE_ENTRY_EXE"

if [ -z "$VERSION" ]; then
    VERSION="$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version[[:space:]]*=[[:space:]]*"\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -n 1)"
fi
[ -n "$VERSION" ] || fail 'cannot read [workspace.package] version from Cargo.toml; pass --version'
printf '%s' "$VERSION" | grep -Eq '^[0-9]+(\.[0-9]+){1,3}$' || fail "version '$VERSION' is not a dotted numeric version"

GIT_DIRTY=0
if [ -z "$GIT_SHA" ]; then
    if command -v git >/dev/null 2>&1; then
        GIT_SHA="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)"
        if [ -n "$GIT_SHA" ]; then
            GIT_DIRTY="$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
            GIT_SHA="$(printf '%s' "$GIT_SHA" | tr '[:upper:]' '[:lower:]')"
        else
            GIT_SHA='unknown'
        fi
    else
        GIT_SHA='unknown'
    fi
else
    printf '%s' "$GIT_SHA" | grep -Eq '^[0-9a-fA-F]{7,40}$' || fail '--git-sha must be a 7-40 character hexadecimal revision'
    GIT_SHA="$(printf '%s' "$GIT_SHA" | tr '[:upper:]' '[:lower:]')"
    if command -v git >/dev/null 2>&1; then
        GIT_DIRTY="$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    fi
fi
SHORT_SHA="$GIT_SHA"
case "$SHORT_SHA" in
    unknown|'') SHORT_SHA='unknown' ;;
    *) SHORT_SHA="$(printf '%s' "$SHORT_SHA" | cut -c1-7)" ;;
esac

BUNDLE_NAME="aurora-studio-test-$TARGET-$VERSION"
if [ -z "$OUT_DIR" ]; then
    OUT_DIR="$ROOT/target/test-bundles"
fi
case "$OUT_DIR" in
    /*) ;;
    *) OUT_DIR="$ROOT/$OUT_DIR" ;;
esac
BUNDLE_DIR="$OUT_DIR/$BUNDLE_NAME"

TARGET_ROOT="${CARGO_TARGET_DIR:-$ROOT/target}"
case "$TARGET_ROOT" in
    /*) ;;
    *) TARGET_ROOT="$ROOT/$TARGET_ROOT" ;;
esac

SEARCH_DIRS=()
if [ -n "$BIN_DIR" ]; then
    [ -d "$BIN_DIR" ] || fail "--bin-dir not found: $BIN_DIR"
    SEARCH_DIRS+=("$(cd -- "$BIN_DIR" && pwd -P)")
else
    SEARCH_DIRS+=(
        "$TARGET_ROOT/$TRIPLE/release"
        "$TARGET_ROOT/release"
        "$ROOT/dist"
        "$ROOT/target/dist"
        "$ROOT/target/ohos/dist"
        "$ROOT/build/android-arm64"
    )
fi

find_artifact() {
    name="$1"
    for dir in "${SEARCH_DIRS[@]}"; do
        if [ -n "$dir" ] && [ -f "$dir/$name" ]; then
            (cd -- "$(dirname -- "$dir/$name")" && printf '%s/%s\n' "$(pwd -P)" "$(basename -- "$name")")
            return 0
        fi
    done
    return 1
}

FOUND_MAIN=()
for name in $MAIN_ARTIFACTS; do
    if path="$(find_artifact "$name")"; then
        FOUND_MAIN+=("$name|$path")
    fi
done
MAIN_INCLUDED=0
[ "${#FOUND_MAIN[@]}" -gt 0 ] && MAIN_INCLUDED=1

# Reserved components. No stub executable is ever created.
OPTIONAL_NAMES=('Hardware Diagnostic' 'Benchmark Suite' 'Report Client')
OPTIONAL_FILES=("hardware-diagnostic" "benchmark-suite" "report-client")
OPTIONAL_DESC=(
    'Standalone backend/device diagnostic probe for the test machine.'
    'Repeatable warm/cold timing and quality-comparison harness.'
    'Opt-in reporting client; uploads must stay disabled by default.'
)
OPTIONAL_REASON=(
    'no build target exists in this repository yet; slot reserved for the next round'
    'no build target exists in this repository yet; slot reserved for the next round'
    'no build target exists in this repository yet; reserved, and no uploader is shipped'
)
case "$TARGET" in
    windows-*) OPTIONAL_FILES=("hardware-diagnostic.exe" "benchmark-suite.exe" "report-client.exe") ;;
esac

FOUND_OPTIONAL=()
for index in 0 1 2; do
    if path="$(find_artifact "${OPTIONAL_FILES[$index]}")"; then
        FOUND_OPTIONAL+=("$index|${OPTIONAL_FILES[$index]}|$path")
    fi
done

CANDIDATE_STATE='reserved'
CANDIDATE_COUNT=0
CANDIDATE_COUNT_KNOWN=0
if [ -n "$CANDIDATES_SOURCE" ]; then
    [ -f "$CANDIDATES_SOURCE" ] || fail "--candidates-source not found: $CANDIDATES_SOURCE"
    CANDIDATE_STATE='included'
    # 'command -v python3' is not enough: on Windows the Microsoft Store
    # app-execution alias satisfies it but exits non-zero, so a plain
    # '|| printf 0' would silently turn a real export into 0 records.
    # Only accept a plain non-negative integer from a Python that actually
    # ran; otherwise report the count as unknown rather than inventing 0.
    candidate_python=''
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 \
            && "$candidate" -c 'import sys' >/dev/null 2>&1; then
            candidate_python="$candidate"
            break
        fi
    done
    if [ -n "$candidate_python" ]; then
        # The Python probe is the single source of truth for both shape and
        # count, so the old grep pre-filter is gone: it rejected a valid export
        # that starts with a UTF-8 BOM and accepted files whose 'candidates'
        # token appeared in a comment or a string. Exit codes mirror the
        # PowerShell script: 0 = counted, 3 = a 'candidates' key that is not a
        # list (count unknown), 4 = unreadable or invalid JSON, 5 = neither an
        # array nor an object with a 'candidates' key.
        candidate_out="$("$candidate_python" - "$CANDIDATES_SOURCE" <<'PY' 2>/dev/null
import json, sys
# utf-8-sig accepts a byte-order mark as well as plain UTF-8, matching the
# PowerShell reader, so a BOM does not turn a real export into 'unknown'.
try:
    with open(sys.argv[1], 'r', encoding='utf-8-sig') as handle:
        data = json.load(handle)
except (OSError, ValueError):
    raise SystemExit(4)
if isinstance(data, list):
    print(len(data))
    raise SystemExit(0)
if not isinstance(data, dict) or 'candidates' not in data:
    raise SystemExit(5)
items = data['candidates']
# A non-list 'candidates' value is not an empty registry. Say so explicitly
# instead of inventing 0 records.
if not isinstance(items, list):
    raise SystemExit(3)
print(len(items))
PY
)" && candidate_rc=0 || candidate_rc=$?
        # The exit code is checked before the digits so a broken export is never
        # mistaken for a number and never read as 0 records.
        case "$candidate_rc" in
            0) case "$candidate_out" in
                   ''|*[!0-9]*) warn 'the candidate export could not be parsed: the record count is reported as unknown' ;;
                   *) CANDIDATE_COUNT="$candidate_out"; CANDIDATE_COUNT_KNOWN=1 ;;
               esac ;;
            3) warn 'the candidate export has no candidates array: the record count is reported as unknown' ;;
            4) fail "--candidates-source is not valid JSON: $CANDIDATES_SOURCE" ;;
            5) fail "--candidates-source must be a JSON array or an object with a 'candidates' array: $CANDIDATES_SOURCE" ;;
            *) warn 'the candidate export could not be read: the record count is reported as unknown' ;;
        esac
    else
        warn 'no working Python interpreter was found: the candidate record count is reported as unknown'
    fi
fi

DOT_AAPE_STATE='reserved'
DOT_AAPE_COUNT=0
DOT_AAPE_FILE='dot-aape/dot-aape.pending.json'
if [ -n "$DOT_AAPE_SOURCE" ]; then
    [ -f "$DOT_AAPE_SOURCE" ] || fail "--dot-aape-source not found: $DOT_AAPE_SOURCE"
    DOT_AAPE_STATE='included'
    DOT_AAPE_COUNT=1
    DOT_AAPE_FILE='dot-aape/dot-aape.json'
fi

CONTRACT_VERSION="$(contract_version)"
collect_toolchain
collect_kernel_hashes
collect_model_allowlist
collect_diagnostic_tools
collect_runtime_dependencies
collect_ffi_symbols
collect_device_harness
PRIMARY_BACKEND="$(primary_backend "$PLATFORM")"

# --- deterministic synthetic assets ----------------------------------------
# Byte-identical to scripts/package_test_bundle.ps1. Formats are ASCII Netpbm
# so the same bytes are produced on Windows, macOS and Linux.
ASSET_NAMES=(
    'synthetic-gradient-64x64.ppm'
    'synthetic-checker-64x64.pgm'
    'synthetic-ramp-256x8.pgm'
    'synthetic-noise-64x64.ppm'
)
ASSET_FORMATS=('P3 PPM' 'P2 PGM' 'P2 PGM' 'P3 PPM')
ASSET_WIDTHS=(64 64 256 64)
ASSET_HEIGHTS=(64 64 8 64)
ASSET_DESCRIPTIONS=(
    'RGB ramp: R = 4*x, G = 4*y, B = 128; exercises channel order and orientation.'
    '8-pixel checkerboard of 0/255; exercises geometry, masks and clipping.'
    'Horizontal 0..255 ramp; exercises tone curves, LUTs and histogram probes.'
    'Deterministic LCG noise (seed 2695938256); exercises denoise/detail stages without a real photo.'
)
ASSET_GENERATORS=(gradient checker ramp noise)
ASSET_HASHES=()
ASSET_SIZES=()

write_pnm_header() {
    printf '%s\n%s\n%s %s\n255\n' "$1" "$ASSET_COMMENT" "$2" "$3"
}

render_asset() {
    generator="$1"
    case "$generator" in
        gradient)
            write_pnm_header 'P3' 64 64
            y=0
            while [ "$y" -lt 64 ]; do
                line=''
                x=0
                while [ "$x" -lt 64 ]; do
                    value="$((x * 4)) $((y * 4)) 128"
                    if [ -n "$line" ]; then line="$line $value"; else line="$value"; fi
                    x=$((x + 1))
                done
                printf '%s\n' "$line"
                y=$((y + 1))
            done
            ;;
        checker)
            write_pnm_header 'P2' 64 64
            y=0
            while [ "$y" -lt 64 ]; do
                line=''
                x=0
                while [ "$x" -lt 64 ]; do
                    cell=$(((x / 8) + (y / 8)))
                    if [ $((cell % 2)) -eq 0 ]; then value=255; else value=0; fi
                    if [ -n "$line" ]; then line="$line $value"; else line="$value"; fi
                    x=$((x + 1))
                done
                printf '%s\n' "$line"
                y=$((y + 1))
            done
            ;;
        ramp)
            write_pnm_header 'P2' 256 8
            y=0
            while [ "$y" -lt 8 ]; do
                line=''
                x=0
                while [ "$x" -lt 256 ]; do
                    if [ -n "$line" ]; then line="$line $x"; else line="$x"; fi
                    x=$((x + 1))
                done
                printf '%s\n' "$line"
                y=$((y + 1))
            done
            ;;
        noise)
            write_pnm_header 'P3' 64 64
            state=2695938256
            y=0
            while [ "$y" -lt 64 ]; do
                line=''
                x=0
                while [ "$x" -lt 64 ]; do
                    pixel=''
                    channel=0
                    while [ "$channel" -lt 3 ]; do
                        state=$(((state * 1664525 + 1013904223) % 4294967296))
                        value=$(((state >> 24) & 255))
                        if [ -n "$pixel" ]; then pixel="$pixel $value"; else pixel="$value"; fi
                        channel=$((channel + 1))
                    done
                    if [ -n "$line" ]; then line="$line $pixel"; else line="$pixel"; fi
                    x=$((x + 1))
                done
                printf '%s\n' "$line"
                y=$((y + 1))
            done
            ;;
        *) fail "unknown synthetic asset generator: $generator" ;;
    esac
}

for index in 0 1 2 3; do
    rendered="$(render_asset "${ASSET_GENERATORS[$index]}")"
    ASSET_HASHES+=("$(printf '%s\n' "$rendered" | sha256_of_stdin)")
    ASSET_SIZES+=("$(printf '%s\n' "$rendered" | wc -c | tr -d ' ')")
done

# --- privacy notice ---------------------------------------------------------
read -r -d '' PRIVACY_NOTICE <<'PRIVACY_NOTICE_EOF' || true
# Privacy Notice

This notice applies to the Aurora Studio test bundle identified by `bundleName`
in `bundle-manifest.json`. Both packaging scripts write this same text; the
requirements are in English so that no encoding layer can alter them.

## 1. Uploads are OFF by default

No upload or network reporting is enabled by default. This bundle contains no
upload client and sends nothing on startup, edit, export or exit. The Report
Client in `bin/` is a reserved slot; if it is added later it must also be off
by default and enabled explicitly by the tester for each run. Disabling upload
does not affect any local function.

## 2. Sanitized technical metrics only (and only after explicit opt-in)

The only fields that may ever be sent are the minimum needed to diagnose
compatibility:

- OS name and version, CPU/GPU architecture, backend class (CUDA / Metal /
  Vulkan / QNN / CPU, etc.) and driver version class;
- statistical summaries of render and inference timings (P50 / P95),
  resolution tier, feature flag states;
- module names and offsets from crash stacks, with no memory contents.

Every field must be previewable, exportable and deletable. No personal
information may be hidden in free-text fields.

## 3. Never collected

- user photos, RAW originals, thumbnails, previews, exports or any pixel data;
- faces, portrait features, biometric templates or face landmarks;
- file paths, file names, directory or album structure, user names, host names
  or device serial numbers;
- EXIF, GPS, camera serial numbers, Capture One sessions or catalogs;
- credentials, tokens, clipboard, keyboard input or screenshots.

## 4. Scope of this test bundle

- `assets/` contains only synthetic patterns generated deterministically by the
  packaging script (PPM/PGM), with no third-party or personal data; see
  `assets/assets-manifest.json`.
- `bin/` contains only local build artifacts. Components that were not built
  are marked `reserved` in `bundle-manifest.json`; no stub program or fake data
  is substituted.
- `autotune/` and `candidates/` are integration slots and neither collect nor
  upload any user data.
- This bundle writes no telemetry file of its own.

## 5. Integrity

- `bundle-manifest.json` records the SHA256 and size of every file;
  `SHA256SUMS.txt` also covers the manifest itself.
- If a checksum does not match, do not run the bundle; report the mismatch to
  the test owner.

## 6. 中文摘要

默认关闭上传：本测试包不含上传客户端，不会自动上报。若未来加入 Report Client，
必须默认关闭、逐次明确选择加入，且仅发送脱敏技术指标（系统/架构/后端类别、
P50/P95 耗时、分辨率档位、功能开关、崩溃模块名与偏移）。绝不采集用户照片、
RAW 原图、任何像素内容、人脸或生物特征、文件路径与文件名、用户名与主机名、
设备序列号、EXIF/GPS、Capture One 会话与 catalog、凭据与 token、剪贴板、
键盘输入或屏幕截图。`assets/` 中的图案均为脚本确定性生成的合成素材。
校验 `SHA256SUMS.txt` 后再运行。

## 7. Contact

Contact the test owner before enabling any reporting.
PRIVACY_NOTICE_EOF

# --- dry run ----------------------------------------------------------------
if [ "$DRY_RUN" -eq 1 ]; then
    printf 'Aurora Studio - test bundle plan (dry-run)\n\n'
    printf '  bundle      : %s\n' "$BUNDLE_DIR"
    printf '  target      : %s (%s)\n' "$TARGET" "$TRIPLE"
    printf '  platform    : %s / %s\n' "$PLATFORM" "$KIND"
    printf '  version     : %s\n' "$VERSION"
    printf '  git         : %s (dirty files: %s)\n' "$GIT_SHA" "$GIT_DIRTY"
    printf '  host        : %s %s\n' "$(host_os)" "$(host_arch)"
    printf '  search dirs : %s\n\n' "${SEARCH_DIRS[*]}"
    printf '  bin/\n'
    if [ "$MAIN_INCLUDED" -eq 1 ]; then
        for entry in ${FOUND_MAIN[@]+"${FOUND_MAIN[@]}"}; do
            printf '    %-22s INCLUDED  bin/%s  <- %s\n' 'Aurora Studio' "${entry%%|*}" "${entry#*|}"
        done
    else
        printf '    %-22s RESERVED  expected %s\n' 'Aurora Studio' "$(for name in $MAIN_ARTIFACTS; do printf 'bin/%s ' "$name"; done)"
        [ "$ALLOW_MISSING" -eq 1 ] || printf '      note: a real run fails unless --allow-missing-binaries is passed.\n'
    fi
    for index in 0 1 2; do
        found=0
        for entry in ${FOUND_OPTIONAL[@]+"${FOUND_OPTIONAL[@]}"}; do
            if [ "${entry%%|*}" -eq "$index" ]; then found=1; fi
        done
        if [ "$found" -eq 1 ]; then
            printf '    %-22s INCLUDED  bin/%s\n' "${OPTIONAL_NAMES[$index]}" "${OPTIONAL_FILES[$index]}"
        else
            printf '    %-22s RESERVED  expected bin/%s\n' "${OPTIONAL_NAMES[$index]}" "${OPTIONAL_FILES[$index]}"
        fi
    done
    printf '\n  assets/ (generated in memory; SHA256)\n'
    for index in 0 1 2 3; do
        printf '    %-40s %8s bytes  %s\n' "${ASSET_NAMES[$index]}" "${ASSET_SIZES[$index]}" "${ASSET_HASHES[$index]}"
    done
    printf '\n'
    if [ "$CANDIDATE_STATE" = included ] && [ "$CANDIDATE_COUNT_KNOWN" -eq 0 ]; then
        printf '  candidates/             INCLUDED  record count unknown (see the warning above) from %s\n' "$CANDIDATES_SOURCE"
    elif [ "$CANDIDATE_STATE" = included ]; then
        printf '  candidates/             INCLUDED  %s candidate record(s) from %s\n' "$CANDIDATE_COUNT" "$CANDIDATES_SOURCE"
    else
        printf '  candidates/             RESERVED  no export supplied; pass --candidates-source <json>\n'
    fi
    printf '  autotune/               RESERVED  drop-in slot; no AutoTune implementation is duplicated\n'
    if [ "$DOT_AAPE_STATE" = included ]; then
        printf '  dot-aape/               INCLUDED  %s (contract %s)\n' "$DOT_AAPE_SOURCE" "$CONTRACT_VERSION"
    else
        printf '  dot-aape/               RESERVED  no Dot export supplied; contract version %s\n' "$CONTRACT_VERSION"
    fi
    printf '  bin/tools/\n'
    for index in 0 1 2 3 4; do
        exe=''
        case "$TARGET" in windows-*) exe='.exe' ;; esac
        if [ "${TOOL_STATUS[$index]}" = included ]; then
            printf '    %-30s INCLUDED  bin/tools/%s%s\n' "${TOOL_NAMES[$index]}" "${TOOL_NAMES[$index]}" "$exe"
        else
            printf '    %-30s MISSING    bin/tools/%s%s\n' "${TOOL_NAMES[$index]}" "${TOOL_NAMES[$index]}" "$exe"
        fi
    done
    printf '\n  device entry points (G06/J02)\n'
    device_label="$(device_state_label)"
    printf '    %-20s %-9s %s\n' 'device-detection' "$device_label" "$DEVICE_HARNESS_FILE"
    printf '    %-20s %-9s %s\n' 'correctness' "$device_label" "$DEVICE_HARNESS_FILE"
    printf '    %-20s %-9s %s\n' 'performance' "$device_label" "$DEVICE_HARNESS_FILE"
    if [ "$FFI_HEADER_PRESENT" -eq 1 ]; then
        printf '    %-20s %-9s %s symbol(s) declared\n' 'ffi header' 'PRESENT' "$FFI_SYMBOL_COUNT"
    else
        printf '    %-20s %-9s %s\n' 'ffi header' 'MISSING' 'crates/portrait/native/include/aurora_portrait_ffi.h'
    fi
    printf '  test checklists/\n'
    printf '    %-20s %s item(s)  test-checklists/thermal.json\n' 'thermal' "${#CHECK_THERMAL[@]}"
    printf '    %-20s %s item(s)  test-checklists/lowMemory.json\n' 'lowMemory' "${#CHECK_LOW_MEMORY[@]}"
    printf '    %-20s %s item(s)  test-checklists/longRun.json\n' 'longRun' "${#CHECK_LONG_RUN[@]}"
    printf '    %-20s %s item(s)  test-checklists/cancellation.json\n' 'cancellation' "${#CHECK_CANCELLATION[@]}"
    printf '  device-support.json     would be written (min API, ABI, thermal signal)\n'
    printf '  hardware-platforms.json would be written (%s BLOCKED, %s UNVERIFIED, none claimed as run)\n' "$HW_BLOCKED_COUNT" "$HW_UNVERIFIED_COUNT"
    printf '  hardware-platforms.md   would be written (restore-to-test guide)\n'
    printf '  PRIVACY-NOTICE.md       would be written (uploads off by default)\n'
    printf '  bundle-manifest.json    would be written (version, Git SHA, toolchain, backends,\n'
    printf '                          kernel hashes, model allowlist, runtime deps, diagnostics,\n'
    printf '                          device entry points, other-hardware states, test checklists,\n'
    printf '                          Dot AAPE slot, target, SHA256)\n'
    printf '  SHA256SUMS.txt          would be written\n'
    printf '\ndry-run: no directories, copies, manifests or checksum files were written.\n'
    exit 0
fi

# --- missing-binary gate ----------------------------------------------------
# A real run with no primary artifact would produce a bundle that contains only
# reserved slots. That is honest, but it is almost always a mistake (the build
# was not run, or --bin-dir points at the wrong place), so refuse it unless the
# caller explicitly opts in. No stub executable is ever written either way.
if [ "$MAIN_INCLUDED" -eq 0 ] && [ "$ALLOW_MISSING" -eq 0 ]; then
    fail "primary artifact(s) not found ($MAIN_ARTIFACTS) in: ${SEARCH_DIRS[*]}. Build the target first (scripts/build_all_platforms.ps1 -Target $TARGET) or pass --allow-missing-binaries."
fi

# --- safety check -----------------------------------------------------------
if [ -e "$BUNDLE_DIR" ]; then
    [ "$FORCE" -eq 1 ] || fail "bundle already exists: $BUNDLE_DIR. Pass --force to replace it."
    [ -f "$BUNDLE_DIR/bundle-manifest.json" ] || fail "refusing to replace $BUNDLE_DIR: bundle-manifest.json is missing"
    grep -q "\"schema\": \"$BUNDLE_SCHEMA\"" "$BUNDLE_DIR/bundle-manifest.json" \
        || fail "refusing to replace $BUNDLE_DIR: schema is not $BUNDLE_SCHEMA"
    rm -rf -- "$BUNDLE_DIR"
fi

# --- build the tree ---------------------------------------------------------
mkdir -p -- "$BUNDLE_DIR/bin" "$BUNDLE_DIR/bin/tools" "$BUNDLE_DIR/autotune" "$BUNDLE_DIR/dot-aape" "$BUNDLE_DIR/assets" "$BUNDLE_DIR/candidates" "$BUNDLE_DIR/test-checklists"

for entry in "${FOUND_MAIN[@]}"; do
    cp -- "${entry#*|}" "$BUNDLE_DIR/bin/${entry%%|*}"
done
for entry in "${FOUND_OPTIONAL[@]}"; do
    rest="${entry#*|}"
    name="${rest%%|*}"
    cp -- "${rest#*|}" "$BUNDLE_DIR/bin/$name"
done

exe=''
case "$TARGET" in windows-*) exe='.exe' ;; esac
index=0
while [ "$index" -lt "${#TOOL_NAMES[@]}" ]; do
    if [ "${TOOL_STATUS[$index]}" = included ]; then
        cp -- "${TOOL_PATHS[$index]}" "$BUNDLE_DIR/bin/tools/${TOOL_NAMES[$index]}$exe"
    fi
    index=$((index + 1))
done
# A real device harness, when found. Never a stub.
if [ "$DEVICE_HARNESS_STATUS" = included ]; then
    cp -- "$DEVICE_HARNESS_PATH" "$BUNDLE_DIR/bin/tools/$DEVICE_HARNESS_FILE"
fi

# bin/README.txt
{
    printf 'Aurora Studio test bundle - bin/\n\n'
    if [ "$MAIN_INCLUDED" -eq 1 ]; then
        for entry in "${FOUND_MAIN[@]}"; do
            printf '  %-22s INCLUDED  bin/%s\n' 'Aurora Studio' "${entry%%|*}"
        done
    else
        expected_main=''
        for name in $MAIN_ARTIFACTS; do
            if [ -z "$expected_main" ]; then
                expected_main="bin/$name"
            else
                expected_main="$expected_main, bin/$name"
            fi
        done
        printf '  %-22s RESERVED  expected %s\n' 'Aurora Studio' "$expected_main"
    fi
    for index in 0 1 2; do
        found=0
        for entry in "${FOUND_OPTIONAL[@]}"; do
            if [ "${entry%%|*}" -eq "$index" ]; then found=1; fi
        done
        if [ "$found" -eq 1 ]; then
            printf '  %-22s INCLUDED  bin/%s\n' "${OPTIONAL_NAMES[$index]}" "${OPTIONAL_FILES[$index]}"
        else
            printf '  %-22s RESERVED  expected bin/%s\n' "${OPTIONAL_NAMES[$index]}" "${OPTIONAL_FILES[$index]}"
            printf '  %-22s           reason: %s\n' '' "${OPTIONAL_REASON[$index]}"
        fi
    done
    printf '\nDiagnostic tools (bin/tools/):\n'
    index=0
    while [ "$index" -lt "${#TOOL_NAMES[@]}" ]; do
        if [ "${TOOL_STATUS[$index]}" = included ]; then
            printf '  %-30s INCLUDED  bin/tools/%s%s\n' "${TOOL_NAMES[$index]}" "${TOOL_NAMES[$index]}" "$exe"
        else
            printf '  %-30s MISSING   bin/tools/%s%s\n' "${TOOL_NAMES[$index]}" "${TOOL_NAMES[$index]}" "$exe"
            printf '  %-30s           reason: %s%s was not found in the search directories; build it with cargo (crates/engine binaries) and pass --bin-dir to include it\n' '' "${TOOL_NAMES[$index]}" "$exe"
        fi
        index=$((index + 1))
    done
    printf '\nDevice entry points (G06/J02) - device detection / correctness / performance:\n'
    device_label="$(device_state_label)"
    printf '  %-20s %-9s %s\n' 'device-detection' "$device_label" "bin/tools/$DEVICE_HARNESS_FILE"
    printf '  %-20s %-9s %s\n' 'correctness' "$device_label" "bin/tools/$DEVICE_HARNESS_FILE"
    printf '  %-20s %-9s %s\n' 'performance' "$device_label" "bin/tools/$DEVICE_HARNESS_FILE"
    cat <<'BIN_EOF'

Reserved entries are slots only. This packager never creates stub
executables or fake data. Build a component, place the artifact in a
search directory (or pass a bin-dir option), then rerun packaging.
Test checklists (thermal, low-memory, long-run, cancellation) live in
../test-checklists/ and name the ABI entry point each item drives.
Machine-readable status: ../bundle-manifest.json
BIN_EOF
} > "$BUNDLE_DIR/bin/README.txt"

# autotune/ slot
cat > "$BUNDLE_DIR/autotune/autotune-slot.json" <<'SLOT_EOF'
{
  "schema": "aurora-studio-autotune-slot/1",
  "status": "reserved",
  "implementationIncluded": false,
  "reason": "The AutoTune subsystem is integrated in a later round. This bundle reserves the drop-in slot and does not duplicate its search engine, timing harness or report transport.",
  "contract": {
    "portraitAggregator": "aurora_portrait::platform_runtime::all_autotune_candidates",
    "engineAggregator": "aurora_engine::platform_dispatch::engine_autotune_candidates",
    "candidateType": "aurora_portrait::autotune::CandidateSpec",
    "verificationLadder": ["UNSUPPORTED", "UNVERIFIED", "DESIGNED", "IMPLEMENTED", "COMPILED", "SYNTHETIC_OK", "DEVICE_OK", "PARITY_OK", "PHOTO_OK", "PRODUCTION_WIRED", "PERF_OK"]
  },
  "expectedDropIn": ["engine.json", "candidates.json", "receipts/"],
  "notProvided": ["AutoTune search engine", "timing harness", "upload or report transport"]
}
SLOT_EOF

cat > "$BUNDLE_DIR/autotune/README.md" <<'AUTOTUNE_EOF'
# AutoTune integration slot (reserved)

This directory is a drop-in slot, not an implementation. The packager does not
duplicate AutoTune logic and does not fabricate candidate or timing records.

Expected contents when the AutoTune subsystem lands:

- `engine.json`   - resolved execution policy and resource budget;
- `candidates.json` - exported candidate registry (see `../candidates/`);
- `receipts/`     - per-run timing and dispatch receipts.

Contract symbols used by the export (read-only references):

- `aurora_portrait::platform_runtime::all_autotune_candidates`
- `aurora_engine::platform_dispatch::engine_autotune_candidates`
- `aurora_portrait::autotune::CandidateSpec`

No upload path is defined here. Any future report transport must remain
opt-in and follow `../PRIVACY-NOTICE.md`.
AUTOTUNE_EOF

# assets/
for index in 0 1 2 3; do
    render_asset "${ASSET_GENERATORS[$index]}" > "$BUNDLE_DIR/assets/${ASSET_NAMES[$index]}"
done

{
    printf '{\n'
    printf '  "schema": "aurora-studio-synthetic-assets/1",\n'
    printf '  "generatedBy": "scripts/package_test_bundle.sh",\n'
    printf '  "deterministic": true,\n'
    printf '  "generator": {\n'
    printf '    "method": "closed-form gradients/checker/ramp plus a 32-bit LCG (state = state * 1664525 + 1013904223 mod 2^32)",\n'
    printf '    "seed": 2695938256,\n'
    printf '    "format": "ASCII Netpbm (P3 PPM / P2 PGM) so bytes are identical on every platform"\n'
    printf '  },\n'
    printf '  "clearance": {\n'
    printf '    "origin": "generated by this packaging script",\n'
    printf '    "thirdPartyContent": false,\n'
    printf '    "personalData": false,\n'
    printf '    "userPhotosOrRaw": false,\n'
    printf '    "note": "These synthetic files add no third-party licence terms. The repository-wide licensing decision (D-1) still applies to Aurora Studio itself."\n'
    printf '  },\n'
    printf '  "files": [\n'
    for index in 0 1 2 3; do
        comma=','
        if [ "$index" -eq 3 ]; then comma=''; fi
        printf '    {\n'
        printf '      "path": "%s",\n' "${ASSET_NAMES[$index]}"
        printf '      "format": "%s",\n' "${ASSET_FORMATS[$index]}"
        printf '      "width": %s,\n' "${ASSET_WIDTHS[$index]}"
        printf '      "height": %s,\n' "${ASSET_HEIGHTS[$index]}"
        printf '      "bytes": %s,\n' "${ASSET_SIZES[$index]}"
        printf '      "sha256": "%s",\n' "${ASSET_HASHES[$index]}"
        printf '      "description": "%s"\n' "${ASSET_DESCRIPTIONS[$index]}"
        printf '    }%s\n' "$comma"
    done
    printf '  ]\n}\n'
} > "$BUNDLE_DIR/assets/assets-manifest.json"

cat > "$BUNDLE_DIR/assets/README.md" <<'ASSETS_EOF'
# Synthetic test assets

All files in this directory are generated deterministically by
`scripts/package_test_bundle.ps1` (or `scripts/package_test_bundle.sh`). They
are plain ASCII Netpbm images:

| File | Format | Use |
|---|---|---|
| synthetic-gradient-64x64.ppm | P3 PPM | channel order, orientation |
| synthetic-checker-64x64.pgm  | P2 PGM | geometry, masks, clipping |
| synthetic-ramp-256x8.pgm     | P2 PGM | tone curves, LUTs, histograms |
| synthetic-noise-64x64.ppm    | P3 PPM | denoise/detail smoke tests |

Origin: self-generated. No third-party image, camera RAW, Capture One asset,
face, or personal data is present. `assets-manifest.json` records the origin,
size, SHA256 and clearance statement. The repository-wide licence decision
(D-1) is unchanged by these files.
ASSETS_EOF

# candidates/
cat > "$BUNDLE_DIR/candidates/README.md" <<'CANDIDATES_EOF'
# AutoTune candidate registry (export slot)

The candidate list is an *export* of the Rust registry, not a second hand-written
catalog. The packager never synthesizes candidate records.

Export source (read-only references):

- `aurora_portrait::platform_runtime::all_autotune_candidates`
- `aurora_engine::platform_dispatch::engine_autotune_candidates`
- record type: `aurora_portrait::autotune::CandidateSpec`

Accepted JSON shape: either a top-level array of candidate objects, or an
object with a `candidates` array. Supply it with the packaging script's
candidates-source option (`-CandidatesSource` in PowerShell, `--candidates-source`
in the POSIX shell):

If no export is supplied, `autotune-candidates.pending.json` records the
reserved state and `bundle-manifest.json` marks this section `reserved`. The
bundle does not pretend an empty registry is a complete one.
CANDIDATES_EOF

if [ "$CANDIDATE_STATE" = included ]; then
    CANDIDATE_FILE='candidates/autotune-candidates.json'
    cp -- "$CANDIDATES_SOURCE" "$BUNDLE_DIR/$CANDIDATE_FILE"
else
    CANDIDATE_FILE='candidates/autotune-candidates.pending.json'
    cat > "$BUNDLE_DIR/$CANDIDATE_FILE" <<'PENDING_EOF'
{
  "schema": "aurora-studio-candidate-export/1",
  "status": "reserved",
  "candidateCount": 0,
  "candidates": [],
  "source": {
    "portraitAggregator": "aurora_portrait::platform_runtime::all_autotune_candidates",
    "engineAggregator": "aurora_engine::platform_dispatch::engine_autotune_candidates",
    "candidateType": "aurora_portrait::autotune::CandidateSpec"
  },
  "note": "No candidate export was supplied. The packager does not synthesize candidate data or reimplement AutoTune. Export the registry and pass it with the candidates-source option."
}
PENDING_EOF
fi

# dot-aape/ slot
if [ "$DOT_AAPE_STATE" = included ]; then
    cp -- "$DOT_AAPE_SOURCE" "$BUNDLE_DIR/$DOT_AAPE_FILE"
else
    {
        printf '{\n'
        printf '  "schema": "aurora-studio-dot-aape-slot/1",\n'
        printf '  "status": "reserved",\n'
        printf '  "contractCrate": "aurora-performance-contracts",\n'
        printf '  "contractVersion": "%s",\n' "$CONTRACT_VERSION"
        printf '  "contractSource": "crates/perf-contracts/src/lib.rs",\n'
        printf '  "envelopes": ["HardwareCapabilities", "RuntimePressureSnapshot", "ResourceBudgetSnapshot", "WorkloadDescriptor", "ExecutionPolicy", "DispatchReceipt"],\n'
        printf '  "consumers": ["aurora_engine::resource_governor", "aurora_portrait::platform_runtime", "Dot AutoTune"],\n'
        printf '  "expectedDropIn": ["hardware-capabilities.json", "runtime-pressure.json", "resource-budget.json", "workload.json", "execution-policy.json", "dispatch-receipts/"],\n'
        printf '  "note": "No Dot AAPE export was supplied. The packager does not synthesize envelopes, measurements or receipts; a missing file means no producer has run for this target."\n'
        printf '}\n'
    } > "$BUNDLE_DIR/$DOT_AAPE_FILE"
fi

printf '%s\n' "$PRIVACY_NOTICE" > "$BUNDLE_DIR/PRIVACY-NOTICE.md"

# --- test-checklists/ (G06/J02) --------------------------------------------
emit_checklist thermal 'Thermal management' "${CHECK_THERMAL[@]}"
emit_checklist lowMemory 'Low-memory pressure' "${CHECK_LOW_MEMORY[@]}"
emit_checklist longRun 'Long-running soak' "${CHECK_LONG_RUN[@]}"
emit_checklist cancellation 'Cancellation' "${CHECK_CANCELLATION[@]}"

cat > "$BUNDLE_DIR/test-checklists/README.md" <<'CHECKLISTS_EOF'
# Test checklists (thermal, low-memory, long-run, cancellation)

Each `*.json` file is a scenario list for the device/correctness harness. The
items name the C ABI entry point they drive and the expected observation; they
are checklists, not results. `executed` is always `false` here because the
packager runs nothing on a device.

Device entry points the checklists assume (see `../bin/README.txt`):

- device detection  - declares the real accelerator set and prints the plan;
- correctness       - synthetic patterns through the fused path vs the CPU reference;
- performance       - warm/cold P50/P95 with the backend that actually ran.

A checklist item is passed only when a real run on a real device produced the
expected observation. Do not copy an expectation into a results file.
CHECKLISTS_EOF

# --- device-support.json ----------------------------------------------------
# Per-platform facts a tester needs before running anything. Recorded, not
# verified: packaging never touches a device.
case "$PLATFORM" in
    android)
        DS_MIN_API='31 (ADPF + 16 KB page support); dlopen-based ADPF keeps older APIs loading'
        DS_ABI='arm64-v8a'
        DS_LIB='libaurora_portrait_ffi.so loaded with System.loadLibrary("aurora_portrait_ffi")'
        DS_THERMAL='AThermal status/headroom read from libandroid.so; ADPF session via dlopen'
        DS_NOTES='The JNI bridge is linked with the NDK c++_static runtime; no vendor NPU/GPU library is vendored.'
        ;;
    ios)
        DS_MIN_API='iOS 16 (Package.swift platforms)'
        DS_ABI='arm64 device; simulator needs its own aarch64-apple-ios-sim build'
        DS_LIB='libaurora_portrait.a linked into the app through the SwiftPM bridge'
        DS_THERMAL='ProcessInfo.thermalState / NSProcessInfo memory pressure reported by the host'
        DS_NOTES='PhotoKit access is read-only; Core ML compute-unit choice does not claim ANE execution.'
        ;;
    ipados)
        DS_MIN_API='iPadOS 16 (same Package.swift platforms entry as iOS)'
        DS_ABI='arm64 device; the tablet device family is selected by the app bundle'
        DS_LIB='libaurora_portrait.a linked into the app through the SwiftPM bridge'
        DS_THERMAL='ProcessInfo.thermalState / NSProcessInfo memory pressure reported by the host'
        DS_NOTES='Shares the aarch64-apple-ios static library with iOS; no separate compilation.'
        ;;
    harmonyos)
        DS_MIN_API='HarmonyOS NEXT with the OHOS Native SDK (NAPI)'
        DS_ABI='arm64 (aarch64-linux-ohos)'
        DS_LIB='libaurora_portrait_ohos.so loaded through NAPI'
        DS_THERMAL='thermal and memory notifications supplied by the OHOS host; no Android/QNN symbol is linked'
        DS_NOTES='scripts/build_ohos_native.ps1 owns the ABI/ELF probes; it never runs on a device.'
        ;;
    *)
        DS_MIN_API='not applicable'
        DS_ABI="$TRIPLE"
        DS_LIB='not applicable'
        DS_THERMAL='not applicable'
        DS_NOTES='Desktop target; use the desktop diagnostic tools instead.'
        ;;
esac

{
    printf '{\n'
    printf '  "schema": "aurora-studio-device-support/1",\n'
    printf '  "target": "%s",\n' "$TARGET"
    printf '  "targetTriple": "%s",\n' "$TRIPLE"
    printf '  "platform": "%s",\n' "$PLATFORM"
    printf '  "kind": "%s",\n' "$KIND"
    printf '  "support": {\n'
    printf '    "minApiLevel": "%s",\n' "$(json_escape "$DS_MIN_API")"
    printf '    "abi": "%s",\n' "$(json_escape "$DS_ABI")"
    printf '    "systemLibrary": "%s",\n' "$(json_escape "$DS_LIB")"
    printf '    "thermalSignal": "%s",\n' "$(json_escape "$DS_THERMAL")"
    printf '    "notes": "%s"\n  },\n' "$(json_escape "$DS_NOTES")"
    printf '  "ffiHeader": {\n'
    printf '    "present": %s,\n' "$(ffi_present_json)"
    printf '    "path": "crates/portrait/native/include/aurora_portrait_ffi.h",\n'
    printf '    "symbolCount": %s,\n' "$FFI_SYMBOL_COUNT"
    printf '    "symbols": ['
    first=1
    if [ "$FFI_HEADER_PRESENT" -eq 1 ] && [ "$FFI_SYMBOL_COUNT" -gt 0 ]; then
        for symbol in "${FFI_SYMBOLS[@]}"; do
            [ "$first" -eq 1 ] || printf ', '
            printf '"%s"' "$(json_escape "$symbol")"
            first=0
        done
    fi
    printf ']\n  },\n'
    printf '  "entryPoints": [\n'
    printf '    {"id": "device-detection", "entry": "%s", "expectedFile": "bin/tools/%s", "status": "%s"},\n' \
        "$DEVICE_HARNESS_FILE" "$DEVICE_HARNESS_FILE" "$DEVICE_HARNESS_STATUS"
    printf '    {"id": "correctness", "entry": "%s", "expectedFile": "bin/tools/%s", "status": "%s"},\n' \
        "$DEVICE_HARNESS_FILE" "$DEVICE_HARNESS_FILE" "$DEVICE_HARNESS_STATUS"
    printf '    {"id": "performance", "entry": "%s --mode performance", "expectedFile": "bin/tools/%s", "status": "%s"}\n' \
        "$DEVICE_HARNESS_FILE" "$DEVICE_HARNESS_FILE" "$DEVICE_HARNESS_STATUS"
    printf '  ],\n'
    printf '  "note": "What the built artifact needs on a real device. Recorded so a tester can prepare the machine; packaging verifies none of it."\n'
    printf '}\n'
} > "$BUNDLE_DIR/device-support.json"

# --- hardware-platforms.json (F05) -----------------------------------------
emit_hardware_platforms

# --- relative file list and hashes -----------------------------------------
# `mapfile` is Bash 4+; macOS still ships Bash 3.2. Read the sorted list into
# an array with a portable while loop, and use sed rather than find -printf.
PAYLOAD_FILES=()
while IFS= read -r rel; do
    [ -n "$rel" ] && PAYLOAD_FILES+=("$rel")
done < <(
    cd -- "$BUNDLE_DIR" && find . -type f \
        ! -name 'bundle-manifest.json' ! -name 'SHA256SUMS.txt' |
        sed 's|^\./||' | LC_ALL=C sort
)
[ "${#PAYLOAD_FILES[@]}" -gt 0 ] || fail 'no payload files were generated'

CREATED_AT="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"

{
    printf '{\n'
    printf '  "schema": "%s",\n' "$BUNDLE_SCHEMA"
    printf '  "product": "Aurora Studio",\n'
    printf '  "bundleName": "%s",\n' "$BUNDLE_NAME"
    printf '  "version": "%s",\n' "$VERSION"
    printf '  "gitSha": "%s",\n' "$GIT_SHA"
    printf '  "gitShaShort": "%s",\n' "$SHORT_SHA"
    printf '  "gitDirtyFiles": %s,\n' "$GIT_DIRTY"
    printf '  "target": "%s",\n' "$TARGET"
    printf '  "targetTriple": "%s",\n' "$TRIPLE"
    printf '  "platform": "%s",\n' "$PLATFORM"
    printf '  "kind": "%s",\n' "$KIND"
    printf '  "createdAt": "%s",\n' "$CREATED_AT"
    printf '  "createdBy": "scripts/package_test_bundle.sh",\n'
    printf '  "checksumAlgorithm": "SHA256",\n'
    printf '  "toolchain": {\n'
    printf '    "rustc": "%s",\n' "$(json_escape "$TOOLCHAIN_RUSTC")"
    printf '    "rustcHostTriple": "%s",\n' "$(json_escape "$TOOLCHAIN_RUSTC_HOST")"
    printf '    "cargo": "%s",\n' "$(json_escape "$TOOLCHAIN_CARGO")"
    printf '    "msvc": "%s",\n' "$(json_escape "$TOOLCHAIN_MSVC")"
    printf '    "xcode": "%s",\n' "$(json_escape "$TOOLCHAIN_XCODE")"
    printf '    "packagingHost": "%s %s"\n  },\n' "$(host_os)" "$(host_arch)"
    printf '  "sections": {\n'
    printf '    "bin": "bin/README.txt",\n'
    printf '    "autotune": "autotune/autotune-slot.json",\n'
    printf '    "assets": "assets/assets-manifest.json",\n'
    printf '    "candidates": "%s",\n' "$CANDIDATE_FILE"
    printf '    "dotAape": "%s",\n' "$DOT_AAPE_FILE"
    printf '    "deviceSupport": "device-support.json",\n'
    printf '    "hardwarePlatforms": "hardware-platforms.json",\n'
    printf '    "testChecklists": "test-checklists/"\n  },\n'
    printf '  "privacy": {\n'
    printf '    "notice": "PRIVACY-NOTICE.md",\n'
    printf '    "defaultUpload": false,\n'
    printf '    "reportingOptIn": "explicit per run",\n'
    printf '    "metrics": "sanitized technical metrics only",\n'
    printf '    "collectsUserMedia": false,\n'
    printf '    "collectsRawFiles": false,\n'
    printf '    "collectsFaceOrBiometricData": false,\n'
    printf '    "collectsUserPaths": false\n  },\n'
    printf '  "backends": {\n'
    printf '    "vocabularySource": "aurora-performance-contracts BackendId (crates/perf-contracts/src/lib.rs)",\n'
    printf '    "primaryForTarget": "%s",\n' "$PRIMARY_BACKEND"
    printf '    "items": [\n'
    first=1
    for backend in $BACKEND_IDS; do
        [ "$first" -eq 1 ] || printf ',\n'
        if backend_has_sources "$backend"; then present=true; else present=false; fi
        printf '      {"id": "%s", "kernelSourcesPresent": %s, "exercisedWhilePackaging": false}' "$backend" "$present"
        first=0
    done
    printf '\n    ],\n'
    printf '    "note": "kernelSourcesPresent records that checked-in kernel sources exist for the backend; it does not mean the backend loaded, matched a reference or met a performance target. Packaging launches no binary."\n  },\n'
    printf '  "kernelHashes": {\n'
    printf '    "algorithm": "SHA256",\n'
    printf '    "scope": "checked-in kernel sources compiled into or loaded by the binary",\n'
    printf '    "count": %s,\n' "$KERNEL_COUNT"
    printf '    "files": [\n'
    index=0
    while [ "$index" -lt "$KERNEL_COUNT" ]; do
        comma=','
        if [ "$index" -eq "$((KERNEL_COUNT - 1))" ]; then comma=''; fi
        printf '      {"backend": "%s", "path": "%s", "bytes": %s, "sha256": "%s"}%s\n' \
            "${KERNEL_BACKEND[$index]}" "${KERNEL_PATH[$index]}" "${KERNEL_BYTES[$index]}" "${KERNEL_SHA[$index]}" "$comma"
        index=$((index + 1))
    done
    printf '    ],\n'
    printf '    "note": "A hash proves which kernel text this bundle corresponds to. It is not evidence that a backend ran, matched a reference, or met a performance target."\n  },\n'
    printf '  "modelAllowlist": {\n'
    printf '    "source": "crates/engine/src/aimask/mod.rs (model_candidates and fp16_sibling blocks)",\n'
    printf '    "provider": "ONNX Runtime (loaded at run time from the local Capture One installation)",\n'
    printf '    "shippedInBundle": false,\n'
    printf '    "distributionNote": "Model weights are third-party Capture One assets. They are never packaged, downloaded or embedded; the allowlist names the files the runtime may load from a licensed local installation.",\n'
    printf '    "allowlist": ['
    first=1
    # Guard the expansion: under `set -u`, Bash 3.2 (macOS) errors on an empty
    # "${MODEL_NAMES[@]}", so only iterate when the array has entries.
    if [ "$MODEL_COUNT" -gt 0 ]; then
        for name in "${MODEL_NAMES[@]}"; do
            [ "$first" -eq 1 ] || printf ', '
            printf '"%s"' "$(json_escape "$name")"
            first=0
        done
    fi
    printf '],\n'
    printf '    "expectedLocation": "AIModels/Common/ subfolders of the local Capture One installation (see the mapping table in the source file)"\n  },\n'
    printf '  "runtimeDependencies": {\n'
    printf '    "note": "No runtime dependency is bundled. The names below are load-time expectations of the built binary, recorded so a tester can prepare the machine.",\n'
    printf '    "dependencies": [\n'
    first=1
    while IFS='|' read -r dep_name dep_role dep_source; do
        [ -n "$dep_name" ] || continue
        [ "$first" -eq 1 ] || printf ',\n'
        printf '      {"name": "%s", "role": "%s", "source": "%s", "shippedInBundle": false}' \
            "$(json_escape "$dep_name")" "$(json_escape "$dep_role")" "$(json_escape "$dep_source")"
        first=0
    done <<EOF
$RUNTIME_DEPENDENCIES
EOF
    printf '\n    ]\n  },\n'
    printf '  "diagnosticTools": [\n'
    index=0
    while [ "$index" -lt "${#TOOL_NAMES[@]}" ]; do
        comma=','
        if [ "$index" -eq "$((${#TOOL_NAMES[@]} - 1))" ]; then comma=''; fi
        if [ "${TOOL_STATUS[$index]}" = included ]; then
            reason=''
        else
            reason="${TOOL_NAMES[$index]}$exe was not found in the search directories; build it with cargo (crates/engine binaries) and pass --bin-dir to include it"
        fi
        printf '    {"name": "%s", "expectedFile": "bin/tools/%s%s", "status": "%s", "description": "%s", "reason": "%s"}%s\n' \
            "${TOOL_NAMES[$index]}" "${TOOL_NAMES[$index]}" "$exe" "${TOOL_STATUS[$index]}" \
            "$(json_escape "${TOOL_DESC[$index]}")" "$(json_escape "$reason")" "$comma"
        index=$((index + 1))
    done
    printf '  ],\n'
    printf '  "testAssets": {\n'
    printf '    "manifest": "assets/assets-manifest.json",\n'
    printf '    "count": 4,\n'
    printf '    "synthetic": true,\n'
    printf '    "source": "generated deterministically by this packaging script",\n'
    printf '    "files": [\n'
    for index in 0 1 2 3; do
        comma=','
        if [ "$index" -eq 3 ]; then comma=''; fi
        printf '      {"path": "assets/%s", "bytes": %s, "sha256": "%s"}%s\n' \
            "${ASSET_NAMES[$index]}" "${ASSET_SIZES[$index]}" "${ASSET_HASHES[$index]}" "$comma"
    done
    printf '    ]\n  },\n'
    printf '  "dotAape": {\n'
    printf '    "status": "%s",\n' "$DOT_AAPE_STATE"
    printf '    "count": %s,\n' "$DOT_AAPE_COUNT"
    printf '    "file": "%s",\n' "$DOT_AAPE_FILE"
    printf '    "contractCrate": "aurora-performance-contracts",\n'
    printf '    "contractVersion": "%s",\n' "$CONTRACT_VERSION"
    printf '    "contractSource": "crates/perf-contracts/src/lib.rs",\n'
    if [ "$DOT_AAPE_STATE" = included ]; then
        printf '    "note": "The supplied Dot export is copied verbatim; the packager does not validate its semantics."\n  },\n'
    else
        printf '    "note": "Reserved drop-in slot. Nothing is synthesized; supply the Dot AAPE export to include real data."\n  },\n'
    fi
    # An export whose records could not be counted is reported as null, not 0:
    # a zero would claim the export was empty, which the script cannot know.
    if [ "$CANDIDATE_STATE" = included ] && [ "$CANDIDATE_COUNT_KNOWN" -eq 0 ]; then
        CANDIDATE_COUNT_JSON='null'
    else
        CANDIDATE_COUNT_JSON="$CANDIDATE_COUNT"
    fi
    printf '  "candidates": {\n    "status": "%s",\n    "count": %s,\n    "file": "%s"\n  },\n' "$CANDIDATE_STATE" "$CANDIDATE_COUNT_JSON" "$CANDIDATE_FILE"
    printf '  "deviceSupport": {\n'
    printf '    "minApiLevel": "%s",\n' "$(json_escape "$DS_MIN_API")"
    printf '    "abi": "%s",\n' "$(json_escape "$DS_ABI")"
    printf '    "systemLibrary": "%s",\n' "$(json_escape "$DS_LIB")"
    printf '    "thermalSignal": "%s"\n  },\n' "$(json_escape "$DS_THERMAL")"
    printf '  "deviceEntryPoints": {\n'
    printf '    "file": "device-support.json",\n'
    printf '    "included": %s,\n' "$(device_included_json)"
    printf '    "total": 3,\n'
    printf '    "ffiHeaderPresent": %s,\n' "$(ffi_present_json)"
    printf '    "ffiHeaderPath": "crates/portrait/native/include/aurora_portrait_ffi.h",\n'
    printf '    "note": "Entry points are named with the C ABI symbols they must reach. An entry point that was not built is reserved; no stub is shipped."\n  },\n'
    printf '  "hardwarePlatforms": {\n'
    printf '    "file": "hardware-platforms.json",\n'
    printf '    "guide": "hardware-platforms.md",\n'
    printf '    "hardwareOnHand": ['
    first_item=1
    old_ifs="$IFS"; IFS='|'
    for item in $HW_ON_HAND; do
        [ "$first_item" -eq 1 ] || printf ', '
        printf '"%s"' "$(json_escape "$item")"
        first_item=0
    done
    IFS="$old_ifs"
    printf '],\n'
    printf '    "blocked": %s,\n' "$HW_BLOCKED_COUNT"
    printf '    "unverified": %s,\n' "$HW_UNVERIFIED_COUNT"
    printf '    "total": %s,\n' "${#HW_PLATFORMS[@]}"
    printf '    "claimedAsRun": 0,\n'
    printf '    "note": "Only windows-x64 (RTX 4070 Ti) and macos-arm64 (Apple M2) have hardware in this round. Every other platform is BLOCKED or UNVERIFIED; none is claimed as run."\n  },\n'
    printf '  "testChecklists": {\n'
    printf '    "directory": "test-checklists/",\n'
    printf '    "files": ["thermal.json", "lowMemory.json", "longRun.json", "cancellation.json"],\n'
    printf '    "counts": {"thermal": %s, "lowMemory": %s, "longRun": %s, "cancellation": %s},\n' \
        "${#CHECK_THERMAL[@]}" "${#CHECK_LOW_MEMORY[@]}" "${#CHECK_LONG_RUN[@]}" "${#CHECK_CANCELLATION[@]}"
    printf '    "executed": false,\n'
    printf '    "note": "Checklists only. The packager runs nothing on a device and marks no item passed."\n  },\n'
    printf '  "components": [\n'
    printf '    {\n'
    printf '      "name": "Aurora Studio",\n      "role": "primary",\n'
    printf '      "status": "%s",\n      "required": true,\n' "$(if [ "$MAIN_INCLUDED" -eq 1 ]; then printf included; else printf reserved; fi)"
    printf '      "files": ['
    if [ "$MAIN_INCLUDED" -eq 1 ]; then
        first=1
        for name in $MAIN_ARTIFACTS; do
            [ "$first" -eq 1 ] || printf ', '
            printf '"bin/%s"' "$name"
            first=0
        done
    fi
    printf '],\n'
    printf '      "expectedFiles": ['
    first=1
    for name in $MAIN_ARTIFACTS; do
        [ "$first" -eq 1 ] || printf ', '
        printf '"bin/%s"' "$name"
        first=0
    done
    printf '],\n'
    if [ "$KIND" = desktop ]; then
        printf '      "description": "Aurora Studio desktop application.",\n'
    else
        printf '      "description": "Aurora Portrait mobile core (static library and/or JNI shared object).",\n'
    fi
    if [ "$MAIN_INCLUDED" -eq 1 ]; then
        printf '      "reason": ""\n'
    else
        printf '      "reason": "primary artifact not built or not found in the search directories"\n'
    fi
    printf '    }'
    for index in 0 1 2; do
        found=0
        for entry in "${FOUND_OPTIONAL[@]}"; do
            if [ "${entry%%|*}" -eq "$index" ]; then found=1; fi
        done
        printf ',\n    {\n'
        printf '      "name": "%s",\n      "role": "reserved-slot",\n' "${OPTIONAL_NAMES[$index]}"
        printf '      "status": "%s",\n      "required": false,\n' "$(if [ "$found" -eq 1 ]; then printf included; else printf reserved; fi)"
        if [ "$found" -eq 1 ]; then printf '      "status": "included",\n      "files": ["bin/%s"],\n' "${OPTIONAL_FILES[$index]}"; else printf '      "status": "reserved",\n      "files": [],\n'; fi
        printf '      "expectedFiles": ["bin/%s"],\n' "${OPTIONAL_FILES[$index]}"
        printf '      "description": "%s",\n' "${OPTIONAL_DESC[$index]}"
        if [ "$found" -eq 1 ]; then printf '      "reason": ""\n'; else printf '      "reason": "%s"\n' "${OPTIONAL_REASON[$index]}"; fi
        printf '    }'
    done
    index=0
    while [ "$index" -lt "${#TOOL_NAMES[@]}" ]; do
        if [ "${TOOL_STATUS[$index]}" = included ]; then
            status='included'
            files="[\"bin/tools/${TOOL_NAMES[$index]}$exe\"]"
            reason=''
        else
            status='missing'
            files='[]'
            reason="${TOOL_NAMES[$index]}$exe was not found in the search directories; build it with cargo (crates/engine binaries) and pass --bin-dir to include it"
        fi
        printf ',\n    {\n'
        printf '      "name": "%s",\n      "role": "diagnostic-tool",\n' "${TOOL_NAMES[$index]}"
        printf '      "status": "%s",\n      "required": false,\n' "$status"
        printf '      "files": %s,\n' "$files"
        printf '      "expectedFiles": ["bin/tools/%s%s"],\n' "${TOOL_NAMES[$index]}" "$exe"
        printf '      "description": "%s",\n' "$(json_escape "${TOOL_DESC[$index]}")"
        printf '      "reason": "%s"\n' "$(json_escape "$reason")"
        printf '    }'
        index=$((index + 1))
    done
    for entry_id in device-detection correctness performance; do
        if [ "$DEVICE_HARNESS_STATUS" = included ]; then
            dev_status='included'
            dev_files="[\"bin/tools/$DEVICE_HARNESS_FILE\"]"
            dev_reason=''
        else
            dev_status='reserved'
            dev_files='[]'
            dev_reason="the $entry_id harness has no build target in this repository yet; the ABI symbols it must reach are recorded in device-support.json"
        fi
        case "$entry_id" in
            performance) dev_entry="$DEVICE_HARNESS_FILE --mode performance" ;;
            *) dev_entry="$DEVICE_HARNESS_FILE" ;;
        esac
        printf ',\n    {\n'
        printf '      "name": "%s",\n      "role": "device-entry-point",\n' "$entry_id"
        printf '      "status": "%s",\n      "required": false,\n' "$dev_status"
        printf '      "files": %s,\n' "$dev_files"
        printf '      "expectedFiles": ["bin/tools/%s"],\n' "$DEVICE_HARNESS_FILE"
        printf '      "entry": "%s",\n' "$(json_escape "$dev_entry")"
        printf '      "reason": "%s"\n' "$(json_escape "$dev_reason")"
        printf '    }'
    done
    printf '\n  ],\n'
    printf '  "files": [\n'
    index=0
    for rel in "${PAYLOAD_FILES[@]}"; do
        comma=','
        if [ "$index" -eq "$((${#PAYLOAD_FILES[@]} - 1))" ]; then comma=''; fi
        printf '    {\n'
        printf '      "path": "%s",\n' "$(json_escape "$rel")"
        printf '      "bytes": %s,\n' "$(wc -c < "$BUNDLE_DIR/$rel" | tr -d ' ')"
        printf '      "sha256": "%s"\n' "$(sha256_of_file "$BUNDLE_DIR/$rel")"
        printf '    }%s\n' "$comma"
        index=$((index + 1))
    done
    printf '  ],\n'
    printf '  "notes": [\n'
    printf '    "No binary was launched while packaging; presence is not runtime or device evidence.",\n'
    printf '    "Reserved components are slots: no stub executable or fabricated data is shipped.",\n'
    printf '    "AutoTune, candidate and Dot AAPE files are integration slots; packaging does not reimplement them.",\n'
    printf '    "Assets are synthetic ASCII Netpbm files generated deterministically by this script.",\n'
    printf '    "Kernel hashes cover checked-in sources only; no compiled kernel was executed.",\n'
    printf '    "The model allowlist names third-party ONNX models that are never bundled or downloaded.",\n'
    printf '    "Device entry points and test checklists are data: no item was executed and none is marked passed.",\n'
    printf '    "Other hardware platforms (AMD HIP/ROCm, Intel Level Zero/OpenVINO, Android Vulkan/QNN, iOS/iPadOS, HarmonyOS) are recorded as BLOCKED or UNVERIFIED; none is claimed as run.",\n'
    printf '    "Manifest paths are relative; no host username, home directory or absolute path is recorded.",\n'
    printf '    "Uploads are off by default; see PRIVACY-NOTICE.md."\n'
    printf '  ]\n}\n'
} > "$BUNDLE_DIR/bundle-manifest.json"

# SHA256SUMS.txt covers every file including the manifest itself.
(
    cd -- "$BUNDLE_DIR"
    while IFS= read -r rel; do
        [ -n "$rel" ] || continue
        printf '%s  %s\n' "$(sha256_of_file "$rel")" "$rel"
    done < <(find . -type f ! -name 'SHA256SUMS.txt' | sed 's|^\./||' | LC_ALL=C sort)
) > "$BUNDLE_DIR/SHA256SUMS.txt"

# --- summary ----------------------------------------------------------------
FILE_COUNT="$(find "$BUNDLE_DIR" -type f | wc -l | tr -d ' ')"
printf 'Aurora Studio - test bundle ready\n'
printf '  bundle      : %s\n' "$BUNDLE_DIR"
printf '  target      : %s (%s)\n' "$TARGET" "$TRIPLE"
printf '  version     : %s\n' "$VERSION"
printf '  git         : %s (dirty files: %s)\n' "$GIT_SHA" "$GIT_DIRTY"
printf '  files       : %s (SHA256SUMS.txt covers the manifest too)\n' "$FILE_COUNT"
if [ "$CANDIDATE_STATE" = included ] && [ "$CANDIDATE_COUNT_KNOWN" -eq 0 ]; then
    printf '  candidates  : %s (record count unknown)\n' "$CANDIDATE_STATE"
else
    printf '  candidates  : %s (%s record(s))\n' "$CANDIDATE_STATE" "$CANDIDATE_COUNT"
fi
printf '  autotune    : reserved slot\n'
printf '  dot-aape    : %s (contract %s)\n' "$DOT_AAPE_STATE" "$CONTRACT_VERSION"
printf '  kernels     : %s checked-in source(s) hashed\n' "$KERNEL_COUNT"
printf '  models      : %s name(s) allowlisted; 0 bundled\n' "$MODEL_COUNT"
printf '  diagnostics : %s/%s included\n' "$TOOL_INCLUDED" "${#TOOL_NAMES[@]}"
printf '  device      : %s/3 entry point(s) included; FFI header %s\n' \
    "$(device_included_json)" "$(ffi_present_label)"
printf '  device file : %s\n' "$BUNDLE_DIR/device-support.json"
printf '  hardware    : %s BLOCKED, %s UNVERIFIED, 0 claimed as run\n' "$HW_BLOCKED_COUNT" "$HW_UNVERIFIED_COUNT"
printf '  checklists  : thermal %s, low-memory %s, long-run %s, cancellation %s item(s) (not executed)\n' \
    "${#CHECK_THERMAL[@]}" "${#CHECK_LOW_MEMORY[@]}" "${#CHECK_LONG_RUN[@]}" "${#CHECK_CANCELLATION[@]}"
printf '  toolchain   : %s / %s\n' "$TOOLCHAIN_RUSTC" "$TOOLCHAIN_CARGO"
if [ "$MAIN_INCLUDED" -eq 1 ]; then
    printf '  primary     : %s\n' "$(for entry in "${FOUND_MAIN[@]}"; do printf 'bin/%s ' "${entry%%|*}"; done)"
else
    printf '  primary     : RESERVED (no binary found; --allow-missing-binaries was used)\n'
fi
for index in 0 1 2; do
    found=0
    for entry in "${FOUND_OPTIONAL[@]}"; do
        if [ "${entry%%|*}" -eq "$index" ]; then found=1; fi
    done
    if [ "$found" -eq 1 ]; then printf '  %-12s: included\n' "${OPTIONAL_NAMES[$index]}"; else printf '  %-12s: reserved\n' "${OPTIONAL_NAMES[$index]}"; fi
done
printf '\n'
printf 'manifest : %s\n' "$BUNDLE_DIR/bundle-manifest.json"
printf 'checksums: %s\n' "$BUNDLE_DIR/SHA256SUMS.txt"
printf 'privacy  : %s\n' "$BUNDLE_DIR/PRIVACY-NOTICE.md"
printf 'No binary was launched and no upload was performed by this script.\n'
