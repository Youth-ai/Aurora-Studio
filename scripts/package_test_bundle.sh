#!/usr/bin/env bash
# Assemble the Aurora Studio next-round test bundle for one target.
#
# This is the POSIX counterpart of scripts/package_test_bundle.ps1. Both scripts
# generate byte-identical synthetic assets and reserve the same component slots.
# See the PowerShell script's comment-based help for the full contract.
#
# Usage:
#   ./scripts/package_test_bundle.sh --dry-run
#   ./scripts/package_test_bundle.sh --target linux-x64 --bin-dir target/x86_64-unknown-linux-gnu/release
#   ./scripts/package_test_bundle.sh --target android-arm64 --candidates-source /path/to/candidates.json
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
        --dry-run)           DRY_RUN=1; shift ;;
        --force)             FORCE=1; shift ;;
        --allow-missing-binaries) ALLOW_MISSING=1; shift ;;
        -h|--help)
            sed -n '2,18p' "$0"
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
        harmonyos)     printf 'aarch64-unknown-linux-ohos' ;;
        *) fail "unknown target: $1 (windows-x64, windows-arm64, macos-arm64, linux-x64, linux-arm64, android-arm64, ios, harmonyos)" ;;
    esac
}

target_platform() {
    case "$1" in
        windows-*) printf 'windows' ;;
        macos-*) printf 'macos' ;;
        linux-*) printf 'linux' ;;
        android-*) printf 'android' ;;
        ios) printf 'ios' ;;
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
        ios) printf 'libaurora_portrait.a' ;;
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

# --- resolve plan -----------------------------------------------------------
[ -n "$TARGET" ] || TARGET="$(default_target)"
TRIPLE="$(target_triple "$TARGET")"
PLATFORM="$(target_platform "$TARGET")"
KIND="$(target_kind "$TARGET")"
MAIN_ARTIFACTS="$(target_main_artifacts "$TARGET")"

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
if [ -n "$CANDIDATES_SOURCE" ]; then
    [ -f "$CANDIDATES_SOURCE" ] || fail "--candidates-source not found: $CANDIDATES_SOURCE"
    if grep -q '^[[:space:]]*\[' "$CANDIDATES_SOURCE" || grep -q '"candidates"' "$CANDIDATES_SOURCE"; then
        CANDIDATE_STATE='included'
        if command -v python3 >/dev/null 2>&1; then
            CANDIDATE_COUNT="$(python3 - "$CANDIDATES_SOURCE" <<'PY' 2>/dev/null || printf '0'
import json, sys
with open(sys.argv[1], 'r', encoding='utf-8') as handle:
    data = json.load(handle)
items = data if isinstance(data, list) else data.get('candidates', [])
print(len(items) if isinstance(items, list) else 0)
PY
)"
        else
            warn 'python3 is unavailable: candidate count could not be read; it is reported as 0'
        fi
    else
        fail "--candidates-source must be a JSON array or an object with a 'candidates' array: $CANDIDATES_SOURCE"
    fi
fi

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
in `bundle-manifest.json`. This is the same text written by the PowerShell
packaging script; the requirements are in English so that no encoding layer can
alter them.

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
        for entry in "${FOUND_MAIN[@]}"; do
            printf '    %-22s INCLUDED  bin/%s  <- %s\n' 'Aurora Studio' "${entry%%|*}" "${entry#*|}"
        done
    else
        printf '    %-22s RESERVED  expected %s\n' 'Aurora Studio' "$(for name in $MAIN_ARTIFACTS; do printf 'bin/%s ' "$name"; done)"
        [ "$ALLOW_MISSING" -eq 1 ] || printf '      note: a real run fails unless --allow-missing-binaries is passed.\n'
    fi
    for index in 0 1 2; do
        found=0
        for entry in "${FOUND_OPTIONAL[@]}"; do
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
    if [ "$CANDIDATE_STATE" = included ]; then
        printf '  candidates/             INCLUDED  %s candidate record(s) from %s\n' "$CANDIDATE_COUNT" "$CANDIDATES_SOURCE"
    else
        printf '  candidates/             RESERVED  no export supplied; pass --candidates-source <json>\n'
    fi
    printf '  autotune/               RESERVED  drop-in slot; no AutoTune implementation is duplicated\n'
    printf '  PRIVACY-NOTICE.md       would be written (uploads off by default)\n'
    printf '  bundle-manifest.json    would be written (version, Git SHA, target, SHA256)\n'
    printf '  SHA256SUMS.txt          would be written\n'
    printf '\ndry-run: no directories, copies, manifests or checksum files were written.\n'
    exit 0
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
mkdir -p -- "$BUNDLE_DIR/bin" "$BUNDLE_DIR/autotune" "$BUNDLE_DIR/assets" "$BUNDLE_DIR/candidates"

for entry in "${FOUND_MAIN[@]}"; do
    cp -- "${entry#*|}" "$BUNDLE_DIR/bin/${entry%%|*}"
done
for entry in "${FOUND_OPTIONAL[@]}"; do
    rest="${entry#*|}"
    name="${rest%%|*}"
    cp -- "${rest#*|}" "$BUNDLE_DIR/bin/$name"
done

# bin/README.txt
{
    printf 'Aurora Studio test bundle - bin/\n\n'
    if [ "$MAIN_INCLUDED" -eq 1 ]; then
        for entry in "${FOUND_MAIN[@]}"; do
            printf '  %-22s INCLUDED  bin/%s\n' 'Aurora Studio' "${entry%%|*}"
        done
    else
        printf '  %-22s RESERVED  expected %s\n' 'Aurora Studio' "$(for name in $MAIN_ARTIFACTS; do printf 'bin/%s ' "$name"; done)"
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
    cat <<'BIN_EOF'

Reserved entries are slots only. This packager never creates stub
executables or fake data. Build a component, place the artifact in a
search directory (or pass --bin-dir), then rerun packaging.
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
`scripts/package_test_bundle.ps1` or `scripts/package_test_bundle.sh`. They are
plain ASCII Netpbm images:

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
object with a `candidates` array. Supply it with:

    package_test_bundle.sh --target <target> --candidates-source <export.json>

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
  "note": "No candidate export was supplied. The packager does not synthesize candidate data or reimplement AutoTune. Export the registry and pass --candidates-source <file>."
}
PENDING_EOF
fi

printf '%s\n' "$PRIVACY_NOTICE" > "$BUNDLE_DIR/PRIVACY-NOTICE.md"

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

json_escape() {
    # Escape the six JSON-significant ASCII characters; the payload is ASCII.
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/\t/\\t/g' -e 's/\r/\\r/g'
}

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
    printf '  "sections": {\n'
    printf '    "bin": "bin/README.txt",\n'
    printf '    "autotune": "autotune/autotune-slot.json",\n'
    printf '    "assets": "assets/assets-manifest.json",\n'
    printf '    "candidates": "%s"\n  },\n' "$CANDIDATE_FILE"
    printf '  "privacy": {\n'
    printf '    "notice": "PRIVACY-NOTICE.md",\n'
    printf '    "defaultUpload": false,\n'
    printf '    "reportingOptIn": "explicit per run",\n'
    printf '    "metrics": "sanitized technical metrics only",\n'
    printf '    "collectsUserMedia": false,\n'
    printf '    "collectsRawFiles": false,\n'
    printf '    "collectsFaceOrBiometricData": false,\n'
    printf '    "collectsUserPaths": false\n  },\n'
    printf '  "candidates": {\n    "status": "%s",\n    "count": %s,\n    "file": "%s"\n  },\n' "$CANDIDATE_STATE" "$CANDIDATE_COUNT" "$CANDIDATE_FILE"
    printf '  "components": [\n'
    printf '    {\n'
    printf '      "name": "Aurora Studio",\n      "role": "primary",\n'
    printf '      "status": "%s",\n      "required": true,\n' "$(if [ "$MAIN_INCLUDED" -eq 1 ]; then printf included; else printf reserved; fi)"
    printf '      "files": ['
    first=1
    for name in $MAIN_ARTIFACTS; do
        [ "$first" -eq 1 ] || printf ', '
        printf '"bin/%s"' "$name"
        first=0
    done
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
        if [ "$found" -eq 1 ]; then printf '      "status": "included",\n      "files": ["bin/%s"],\n' "${OPTIONAL_FILES[$index]}"; else printf '      "status": "reserved",\n      "files": [],\n'; fi
        printf '      "expectedFiles": ["bin/%s"],\n' "${OPTIONAL_FILES[$index]}"
        printf '      "description": "%s",\n' "${OPTIONAL_DESC[$index]}"
        if [ "$found" -eq 1 ]; then printf '      "reason": ""\n'; else printf '      "reason": "%s"\n' "${OPTIONAL_REASON[$index]}"; fi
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
    printf '    "AutoTune and candidate files are integration slots; packaging does not reimplement them.",\n'
    printf '    "Assets are synthetic ASCII Netpbm files generated deterministically by this script.",\n'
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
printf '  candidates  : %s (%s record(s))\n' "$CANDIDATE_STATE" "$CANDIDATE_COUNT"
printf '  autotune    : reserved slot\n'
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
