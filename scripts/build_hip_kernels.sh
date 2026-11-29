#!/usr/bin/env bash
# Compiles crates/portrait/native/hip/pixel_fusion.hip into a HIP code object
# (HSACO) or fatbin that crates/portrait/src/hip_backend.rs can load.
#
# The Rust host never links AMD libraries and never ships a compiled AMD
# binary. It loads a module at runtime with `hipModuleLoadData` and launches the
# `pixel_fusion` entry with the same 336-byte ordered argument block CUDA uses
# (`cuda_backend::FusionUniforms`).
#
# Every produced module gets a `<module>.manifest` sidecar whose `abi=` line
# attests the kernel argument layout. The host refuses a module whose manifest
# is missing or does not read `pixel_fusion_uniforms_v2`: launching the 336-byte
# block against the legacy 52-byte `PixelFusionParams` kernel would be undefined
# behaviour.
#
# The checked-in `pixel_fusion.hip` currently declares the legacy 52-byte
# struct, so this script refuses to build it unless --allow-legacy-abi is given
# (for toolchain smoke tests only). Porting that kernel is owned outside this
# script.
#
# Exit codes: 0 ok, 2 no hipcc, 3 legacy ABI without opt-in, 4 bad arguments,
#             5 compile failure.

set -euo pipefail

ORDERED_ABI="pixel_fusion_uniforms_v2"
LEGACY_ABI="pixel_fusion_params_v1_52"
ENTRY_POINT="pixel_fusion"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
SOURCE="$REPO_ROOT/crates/portrait/native/hip/pixel_fusion.hip"

ARCHS=()
OUT_DIR=""
HIPCC_BIN=""
FATBIN=0
ALLOW_LEGACY=0

usage() {
  cat <<'USAGE'
Usage: scripts/build_hip_kernels.sh [options]

Options:
  --arch LIST         Comma-separated AMD targets (also repeatable).
                      Defaults to $AURORA_HIP_ARCH or gfx1030,gfx1100,gfx90a.
  --out-dir DIR       Output directory. Defaults to <repo>/target/hip.
  --hipcc PATH        hipcc to use. Defaults to PATH, then /opt/rocm/bin.
  --fatbin            Also emit a clang fat binary next to each HSACO.
  --allow-legacy-abi  Build even when the source still declares the legacy
                      52-byte block. The manifest records the legacy tag and
                      the Rust host will refuse it.
  -h, --help          Show this help.

Examples:
  scripts/build_hip_kernels.sh --arch gfx1100
  scripts/build_hip_kernels.sh --arch gfx1030,gfx1100,gfx90a --fatbin
USAGE
}

need_value() {
  if [[ $# -lt 2 ]]; then
    echo "ERROR: $1 needs a value" >&2
    exit 4
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      need_value "$@"
      extra=()
      IFS=',' read -r -a extra <<< "$2"
      for value in "${extra[@]}"; do
        value="$(echo "$value" | tr -d '[:space:]')"
        if [[ -n "$value" ]]; then
          ARCHS+=("$value")
        fi
      done
      shift 2
      ;;
    --out-dir)
      need_value "$@"
      OUT_DIR="$2"
      shift 2
      ;;
    --hipcc)
      need_value "$@"
      HIPCC_BIN="$2"
      shift 2
      ;;
    --fatbin)
      FATBIN=1
      shift
      ;;
    --allow-legacy-abi)
      ALLOW_LEGACY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 4
      ;;
  esac
done

if [[ ! -f "$SOURCE" ]]; then
  echo "ERROR: HIP kernel source not found: $SOURCE" >&2
  exit 4
fi

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$REPO_ROOT/target/hip"
fi

if [[ -z "$HIPCC_BIN" ]]; then
  if command -v hipcc >/dev/null 2>&1; then
    HIPCC_BIN="$(command -v hipcc)"
  elif [[ -x /opt/rocm/bin/hipcc ]]; then
    HIPCC_BIN="/opt/rocm/bin/hipcc"
  else
    echo "ERROR: hipcc was not found." >&2
    echo "       Install ROCm (https://rocm.docs.amd.com) or pass --hipcc PATH." >&2
    exit 2
  fi
fi

# Same rule as `hip_backend::hip_source_abi`: the ordered block is the only ABI
# the host can launch, so the sidecar attestation is derived from the source.
detect_abi() {
  if grep -q 'PixelFusionUniforms' "$SOURCE" \
    && grep -Eq 'sizeof[[:space:]]*\([[:space:]]*PixelFusionUniforms[[:space:]]*\)[[:space:]]*==[[:space:]]*336' "$SOURCE" \
    && grep -q 'ops[[:space:]]*\[' "$SOURCE"; then
    printf '%s' "$ORDERED_ABI"
  else
    printf '%s' "$LEGACY_ABI"
  fi
}

write_manifest() {
  local module="$1"
  local arch="$2"
  local abi="$3"
  {
    printf 'abi=%s\n' "$abi"
    printf 'entry=%s\n' "$ENTRY_POINT"
    printf 'arch=%s\n' "$arch"
    printf 'source=crates/portrait/native/hip/pixel_fusion.hip\n'
    printf 'toolchain=%s\n' "$TOOLCHAIN"
    printf 'rocm=%s\n' "$ROCM_VERSION"
    printf 'generated=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$module.manifest"
  echo "  manifest -> $module.manifest"
}

ABI="$(detect_abi)"
if [[ "$ABI" != "$ORDERED_ABI" ]]; then
  if [[ "$ALLOW_LEGACY" -ne 1 ]]; then
    echo "ERROR: the checked-in HIP kernel still declares the legacy 52-byte PixelFusionParams block." >&2
    echo "       The Rust host launches the 336-byte ordered PixelFusionUniforms block (the CUDA" >&2
    echo "       twin in native/cuda/pixel_fusion.cu) and will refuse a legacy module." >&2
    echo "       Port native/hip/pixel_fusion.hip to the ordered block, or pass --allow-legacy-abi" >&2
    echo "       for a toolchain smoke test." >&2
    exit 3
  fi
  echo "WARNING: building a module whose manifest records the LEGACY 52-byte ABI." >&2
  echo "         The HIP backend will refuse to load it." >&2
fi

if [[ ${#ARCHS[@]} -eq 0 ]]; then
  if [[ -n "${AURORA_HIP_ARCH:-}" ]]; then
    IFS=',' read -r -a ARCHS <<< "$AURORA_HIP_ARCH"
  else
    ARCHS=(gfx1030 gfx1100 gfx90a)
  fi
fi

# Drop duplicates and blanks while keeping the requested order.
UNIQUE_ARCHS=()
for arch in "${ARCHS[@]}"; do
  arch="$(echo "$arch" | tr -d '[:space:]')"
  if [[ -z "$arch" ]]; then
    continue
  fi
  is_duplicate=0
  for seen in "${UNIQUE_ARCHS[@]:-}"; do
    if [[ "$seen" == "$arch" ]]; then
      is_duplicate=1
      break
    fi
  done
  if [[ "$is_duplicate" -eq 1 ]]; then
    continue
  fi
  UNIQUE_ARCHS+=("$arch")
done
ARCHS=()
if [[ ${#UNIQUE_ARCHS[@]} -gt 0 ]]; then
  ARCHS=("${UNIQUE_ARCHS[@]}")
fi

if [[ ${#ARCHS[@]} -eq 0 ]]; then
  echo "ERROR: no GPU architecture requested." >&2
  exit 4
fi

mkdir -p "$OUT_DIR"

TOOLCHAIN="$("$HIPCC_BIN" --version 2>/dev/null | head -n1 || true)"
if [[ -z "$TOOLCHAIN" ]]; then
  TOOLCHAIN="hipcc (version unknown)"
fi
# ROCm 7 uses a larger hipDeviceProp_t; the manifest's rocm= line tells the
# host which zeroed property buffer size to hand hipGetDeviceProperties.
ROCM_VERSION="unknown"
if [[ "$TOOLCHAIN" =~ ROCm[^0-9]*([0-9]+\.[0-9]+) ]]; then
  ROCM_VERSION="${BASH_REMATCH[1]}"
elif [[ "$TOOLCHAIN" =~ ([0-9]+\.[0-9]+) ]]; then
  ROCM_VERSION="${BASH_REMATCH[1]}"
fi

echo "hipcc      : $HIPCC_BIN"
echo "source     : $SOURCE"
echo "output     : $OUT_DIR"
echo "targets    : ${ARCHS[*]}"
echo "kernel ABI : $ABI"
echo

PRIMARY=""
FAILURES=0

for target in "${ARCHS[@]}"; do
  hsaco="$OUT_DIR/pixel_fusion.$target.hsaco"
  echo "==> $target -> $hsaco"

  # `--genco` emits a loadable code object; `--offload-arch` selects the ISA.
  # `-ffp-contract=off` keeps the per-stage re-quantisation byte-comparable
  # with the CPU reference, matching the CUDA build's `-fmad=false`.
  if ! "$HIPCC_BIN" --genco -O3 -std=c++17 -ffp-contract=off -fno-fast-math \
      "--offload-arch=$target" "$SOURCE" -o "$hsaco"; then
    echo "ERROR: hipcc --genco failed for $target." >&2
    FAILURES=$((FAILURES + 1))
    continue
  fi
  write_manifest "$hsaco" "$target" "$ABI"
  if [[ -z "$PRIMARY" ]]; then
    PRIMARY="$hsaco"
  fi

  if [[ "$FATBIN" -eq 1 ]]; then
    fatbin="$OUT_DIR/pixel_fusion.$target.fatbin"
    echo "    fatbin -> $fatbin"
    if ! "$HIPCC_BIN" --fatbin -O3 -std=c++17 -ffp-contract=off -fno-fast-math \
        "--offload-arch=$target" "$SOURCE" -o "$fatbin"; then
      echo "ERROR: hipcc --fatbin failed for $target." >&2
      FAILURES=$((FAILURES + 1))
      continue
    fi
    write_manifest "$fatbin" "$target" "$ABI"
  fi
done

if [[ "$FAILURES" -gt 0 ]]; then
  echo "ERROR: $FAILURES target(s) failed." >&2
  exit 5
fi

# The backend looks for `pixel_fusion.hsaco` / `pixel_fusion.fatbin` next to the
# executable, so a single-target build also gets the canonical name.
if [[ ${#ARCHS[@]} -eq 1 && -n "$PRIMARY" ]]; then
  canonical="$OUT_DIR/pixel_fusion.hsaco"
  cp -f "$PRIMARY" "$canonical"
  write_manifest "$canonical" "${ARCHS[0]}" "$ABI"
  echo "canonical  : $canonical"
  per_arch_fatbin="$OUT_DIR/pixel_fusion.${ARCHS[0]}.fatbin"
  if [[ "$FATBIN" -eq 1 && -f "$per_arch_fatbin" ]]; then
    cp -f "$per_arch_fatbin" "$OUT_DIR/pixel_fusion.fatbin"
    write_manifest "$OUT_DIR/pixel_fusion.fatbin" "${ARCHS[0]}" "$ABI"
  fi
fi

echo
echo "Done. Point the runtime at a module with:"
echo "  export AURORA_HIP_MODULE='$OUT_DIR/pixel_fusion.hsaco'"
if [[ "$ABI" != "$ORDERED_ABI" ]]; then
  echo "NOTE: the manifest records the legacy ABI; the HIP backend will refuse to load it."
fi
exit 0
