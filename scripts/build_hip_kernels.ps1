<#
.SYNOPSIS
    Compiles crates/portrait/native/hip/pixel_fusion.hip into a HIP code object
    (HSACO) or fatbin that `crates/portrait/src/hip_backend.rs` can load.

.DESCRIPTION
    The Rust host never links AMD libraries and never ships a compiled AMD
    binary. It loads a module at runtime with `hipModuleLoadData` and launches
    the `pixel_fusion` entry with the same 336-byte ordered argument block CUDA
    uses (`cuda_backend::FusionUniforms`).

    Every produced module gets a `<module>.manifest` sidecar whose `abi=` line
    attests the kernel argument layout. The host refuses a module whose
    manifest is missing or does not read `pixel_fusion_uniforms_v2`: launching
    the 336-byte block against the legacy 52-byte `PixelFusionParams` kernel
    would be undefined behaviour.

    The checked-in `pixel_fusion.hip` currently declares the legacy 52-byte
    struct, so this script refuses to build it unless -AllowLegacyAbi is given
    (for toolchain smoke tests only). Porting that kernel is owned outside this
    script.

.PARAMETER Arch
    AMD GPU targets, e.g. gfx1100 (RDNA3), gfx1030 (RDNA2), gfx90a (CDNA2),
    gfx1103 / gfx1035 (APUs). Defaults to $env:AURORA_HIP_ARCH split on ','
    or to gfx1030,gfx1100,gfx90a.

.PARAMETER HipSdkRoot
    ROCm/HIP SDK root that contains bin/hipcc.bat. Defaults to $env:HIP_PATH.

.PARAMETER OutDir
    Output directory. Defaults to <repo>/target/hip, which is a build artifact
    location and is not committed.

.PARAMETER Fatbin
    Also emit a clang fat binary next to each HSACO.

.PARAMETER AllowLegacyAbi
    Build even when the source still declares the legacy 52-byte block. The
    resulting manifest records the legacy tag and the Rust host will refuse it.

.EXAMPLE
    pwsh scripts/build_hip_kernels.ps1 -Arch gfx1100

.EXAMPLE
    pwsh scripts/build_hip_kernels.ps1 -Arch gfx1030,gfx1100,gfx90a -Fatbin
#>
[CmdletBinding()]
param(
    [string[]]$Arch = @(),
    [string]$HipSdkRoot = $env:HIP_PATH,
    [string]$OutDir = '',
    [switch]$Fatbin,
    [switch]$AllowLegacyAbi
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$SourcePath = Join-Path $RepoRoot 'crates/portrait/native/hip/pixel_fusion.hip'
$EntryPoint = 'pixel_fusion'
$OrderedAbi = 'pixel_fusion_uniforms_v2'
$LegacyAbi = 'pixel_fusion_params_v1_52'

if (-not (Test-Path -LiteralPath $SourcePath)) {
    throw "HIP kernel source not found: $SourcePath"
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot 'target/hip'
}

function Resolve-Hipcc {
    param([string]$SdkRoot)

    $candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($SdkRoot)) {
        $candidates.Add((Join-Path $SdkRoot 'bin/hipcc.bat'))
        $candidates.Add((Join-Path $SdkRoot 'bin/hipcc.exe'))
        $candidates.Add((Join-Path $SdkRoot 'bin/hipcc'))
    }
    $onPath = Get-Command hipcc -ErrorAction SilentlyContinue
    if ($null -ne $onPath) {
        $candidates.Add($onPath.Source)
    }
    $rocmRoot = 'C:\Program Files\AMD\ROCm'
    if (Test-Path -LiteralPath $rocmRoot) {
        Get-ChildItem -LiteralPath $rocmRoot -Directory -ErrorAction SilentlyContinue |
            Sort-Object -Property Name -Descending |
            ForEach-Object { $candidates.Add((Join-Path $_.FullName 'bin/hipcc.bat')) }
    }
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return $candidate
        }
    }
    return $null
}

# Same rule as `hip_backend::hip_source_abi`: the ordered block is the only ABI
# the host can launch, so the sidecar attestation is derived from the source.
function Get-KernelAbi {
    param([string]$Text)

    $hasUniforms = $Text -match 'PixelFusionUniforms'
    $hasSize = $Text -match 'sizeof\s*\(\s*PixelFusionUniforms\s*\)\s*==\s*336'
    $hasOps = $Text -match 'ops\s*\['
    if ($hasUniforms -and $hasSize -and $hasOps) {
        return $OrderedAbi
    }
    return $LegacyAbi
}

function Write-Manifest {
    param(
        [string]$ModulePath,
        [string]$Abi,
        [string]$Arch,
        [string]$Toolchain,
        [string]$RocmVersion
    )

    $lines = @(
        "abi=$Abi",
        "entry=$EntryPoint",
        "arch=$Arch",
        "source=crates/portrait/native/hip/pixel_fusion.hip",
        "toolchain=$Toolchain",
        "rocm=$RocmVersion",
        "generated=$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))"
    )
    $manifestPath = "$ModulePath.manifest"
    Set-Content -LiteralPath $manifestPath -Value ($lines -join "`n") -Encoding ascii
    Write-Host "  manifest -> $manifestPath"
}

$hipcc = Resolve-Hipcc -SdkRoot $HipSdkRoot
if ($null -eq $hipcc) {
    Write-Host 'ERROR: hipcc was not found.' -ForegroundColor Red
    Write-Host 'Install the AMD HIP SDK / ROCm and set HIP_PATH, or pass -HipSdkRoot.' -ForegroundColor Red
    exit 2
}

$sourceText = Get-Content -LiteralPath $SourcePath -Raw
$abi = Get-KernelAbi -Text $sourceText
if ($abi -ne $OrderedAbi) {
    if (-not $AllowLegacyAbi) {
        Write-Host 'ERROR: the checked-in HIP kernel still declares the legacy 52-byte PixelFusionParams block.' -ForegroundColor Red
        Write-Host '       The Rust host launches the 336-byte ordered PixelFusionUniforms block (the CUDA' -ForegroundColor Red
        Write-Host '       twin in native/cuda/pixel_fusion.cu) and will refuse a legacy module.' -ForegroundColor Red
        Write-Host '       Port native/hip/pixel_fusion.hip to the ordered block, or pass -AllowLegacyAbi for a toolchain smoke test.' -ForegroundColor Red
        exit 3
    }
    Write-Warning 'Building a module whose manifest records the LEGACY 52-byte ABI. The HIP backend will refuse to load it.'
}

if ($Arch.Count -eq 0) {
    $envArch = $env:AURORA_HIP_ARCH
    if (-not [string]::IsNullOrWhiteSpace($envArch)) {
        $Arch = @($envArch.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    } else {
        $Arch = @('gfx1030', 'gfx1100', 'gfx90a')
    }
}
$Arch = @($Arch | Where-Object { $_ } | Select-Object -Unique)
if ($Arch.Count -eq 0) {
    Write-Host 'ERROR: no GPU architecture requested.' -ForegroundColor Red
    exit 4
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$versionLine = (& $hipcc --version 2>$null | Select-Object -First 1)
if ([string]::IsNullOrWhiteSpace($versionLine)) {
    $versionLine = 'hipcc (version unknown)'
}
# ROCm 7 uses a larger hipDeviceProp_t; the manifest's rocm= line tells the
# host which zeroed property buffer size to hand hipGetDeviceProperties.
$rocmVersion = 'unknown'
if ($versionLine -match 'ROCm[^\d]*(\d+(?:\.\d+)?)') {
    $rocmVersion = $Matches[1]
} elseif (-not [string]::IsNullOrWhiteSpace($env:HIP_PATH) -and $env:HIP_PATH -match '(\d+\.\d+)') {
    $rocmVersion = $Matches[1]
} elseif ($versionLine -match '\b(\d+\.\d+)\b') {
    $rocmVersion = $Matches[1]
}

Write-Host "hipcc      : $hipcc"
Write-Host "source     : $SourcePath"
Write-Host "output     : $OutDir"
Write-Host "targets    : $($Arch -join ', ')"
Write-Host "kernel ABI : $abi"
Write-Host ''

$primary = $null
$failures = 0

foreach ($target in $Arch) {
    $hsaco = Join-Path $OutDir ("pixel_fusion.{0}.hsaco" -f $target)
    Write-Host "==> $target -> $hsaco"

    # `--genco` emits a loadable code object; `--offload-arch` selects the ISA.
    # `-ffp-contract=off` keeps the per-stage re-quantisation byte-comparable
    # with the CPU reference, matching the CUDA build's `-fmad=false`.
    $arguments = @(
        '--genco',
        '-O3',
        '-std=c++17',
        '-ffp-contract=off',
        '-fno-fast-math',
        "--offload-arch=$target",
        $SourcePath,
        '-o', $hsaco
    )
    & $hipcc @arguments
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: hipcc --genco failed for $target (exit $LASTEXITCODE)." -ForegroundColor Red
        $failures++
        continue
    }
    Write-Manifest -ModulePath $hsaco -Abi $abi -Arch $target -Toolchain $versionLine -RocmVersion $rocmVersion
    if ($null -eq $primary) { $primary = $hsaco }

    if ($Fatbin) {
        $fatbin = Join-Path $OutDir ("pixel_fusion.{0}.fatbin" -f $target)
        Write-Host "    fatbin -> $fatbin"
        & $hipcc --fatbin '-O3' '-std=c++17' '-ffp-contract=off' '-fno-fast-math' "--offload-arch=$target" $SourcePath '-o' $fatbin
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: hipcc --fatbin failed for $target (exit $LASTEXITCODE)." -ForegroundColor Red
            $failures++
            continue
        }
        Write-Manifest -ModulePath $fatbin -Abi $abi -Arch $target -Toolchain $versionLine -RocmVersion $rocmVersion
    }
}

if ($failures -gt 0) {
    Write-Host "ERROR: $failures target(s) failed." -ForegroundColor Red
    exit 5
}

# The backend looks for `pixel_fusion.hsaco` / `pixel_fusion.fatbin` next to the
# executable, so a single-target build also gets the canonical name.
if ($Arch.Count -eq 1 -and $null -ne $primary) {
    $canonical = Join-Path $OutDir 'pixel_fusion.hsaco'
    Copy-Item -LiteralPath $primary -Destination $canonical -Force
    Write-Manifest -ModulePath $canonical -Abi $abi -Arch $Arch[0] -Toolchain $versionLine -RocmVersion $rocmVersion
    Write-Host "canonical  : $canonical"
    if ($Fatbin) {
        $fatbinPrimary = Join-Path $OutDir ("pixel_fusion.{0}.fatbin" -f $Arch[0])
        if (Test-Path -LiteralPath $fatbinPrimary) {
            $canonicalFatbin = Join-Path $OutDir 'pixel_fusion.fatbin'
            Copy-Item -LiteralPath $fatbinPrimary -Destination $canonicalFatbin -Force
            Write-Manifest -ModulePath $canonicalFatbin -Abi $abi -Arch $Arch[0] -Toolchain $versionLine -RocmVersion $rocmVersion
        }
    }
}

Write-Host ''
Write-Host 'Done. Point the runtime at a module with:'
Write-Host "  `$env:AURORA_HIP_MODULE = '$(Join-Path $OutDir 'pixel_fusion.hsaco')'"
if ($abi -ne $OrderedAbi) {
    Write-Host 'NOTE: the manifest records the legacy ABI; the HIP backend will refuse to load it.' -ForegroundColor Yellow
}
exit 0
