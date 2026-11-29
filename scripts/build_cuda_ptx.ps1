#requires -Version 5.1
<#
.SYNOPSIS
    Builds the fused pixel-stage kernel for every supported NVIDIA architecture.

.DESCRIPTION
    Produces, from crates/portrait/native/cuda/pixel_fusion.cu:

      * pixel_fusion.ptx          - the image `cuda_backend.rs` embeds with
                                    `include_str!`; built for the default virtual
                                    arch (compute_89 by default) so the driver
                                    JITs it forward onto Blackwell and later.
      * pixel_fusion_sm<XX>.ptx   - one PTX image per real architecture, for
                                    inspection and for a future explicit
                                    per-device selection.
      * pixel_fusion.fatbin       - cubins for every real architecture plus the
                                    compute_89 PTX fallback.

    Architectures: Turing sm_75, Ampere sm_80 and sm_86, Ada sm_89. A card older
    than sm_75 cannot run this PTX; `cuda_backend::CudaArchSupport` reports that
    as a typed refusal instead of pretending to dispatch.

    `-fmad=false` is mandatory: the kernel must keep the CPU reference's
    rounding (`__fsqrt_rn`, `roundf` ties away from zero). `--use_fast_math` is
    never passed. `-O3` is source-order safe because every arithmetic operation
    is an explicit `__f*_rn` intrinsic.

.PARAMETER CudaRoot
    CUDA Toolkit root (the directory containing bin\nvcc.exe). Defaults to
    $env:CUDA_PATH, then to nvcc.exe on PATH.

.PARAMETER OutDir
    Output directory. Defaults to crates/portrait/native/cuda.

.PARAMETER DefaultArch
    Virtual architecture for the embedded pixel_fusion.ptx (default 89).

.PARAMETER NoPerArchPtx
    Skip the per-architecture PTX images.

.PARAMETER NoFatbin
    Skip the fatbin.

.PARAMETER DryRun
    Print the nvcc command lines without running them.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/build_cuda_ptx.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/build_cuda_ptx.ps1 `
        -CudaRoot 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4' -DryRun
#>
[CmdletBinding()]
param(
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$OutDir,
    [int]$DefaultArch = 89,
    [switch]$NoPerArchPtx,
    [switch]$NoFatbin,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot 'crates/portrait/native/cuda'
}
$Source = Join-Path $RepoRoot 'crates/portrait/native/cuda/pixel_fusion.cu'

# Turing, Ampere (two SM revisions) and Ada. The kernel issues no tensor or
# matrix instructions, so any card at or above the PTX target is sufficient.
$Arches = @(
    [pscustomobject]@{ Family = 'Turing'; Sm = 75 },
    [pscustomobject]@{ Family = 'Ampere'; Sm = 80 },
    [pscustomobject]@{ Family = 'Ampere'; Sm = 86 },
    [pscustomobject]@{ Family = 'Ada';    Sm = 89 }
)

if (-not (Test-Path -LiteralPath $Source)) {
    throw "source not found: $Source"
}
if (-not (Test-Path -LiteralPath $OutDir)) {
    if ($DryRun) {
        Write-Host "would create $OutDir"
    } else {
        New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
    }
}

$NvccExecutable = $null
if ($CudaRoot) {
    $candidate = Join-Path $CudaRoot 'bin/nvcc.exe'
    if (Test-Path -LiteralPath $candidate) {
        $NvccExecutable = $candidate
    }
}
if (-not $NvccExecutable) {
    $command = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($command) {
        $NvccExecutable = $command.Source
    }
}
if (-not $NvccExecutable) {
    if ($DryRun) {
        $NvccExecutable = 'nvcc'
    } else {
        throw 'nvcc.exe not found: pass -CudaRoot or put the CUDA Toolkit bin directory on PATH'
    }
}
if (-not $DryRun) {
    $version = & $NvccExecutable --version
    if ($LASTEXITCODE -ne 0) {
        throw "nvcc --version failed ($LASTEXITCODE)"
    }
    Write-Host ($version | Select-Object -First 1)
}

# Mandatory precision flag. Do not add --use_fast_math and do not lower -fmad.
$Common = @('-std=c++17', '-O3', '-fmad=false')

function Invoke-Nvcc {
    param([string[]]$Arguments)
    $rendered = 'nvcc ' + ($Arguments -join ' ')
    Write-Host $rendered
    if ($DryRun) {
        return
    }
    & $NvccExecutable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "nvcc failed ($LASTEXITCODE): $rendered"
    }
}

function Assert-PtxHeader {
    param(
        [string]$Path,
        [int]$ExpectedSm
    )
    if ($DryRun -or -not (Test-Path -LiteralPath $Path)) {
        return
    }
    $text = Get-Content -LiteralPath $Path -Raw
    if ($text.Contains('AURORA-PTX-PLACEHOLDER')) {
        throw "$Path is a placeholder, not an nvcc output"
    }
    $version = [regex]::Match($text, '\.version\s+(\d+)\.(\d+)')
    if (-not $version.Success) {
        throw "$Path has no .version header"
    }
    $target = [regex]::Match($text, '\.target\s+sm_(\d+)')
    if (-not $target.Success) {
        throw "$Path has no .target sm_XX header"
    }
    $sm = [int]$target.Groups[1].Value
    if ($sm -ne $ExpectedSm) {
        throw "expected sm_$ExpectedSm in $Path, found sm_$sm"
    }
    Write-Host ("  {0}: .version {1}.{2}, .target sm_{3}" -f `
        (Split-Path -Leaf $Path), $version.Groups[1].Value, $version.Groups[2].Value, $sm)
}

function Write-Hash {
    param([string]$Path)
    if ($DryRun -or -not (Test-Path -LiteralPath $Path)) {
        return
    }
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $Path
    Write-Host ("  SHA256 {0}  {1}" -f $hash.Hash, (Split-Path -Leaf $Path))
}

# 1. The embedded image. compute_89 PTX is forward compatible: a newer driver
#    (Blackwell / sm_100+) JITs it, while sm_89 cards run it natively.
$EmbeddedPtx = Join-Path $OutDir 'pixel_fusion.ptx'
Invoke-Nvcc ($Common + @("-arch=compute_$DefaultArch", '-ptx', $Source, '-o', $EmbeddedPtx))
Assert-PtxHeader -Path $EmbeddedPtx -ExpectedSm $DefaultArch

# 2. One PTX image per real architecture.
if (-not $NoPerArchPtx) {
    foreach ($arch in $Arches) {
        $out = Join-Path $OutDir ("pixel_fusion_sm{0}.ptx" -f $arch.Sm)
        Invoke-Nvcc ($Common + @(("-arch=compute_{0}" -f $arch.Sm), '-ptx', $Source, '-o', $out))
        Assert-PtxHeader -Path $out -ExpectedSm $arch.Sm
        Write-Hash -Path $out
    }
}

# 3. Fatbin: real cubins plus the forward-compatible PTX fallback.
if (-not $NoFatbin) {
    $Fatbin = Join-Path $OutDir 'pixel_fusion.fatbin'
    $gencodes = @()
    foreach ($arch in $Arches) {
        $gencodes += @('-gencode', ("arch=compute_{0},code=sm_{0}" -f $arch.Sm))
    }
    $gencodes += @('-gencode', ("arch=compute_{0},code=compute_{0}" -f $DefaultArch))
    Invoke-Nvcc ($Common + @('-fatbin') + $gencodes + @($Source, '-o', $Fatbin))
    Write-Hash -Path $Fatbin
}

Write-Hash -Path $EmbeddedPtx
Write-Host ''
Write-Host 'Done. pixel_fusion.ptx is embedded by crates/portrait/src/cuda_backend.rs.'
Write-Host 'Rebuild the Rust crate after replacing it; never ship the placeholder marker.'
