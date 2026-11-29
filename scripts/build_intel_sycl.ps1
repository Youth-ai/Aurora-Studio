<#
.SYNOPSIS
    Compiles crates/portrait/native/intel/pixel_fusion.cl into a SPIR-V / ZEBIN
    module that `crates/portrait/src/sycl_openvino_backend.rs` can load through
    Level Zero.

.DESCRIPTION
    The Rust host never links Intel libraries and never ships a compiled Intel
    binary. It resolves `ze_loader` at runtime, creates the module with
    `zeModuleCreate`, and launches the `pixel_fusion` entry with the same
    336-byte ordered argument block the CUDA and HIP backends use
    (`cuda_backend::FusionUniforms`) plus the `encode_stages` LUT blob.

    Two output formats are supported:

      * ZEBIN  - the native binary `zeModuleCreate` consumes directly. Only
                 Intel `ocloc` produces this format.
      * SPIR-V - portable IL that the driver JITs. Produced by `ocloc -spirv`
                 or, when only the oneAPI compiler is installed, by `icpx`
                 (LLVM bitcode via cc1 + `llvm-spirv`).

    Every produced module gets a `<module>.manifest` sidecar whose `abi=` line
    reads `pixel_fusion_uniforms_v2`. The host refuses a discovered module
    whose manifest is missing or attests a different layout: launching the
    336-byte block against an unknown kernel would be undefined behaviour.

.PARAMETER Device
    Intel GPU target for `ocloc`, for example `dg2` (Arc), `mtl`/`lnl`
    (Core Ultra), `adl` (Iris Xe), `pvc`, or an explicit PCI/device id.
    Defaults to $env:AURORA_INTEL_DEVICE. Required for ocloc builds.

.PARAMETER OutDir
    Output directory. Defaults to <repo>/target/intel, a build-artifact
    location that is not committed.

.PARAMETER Format
    spirv, zebin or both (default). The `icpx` path can only emit spirv.

.PARAMETER OclocPath
    Explicit path to ocloc(.exe). Defaults to $env:OCLOC_PATH or PATH.

.PARAMETER IcpxPath
    Explicit path to icpx(.exe). Defaults to $env:ICPX_PATH or PATH.

.PARAMETER UseIcpx
    Use the icpx + llvm-spirv path instead of ocloc. SPIR-V only.

.EXAMPLE
    pwsh scripts/build_intel_sycl.ps1 -Device dg2 -Format both

.EXAMPLE
    pwsh scripts/build_intel_sycl.ps1 -Device mtl -Format zebin -OutDir C:\build\intel

.EXAMPLE
    pwsh scripts/build_intel_sycl.ps1 -UseIcpx -Format spirv
#>
[CmdletBinding()]
param(
    [string]$Device = $env:AURORA_INTEL_DEVICE,
    [string]$OutDir = '',
    [ValidateSet('spirv', 'zebin', 'both')]
    [string]$Format = 'both',
    [string]$OclocPath = $env:OCLOC_PATH,
    [string]$IcpxPath = $env:ICPX_PATH,
    [switch]$UseIcpx
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$SourcePath = Join-Path $RepoRoot 'crates/portrait/native/intel/pixel_fusion.cl'
$EntryPoint = 'pixel_fusion'
$OrderedAbi = 'pixel_fusion_uniforms_v2'

if (-not (Test-Path -LiteralPath $SourcePath)) {
    throw "Intel kernel source not found: $SourcePath"
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot 'target/intel'
}

# Same rule as the Rust host and the HIP build script: only the 336-byte
# ordered block is launchable, so the sidecar attestation is derived from the
# source instead of being asserted by hand.
function Test-OrderedAbi {
    param([string]$Text)

    $hasUniforms = $Text -match 'PixelFusionUniforms'
    $hasSize = $Text -match 'sizeof\s*\(\s*PixelFusionUniforms\s*\)\s*==\s*336'
    $hasOps = $Text -match 'ops\s*\['
    return ($hasUniforms -and $hasSize -and $hasOps)
}

function Resolve-Tool {
    param(
        [string]$Explicit,
        [string]$EnvironmentValue,
        [string[]]$Names
    )

    if (-not [string]::IsNullOrWhiteSpace($Explicit)) {
        if (Test-Path -LiteralPath $Explicit) { return (Resolve-Path -LiteralPath $Explicit).Path }
        throw "Tool not found at explicit path: $Explicit"
    }
    if (-not [string]::IsNullOrWhiteSpace($EnvironmentValue)) {
        if (Test-Path -LiteralPath $EnvironmentValue) { return (Resolve-Path -LiteralPath $EnvironmentValue).Path }
        throw "Tool not found at environment path: $EnvironmentValue"
    }
    foreach ($name in $Names) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $command) { return $command.Source }
    }
    return $null
}

function Write-Manifest {
    param(
        [string]$ModulePath,
        [string]$ModuleFormat,
        [string]$TargetDevice,
        [string]$Toolchain
    )

    $lines = @(
        "abi=$OrderedAbi",
        "entry=$EntryPoint",
        "format=$ModuleFormat",
        "device=$TargetDevice",
        "source=crates/portrait/native/intel/pixel_fusion.cl",
        "toolchain=$Toolchain",
        "generated=$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))"
    )
    Set-Content -LiteralPath "$ModulePath.manifest" -Value ($lines -join "`n") -Encoding ascii
    Write-Host "  manifest -> $ModulePath.manifest"
}

function Publish-Artifact {
    param(
        [string]$Produced,
        [string]$CanonicalName,
        [string]$ModuleFormat,
        [string]$TargetDevice,
        [string]$Toolchain
    )

    $canonical = Join-Path $OutDir $CanonicalName
    Copy-Item -LiteralPath $Produced -Destination $canonical -Force
    Write-Manifest -ModulePath $canonical -ModuleFormat $ModuleFormat -TargetDevice $TargetDevice -Toolchain $Toolchain
    $item = Get-Item -LiteralPath $canonical
    $hash = (Get-FileHash -LiteralPath $canonical -Algorithm SHA256).Hash
    Write-Host ("  {0,-22} {1,10} bytes  sha256={2}" -f $item.Name, $item.Length, $hash)
    return $canonical
}

function Invoke-Ocloc {
    param(
        [string]$Ocloc,
        [string]$StageDir,
        [string]$TargetDevice,
        [string]$ModuleFormat
    )

    $arguments = @(
        'compile',
        '-file', $SourcePath,
        '-device', $TargetDevice,
        # Leading space keeps ocloc from parsing the option as its own flag.
        '-options', ' -cl-std=CL2.0'
    )
    if ($ModuleFormat -eq 'spirv') {
        $arguments = @('compile', '-file', $SourcePath, '-spirv', '-device', $TargetDevice,
            '-options', ' -cl-std=CL2.0')
    }

    Write-Host "   ocloc $($arguments -join ' ')"
    # ocloc writes relative to the current directory; stage there so the
    # produced file is unambiguous regardless of the -output spelling.
    Push-Location -LiteralPath $StageDir
    try {
        & $Ocloc @arguments | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "ocloc failed for $ModuleFormat (exit $LASTEXITCODE)"
        }

        $extension = if ($ModuleFormat -eq 'spirv') { '*.spv' } else { '*.bin' }
        $produced = Get-ChildItem -LiteralPath $StageDir -File -Filter $extension -ErrorAction SilentlyContinue |
            Sort-Object -Property LastWriteTimeUtc -Descending |
            Select-Object -First 1
        if ($null -eq $produced) {
            # Some ocloc revisions emit a .zebin suffix for native output.
            $produced = Get-ChildItem -LiteralPath $StageDir -File -Filter '*.zebin' -ErrorAction SilentlyContinue |
                Sort-Object -Property LastWriteTimeUtc -Descending |
                Select-Object -First 1
        }
        if ($null -eq $produced) {
            throw "ocloc reported success but produced no $ModuleFormat file in $StageDir"
        }
        return $produced.FullName
    }
    finally {
        Pop-Location
    }
}

function Invoke-IcpxSpirv {
    param(
        [string]$Icpx,
        [string]$StageDir
    )

    $bitcode = Join-Path $StageDir 'pixel_fusion.bc'
    Write-Host "   icpx -cc1 -x cl -cl-std=CL2.0 -triple spir64-unknown-unknown"
    & $Icpx -cc1 -x cl -cl-std=CL2.0 -triple spir64-unknown-unknown -emit-llvm-bc -o $bitcode $SourcePath | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "icpx device compilation failed (exit $LASTEXITCODE)"
    }

    $llvmSpirv = Resolve-Tool -Explicit '' -EnvironmentValue $env:LLVM_SPIRV_PATH -Names @('llvm-spirv.exe', 'llvm-spirv')
    if ($null -eq $llvmSpirv) {
        $alongside = Join-Path (Split-Path -Parent $Icpx) 'llvm-spirv.exe'
        if (Test-Path -LiteralPath $alongside) { $llvmSpirv = $alongside }
    }
    if ($null -eq $llvmSpirv) {
        throw 'llvm-spirv was not found. Set LLVM_SPIRV_PATH or use the ocloc path (-UseIcpx omitted).'
    }

    $spirv = Join-Path $StageDir 'pixel_fusion.spv'
    & $llvmSpirv $bitcode -o $spirv | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "llvm-spirv failed (exit $LASTEXITCODE)"
    }
    return $spirv
}

$sourceText = Get-Content -LiteralPath $SourcePath -Raw
if (-not (Test-OrderedAbi -Text $sourceText)) {
    Write-Host 'ERROR: pixel_fusion.cl does not declare the ordered 336-byte PixelFusionUniforms block.' -ForegroundColor Red
    Write-Host '       The Rust host binds cuda_backend::FusionUniforms (336 bytes); refusing to build a mismatched kernel.' -ForegroundColor Red
    exit 3
}

$ocloc = Resolve-Tool -Explicit $OclocPath -EnvironmentValue $env:OCLOC_PATH -Names @('ocloc.exe', 'ocloc')
$icpx = Resolve-Tool -Explicit $IcpxPath -EnvironmentValue $env:ICPX_PATH -Names @('icpx.exe', 'icpx')

if ($UseIcpx -and $null -eq $icpx) {
    Write-Host 'ERROR: -UseIcpx was given but icpx was not found.' -ForegroundColor Red
    Write-Host 'Install the Intel oneAPI DPC++ compiler or pass -IcpxPath.' -ForegroundColor Red
    exit 2
}
if (-not $UseIcpx -and $null -eq $ocloc) {
    Write-Host 'ERROR: ocloc was not found.' -ForegroundColor Red
    Write-Host 'Install the Intel oneAPI compiler / OpenCL driver, set OCLOC_PATH, or pass -OclocPath.' -ForegroundColor Red
    Write-Host 'The icpx-only fallback can emit SPIR-V: -UseIcpx -Format spirv.' -ForegroundColor Red
    exit 2
}
if ($UseIcpx -and $Format -eq 'zebin') {
    Write-Host 'ERROR: the icpx fallback cannot emit ZEBIN; use ocloc or -Format spirv.' -ForegroundColor Red
    exit 4
}

$formats = switch ($Format) {
    'both' { @('spirv', 'zebin') }
    default { @($Format) }
}

if (-not $UseIcpx) {
    if ([string]::IsNullOrWhiteSpace($Device)) {
        Write-Host 'ERROR: -Device is required for ocloc builds (for example: -Device dg2, mtl, adl, pvc).' -ForegroundColor Red
        Write-Host 'Set AURORA_INTEL_DEVICE or pass -Device.' -ForegroundColor Red
        exit 4
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$toolchain = if ($UseIcpx) { (& $icpx --version 2>$null | Select-Object -First 1) } else { (& $ocloc --version 2>$null | Select-Object -First 1) }
if ([string]::IsNullOrWhiteSpace($toolchain)) { $toolchain = 'Intel toolchain (version unknown)' }

Write-Host "toolchain  : $toolchain"
Write-Host "source     : $SourcePath"
Write-Host "output     : $OutDir"
Write-Host "device     : $(if ($UseIcpx) { '(spir64 generic)' } else { $Device })"
Write-Host "formats    : $($formats -join ', ')"
Write-Host "kernel ABI : $OrderedAbi"
Write-Host ''

$published = New-Object System.Collections.Generic.List[string]
$failures = 0

foreach ($moduleFormat in $formats) {
    $stage = Join-Path $OutDir (".staging-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    try {
        Write-Host "==> $moduleFormat"
        if ($UseIcpx) {
            $produced = Invoke-IcpxSpirv -Icpx $icpx -StageDir $stage
            $canonicalName = 'pixel_fusion.spv'
        } else {
            $produced = Invoke-Ocloc -Ocloc $ocloc -StageDir $stage -TargetDevice $Device -ModuleFormat $moduleFormat
            $canonicalName = if ($moduleFormat -eq 'spirv') { 'pixel_fusion.spv' } else { 'pixel_fusion.zebin' }
        }
        $target = if ($UseIcpx) { 'spir64' } else { $Device }
        [void](Publish-Artifact -Produced $produced -CanonicalName $canonicalName -ModuleFormat $moduleFormat -TargetDevice $target -Toolchain $toolchain)
        $published.Add((Join-Path $OutDir $canonicalName))
    }
    catch {
        Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
        $failures++
    }
    finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if ($failures -gt 0) {
    Write-Host "ERROR: $failures format(s) failed." -ForegroundColor Red
    exit 5
}

Write-Host ''
Write-Host 'Done. Point the runtime at a module with one of:'
foreach ($artifact in $published) {
    Write-Host "  `$env:AURORA_INTEL_MODULE = '$artifact'"
}
Write-Host 'or copy pixel_fusion.spv / pixel_fusion.zebin (plus its .manifest) next to aurora-studio.exe.'
exit 0
