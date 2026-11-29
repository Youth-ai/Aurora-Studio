#requires -Version 5.1
<#
.SYNOPSIS
    Assembles the Aurora Studio next-round test bundle for one target.

.DESCRIPTION
    Creates a self-describing directory tree:

      bin/                  Aurora Studio plus the reserved slots for Hardware
                            Diagnostic, Benchmark Suite and Report Client.
                            Missing components are marked reserved in
                            bundle-manifest.json and bin/README.txt; this script
                            never writes stub executables or fake data.
      autotune/             A reserved drop-in slot. The AutoTune search engine
                            is not reimplemented here.
      assets/               Four synthetic PPM/PGM files generated
                            deterministically from integer formulas, plus a
                            clearance manifest with SHA256, origin and licence
                            status. No third-party, private or personal data.
      candidates/           The exported AutoTune candidate registry. Supply one
                            with -CandidatesSource; otherwise the slot records
                            that no export was supplied. This script does not
                            synthesize candidate records.
      bundle-manifest.json  Version, Git SHA, target, component statuses and the
                            SHA256 of every payload file.
      PRIVACY-NOTICE.md     Uploads off by default; sanitized technical metrics
                            only; never photos, RAW, faces or paths.
      SHA256SUMS.txt        Covers the manifest itself as well.

    -DryRun resolves everything and prints the plan, but writes nothing: no
    directories, no copies, no manifest. Asset bytes are still generated in
    memory and hashed so the dry run exercises the same code path.

.PARAMETER Target
    windows-x64, windows-arm64, macos-arm64, linux-x64, linux-arm64,
    android-arm64, ios or harmonyos. Defaults to the host platform.

.PARAMETER Version
    Bundle version. Defaults to [workspace.package] version in Cargo.toml.

.PARAMETER GitSha
    Override the git revision recorded in the manifest.

.PARAMETER BinDir
    Directory that contains the built binaries. When omitted, the script looks
    in target/<triple>/release, target/release, dist/, target/dist/,
    target/ohos/dist/ and build/android-arm64/.

.PARAMETER OutDir
    Parent directory for the bundle. Defaults to <repo>/target/test-bundles.

.PARAMETER CandidatesSource
    JSON export of the AutoTune candidate registry. Must be a JSON array or an
    object with a "candidates" array.

.PARAMETER DryRun
    Print the plan without writing anything.

.PARAMETER Force
    Replace an existing bundle, but only after checking that
    bundle-manifest.json declares the aurora-studio-test-bundle/1 schema.

.PARAMETER AllowMissingBinaries
    Assemble the bundle even when the primary binary/library is absent. The
    component is then marked reserved instead of failing the run.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_test_bundle.ps1 -DryRun

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_test_bundle.ps1 `
        -Target windows-x64 -BinDir target/x86_64-pc-windows-msvc/release -Force

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_test_bundle.ps1 `
        -Target android-arm64 -CandidatesSource C:\exports\autotune-candidates.json
#>
[CmdletBinding()]
param(
    [string]$Target = '',

    [string]$Version = '',

    [string]$GitSha = '',

    [string]$BinDir = '',

    [string]$OutDir = '',

    [string]$CandidatesSource = '',

    [switch]$DryRun,

    [switch]$Force,

    [switch]$AllowMissingBinaries
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# The script body is ASCII except for the generated privacy notice. This file is
# UTF-8 with BOM so Windows PowerShell 5.1 decodes that here-string correctly;
# Write-TextFile writes all generated files as UTF-8 without BOM.

$script:Repo = Split-Path -Parent $PSScriptRoot
$script:Invariant = [System.Globalization.CultureInfo]::InvariantCulture
$script:BundleSchema = 'aurora-studio-test-bundle/1'
$script:Utf8NoBom = New-Object 'System.Text.UTF8Encoding' -ArgumentList $false

# ---------------------------------------------------------------------------
# Host and target table
# ---------------------------------------------------------------------------
function Get-HostOs {
    if ($env:OS -eq 'Windows_NT') { return 'windows' }
    if (Test-Path -LiteralPath '/System/Library/CoreServices') { return 'macos' }
    if (Test-Path -LiteralPath '/proc/self') { return 'linux' }
    return 'unknown'
}

function Get-HostArch {
    $raw = ''
    if ($env:PROCESSOR_ARCHITECTURE) {
        $raw = $env:PROCESSOR_ARCHITECTURE
    } else {
        $uname = Get-Command -Name 'uname' -ErrorAction SilentlyContinue
        if ($uname) {
            $previous = $ErrorActionPreference
            $ErrorActionPreference = 'Continue'
            $raw = (& uname -m 2>$null | Out-String).Trim()
            $ErrorActionPreference = $previous
        }
    }
    switch ($raw.ToLowerInvariant()) {
        'amd64' { return 'x64' }
        'x86_64' { return 'x64' }
        'arm64' { return 'arm64' }
        'aarch64' { return 'arm64' }
        default { return $raw.ToLowerInvariant() }
    }
}

$script:HostOs = Get-HostOs
$script:HostArch = Get-HostArch

$targetTable = [ordered]@{
    'windows-x64' = [pscustomobject]@{
        Triple = 'x86_64-pc-windows-msvc'; Platform = 'windows'; Kind = 'desktop'; ExeExt = '.exe'
        MainArtifacts = @('aurora-studio.exe')
    }
    'windows-arm64' = [pscustomobject]@{
        Triple = 'aarch64-pc-windows-msvc'; Platform = 'windows'; Kind = 'desktop'; ExeExt = '.exe'
        MainArtifacts = @('aurora-studio.exe')
    }
    'macos-arm64' = [pscustomobject]@{
        Triple = 'aarch64-apple-darwin'; Platform = 'macos'; Kind = 'desktop'; ExeExt = ''
        MainArtifacts = @('aurora-studio')
    }
    'linux-x64' = [pscustomobject]@{
        Triple = 'x86_64-unknown-linux-gnu'; Platform = 'linux'; Kind = 'desktop'; ExeExt = ''
        MainArtifacts = @('aurora-studio')
    }
    'linux-arm64' = [pscustomobject]@{
        Triple = 'aarch64-unknown-linux-gnu'; Platform = 'linux'; Kind = 'desktop'; ExeExt = ''
        MainArtifacts = @('aurora-studio')
    }
    'android-arm64' = [pscustomobject]@{
        Triple = 'aarch64-linux-android'; Platform = 'android'; Kind = 'mobile'; ExeExt = ''
        MainArtifacts = @('libaurora_portrait_ffi.so', 'libaurora_portrait.a')
    }
    'ios' = [pscustomobject]@{
        Triple = 'aarch64-apple-ios'; Platform = 'ios'; Kind = 'mobile'; ExeExt = ''
        MainArtifacts = @('libaurora_portrait.a')
    }
    'harmonyos' = [pscustomobject]@{
        Triple = 'aarch64-unknown-linux-ohos'; Platform = 'harmonyos'; Kind = 'mobile'; ExeExt = ''
        MainArtifacts = @('libaurora_portrait_ohos.so', 'libaurora_portrait.a')
    }
}

$validTargets = @($targetTable.Keys)

function Get-DefaultTarget {
    if ($script:HostOs -eq 'windows') { return 'windows-x64' }
    if ($script:HostOs -eq 'macos') { return 'macos-arm64' }
    if ($script:HostOs -eq 'linux') {
        if ($script:HostArch -eq 'arm64') { return 'linux-arm64' }
        return 'linux-x64'
    }
    return 'windows-x64'
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
function Find-Executable {
    param([string]$Name)
    if (-not $Name) { return $null }
    $command = Get-Command -Name $Name -ErrorAction SilentlyContinue
    if ($null -eq $command) { return $null }
    if ($command.Source) { return $command.Source }
    if ($command.PSObject.Properties.Name -contains 'Path' -and $command.Path) { return $command.Path }
    return $null
}

function Invoke-Capture {
    param([string]$FilePath, [string[]]$Arguments)
    if (-not $FilePath) { return $null }
    $previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = & $FilePath @Arguments 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        return (($output | Out-String).Trim())
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Get-WorkspaceVersion {
    $cargoToml = Join-Path $script:Repo 'Cargo.toml'
    if (-not (Test-Path -LiteralPath $cargoToml)) { return '' }
    $text = Get-Content -LiteralPath $cargoToml -Raw
    $match = [regex]::Match($text, '(?ms)^\[workspace\.package\].*?^version\s*=\s*"([^"]+)"')
    if ($match.Success) { return $match.Groups[1].Value }
    return ''
}

function Get-GitInfo {
    param([string]$Override)

    $sha = 'unknown'
    $dirty = 0
    $git = Find-Executable 'git'
    if ($git) {
        $previous = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $rev = (& $git -C $script:Repo rev-parse HEAD 2>$null | Out-String).Trim()
            $statusLines = @(& $git -C $script:Repo status --porcelain 2>$null)
            $ErrorActionPreference = $previous
        } catch {
            $ErrorActionPreference = $previous
            $rev = ''
            $statusLines = @()
        }
        if ($rev) { $sha = $rev.ToLowerInvariant() }
        $dirty = @($statusLines | Where-Object { $_ }).Count
    }

    if ($Override) {
        if ($Override -notmatch '^[0-9a-fA-F]{7,40}$') {
            throw "-GitSha must be a 7-40 character hexadecimal revision: $Override"
        }
        $sha = $Override.ToLowerInvariant()
    }

    $short = 'unknown'
    if ($sha -match '^[0-9a-f]{7,40}$') {
        $short = $sha.Substring(0, 7)
    }
    return [pscustomobject]@{ Sha = $sha; Short = $short; Dirty = $dirty }
}

function Write-TextFile {
    param([string]$Path, [string]$Text)
    [System.IO.File]::WriteAllText($Path, $Text, $script:Utf8NoBom)
}

function Get-BytesSha256 {
    param([byte[]]$Bytes)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $hash = $sha.ComputeHash($Bytes)
    } finally {
        $sha.Dispose()
    }
    return ([System.BitConverter]::ToString($hash) -replace '-', '').ToLowerInvariant()
}

function Get-FileSha256 {
    param([string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Find-Artifact {
    param([string]$Name, [string[]]$Directories)
    foreach ($directory in $Directories) {
        if (-not $directory -or -not (Test-Path -LiteralPath $directory)) { continue }
        $path = Join-Path $directory $Name
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            return (Resolve-Path -LiteralPath $path).Path
        }
    }
    return $null
}

# ---------------------------------------------------------------------------
# Deterministic synthetic assets
#
# Formats are ASCII PPM (P3) and PGM (P2), so the bytes are identical on every
# platform and easy to inspect with a text editor. The same formulas are used by
# scripts/package_test_bundle.sh.
# ---------------------------------------------------------------------------
$script:AssetComment = '# Aurora Studio synthetic test asset - generated deterministically; no third-party or personal data.'

function New-PnmHeader {
    param([string]$Magic, [int]$Width, [int]$Height)
    return "$Magic`n$($script:AssetComment)`n$Width $Height`n255`n"
}

function New-GradientText {
    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append((New-PnmHeader -Magic 'P3' -Width 64 -Height 64))
    for ($y = 0; $y -lt 64; $y++) {
        $row = New-Object System.Collections.Generic.List[string]
        for ($x = 0; $x -lt 64; $x++) {
            $red = ($x * 4).ToString($script:Invariant)
            $green = ($y * 4).ToString($script:Invariant)
            $row.Add("$red $green 128")
        }
        [void]$builder.Append(($row -join ' ')).Append("`n")
    }
    return $builder.ToString()
}

function New-CheckerText {
    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append((New-PnmHeader -Magic 'P2' -Width 64 -Height 64))
    for ($y = 0; $y -lt 64; $y++) {
        $row = New-Object System.Collections.Generic.List[string]
        for ($x = 0; $x -lt 64; $x++) {
            $cell = [int]([math]::Floor($x / 8)) + [int]([math]::Floor($y / 8))
            if (($cell % 2) -eq 0) { $row.Add('255') } else { $row.Add('0') }
        }
        [void]$builder.Append(($row -join ' ')).Append("`n")
    }
    return $builder.ToString()
}

function New-RampText {
    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append((New-PnmHeader -Magic 'P2' -Width 256 -Height 8))
    for ($y = 0; $y -lt 8; $y++) {
        $row = New-Object System.Collections.Generic.List[string]
        for ($x = 0; $x -lt 256; $x++) {
            $row.Add($x.ToString($script:Invariant))
        }
        [void]$builder.Append(($row -join ' ')).Append("`n")
    }
    return $builder.ToString()
}

function New-NoiseText {
    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append((New-PnmHeader -Magic 'P3' -Width 64 -Height 64))
    # 32-bit LCG, kept in [double] because 2695938256 * 1664525 exceeds
    # [int]::MaxValue and PowerShell's uint64 multiplication overflows to a
    # terminating error. Doubles hold the product (< 2^53) exactly.
    [double]$state = 2695938256.0
    for ($y = 0; $y -lt 64; $y++) {
        $row = New-Object System.Collections.Generic.List[string]
        for ($x = 0; $x -lt 64; $x++) {
            $pixel = New-Object System.Collections.Generic.List[string]
            for ($channel = 0; $channel -lt 3; $channel++) {
                $state = [math]::Floor(($state * 1664525 + 1013904223) % 4294967296)
                $value = [int]([math]::Floor($state / 16777216)) -band 255
                $pixel.Add($value.ToString($script:Invariant))
            }
            $row.Add(($pixel -join ' '))
        }
        [void]$builder.Append(($row -join ' ')).Append("`n")
    }
    return $builder.ToString()
}

function Get-AssetText {
    param([string]$Generator)
    switch ($Generator) {
        'gradient' { return (New-GradientText) }
        'checker' { return (New-CheckerText) }
        'ramp' { return (New-RampText) }
        'noise' { return (New-NoiseText) }
        default { throw "unknown synthetic asset generator: $Generator" }
    }
}

$assetSpecs = @(
    [pscustomobject]@{
        Name = 'synthetic-gradient-64x64.ppm'; Format = 'P3 PPM'
        Width = 64; Height = 64; Generator = 'gradient'
        Description = 'RGB ramp: R = 4*x, G = 4*y, B = 128; exercises channel order and orientation.'
    }
    [pscustomobject]@{
        Name = 'synthetic-checker-64x64.pgm'; Format = 'P2 PGM'
        Width = 64; Height = 64; Generator = 'checker'
        Description = '8-pixel checkerboard of 0/255; exercises geometry, masks and clipping.'
    }
    [pscustomobject]@{
        Name = 'synthetic-ramp-256x8.pgm'; Format = 'P2 PGM'
        Width = 256; Height = 8; Generator = 'ramp'
        Description = 'Horizontal 0..255 ramp; exercises tone curves, LUTs and histogram probes.'
    }
    [pscustomobject]@{
        Name = 'synthetic-noise-64x64.ppm'; Format = 'P3 PPM'
        Width = 64; Height = 64; Generator = 'noise'
        Description = 'Deterministic LCG noise (seed 2695938256); exercises denoise/detail stages without a real photo.'
    }
)

# ---------------------------------------------------------------------------
# Privacy notice
#
# The notice is intentionally bilingual. It describes defaults and hard limits,
# not an implementation: this bundle ships no uploader.
# ---------------------------------------------------------------------------
$privacyNotice = @'
# Privacy Notice

This notice applies to the Aurora Studio test bundle identified by `bundleName`
in `bundle-manifest.json`. This is the same text written by the POSIX packaging
script; the requirements are in English so that no encoding layer can alter
them.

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

## 6. Contact

Contact the test owner before enabling any reporting.
'@

# The Chinese summary below is appended at runtime from Unicode escapes, so
# this .ps1 stays 7-bit ASCII (Windows PowerShell 5.1 reads it identically on
# any ANSI code page). The same paragraph is written by package_test_bundle.sh.
function ConvertFrom-CodePoints {
    param([int[]]$CodePoints)
    $builder = New-Object System.Text.StringBuilder
    foreach ($codePoint in $CodePoints) { [void]$builder.Append([char]$codePoint) }
    return $builder.ToString()
}

$privacyNotice += "`n`n## 7. " + (ConvertFrom-CodePoints @(0x4E2D, 0x6587, 0x6458, 0x8981)) + "`n`n"
$privacyNotice += (ConvertFrom-CodePoints @(
    0x9ED8,0x8BA4,0x5173,0x95ED,0x4E0A,0x4F20,0xFF1A,0x672C,0x6D4B,0x8BD5,
    0x5305,0x4E0D,0x542B,0x4E0A,0x4F20,0x5BA2,0x6237,0x7AEF,0xFF0C,0x4E0D,
    0x4F1A,0x81EA,0x52A8,0x4E0A,0x62A5,0x3002,0x82E5,0x672A,0x6765,0x52A0,
    0x5165,0x20,0x52A0,0x5165,0xFF0C
))
$privacyNotice += (ConvertFrom-CodePoints @(
    0x5FC5,0x987B,0x9ED8,0x8BA4,0x5173,0x95ED,0x3001,0x9010,0x6B21,0x660E,
    0x786E,0x9009,0x62E9,0x52A0,0x5165,0xFF0C,0x4EC5,0x53D1,0x9001,0x8131,
    0x654F,0x6280,0x672F,0x6307,0x6807,0x3002
))
$privacyNotice += "`nContact the test owner before enabling any reporting.`n"

# ---------------------------------------------------------------------------
# Resolve the plan (no writes in this section)
# ---------------------------------------------------------------------------
if (-not $Target) { $Target = Get-DefaultTarget }
if ($validTargets -notcontains $Target) {
    throw "-Target must be one of: $($validTargets -join ', ')"
}
$definition = $targetTable[$Target]

if (-not $Version) { $Version = Get-WorkspaceVersion }
if (-not $Version) { throw 'cannot read [workspace.package] version from Cargo.toml; pass -Version' }
if ($Version -notmatch '^[0-9]+(\.[0-9]+){1,3}$') {
    throw "version '$Version' is not a dotted numeric version"
}

$gitInfo = Get-GitInfo -Override $GitSha
$bundleName = "aurora-studio-test-$Target-$Version"

if (-not $OutDir) {
    $OutDir = Join-Path $script:Repo 'target/test-bundles'
} else {
    $OutDir = [System.IO.Path]::GetFullPath($OutDir)
}
$bundleDir = Join-Path $OutDir $bundleName

if ($env:CARGO_TARGET_DIR) {
    $rootCandidate = $env:CARGO_TARGET_DIR
    if (-not [System.IO.Path]::IsPathRooted($rootCandidate)) {
        $rootCandidate = Join-Path $script:Repo $rootCandidate
    }
    $script:TargetRoot = [System.IO.Path]::GetFullPath($rootCandidate)
} else {
    $script:TargetRoot = Join-Path $script:Repo 'target'
}

$searchDirs = New-Object System.Collections.Generic.List[string]
if ($BinDir) {
    if (-not (Test-Path -LiteralPath $BinDir)) { throw "-BinDir not found: $BinDir" }
    $searchDirs.Add((Resolve-Path -LiteralPath $BinDir).Path)
} else {
    $searchDirs.Add((Join-Path $script:TargetRoot (Join-Path $definition.Triple 'release')))
    $searchDirs.Add((Join-Path $script:TargetRoot 'release'))
    $searchDirs.Add((Join-Path $script:Repo 'dist'))
    $searchDirs.Add((Join-Path $script:Repo 'target/dist'))
    $searchDirs.Add((Join-Path $script:Repo 'target/ohos/dist'))
    $searchDirs.Add((Join-Path $script:Repo 'build/android-arm64'))
}

$mainArtifacts = @()
foreach ($name in $definition.MainArtifacts) {
    $source = Find-Artifact -Name $name -Directories @($searchDirs)
    if ($source) {
        $mainArtifacts += [pscustomobject]@{ Name = $name; Source = $source }
    }
}

$optionalSpecs = @(
    [pscustomobject]@{
        Name = 'Hardware Diagnostic'; File = "hardware-diagnostic$($definition.ExeExt)"
        Description = 'Standalone backend/device diagnostic probe for the test machine.'
        Reason = 'no build target exists in this repository yet; slot reserved for the next round'
    }
    [pscustomobject]@{
        Name = 'Benchmark Suite'; File = "benchmark-suite$($definition.ExeExt)"
        Description = 'Repeatable warm/cold timing and quality-comparison harness.'
        Reason = 'no build target exists in this repository yet; slot reserved for the next round'
    }
    [pscustomobject]@{
        Name = 'Report Client'; File = "report-client$($definition.ExeExt)"
        Description = 'Opt-in reporting client; uploads must stay disabled by default.'
        Reason = 'no build target exists in this repository yet; reserved, and no uploader is shipped'
    }
)

$optionalArtifacts = @()
foreach ($spec in $optionalSpecs) {
    $source = Find-Artifact -Name $spec.File -Directories @($searchDirs)
    $optionalArtifacts += [pscustomobject]@{
        Name = $spec.Name; File = $spec.File; Description = $spec.Description
        Reason = $spec.Reason; Source = $source
    }
}

$mainIncluded = $mainArtifacts.Count -gt 0
if (-not $mainIncluded -and -not $AllowMissingBinaries -and -not $DryRun) {
    $hint = "Build the target first (scripts/build_all_platforms.ps1 -Target $Target) or pass -AllowMissingBinaries."
    throw "primary artifact(s) not found ($($definition.MainArtifacts -join ', ')) in: $($searchDirs -join '; '). $hint"
}

$candidateParsed = $null
$candidateCount = 0
$candidateState = 'reserved'
if ($CandidatesSource) {
    if (-not (Test-Path -LiteralPath $CandidatesSource -PathType Leaf)) {
        throw "-CandidatesSource not found: $CandidatesSource"
    }
    try {
        $candidateParsed = Get-Content -LiteralPath $CandidatesSource -Raw | ConvertFrom-Json
    } catch {
        throw "-CandidatesSource is not valid JSON: $($_.Exception.Message)"
    }
    if ($candidateParsed -is [System.Array]) {
        $candidateCount = @($candidateParsed).Count
    } elseif ($candidateParsed.PSObject.Properties.Name -contains 'candidates') {
        $candidateCount = @($candidateParsed.candidates).Count
    } else {
        throw "-CandidatesSource must be a JSON array or an object with a 'candidates' array"
    }
    $candidateState = 'included'
}

# Generate and hash every asset in memory, even for a dry run, so the dry run
# exercises the same deterministic byte path as a real packaging run.
$assetEntries = @()
foreach ($spec in $assetSpecs) {
    $text = Get-AssetText -Generator $spec.Generator
    $bytes = [System.Text.Encoding]::ASCII.GetBytes($text)
    $assetEntries += [pscustomobject]@{
        Spec = $spec
        Text = $text
        Bytes = $bytes
        Sha256 = (Get-BytesSha256 -Bytes $bytes)
    }
}

# ---------------------------------------------------------------------------
# Dry run: print the plan and stop
# ---------------------------------------------------------------------------
if ($DryRun) {
    Write-Host 'Aurora Studio - test bundle plan (dry-run)'
    Write-Host ''
    Write-Host ("  bundle      : {0}" -f $bundleDir)
    Write-Host ("  target      : {0} ({1})" -f $Target, $definition.Triple)
    Write-Host ("  platform    : {0} / {1}" -f $definition.Platform, $definition.Kind)
    Write-Host ("  version     : {0}" -f $Version)
    Write-Host ("  git         : {0} (dirty files: {1})" -f $gitInfo.Sha, $gitInfo.Dirty)
    Write-Host ("  host        : {0} {1}" -f $script:HostOs, $script:HostArch)
    Write-Host ("  search dirs : {0}" -f ($searchDirs -join '; '))
    Write-Host ''
    Write-Host '  bin/'
    if ($mainIncluded) {
        foreach ($artifact in $mainArtifacts) {
            Write-Host ("    {0,-22} INCLUDED  bin/{1}  <- {2}" -f 'Aurora Studio', $artifact.Name, $artifact.Source)
        }
    } else {
        Write-Host ("    {0,-22} RESERVED  expected {1}" -f 'Aurora Studio', (($definition.MainArtifacts | ForEach-Object { "bin/$_" }) -join ', '))
        if (-not $AllowMissingBinaries) {
            Write-Host '      note: a real run fails unless -AllowMissingBinaries is passed.'
        }
    }
    foreach ($artifact in $optionalArtifacts) {
        if ($artifact.Source) {
            Write-Host ("    {0,-22} INCLUDED  bin/{1}  <- {2}" -f $artifact.Name, $artifact.File, $artifact.Source)
        } else {
            Write-Host ("    {0,-22} RESERVED  expected bin/{1}" -f $artifact.Name, $artifact.File)
        }
    }
    Write-Host ''
    Write-Host '  assets/ (generated in memory; SHA256)'
    foreach ($entry in $assetEntries) {
        Write-Host ("    {0,-40} {1,8} bytes  {2}" -f $entry.Spec.Name, $entry.Bytes.Length, $entry.Sha256)
    }
    Write-Host ''
    if ($candidateState -eq 'included') {
        Write-Host ("  candidates/             INCLUDED  {0} candidate record(s) from {1}" -f $candidateCount, $CandidatesSource)
    } else {
        Write-Host '  candidates/             RESERVED  no export supplied; pass -CandidatesSource <json>'
    }
    Write-Host '  autotune/               RESERVED  drop-in slot; no AutoTune implementation is duplicated'
    Write-Host '  PRIVACY-NOTICE.md       would be written (uploads off by default)'
    Write-Host '  bundle-manifest.json    would be written (version, Git SHA, target, SHA256)'
    Write-Host '  SHA256SUMS.txt          would be written'
    Write-Host ''
    Write-Host 'dry-run: no directories, copies, manifests or checksum files were written.'
    exit 0
}

# ---------------------------------------------------------------------------
# Safety check on an existing bundle
# ---------------------------------------------------------------------------
if (Test-Path -LiteralPath $bundleDir) {
    if (-not $Force) {
        throw "bundle already exists: $bundleDir. Pass -Force to replace it."
    }
    $existingManifest = Join-Path $bundleDir 'bundle-manifest.json'
    if (-not (Test-Path -LiteralPath $existingManifest -PathType Leaf)) {
        throw "refusing to replace ${bundleDir}: bundle-manifest.json is missing, so this is not a generated test bundle"
    }
    $existing = $null
    try {
        $existing = Get-Content -LiteralPath $existingManifest -Raw | ConvertFrom-Json
    } catch {
        throw "refusing to replace ${bundleDir}: bundle-manifest.json is not valid JSON"
    }
    if ($existing.PSObject.Properties.Name -notcontains 'schema' -or $existing.schema -ne $script:BundleSchema) {
        throw "refusing to replace ${bundleDir}: schema is not $($script:BundleSchema)"
    }
    Remove-Item -LiteralPath $bundleDir -Recurse -Force
}

# ---------------------------------------------------------------------------
# Create the tree
# ---------------------------------------------------------------------------
$binDirPath = Join-Path $bundleDir 'bin'
$autotuneDirPath = Join-Path $bundleDir 'autotune'
$assetsDirPath = Join-Path $bundleDir 'assets'
$candidatesDirPath = Join-Path $bundleDir 'candidates'
foreach ($directory in @($bundleDir, $binDirPath, $autotuneDirPath, $assetsDirPath, $candidatesDirPath)) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}

# --- bin/ -------------------------------------------------------------------
foreach ($artifact in $mainArtifacts) {
    $destination = Join-Path $binDirPath $artifact.Name
    Copy-Item -LiteralPath $artifact.Source -Destination $destination -Force
}
foreach ($artifact in $optionalArtifacts) {
    if ($artifact.Source) {
        $destination = Join-Path $binDirPath $artifact.File
        Copy-Item -LiteralPath $artifact.Source -Destination $destination -Force
    }
}

$binLines = New-Object System.Collections.Generic.List[string]
$binLines.Add('Aurora Studio test bundle - bin/')
$binLines.Add('')
if ($mainIncluded) {
    foreach ($artifact in $mainArtifacts) {
        $binLines.Add(("  {0,-22} INCLUDED  bin/{1}" -f 'Aurora Studio', $artifact.Name))
    }
} else {
    $binLines.Add(("  {0,-22} RESERVED  expected {1}" -f 'Aurora Studio', (($definition.MainArtifacts | ForEach-Object { "bin/$_" }) -join ', ')))
}
foreach ($artifact in $optionalArtifacts) {
    if ($artifact.Source) {
        $binLines.Add(("  {0,-22} INCLUDED  bin/{1}" -f $artifact.Name, $artifact.File))
    } else {
        $binLines.Add(("  {0,-22} RESERVED  expected bin/{1}" -f $artifact.Name, $artifact.File))
        $binLines.Add(("  {0,-22}           reason: {1}" -f '', $artifact.Reason))
    }
}
$binLines.Add('')
$binLines.Add('Reserved entries are slots only. This packager never creates stub')
$binLines.Add('executables or fake data. Build a component, place the artifact in a')
$binLines.Add('search directory (or pass -BinDir), then rerun packaging.')
$binLines.Add('Machine-readable status: ../bundle-manifest.json')
$binLines.Add('')
Write-TextFile -Path (Join-Path $binDirPath 'README.txt') -Text (($binLines -join "`n") + "`n")

# --- autotune/ --------------------------------------------------------------
$autotuneSlot = [ordered]@{
    schema = 'aurora-studio-autotune-slot/1'
    status = 'reserved'
    implementationIncluded = $false
    reason = 'The AutoTune subsystem is integrated in a later round. This bundle reserves the drop-in slot and does not duplicate its search engine, timing harness or report transport.'
    contract = [ordered]@{
        portraitAggregator = 'aurora_portrait::platform_runtime::all_autotune_candidates'
        engineAggregator = 'aurora_engine::platform_dispatch::engine_autotune_candidates'
        candidateType = 'aurora_portrait::autotune::CandidateSpec'
        verificationLadder = @('UNSUPPORTED', 'UNVERIFIED', 'DESIGNED', 'IMPLEMENTED', 'COMPILED', 'SYNTHETIC_OK', 'DEVICE_OK', 'PARITY_OK', 'PHOTO_OK', 'PRODUCTION_WIRED', 'PERF_OK')
    }
    expectedDropIn = @('engine.json', 'candidates.json', 'receipts/')
    notProvided = @('AutoTune search engine', 'timing harness', 'upload or report transport')
}
Write-TextFile -Path (Join-Path $autotuneDirPath 'autotune-slot.json') -Text (($autotuneSlot | ConvertTo-Json -Depth 6) + "`n")

$autotuneReadme = @'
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
'@
Write-TextFile -Path (Join-Path $autotuneDirPath 'README.md') -Text ($autotuneReadme + "`n")

# --- assets/ ----------------------------------------------------------------
foreach ($entry in $assetEntries) {
    Write-TextFile -Path (Join-Path $assetsDirPath $entry.Spec.Name) -Text $entry.Text
}

$assetManifest = [ordered]@{
    schema = 'aurora-studio-synthetic-assets/1'
    generatedBy = 'scripts/package_test_bundle.ps1'
    deterministic = $true
    generator = [ordered]@{
        method = 'closed-form gradients/checker/ramp plus a 32-bit LCG (state = state * 1664525 + 1013904223 mod 2^32)'
        seed = 2695938256
        format = 'ASCII Netpbm (P3 PPM / P2 PGM) so bytes are identical on every platform'
    }
    clearance = [ordered]@{
        origin = 'generated by this packaging script'
        thirdPartyContent = $false
        personalData = $false
        userPhotosOrRaw = $false
        note = 'These synthetic files add no third-party licence terms. The repository-wide licensing decision (D-1) still applies to Aurora Studio itself.'
    }
    files = @($assetEntries | ForEach-Object {
        [ordered]@{
            path = $_.Spec.Name
            format = $_.Spec.Format
            width = $_.Spec.Width
            height = $_.Spec.Height
            bytes = $_.Bytes.Length
            sha256 = $_.Sha256
            description = $_.Spec.Description
        }
    })
}
Write-TextFile -Path (Join-Path $assetsDirPath 'assets-manifest.json') -Text (($assetManifest | ConvertTo-Json -Depth 8) + "`n")

$assetsReadme = @'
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
'@
Write-TextFile -Path (Join-Path $assetsDirPath 'README.md') -Text ($assetsReadme + "`n")

# --- candidates/ ------------------------------------------------------------
$candidatesReadme = @'
# AutoTune candidate registry (export slot)

The candidate list is an *export* of the Rust registry, not a second hand-written
catalog. The packager never synthesizes candidate records.

Export source (read-only references):

- `aurora_portrait::platform_runtime::all_autotune_candidates`
- `aurora_engine::platform_dispatch::engine_autotune_candidates`
- record type: `aurora_portrait::autotune::CandidateSpec`

Accepted JSON shape: either a top-level array of candidate objects, or an
object with a `candidates` array. Supply it with:

    package_test_bundle.ps1 -Target <target> -CandidatesSource <export.json>

If no export is supplied, `autotune-candidates.pending.json` records the
reserved state and `bundle-manifest.json` marks this section `reserved`. The
bundle does not pretend an empty registry is a complete one.
'@
Write-TextFile -Path (Join-Path $candidatesDirPath 'README.md') -Text ($candidatesReadme + "`n")

$candidateManifestPath = ''
if ($candidateState -eq 'included') {
    $candidateManifestPath = 'candidates/autotune-candidates.json'
    Copy-Item -LiteralPath $CandidatesSource -Destination (Join-Path $bundleDir $candidateManifestPath) -Force
} else {
    $candidateManifestPath = 'candidates/autotune-candidates.pending.json'
    $pending = [ordered]@{
        schema = 'aurora-studio-candidate-export/1'
        status = 'reserved'
        candidateCount = 0
        candidates = @()
        source = [ordered]@{
            portraitAggregator = 'aurora_portrait::platform_runtime::all_autotune_candidates'
            engineAggregator = 'aurora_engine::platform_dispatch::engine_autotune_candidates'
            candidateType = 'aurora_portrait::autotune::CandidateSpec'
        }
        note = 'No candidate export was supplied. The packager does not synthesize candidate data or reimplement AutoTune. Export the registry and pass -CandidatesSource <file>.'
    }
    Write-TextFile -Path (Join-Path $bundleDir $candidateManifestPath) -Text (($pending | ConvertTo-Json -Depth 6) + "`n")
}

# --- privacy notice ---------------------------------------------------------
Write-TextFile -Path (Join-Path $bundleDir 'PRIVACY-NOTICE.md') -Text ($privacyNotice + "`n")

# ---------------------------------------------------------------------------
# Component table and manifest
# ---------------------------------------------------------------------------
$components = New-Object System.Collections.Generic.List[object]
$components.Add([ordered]@{
    name = 'Aurora Studio'
    role = 'primary'
    status = $(if ($mainIncluded) { 'included' } else { 'reserved' })
    required = $true
    files = @($mainArtifacts | ForEach-Object { "bin/$($_.Name)" })
    expectedFiles = @($definition.MainArtifacts | ForEach-Object { "bin/$_" })
    description = $(if ($definition.Kind -eq 'desktop') { 'Aurora Studio desktop application.' } else { 'Aurora Portrait mobile core (static library and/or JNI shared object).' })
    reason = $(if ($mainIncluded) { '' } else { 'primary artifact not built or not found in the search directories' })
})
foreach ($artifact in $optionalArtifacts) {
    $included = $null -ne $artifact.Source
    $components.Add([ordered]@{
        name = $artifact.Name
        role = 'reserved-slot'
        status = $(if ($included) { 'included' } else { 'reserved' })
        required = $false
        files = $(if ($included) { @("bin/$($artifact.File)") } else { @() })
        expectedFiles = @("bin/$($artifact.File)")
        description = $artifact.Description
        reason = $(if ($included) { '' } else { $artifact.Reason })
    })
}

$createdAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')

$rootFull = (Resolve-Path -LiteralPath $bundleDir).Path
$prefix = $rootFull
if (-not $prefix.EndsWith([string][System.IO.Path]::DirectorySeparatorChar)) {
    $prefix += [System.IO.Path]::DirectorySeparatorChar
}
$payloadFiles = @(
    Get-ChildItem -LiteralPath $bundleDir -Recurse -File |
        Where-Object { $_.Name -ne 'bundle-manifest.json' -and $_.Name -ne 'SHA256SUMS.txt' } |
        Sort-Object FullName |
        ForEach-Object {
            [ordered]@{
                path = $_.FullName.Substring($prefix.Length).Replace('\', '/')
                bytes = $_.Length
                sha256 = (Get-FileSha256 -Path $_.FullName)
            }
        }
)

$manifest = [ordered]@{
    schema = $script:BundleSchema
    product = 'Aurora Studio'
    bundleName = $bundleName
    version = $Version
    gitSha = $gitInfo.Sha
    gitShaShort = $gitInfo.Short
    gitDirtyFiles = $gitInfo.Dirty
    target = $Target
    targetTriple = $definition.Triple
    platform = $definition.Platform
    kind = $definition.Kind
    createdAt = $createdAt
    createdBy = 'scripts/package_test_bundle.ps1'
    checksumAlgorithm = 'SHA256'
    sections = [ordered]@{
        bin = 'bin/README.txt'
        autotune = 'autotune/autotune-slot.json'
        assets = 'assets/assets-manifest.json'
        candidates = $candidateManifestPath
    }
    privacy = [ordered]@{
        notice = 'PRIVACY-NOTICE.md'
        defaultUpload = $false
        reportingOptIn = 'explicit per run'
        metrics = 'sanitized technical metrics only'
        collectsUserMedia = $false
        collectsRawFiles = $false
        collectsFaceOrBiometricData = $false
        collectsUserPaths = $false
    }
    candidates = [ordered]@{
        status = $candidateState
        count = $candidateCount
        file = $candidateManifestPath
    }
    components = @($components)
    files = $payloadFiles
    notes = @(
        'No binary was launched while packaging; presence is not runtime or device evidence.'
        'Reserved components are slots: no stub executable or fabricated data is shipped.'
        'AutoTune and candidate files are integration slots; packaging does not reimplement them.'
        'Assets are synthetic ASCII Netpbm files generated deterministically by this script.'
        'Manifest paths are relative; no host username, home directory or absolute path is recorded.'
        'Uploads are off by default; see PRIVACY-NOTICE.md.'
    )
}

Write-TextFile -Path (Join-Path $bundleDir 'bundle-manifest.json') -Text (($manifest | ConvertTo-Json -Depth 12) + "`n")

# SHA256SUMS.txt covers every file including bundle-manifest.json.
$sumLines = @(
    Get-ChildItem -LiteralPath $bundleDir -Recurse -File |
        Where-Object { $_.Name -ne 'SHA256SUMS.txt' } |
        Sort-Object FullName |
        ForEach-Object {
            $relative = $_.FullName.Substring($prefix.Length).Replace('\', '/')
            "{0}  {1}" -f (Get-FileSha256 -Path $_.FullName), $relative
        }
)
Write-TextFile -Path (Join-Path $bundleDir 'SHA256SUMS.txt') -Text (($sumLines -join "`n") + "`n")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
$fileCount = @(Get-ChildItem -LiteralPath $bundleDir -Recurse -File).Count
Write-Host 'Aurora Studio - test bundle ready'
Write-Host ("  bundle      : {0}" -f $bundleDir)
Write-Host ("  target      : {0} ({1})" -f $Target, $definition.Triple)
Write-Host ("  version     : {0}" -f $Version)
Write-Host ("  git         : {0} (dirty files: {1})" -f $gitInfo.Sha, $gitInfo.Dirty)
Write-Host ("  files       : {0} (SHA256SUMS.txt covers the manifest too)" -f $fileCount)
Write-Host ("  candidates  : {0} ({1} record(s))" -f $candidateState, $candidateCount)
Write-Host '  autotune    : reserved slot'
if ($mainIncluded) {
    Write-Host ("  primary     : {0}" -f (($mainArtifacts | ForEach-Object { "bin/$($_.Name)" }) -join ', '))
} else {
    Write-Host '  primary     : RESERVED (no binary found; -AllowMissingBinaries was used)'
}
foreach ($artifact in $optionalArtifacts) {
    $state = if ($artifact.Source) { 'included' } else { 'reserved' }
    Write-Host ("  {0,-12}: {1}" -f $artifact.Name, $state)
}
Write-Host ''
Write-Host ("manifest : {0}" -f (Join-Path $bundleDir 'bundle-manifest.json'))
Write-Host ("checksums: {0}" -f (Join-Path $bundleDir 'SHA256SUMS.txt'))
Write-Host ("privacy  : {0}" -f (Join-Path $bundleDir 'PRIVACY-NOTICE.md'))
Write-Host 'No binary was launched and no upload was performed by this script.'
