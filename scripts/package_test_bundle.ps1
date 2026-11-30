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
      dot-aape/             A reserved drop-in slot for Dot AAPE data. Supply a
                            JSON export with -DotAapeSource; otherwise the slot
                            records the reserved state and the contract version.
                            The packager never invents an AAPE envelope.
      bin/tools/            Real diagnostic binaries found in the search
                            directories. A tool that was not built is reported
                            missing; this script never writes a stub.
      test-checklists/      Four checklists (thermal, low-memory, long-run,
                            cancellation) as JSON. Every item names the C ABI
                            entry point it drives and the expected observation;
                            executed is false because packaging runs nothing.
      device-support.json   Per-platform device facts (min API, ABI, system
                            library, thermal signal) and the device / correctness
                            / performance entry points with the ABI symbols each
                            must reach. Recorded, not verified.
      hardware-platforms.json  Other hardware platforms (AMD HIP/ROCm, Intel
                            Level Zero/OpenVINO, Android Vulkan/QNN, iOS/iPadOS,
                            HarmonyOS) with an explicit BLOCKED or UNVERIFIED
                            state and the fields needed to resume testing once
                            the hardware exists. Nothing is claimed as run.
      hardware-platforms.md A short human-readable restore-to-test guide built
                            from the same data.
      bundle-manifest.json  Version, Git SHA, target, component statuses, the
                            SHA256 of every payload file, the packaging
                            toolchain, the AAPE backend vocabulary, the SHA256
                            of every checked-in kernel source, the legal model
                            allowlist, runtime dependencies, diagnostic tools,
                            device entry points, other-hardware platform states,
                            test checklists, test assets, the privacy summary and
                            the Dot AAPE slot state.
      PRIVACY-NOTICE.md     Uploads off by default; sanitized technical metrics
                            only; never photos, RAW, faces or paths.
      SHA256SUMS.txt        Covers the manifest itself as well.

    -DryRun resolves everything and prints the plan, but writes nothing: no
    directories, no copies, no manifest. Asset bytes are still generated in
    memory and hashed so the dry run exercises the same code path.

.PARAMETER Target
    windows-x64, windows-arm64, macos-arm64, linux-x64, linux-arm64,
    android-arm64, ios, ipados or harmonyos. Defaults to the host platform.
    ios and ipados share the aarch64-apple-ios static library; the target name
    only labels the device family the bundle is for.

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

.PARAMETER DotAapeSource
    Optional JSON export of Dot AAPE data (envelopes or a producer receipt).
    Copied into dot-aape/ as-is. Without it, dot-aape/ records the reserved
    state; no envelope is synthesized.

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

    [string]$DotAapeSource = '',

    [switch]$DryRun,

    [switch]$Force,

    [switch]$AllowMissingBinaries
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# The script body and every user-visible string are 7-bit ASCII, so Windows
# PowerShell 5.1 reads this file identically under any ANSI code page. The
# Chinese paragraph in PRIVACY-NOTICE.md is built at run time from Unicode code
# points. Write-TextFile writes every generated file as UTF-8 without BOM.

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
    # iPadOS consumes the same aarch64-apple-ios static library; the tablet
    # device family is an app-bundle property, not a Rust target. The target
    # exists so a tablet bundle can be labelled and checked explicitly.
    'ipados' = [pscustomobject]@{
        Triple = 'aarch64-apple-ios'; Platform = 'ipados'; Kind = 'mobile'; ExeExt = ''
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
# Manifest data collectors
#
# Every collector reads only repository state that is already on disk. A value
# that cannot be determined is recorded as 'unknown', never as a plausible
# guess. Nothing here launches a binary.
# ---------------------------------------------------------------------------

function Get-ToolchainFacts {
    $rustcVersion = ''
    $rustcHost = ''
    $rustc = Find-Executable 'rustc'
    if ($rustc) {
        $output = Invoke-Capture $rustc @('--version', '--verbose')
        if ($output) {
            foreach ($line in ($output -split "`r?`n")) {
                if ($line -match '^rustc\s+(\S+)') { $rustcVersion = $Matches[1] }
                if ($line -match '^host:\s*(\S+)') { $rustcHost = $Matches[1] }
            }
        }
    }
    $cargoVersion = ''
    $cargo = Find-Executable 'cargo'
    if ($cargo) {
        $cargoVersion = Invoke-Capture $cargo @('--version')
        if ($cargoVersion) { $cargoVersion = ($cargoVersion -split "`r?`n")[0] }
    }
    $msvc = ''
    if ($script:HostOs -eq 'windows') {
        $vswhere = $null
        if (${env:ProgramFiles(x86)}) {
            $candidate = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
            if (Test-Path -LiteralPath $candidate) { $vswhere = $candidate }
        }
        if ($vswhere) {
            $install = Invoke-Capture $vswhere @('-latest', '-products', '*', '-property', 'installationPath')
            if ($install) {
                $install = ($install -split "`r?`n")[0].Trim()
                if (Test-Path -LiteralPath $install) {
                    $hit = Get-ChildItem -Path (Join-Path $install 'VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe') -ErrorAction SilentlyContinue |
                        Sort-Object FullName -Descending | Select-Object -First 1
                    if ($hit) {
                        $versionMatch = [regex]::Match($hit.FullName, 'MSVC[\\/]([0-9]+\.[0-9]+\.[0-9]+)[\\/]')
                        if ($versionMatch.Success) {
                            $msvc = 'MSVC ' + $versionMatch.Groups[1].Value
                        } else {
                            $msvc = 'MSVC cl.exe present (version not captured)'
                        }
                    }
                }
            }
        }
        if (-not $msvc) {
            $cl = Find-Executable 'cl.exe'
            if ($cl) { $msvc = 'MSVC cl.exe on PATH (version not captured)' }
        }
    }
    $xcode = ''
    if ($script:HostOs -eq 'macos') {
        $xcrun = Find-Executable 'xcrun'
        if ($xcrun) {
            $xcode = Invoke-Capture $xcrun @('--version')
            if (-not $xcode) { $xcode = 'xcrun present; version not captured' }
        }
    }
    return [ordered]@{
        rustc = $(if ($rustcVersion) { $rustcVersion } else { 'unknown' })
        rustcHostTriple = $(if ($rustcHost) { $rustcHost } else { 'unknown' })
        cargo = $(if ($cargoVersion) { $cargoVersion } else { 'unknown' })
        msvc = $(if ($msvc) { $msvc } else { 'not used on this host' })
        xcode = $(if ($xcode) { $xcode } else { 'not used on this host' })
        packagingHost = ('{0} {1}' -f $script:HostOs, $script:HostArch)
    }
}

# The AAPE backend vocabulary from crates/perf-contracts (serde snake_case).
# Recorded as declared vocabulary with per-platform availability facts; a
# backend listed here is not evidence that it was exercised on this machine.
$script:BackendIds = @('cpu', 'cuda', 'metal', 'vulkan', 'dx12', 'hip', 'sycl', 'opencl', 'npu', 'unknown')

function Get-BackendFacts {
    param($Definition)

    $primary = 'cpu'
    switch ($Definition.Platform) {
        'windows' { $primary = 'dx12' }
        'macos' { $primary = 'metal' }
        'android' { $primary = 'vulkan' }
        'harmonyos' { $primary = 'vulkan' }
        'ios' { $primary = 'metal' }
        'ipados' { $primary = 'metal' }
        'linux' { $primary = 'vulkan' }
    }

    # Map each checked-in kernel folder to the BackendId it serves.
    $folderBackends = [ordered]@{
        'cuda' = 'cuda'
        'metal' = 'metal'
        'wgsl' = 'vulkan'
        'vulkan' = 'vulkan'
        'hip' = 'hip'
        'intel' = 'sycl'
        'hlsl' = 'dx12'
    }
    $found = New-Object System.Collections.Generic.List[string]
    foreach ($root in @('crates/engine/native', 'crates/portrait/native')) {
        foreach ($folder in $folderBackends.Keys) {
            if (Test-Path -LiteralPath (Join-Path $script:Repo ($root + '/' + $folder))) {
                $backend = $folderBackends[$folder]
                if (-not $found.Contains($backend)) { $found.Add($backend) }
            }
        }
    }

    $items = New-Object System.Collections.Generic.List[object]
    foreach ($id in $script:BackendIds) {
        $items.Add([ordered]@{
            id = $id
            kernelSourcesPresent = $found.Contains($id)
            exercisedWhilePackaging = $false
        })
    }

    return [ordered]@{
        vocabularySource = 'aurora-performance-contracts BackendId (crates/perf-contracts/src/lib.rs)'
        primaryForTarget = $primary
        items = $items.ToArray()
        note = 'kernelSourcesPresent records that checked-in kernel sources exist for the backend; it does not mean the backend loaded, matched a reference or met a performance target. Packaging launches no binary.'
    }
}

function Get-KernelHashes {
    # SHA256 of every checked-in kernel source, grouped by backend. These are
    # the sources compiled into or loaded by the binary; the hash proves which
    # kernel text this bundle corresponds to, not that any of it ran.
    # Order: (relative path, extension) sorted ordinally, so both packaging
    # scripts emit the same sequence.
    $groups = @(
        [pscustomobject]@{ Backend = 'cuda'; Dirs = @('crates/engine/native/cuda', 'crates/portrait/native/cuda'); Extensions = @('.ptx') }
        [pscustomobject]@{ Backend = 'metal'; Dirs = @('crates/engine/native/metal', 'crates/portrait/native/metal'); Extensions = @('.metal') }
        [pscustomobject]@{ Backend = 'vulkan'; Dirs = @('crates/engine/native/wgsl', 'crates/portrait/native/wgsl', 'crates/portrait/native/vulkan'); Extensions = @('.wgsl', '.comp') }
        [pscustomobject]@{ Backend = 'hip'; Dirs = @('crates/engine/native/hip', 'crates/portrait/native/hip'); Extensions = @('.hip') }
        [pscustomobject]@{ Backend = 'sycl'; Dirs = @('crates/engine/native/intel', 'crates/portrait/native/intel'); Extensions = @('.cl') }
        [pscustomobject]@{ Backend = 'dx12'; Dirs = @('crates/portrait/native/hlsl'); Extensions = @('.hlsl') }
    )

    $entries = New-Object System.Collections.Generic.List[object]
    foreach ($group in $groups) {
        $files = New-Object System.Collections.Generic.List[object]
        foreach ($dir in $group.Dirs) {
            $full = Join-Path $script:Repo $dir
            if (-not (Test-Path -LiteralPath $full)) { continue }
            foreach ($extension in $group.Extensions) {
                $hits = Get-ChildItem -LiteralPath $full -File -Filter ('*' + $extension) -ErrorAction SilentlyContinue
                foreach ($file in $hits) {
                    $files.Add([pscustomobject]@{ Path = ('{0}/{1}' -f $dir, $file.Name); Full = $file.FullName; Length = $file.Length })
                }
            }
        }
        $byPath = @{}
        foreach ($file in $files) { $byPath[$file.Path] = $file }
        $ordered = [string[]]@($byPath.Keys)
        [System.Array]::Sort($ordered, [System.StringComparer]::Ordinal)
        foreach ($pathKey in $ordered) {
            $file = $byPath[$pathKey]
            $entries.Add([ordered]@{
                backend = $group.Backend
                path = $file.Path
                bytes = $file.Length
                sha256 = (Get-FileSha256 -Path $file.Full)
            })
        }
    }
    return $entries.ToArray()
}

function Get-AllowlistedModelNames {
    # Only the model_candidates mapping block and the fp16_sibling fallbacks
    # name real models. Reading those two blocks keeps test literals such as
    # "not-a-model.onnx" and measured-timing tables out of the allowlist.
    $source = Join-Path $script:Repo 'crates/engine/src/aimask/mod.rs'
    $names = New-Object System.Collections.Generic.List[string]
    if (-not (Test-Path -LiteralPath $source)) { return $names.ToArray() }

    $inMapping = $false
    $inFp16 = $false
    foreach ($line in (Get-Content -LiteralPath $source)) {
        if ($line -match 'fn\s+model_candidates') { $inMapping = $true }
        if ($line -match 'fn\s+fp16_sibling') { $inFp16 = $true }
        if ($inMapping -or $inFp16) {
            foreach ($matchFound in [regex]::Matches($line, '"([A-Za-z0-9_.\-]+\.onnx)"')) {
                $name = $matchFound.Groups[1].Value
                if (-not $names.Contains($name)) { $names.Add($name) }
            }
        }
        if ($inMapping -and $line -match '^\s*_\s*=>\s*"AIModels/Common"') { $inMapping = $false }
        if ($inFp16 -and $line -match '^\}') { $inFp16 = $false }
    }
    return $names.ToArray()
}

function Get-ModelAllowlistFacts {
    # The legal model allowlist. The runtime consumes Capture One's own ONNX
    # models from a licensed local installation; the model files themselves are
    # third-party/private and are NOT part of this bundle. Recording their names
    # here is a compatibility declaration, not a distribution.
    $names = Get-AllowlistedModelNames
    return [ordered]@{
        source = 'crates/engine/src/aimask/mod.rs (model_candidates and fp16_sibling blocks)'
        provider = 'ONNX Runtime (loaded at run time from the local Capture One installation)'
        shippedInBundle = $false
        distributionNote = 'Model weights are third-party Capture One assets. They are never packaged, downloaded or embedded; the allowlist names the files the runtime may load from a licensed local installation.'
        allowlist = $names
        expectedLocation = 'AIModels/Common/ subfolders of the local Capture One installation (see the mapping table in the source file)'
    }
}

function Get-RuntimeDependencyFacts {
    param($Definition)

    $dependencies = New-Object System.Collections.Generic.List[object]
    if ($Definition.Platform -eq 'windows') {
        $dependencies.Add([ordered]@{
            name = 'onnxruntime'; role = 'AI inference runtime'
            source = 'operator-supplied; loaded at run time from runtime/onnxruntime/ or the Capture One installation'
            shippedInBundle = $false
        })
        $dependencies.Add([ordered]@{
            name = 'libraw-25.dll'; role = 'RAW decoding (plus its MSYS2 mingw64 runtime DLLs)'
            source = 'operator-supplied; built by scripts/build-libraw-windows.ps1 into vendor/libraw'
            shippedInBundle = $false
        })
        $dependencies.Add([ordered]@{
            name = 'd3d12.dll / dxgi.dll / d3dcompiler_47.dll'; role = 'Direct3D 12 compute'
            source = 'ships with Windows 10/11'
            shippedInBundle = $false
        })
        $dependencies.Add([ordered]@{
            name = 'OpenCL.dll'; role = 'optional OpenCL probe'
            source = 'ships with the GPU driver'
            shippedInBundle = $false
        })
    } elseif ($Definition.Platform -eq 'macos' -or $Definition.Platform -eq 'ios' -or $Definition.Platform -eq 'ipados') {
        $dependencies.Add([ordered]@{
            name = 'libonnxruntime*.dylib'; role = 'AI inference runtime'
            source = 'operator-supplied; discovered via the libonnxruntime search list'
            shippedInBundle = $false
        })
        $dependencies.Add([ordered]@{
            name = 'Metal / Metal Performance Shaders'; role = 'GPU compute'
            source = 'ships with macOS / iOS / iPadOS'
            shippedInBundle = $false
        })
    } elseif ($Definition.Platform -eq 'android') {
        $dependencies.Add([ordered]@{
            name = 'libEGL.so / libGLESv3.so / Vulkan loader'; role = 'GPU compute'
            source = 'ships with Android'
            shippedInBundle = $false
        })
    } elseif ($Definition.Platform -eq 'harmonyos') {
        $dependencies.Add([ordered]@{
            name = 'Vulkan loader / NNRt'; role = 'GPU compute and neural runtime'
            source = 'ships with HarmonyOS NEXT'
            shippedInBundle = $false
        })
    } elseif ($Definition.Platform -eq 'linux') {
        $dependencies.Add([ordered]@{
            name = 'libonnxruntime.so'; role = 'AI inference runtime'
            source = 'operator-supplied'
            shippedInBundle = $false
        })
        $dependencies.Add([ordered]@{
            name = 'Vulkan loader (libvulkan.so.1)'; role = 'GPU compute'
            source = 'ships with the GPU driver'
            shippedInBundle = $false
        })
    }
    $dependencies.Add([ordered]@{
        name = 'Microsoft Visual C++ Redistributable'; role = 'MSVC C/C++ runtime'
        source = $(if ($Definition.Platform -eq 'windows') { 'required on the test machine' } else { 'not applicable' })
        shippedInBundle = $false
    })
    if ($Definition.Platform -eq 'android') {
        $dependencies.Add([ordered]@{
            name = 'libc++_static.a (NDK)'; role = 'C++ runtime the JNI bridge is linked against'
            source = 'linked statically at build time by scripts/build_all_platforms.ps1 (-DANDROID_STL=c++_static); nothing to install on the device'
            shippedInBundle = $false
        })
    }

    return [ordered]@{
        note = 'No runtime dependency is bundled. The names below are load-time expectations of the built binary, recorded so a tester can prepare the machine.'
        dependencies = $dependencies.ToArray()
    }
}

function Get-DiagnosticToolFacts {
    param($Definition, [string[]]$Directories)

    $tools = @(
        [pscustomobject]@{
            Name = 'aurora-hardware-registry'; Description = 'Performance-report collector; serves the read-only Dot AutoTune export.'
            Role = 'registry'
        }
        [pscustomobject]@{
            Name = 'aurora_device_check'; Description = 'Non-interactive backend/inference device probe.'
            Role = 'probe'
        }
        [pscustomobject]@{
            Name = 'aimask_probe'; Description = 'ONNX segmentation model availability and session probe.'
            Role = 'probe'
        }
        [pscustomobject]@{
            Name = 'demosaic_probe'; Description = 'RAW demosaic stage probe.'
            Role = 'probe'
        }
        [pscustomobject]@{
            Name = 'eye_probe'; Description = 'Closed-eye detection probe.'
            Role = 'probe'
        }
    )
    $exeExtension = $Definition.ExeExt
    $results = New-Object System.Collections.Generic.List[object]
    foreach ($tool in $tools) {
        $fileName = $tool.Name + $exeExtension
        $source = Find-Artifact -Name $fileName -Directories $Directories
        $results.Add([ordered]@{
            name = $tool.Name
            expectedFile = ('bin/tools/{0}' -f $fileName)
            status = $(if ($source) { 'included' } else { 'missing' })
            description = $tool.Description
            reason = $(if ($source) { '' } else { ('{0} was not found in the search directories; build it with cargo (crates/engine binaries) and pass --bin-dir to include it' -f $fileName) })
        })
    }
    return $results.ToArray()
}

function Get-AapeContractFacts {
    # Dot AAPE contract facts read from crates/perf-contracts. The crate is the
    # single source of truth; the packager never hard-codes a second version.
    $libPath = Join-Path $script:Repo 'crates/perf-contracts/src/lib.rs'
    $version = 'unknown'
    $present = Test-Path -LiteralPath $libPath
    if ($present) {
        $text = Get-Content -LiteralPath $libPath -Raw
        $match = [regex]::Match($text, 'CONTRACT_VERSION\s*:\s*&str\s*=\s*"([^"]+)"')
        if ($match.Success) { $version = $match.Groups[1].Value }
    }
    return [pscustomobject]@{
        Present = $present
        Version = $version
    }
}

# ---------------------------------------------------------------------------
# Device / correctness / performance entry points (G06, J02)
#
# Each entry point is a named component with the executable or harness that
# drives it and the C ABI symbols it must reach. The packager does not build,
# run or stub any of them: a harness that is absent is a reserved slot with a
# reason, exactly like the other components.
#
# The ABI symbol lists come from the checked-in FFI header when present, so the
# manifest names what the artifact must export instead of a hand-kept copy.
# ---------------------------------------------------------------------------
function Get-FfiHeaderSymbols {
    $relative = 'crates/portrait/native/include/aurora_portrait_ffi.h'
    $headerPath = Join-Path $script:Repo $relative
    $symbols = New-Object System.Collections.Generic.List[string]
    if (-not (Test-Path -LiteralPath $headerPath)) {
        return [pscustomobject]@{ Present = $false; Path = $relative; Symbols = @() }
    }
    $text = Get-Content -LiteralPath $headerPath -Raw
    foreach ($matchFound in [regex]::Matches($text, 'aurora_[a-z0-9_]+\s*\(')) {
        $name = ($matchFound.Value -replace '\s*\($', '')
        if (-not $symbols.Contains($name)) { $symbols.Add($name) }
    }
    return [pscustomobject]@{
        Present = $true
        Path = $relative
        Symbols = $symbols.ToArray()
    }
}

function Get-DeviceTestComponents {
    param($Definition, [string[]]$Directories)

    $ffi = Get-FfiHeaderSymbols

    # The mobile ABI is one C surface on iOS/iPadOS, Android and HarmonyOS, so
    # the required symbol set is shared; the harness that drives it is not.
    $requiredSymbols = @(
        'aurora_session_create', 'aurora_session_destroy',
        'aurora_portrait_declare_backend', 'aurora_portrait_select_backend',
        'aurora_process_rgba8', 'aurora_last_receipt', 'aurora_budget_snapshot',
        'aurora_cancel_token_create', 'aurora_cancel_token_cancel',
        'aurora_notify_thermal_state', 'aurora_notify_memory_pressure',
        'aurora_capabilities_json', 'aurora_status_name'
    )
    if ($ffi.Present) {
        # Keep only symbols the header actually declares; a required symbol the
        # header no longer declares is a real mismatch, not something to hide.
        $declared = @($ffi.Symbols)
        $requiredSymbols = @($requiredSymbols | Where-Object { $declared -contains $_ })
    }

    $harnessName = switch ($Definition.Platform) {
        'android' { 'aurora-device-check-android' }
        'ios' { 'aurora-device-check-ios' }
        'ipados' { 'aurora-device-check-ipados' }
        'harmonyos' { 'aurora-device-check-ohos' }
        default { 'aurora-device-check' }
    }
    $harnessKind = switch ($Definition.Platform) {
        'android' { 'JNI instrumented test (androidTest) driving libaurora_portrait_ffi.so' }
        'ios' { 'XCTest bundle linking libaurora_portrait.a through the SwiftPM bridge' }
        'ipados' { 'XCTest bundle linking libaurora_portrait.a through the SwiftPM bridge' }
        'harmonyos' { 'OHOS NAPI test page driving libaurora_portrait_ohos.so' }
        default { 'native executable linking the engine library' }
    }
    $harnessFile = '{0}{1}' -f $harnessName, $Definition.ExeExt
    $harnessPath = Find-Artifact -Name $harnessFile -Directories @($Directories)
    $harnessStatus = $(if ($harnessPath) { 'included' } else { 'reserved' })
    $expectedFile = 'bin/tools/' + $harnessFile

    return @(
        [pscustomobject]@{
            Id = 'device-detection'; Name = 'Device Detection'
            Description = 'Non-interactive backend/device probe: declares the real accelerator set and prints the dispatch plan. It must not infer hardware from the OS name.'
            Entry = $harnessName; EntryKind = $harnessKind; ExpectedFile = $expectedFile
            RequiredSymbols = @('aurora_portrait_declare_backend', 'aurora_portrait_select_backend', 'aurora_capabilities_json')
            Status = $harnessStatus; Source = $harnessPath
            Reason = $(if ($harnessPath) { '' } else { 'the device-detection harness has no build target in this repository yet; the ABI symbols it must reach are listed so the next round can implement it' })
        }
        [pscustomobject]@{
            Id = 'correctness'; Name = 'Correctness Suite'
            Description = 'Synthetic-pattern correctness: the four assets/ images through the fused pixel path, byte-exact against the CPU reference, plus Strict-mode refusal and cancellation semantics.'
            Entry = $harnessName; EntryKind = $harnessKind; ExpectedFile = $expectedFile
            RequiredSymbols = $requiredSymbols
            Status = $harnessStatus; Source = $harnessPath
            Reason = $(if ($harnessPath) { '' } else { 'the correctness harness has no build target in this repository yet; the asset set and ABI symbols it must exercise are recorded' })
        }
        [pscustomobject]@{
            Id = 'performance'; Name = 'Performance Suite'
            Description = 'Warm/cold timing with P50/P95, resolution tiers and quality parity; reports the backend that actually ran, never a plan.'
            Entry = ('{0} --mode performance' -f $harnessName); EntryKind = $harnessKind; ExpectedFile = $expectedFile
            RequiredSymbols = @('aurora_process_rgba8', 'aurora_last_receipt', 'aurora_budget_snapshot')
            Status = $harnessStatus; Source = $harnessPath
            Reason = $(if ($harnessPath) { '' } else { 'the performance harness has no build target in this repository yet; it must report P50/P95 and the executed backend, so a placeholder would be worse than an empty slot' })
        }
    )
}

function Get-TestChecklists {
    # The four test checklists G06/J02 asks for. Each item names what is
    # observed, the ABI entry point that drives it and the pass condition. The
    # packager writes them as data; it does not claim any item was run.
    $thermal = @(
        [ordered]@{ id = 'thermal-nominal'; driver = 'aurora_notify_thermal_state(Nominal)'; expect = 'dispatch_budget_percent = 100; accelerator backends allowed' }
        [ordered]@{ id = 'thermal-fair'; driver = 'aurora_notify_thermal_state(Fair)'; expect = 'budget = 80%; at most 2 in-flight dispatches' }
        [ordered]@{ id = 'thermal-serious'; driver = 'aurora_notify_thermal_state(Serious)'; expect = 'budget = 50%; GPU backends rejected (RejectedThermal); NPU still allowed' }
        [ordered]@{ id = 'thermal-critical'; driver = 'aurora_notify_thermal_state(Critical)'; expect = 'budget = 25%; every accelerator rejected; CPU reference keeps working' }
        [ordered]@{ id = 'thermal-recovery'; driver = 'aurora_notify_thermal_state(Nominal) after Critical'; expect = 'budget returns to 100%; the previous plan is not reused as evidence' }
        [ordered]@{ id = 'thermal-invalid'; driver = 'aurora_notify_thermal_state(99)'; expect = 'returns AURORA_STATUS_INVALID_ARGUMENT; state unchanged' }
    )
    $memory = @(
        [ordered]@{ id = 'memory-normal'; driver = 'aurora_notify_memory_pressure(Normal)'; expect = 'VRAM 100%, staging 100%' }
        [ordered]@{ id = 'memory-warning'; driver = 'aurora_notify_memory_pressure(Warning)'; expect = 'VRAM 35%, staging 25%, budget 60%' }
        [ordered]@{ id = 'memory-critical'; driver = 'aurora_notify_memory_pressure(Critical)'; expect = 'VRAM 10%, staging 5%, budget 25%; accelerators rejected (RejectedMemory)' }
        [ordered]@{ id = 'memory-tiled-fallback'; driver = 'aurora_process_rgba8 under Warning'; expect = 'receipt.tiled_fallback = 1; pixels still byte-exact against the CPU reference' }
        [ordered]@{ id = 'memory-combined'; driver = 'Fair + Warning'; expect = 'budget = 48% (80% * 60%), one in-flight dispatch' }
        [ordered]@{ id = 'memory-invalid'; driver = 'aurora_notify_memory_pressure(7)'; expect = 'returns AURORA_STATUS_INVALID_ARGUMENT; state unchanged' }
    )
    $soak = @(
        [ordered]@{ id = 'soak-session-churn'; driver = 'create/destroy sessions and cancel tokens in a loop'; expect = 'no handle leak (aurora_session_destroy of a stale handle returns InvalidHandle), no panic across the FFI' }
        [ordered]@{ id = 'soak-steady-render'; driver = 'repeat aurora_process_rgba8 at a fixed resolution for the soak window'; expect = 'RSS and VRAM plateau; no monotonic growth in receipt.memory_passes' }
        [ordered]@{ id = 'soak-thermal-cycle'; driver = 'cycle thermal states Nominal..Critical while rendering'; expect = 'each transition applies the documented budget; no torn frames' }
        [ordered]@{ id = 'soak-pressure-cycle'; driver = 'cycle memory pressure Normal..Critical while rendering'; expect = 'tiled fallback engages and releases; output stays byte-exact' }
        [ordered]@{ id = 'soak-long-run'; driver = 'run for the configured long-run duration'; expect = 'no crash, no watchdog kill, device temperature reported by the OS not inferred' }
    )
    $cancel = @(
        [ordered]@{ id = 'cancel-before-dispatch'; driver = 'aurora_cancel_token_cancel then aurora_process_rgba8 with cancel_token'; expect = 'AURORA_STATUS_CANCELLED; destination buffer is not written' }
        [ordered]@{ id = 'cancel-idempotent'; driver = 'aurora_cancel_token_cancel twice'; expect = 'both calls return AURORA_STATUS_OK' }
        [ordered]@{ id = 'cancel-unknown-token'; driver = 'aurora_cancel_token_is_cancelled(u64::MAX)'; expect = 'AURORA_STATUS_INVALID_HANDLE; no pixels touched' }
        [ordered]@{ id = 'cancel-token-destroy'; driver = 'aurora_cancel_token_destroy twice'; expect = 'first OK, second INVALID_HANDLE' }
        [ordered]@{ id = 'cancel-mid-flight'; driver = 'cancel a token while a dispatch is in flight'; expect = 'the in-flight frame may finish; no later frame uses the cancelled token; pending keeps only the newest value' }
        [ordered]@{ id = 'cancel-strict-mode'; driver = 'cancel under ExecutionMode::Strict'; expect = 'cancellation is not reported as StrictRejected; status is CANCELLED' }
    )
    return [ordered]@{
        thermal = $thermal
        lowMemory = $memory
        longRun = $soak
        cancellation = $cancel
    }
}

# ---------------------------------------------------------------------------
# Other hardware platforms (F05)
#
# The dual-machine round only has a Windows RTX 4070 Ti and a macOS Apple M2.
# Every other accelerator/platform is recorded with an explicit state instead of
# being implied by an OS name. A platform without hardware on hand is BLOCKED;
# a platform whose code compiles but has never run on that hardware is
# UNVERIFIED. Neither is ever written as passing. Each entry carries the fields
# a tester needs to resume the platform once the hardware exists.
# ---------------------------------------------------------------------------
$script:HardwarePlatformIds = @(
    'amd-hip-rocm', 'intel-level-zero', 'intel-openvino', 'android-vulkan',
    'android-qnn', 'ios', 'ipados', 'harmonyos'
)

function Get-HardwarePlatformFacts {
    param($Definition)

    # Common resume fields. They describe how to lift a BLOCKED/UNVERIFIED
    # platform, not what was observed; nothing here is claimed as run.
    $resumeFields = [ordered]@{
        requiredHardware = ''
        requiredSdk = ''
        buildEntry = ''
        restoreSteps = @()
        evidenceToCollect = @()
        blockingReason = ''
    }

    $platforms = New-Object System.Collections.Generic.List[object]
    $add = {
        param(
            [string]$Id, [string]$DisplayName, [string]$Backend,
            [string]$Status, [string]$Reason, [string]$Hardware, [string]$Sdk,
            [string]$BuildEntry, [string[]]$RestoreSteps, [string[]]$Evidence,
            [string]$HostRequirement
        )
        $platforms.Add([ordered]@{
            id = $Id
            displayName = $DisplayName
            backend = $Backend
            status = $Status
            statusBasis = 'This round has no hardware for this platform; the state is recorded, not observed.'
            blockingReason = $Reason
            resume = [ordered]@{
                requiredHardware = $Hardware
                requiredSdk = $Sdk
                hostRequirement = $HostRequirement
                buildEntry = $BuildEntry
                restoreSteps = @($RestoreSteps)
                evidenceToCollect = @($Evidence)
            }
            claimedInThisBundle = $false
        })
    }

    & $add 'amd-hip-rocm' 'AMD HIP / ROCm' 'hip' 'BLOCKED' `
        'No AMD GPU and no ROCm/HIP runtime on either profiling machine.' `
        'AMD Radeon (RDNA2/RDNA3) GPU with a ROCm-supported Windows or Linux driver' `
        'ROCm/HIP SDK with hipcc and the matching runtime' `
        'scripts/build_hip_kernels.ps1 / scripts/build_hip_kernels.sh (kernel sources only)' `
        @('Install ROCm/HIP and confirm hipcc --version reports the target GPU arch.',
          'Build crates/engine/native/hip and crates/portrait/native/hip with build_hip_kernels.',
          'Run the device-detection harness and confirm hip is declared, not inferred.',
          'Run the correctness suite against the CPU reference, then the performance gate.') `
        @('device-detection receipt showing backend=hip', 'correctness byte-exact vs CPU reference', 'warm P50/P95/P99 with request counters') `
        'Linux host (preferred) or Windows with the HIP SDK'

    & $add 'intel-level-zero' 'Intel Level Zero' 'sycl' 'BLOCKED' `
        'No Intel Arc GPU and no oneAPI Level Zero loader on either profiling machine.' `
        'Intel Arc / Data Center GPU with a Level Zero driver' `
        'oneAPI DPC++/Level Zero SDK (ze_loader, ze_intel_gpu)' `
        'scripts/build_intel_sycl.ps1 (SYCL kernel sources only)' `
        @('Install the Intel GPU driver and oneAPI Level Zero runtime, then confirm zeinfo/ze_loader is loadable.',
          'Build the intel kernel sources with build_intel_sycl.',
          'Declare sycl through the device-detection harness, then confirm the loader selects the Arc device.',
          'Run correctness against the CPU reference, then the performance gate.') `
        @('device-detection receipt showing backend=sycl', 'correctness byte-exact vs CPU reference', 'warm P50/P95/P99 with request counters') `
        'Windows or Linux host with an Intel Arc GPU'

    & $add 'intel-openvino' 'Intel OpenVINO' 'npu' 'BLOCKED' `
        'No Intel NPU (Core Ultra / Meteor Lake+) and no OpenVINO runtime on either profiling machine.' `
        'Intel Core Ultra (Meteor Lake or newer) with an NPU, or an Intel GPU OpenVINO target' `
        'OpenVINO runtime with the NPU or GPU plugin' `
        'No dedicated build script in this repository; ONNX Runtime is the current inference path.' `
        @('Install OpenVINO and confirm the NPU or GPU plugin enumerates.',
          'Map the ONNX model set onto the OpenVINO plugin and record the device string.',
          'Declare npu through the device-detection harness only when the plugin actually executes.',
          'Record inference receipts distinguishing CPU/GPU/NPU execution.') `
        @('device-detection receipt showing backend=npu', 'inference receipt with the executed device', 'correctness vs the CPU reference') `
        'Windows or Linux host with an Intel NPU/GPU and OpenVINO'

    & $add 'android-vulkan' 'Android Vulkan' 'vulkan' 'UNVERIFIED' `
        'The Vulkan compute path compiles, but no Android device with a Vulkan driver has run it.' `
        'Android device with a Vulkan 1.1+ driver (Adreno/Mali/Immortalis)' `
        'Android NDK for the build; the Vulkan loader ships with the device' `
        'scripts/build_all_platforms.ps1 -Target android-arm64 (compiles libaurora_portrait_ffi.so)' `
        @('Connect an Android device with a Vulkan driver, then confirm vulkaninfo reports the device.',
          'Install the built libaurora_portrait_ffi.so through the JNI bridge.',
          'Run the device-detection harness, then confirm vulkan is declared and a pipeline is created.',
          'Run correctness against the CPU reference, then the performance gate with counters.') `
        @('device-detection receipt showing backend=vulkan', 'correctness byte-exact vs CPU reference', 'warm P50/P95/P99 with request counters') `
        'Any host for the build; the device must be attached for the run'

    & $add 'android-qnn' 'Qualcomm QNN / QAIRT' 'npu' 'BLOCKED' `
        'No Qualcomm Snapdragon device and no QNN SDK on either profiling machine.' `
        'Qualcomm Snapdragon device with an HTP/NPU' `
        'Qualcomm QNN / QAIRT SDK and a device-matched HTP library' `
        'scripts/build_all_platforms.ps1 -Target android-arm64 (JNI bridge only)' `
        @('Install the QNN SDK and stage the matching HTP libraries for the device.',
          'Load and validate the quantized model through QNN, then record the quantization check.',
          'Declare npu through the device-detection harness only when the HTP context executes.',
          'Record inference receipts distinguishing CPU/GPU/NPU execution.') `
        @('device-detection receipt showing backend=npu', 'QNN inference receipt with quantization result', 'correctness vs the CPU reference') `
        'Any host for the build; a Snapdragon device is required for the run'

    & $add 'ios' 'iOS' 'metal' 'UNVERIFIED' `
        'The Metal compute path compiles for aarch64-apple-ios, but no iPhone has run it.' `
        'iPhone with an A-series/M-series chip on iOS 16+' `
        'Xcode with the iphoneos SDK; a signing identity for device install' `
        'scripts/build_all_platforms.ps1 -Target ios (macOS host)' `
        @('Build libaurora_portrait.a with the iphoneos SDK and link it through the SwiftPM bridge.',
          'Install the XCTest bundle on a real iPhone, then confirm Metal device enumeration.',
          'Run the device-detection harness, then confirm metal is declared, not assumed from the OS.',
          'Run correctness against the CPU reference, then the performance gate with counters.') `
        @('device-detection receipt showing backend=metal', 'correctness byte-exact vs CPU reference', 'warm P50/P95/P99 with request counters') `
        'macOS host with Xcode; an iPhone is required for the run'

    & $add 'ipados' 'iPadOS' 'metal' 'UNVERIFIED' `
        'Shares the aarch64-apple-ios library; no iPad has run it.' `
        'iPad with an M-series or A-series chip on iPadOS 16+' `
        'Xcode with the iphoneos SDK; a signing identity for device install' `
        'scripts/build_all_platforms.ps1 -Target ipados (macOS host)' `
        @('Build libaurora_portrait.a and link it through the SwiftPM bridge into a tablet app bundle.',
          'Install the XCTest bundle on a real iPad, then confirm Metal device enumeration.',
          'Run the device-detection harness, then confirm metal is declared and the tablet family is selected.',
          'Run correctness against the CPU reference, then the performance gate with counters.') `
        @('device-detection receipt showing backend=metal', 'correctness byte-exact vs CPU reference', 'warm P50/P95/P99 with request counters') `
        'macOS host with Xcode; an iPad is required for the run'

    & $add 'harmonyos' 'HarmonyOS' 'vulkan' 'UNVERIFIED' `
        'The OHOS Vulkan path compiles through scripts/build_ohos_native.ps1, but no HarmonyOS device has run it.' `
        'HarmonyOS NEXT device with a Vulkan driver' `
        'OHOS Native SDK (node_api.h) for the build; the Vulkan loader ships with the device' `
        'scripts/build_ohos_native.ps1 (delegated by build_all_platforms.ps1 -Target harmonyos)' `
        @('Build libaurora_portrait_ohos.so with the OHOS Native SDK.',
          'Install the NAPI test page on a real HarmonyOS NEXT device.',
          'Run the device-detection harness, then confirm vulkan is declared and the shader ABI is accepted.',
          'Run correctness against the CPU reference, then the performance gate with counters.') `
        @('device-detection receipt showing backend=vulkan', 'correctness byte-exact vs CPU reference', 'warm P50/P95/P99 with request counters') `
        'Windows/macOS/Linux host with the OHOS SDK; a HarmonyOS device is required for the run'

    return [ordered]@{
        note = 'Only windows-x64 (RTX 4070 Ti) and macos-arm64 (Apple M2) have hardware in this round. Every other platform is recorded as BLOCKED (no hardware) or UNVERIFIED (compiles, never ran on that hardware). A state here is never a pass.'
        hardwareOnHand = @('windows-x64 (NVIDIA RTX 4070 Ti)', 'macos-arm64 (Apple M2)')
        platforms = $platforms.ToArray()
    }
}

function Get-DeviceSupportFacts {
    param($Definition)
    # What the built artifact needs on a real device, per platform. Recorded so
    # a tester knows what to prepare; nothing here is verified by packaging.
    switch ($Definition.Platform) {
        'android' {
            return [ordered]@{
                minApiLevel = '31 (ADPF + 16 KB page support); dlopen-based ADPF keeps older APIs loading'
                abi = 'arm64-v8a'
                systemLibrary = 'libaurora_portrait_ffi.so loaded with System.loadLibrary("aurora_portrait_ffi")'
                thermalSignal = 'AThermal status/headroom read from libandroid.so; ADPF session via dlopen'
                notes = 'The JNI bridge is linked with the NDK c++_static runtime; no vendor NPU/GPU library is vendored.'
            }
        }
        'ios' {
            return [ordered]@{
                minApiLevel = 'iOS 16 (Package.swift platforms)'
                abi = 'arm64 device; simulator needs its own aarch64-apple-ios-sim build'
                systemLibrary = 'libaurora_portrait.a linked into the app through the SwiftPM bridge'
                thermalSignal = 'ProcessInfo.thermalState / NSProcessInfo memory pressure reported by the host'
                notes = 'PhotoKit access is read-only; Core ML compute-unit choice does not claim ANE execution.'
            }
        }
        'ipados' {
            return [ordered]@{
                minApiLevel = 'iPadOS 16 (same Package.swift platforms entry as iOS)'
                abi = 'arm64 device; the tablet device family is selected by the app bundle'
                systemLibrary = 'libaurora_portrait.a linked into the app through the SwiftPM bridge'
                thermalSignal = 'ProcessInfo.thermalState / NSProcessInfo memory pressure reported by the host'
                notes = 'Shares the aarch64-apple-ios static library with iOS; no separate compilation.'
            }
        }
        'harmonyos' {
            return [ordered]@{
                minApiLevel = 'HarmonyOS NEXT with the OHOS Native SDK (NAPI)'
                abi = 'arm64 (aarch64-linux-ohos)'
                systemLibrary = 'libaurora_portrait_ohos.so loaded through NAPI'
                thermalSignal = 'thermal and memory notifications supplied by the OHOS host; no Android/QNN symbol is linked'
                notes = 'scripts/build_ohos_native.ps1 owns the ABI/ELF probes; it never runs on a device.'
            }
        }
        default {
            return [ordered]@{
                minApiLevel = 'not applicable'
                abi = $Definition.Triple
                systemLibrary = 'not applicable'
                thermalSignal = 'not applicable'
                notes = 'Desktop target; use the desktop diagnostic tools instead.'
            }
        }
    }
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

'@

# The Chinese summary below is stored as "~XXXX" code-point escapes and expanded
# at runtime, so this .ps1 stays 7-bit ASCII (Windows PowerShell 5.1 decodes the
# file with the active ANSI code page, so raw CJK bytes would be mangled).
# package_test_bundle.sh writes the identical paragraph from its UTF-8 heredoc.
function ConvertFrom-TildeEscapes {
    param([string]$Text)
    $builder = New-Object System.Text.StringBuilder
    $index = 0
    while ($index -lt $Text.Length) {
        $char = $Text[$index]
        if ($char -eq '~' -and ($index + 4) -lt $Text.Length) {
            $codePoint = 0
            $parsed = [int]::TryParse(
                $Text.Substring($index + 1, 4),
                [System.Globalization.NumberStyles]::HexNumber,
                [System.Globalization.CultureInfo]::InvariantCulture,
                [ref]$codePoint)
            if ($parsed) {
                [void]$builder.Append([char]$codePoint)
                $index += 5
                continue
            }
        }
        [void]$builder.Append($char)
        $index++
    }
    return $builder.ToString()
}

$privacyNotice += "`n## 6. " + (ConvertFrom-TildeEscapes '~4E2D~6587~6458~8981') + "`n`n"
$privacyNotice += ConvertFrom-TildeEscapes (@(
    '~9ED8~8BA4~5173~95ED~4E0A~4F20~FF1A~672C~6D4B~8BD5~5305~4E0D~542B~4E0A~4F20~5BA2~6237~7AEF~FF0C~4E0D~4F1A~81EA~52A8~4E0A~62A5~3002~82E5~672A~6765~52A0~5165 Report Client~FF0C'
    '~5FC5~987B~9ED8~8BA4~5173~95ED~3001~9010~6B21~660E~786E~9009~62E9~52A0~5165~FF0C~4E14~4EC5~53D1~9001~8131~654F~6280~672F~6307~6807~FF08~7CFB~7EDF/~67B6~6784/~540E~7AEF~7C7B~522B~3001'
    'P50/P95 ~8017~65F6~3001~5206~8FA8~7387~6863~4F4D~3001~529F~80FD~5F00~5173~3001~5D29~6E83~6A21~5757~540D~4E0E~504F~79FB~FF09~3002~7EDD~4E0D~91C7~96C6~7528~6237~7167~7247~3001'
    'RAW ~539F~56FE~3001~4EFB~4F55~50CF~7D20~5185~5BB9~3001~4EBA~8138~6216~751F~7269~7279~5F81~3001~6587~4EF6~8DEF~5F84~4E0E~6587~4EF6~540D~3001~7528~6237~540D~4E0E~4E3B~673A~540D~3001'
    '~8BBE~5907~5E8F~5217~53F7~3001EXIF/GPS~3001Capture One ~4F1A~8BDD~4E0E catalog~3001~51ED~636E~4E0E token~3001~526A~8D34~677F~3001'
    '~952E~76D8~8F93~5165~6216~5C4F~5E55~622A~56FE~3002`assets/` ~4E2D~7684~56FE~6848~5747~4E3A~811A~672C~786E~5B9A~6027~751F~6210~7684~5408~6210~7D20~6750~3002'
    '~6821~9A8C `SHA256SUMS.txt` ~540E~518D~8FD0~884C~3002'
) -join "`n")
$privacyNotice += "`n`n## 7. Contact`n`nContact the test owner before enabling any reporting."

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
    $searchDirs.Add((Join-Path $script:Repo (Join-Path 'target/platforms' $Target)))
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

$toolchainFacts = Get-ToolchainFacts
$contractFacts = Get-AapeContractFacts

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

$diagnosticTools = @(Get-DiagnosticToolFacts -Definition $definition -Directories @($searchDirs))
$diagnosticPaths = @{}
$toolFilesIncluded = 0
foreach ($tool in $diagnosticTools) {
    if ($tool.status -eq 'included') {
        $toolFilesIncluded++
        $foundPath = Find-Artifact -Name (Split-Path -Leaf $tool.expectedFile) -Directories @($searchDirs)
        if ($foundPath) { $diagnosticPaths[$tool.name] = $foundPath }
    }
}

# G06/J02: device/correctness/performance entry points and the four test
# checklists. Both are data: nothing here is executed while packaging.
$deviceComponents = @(Get-DeviceTestComponents -Definition $definition -Directories @($searchDirs))
$devicePaths = @{}
foreach ($component in $deviceComponents) {
    if ($component.Source) { $devicePaths[$component.Id] = $component.Source }
}
$deviceIncluded = @($deviceComponents | Where-Object { $_.Status -eq 'included' }).Count
$ffiSymbols = Get-FfiHeaderSymbols
$testChecklists = Get-TestChecklists
$deviceSupport = Get-DeviceSupportFacts -Definition $definition
$hardwarePlatforms = Get-HardwarePlatformFacts -Definition $definition
$hardwareBlocked = @($hardwarePlatforms.platforms | Where-Object { $_.status -eq 'BLOCKED' }).Count
$hardwareUnverified = @($hardwarePlatforms.platforms | Where-Object { $_.status -eq 'UNVERIFIED' }).Count

$dotAapeState = 'reserved'
$dotAapeCount = 0
$dotAapeFile = 'dot-aape/dot-aape.pending.json'
$dotAapeParsedOk = $true
if ($DotAapeSource) {
    if (-not (Test-Path -LiteralPath $DotAapeSource -PathType Leaf)) {
        throw "-DotAapeSource not found: $DotAapeSource"
    }
    try {
        $null = Get-Content -LiteralPath $DotAapeSource -Raw | ConvertFrom-Json
    } catch {
        $dotAapeParsedOk = $false
        throw "-DotAapeSource is not valid JSON: $($_.Exception.Message)"
    }
    $dotAapeState = 'included'
    $dotAapeFile = 'dot-aape/dot-aape.json'
    $dotAapeCount = 1
}

$candidateParsed = $null
$candidateCount = 0
$candidateCountKnown = $true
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
        # A non-array value such as 5, null, "x" or a JSON object is not an empty
        # registry, and '@(...).Count' would happily report any of them as 1. The
        # count is unknown in that case: report null rather than invent a number.
        $candidateValue = $candidateParsed.candidates
        if ($candidateValue -is [System.Array]) {
            $candidateCount = @($candidateValue).Count
        } else {
            $candidateCountKnown = $false
            Write-Warning 'the candidate export has no candidates array: the record count is reported as unknown'
        }
    } else {
        throw "-CandidatesSource must be a JSON array or an object with a 'candidates' array"
    }
    $candidateState = 'included'
}
$candidateCountLabel = if ($candidateCountKnown) { "$candidateCount record(s)" } else { 'record count unknown' }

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
        Write-Host ("  candidates/             INCLUDED  {0} from {1}" -f $candidateCountLabel, $CandidatesSource)
    } else {
        Write-Host '  candidates/             RESERVED  no export supplied; pass -CandidatesSource <json>'
    }
    Write-Host '  autotune/               RESERVED  drop-in slot; no AutoTune implementation is duplicated'
    if ($dotAapeState -eq 'included') {
        Write-Host ("  dot-aape/               INCLUDED  {0} ({1})" -f $DotAapeSource, $contractFacts.Version)
    } else {
        Write-Host ("  dot-aape/               RESERVED  no Dot export supplied; contract version {0}" -f $contractFacts.Version)
    }
    Write-Host '  bin/tools/'
    foreach ($tool in $diagnosticTools) {
        if ($tool.status -eq 'included') {
            Write-Host ("    {0,-30} INCLUDED  {1}" -f $tool.name, $tool.expectedFile)
        } else {
            Write-Host ("    {0,-30} MISSING    {1}" -f $tool.name, $tool.expectedFile)
        }
    }
    Write-Host ''
    Write-Host '  device entry points (G06/J02)'
    foreach ($component in $deviceComponents) {
        $state = if ($component.Status -eq 'included') { 'INCLUDED' } else { 'RESERVED' }
        Write-Host ("    {0,-20} {1,-9} {2}" -f $component.Id, $state, $component.Entry)
    }
    if ($ffiSymbols.Present) {
        Write-Host ("    {0,-20} {1,-9} {2} symbol(s) declared" -f 'ffi header', 'PRESENT', $ffiSymbols.Symbols.Count)
    } else {
        Write-Host ("    {0,-20} {1,-9} {2}" -f 'ffi header', 'MISSING', $ffiSymbols.Path)
    }
    Write-Host '  test checklists/'
    foreach ($name in @('thermal', 'lowMemory', 'longRun', 'cancellation')) {
        Write-Host ("    {0,-20} {1} item(s)  test-checklists/{2}.json" -f $name, $testChecklists[$name].Count, $name)
    }
    Write-Host '  device-support.json     would be written (min API, ABI, thermal signal)'
    Write-Host ("  hardware-platforms.json would be written ({0} BLOCKED, {1} UNVERIFIED, none claimed as run)" -f $hardwareBlocked, $hardwareUnverified)
    foreach ($platform in $hardwarePlatforms.platforms) {
        Write-Host ("    {0,-18} {1,-10} {2}" -f $platform.id, $platform.status, $platform.blockingReason)
    }
    Write-Host '  hardware-platforms.md   would be written (restore-to-test guide)'
    Write-Host '  PRIVACY-NOTICE.md       would be written (uploads off by default)'
    Write-Host '  bundle-manifest.json    would be written (version, Git SHA, toolchain, backends,'
    Write-Host '                          kernel hashes, model allowlist, runtime deps, diagnostics,'
    Write-Host '                          device entry points, test checklists, Dot AAPE slot, target, SHA256)'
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
$toolsDirPath = Join-Path $bundleDir (Join-Path 'bin' 'tools')
$autotuneDirPath = Join-Path $bundleDir 'autotune'
$dotAapeDirPath = Join-Path $bundleDir 'dot-aape'
$assetsDirPath = Join-Path $bundleDir 'assets'
$candidatesDirPath = Join-Path $bundleDir 'candidates'
$checklistsDirPath = Join-Path $bundleDir 'test-checklists'
foreach ($directory in @($bundleDir, $binDirPath, $toolsDirPath, $autotuneDirPath, $dotAapeDirPath, $assetsDirPath, $candidatesDirPath, $checklistsDirPath)) {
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

foreach ($tool in $diagnosticTools) {
    if ($tool.status -eq 'included' -and $diagnosticPaths.ContainsKey($tool.name)) {
        $destination = Join-Path $toolsDirPath (Split-Path -Leaf $tool.expectedFile)
        Copy-Item -LiteralPath $diagnosticPaths[$tool.name] -Destination $destination -Force
    }
}
# Device harnesses, when a real one was found. Never a stub.
foreach ($component in $deviceComponents) {
    if ($component.Status -eq 'included' -and $devicePaths.ContainsKey($component.Id)) {
        $leaf = Split-Path -Leaf $component.ExpectedFile
        $destination = Join-Path $toolsDirPath $leaf
        if (-not (Test-Path -LiteralPath $destination)) {
            Copy-Item -LiteralPath $devicePaths[$component.Id] -Destination $destination -Force
        }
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
$binLines.Add('Diagnostic tools (bin/tools/):')
foreach ($tool in $diagnosticTools) {
    if ($tool.status -eq 'included') {
        $binLines.Add(("  {0,-30} INCLUDED  {1}" -f $tool.name, $tool.expectedFile))
    } else {
        $binLines.Add(("  {0,-30} MISSING   {1}" -f $tool.name, $tool.expectedFile))
        $binLines.Add(("  {0,-30}           reason: {1}" -f '', $tool.reason))
    }
}
$binLines.Add('')
$binLines.Add('Device entry points (G06/J02) - device detection / correctness / performance:')
foreach ($component in $deviceComponents) {
    if ($component.Status -eq 'included') {
        $binLines.Add(("  {0,-20} INCLUDED  {1}" -f $component.Id, $component.ExpectedFile))
    } else {
        $binLines.Add(("  {0,-20} RESERVED  expected {1}" -f $component.Id, $component.ExpectedFile))
        $binLines.Add(("  {0,-20}           reason: {1}" -f '', $component.Reason))
    }
}
$binLines.Add('')
$binLines.Add('Reserved entries are slots only. This packager never creates stub')
$binLines.Add('executables or fake data. Build a component, place the artifact in a')
$binLines.Add('search directory (or pass a bin-dir option), then rerun packaging.')
$binLines.Add('Test checklists (thermal, low-memory, long-run, cancellation) live in')
$binLines.Add('../test-checklists/ and name the ABI entry point each item drives.')
$binLines.Add('Machine-readable status: ../bundle-manifest.json')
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
object with a `candidates` array. Supply it with the packaging script's
candidates-source option (`-CandidatesSource` in PowerShell, `--candidates-source`
in the POSIX shell):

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
        note = 'No candidate export was supplied. The packager does not synthesize candidate data or reimplement AutoTune. Export the registry and pass it with the candidates-source option.'
    }
    Write-TextFile -Path (Join-Path $bundleDir $candidateManifestPath) -Text (($pending | ConvertTo-Json -Depth 6) + "`n")
}

# --- privacy notice ---------------------------------------------------------
Write-TextFile -Path (Join-Path $bundleDir 'PRIVACY-NOTICE.md') -Text ($privacyNotice + "`n")

# --- dot-aape/ ---------------------------------------------------------------
if ($dotAapeState -eq 'included') {
    Copy-Item -LiteralPath $DotAapeSource -Destination (Join-Path $bundleDir $dotAapeFile) -Force
} else {
    $pending = [ordered]@{
        schema = 'aurora-studio-dot-aape-slot/1'
        status = 'reserved'
        contractCrate = 'aurora-performance-contracts'
        contractVersion = $contractFacts.Version
        contractSource = 'crates/perf-contracts/src/lib.rs'
        envelopes = @(
            'HardwareCapabilities', 'RuntimePressureSnapshot', 'ResourceBudgetSnapshot',
            'WorkloadDescriptor', 'ExecutionPolicy', 'DispatchReceipt'
        )
        consumers = @('aurora_engine::resource_governor', 'aurora_portrait::platform_runtime', 'Dot AutoTune')
        expectedDropIn = @('hardware-capabilities.json', 'runtime-pressure.json', 'resource-budget.json', 'workload.json', 'execution-policy.json', 'dispatch-receipts/')
        note = 'No Dot AAPE export was supplied. The packager does not synthesize envelopes, measurements or receipts; a missing file means no producer has run for this target.'
    }
    Write-TextFile -Path (Join-Path $bundleDir $dotAapeFile) -Text (($pending | ConvertTo-Json -Depth 6) + "`n")
}

# --- test-checklists/ (G06/J02) ---------------------------------------------
# Four checklists as data. Every item is a scenario the tester drives through
# the C ABI; none is marked run, and the packager cannot mark one passed.
$checklistTitles = [ordered]@{
    thermal = 'Thermal management'
    lowMemory = 'Low-memory pressure'
    longRun = 'Long-running soak'
    cancellation = 'Cancellation'
}
$checklistNotes = [ordered]@{
    thermal = 'Drive aurora_notify_thermal_state through Nominal/Fair/Serious/Critical and read aurora_budget_snapshot + aurora_portrait_last_dispatch_info. A plan is not execution: read the receipt for the backend that actually ran.'
    lowMemory = 'Drive aurora_notify_memory_pressure and verify the VRAM/staging budget and tiled fallback. Pixels must stay byte-exact against the CPU reference at every pressure level.'
    longRun = 'Repeat sessions and renders for the soak window. Watch for handle leaks, monotonic memory growth and OS-reported thermal throttling; do not infer temperature.'
    cancellation = 'Exercise the cancel-token ABI before, during and after a dispatch, including Strict mode. A cancelled dispatch must not write the destination buffer.'
}
foreach ($name in @('thermal', 'lowMemory', 'longRun', 'cancellation')) {
    $checklist = [ordered]@{
        schema = 'aurora-studio-test-checklist/1'
        name = $name
        title = $checklistTitles[$name]
        target = $Target
        targetTriple = $definition.Triple
        platform = $definition.Platform
        items = $testChecklists[$name]
        executed = $false
        note = $checklistNotes[$name]
    }
    Write-TextFile -Path (Join-Path $checklistsDirPath ($name + '.json')) -Text (($checklist | ConvertTo-Json -Depth 8) + "`n")
}
$checklistsReadme = @'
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
'@
Write-TextFile -Path (Join-Path $checklistsDirPath 'README.md') -Text ($checklistsReadme + "`n")

# --- device-support.json ----------------------------------------------------
$deviceSupportDoc = [ordered]@{
    schema = 'aurora-studio-device-support/1'
    target = $Target
    targetTriple = $definition.Triple
    platform = $definition.Platform
    kind = $definition.Kind
    support = $deviceSupport
    ffiHeader = [ordered]@{
        present = $ffiSymbols.Present
        path = $ffiSymbols.Path
        symbolCount = $ffiSymbols.Symbols.Count
        symbols = @($ffiSymbols.Symbols)
    }
    entryPoints = @($deviceComponents | ForEach-Object {
        [ordered]@{
            id = $_.Id
            name = $_.Name
            entry = $_.Entry
            entryKind = $_.EntryKind
            expectedFile = $_.ExpectedFile
            requiredSymbols = @($_.RequiredSymbols)
            status = $_.Status
            reason = $_.Reason
        }
    })
    note = 'What the built artifact needs on a real device. Recorded so a tester can prepare the machine; packaging verifies none of it.'
}
Write-TextFile -Path (Join-Path $bundleDir 'device-support.json') -Text (($deviceSupportDoc | ConvertTo-Json -Depth 8) + "`n")

# --- hardware-platforms.json (F05) -----------------------------------------
# Other hardware platforms, honestly labelled. Nothing here is a run result.
$hardwareDoc = [ordered]@{
    schema = 'aurora-studio-hardware-platforms/1'
    target = $Target
    targetTriple = $definition.Triple
    generatedBy = 'scripts/package_test_bundle.ps1'
    note = $hardwarePlatforms.note
    hardwareOnHand = @($hardwarePlatforms.hardwareOnHand)
    statusVocabulary = [ordered]@{
        BLOCKED = 'No hardware or runtime for this platform exists on the profiling machines. The platform cannot be tested until the required hardware is supplied.'
        UNVERIFIED = 'The platform compiles, but no run on that hardware has produced evidence. Compilation is not device evidence.'
        DEVICE_OK = 'A real device run produced a receipt. Never written by the packager.'
    }
    platforms = @($hardwarePlatforms.platforms)
}
Write-TextFile -Path (Join-Path $bundleDir 'hardware-platforms.json') -Text (($hardwareDoc | ConvertTo-Json -Depth 10) + "`n")

$hardwareReadmeLines = New-Object System.Collections.Generic.List[string]
$hardwareReadmeLines.Add('# Other hardware platforms (F05)')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('This bundle is assembled on one of two machines: Windows + RTX 4070 Ti, or')
$hardwareReadmeLines.Add('macOS + Apple M2. Every other platform below is recorded with an explicit')
$hardwareReadmeLines.Add('state. The packager never writes a passing state.')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('| Platform | Backend | Status | Resume when hardware exists |')
$hardwareReadmeLines.Add('|---|---|---|---|')
foreach ($platform in $hardwarePlatforms.platforms) {
    $hardwareReadmeLines.Add(('| {0} | {1} | {2} | {3} |' -f $platform.displayName, $platform.backend, $platform.status, $platform.resume.requiredHardware))
}
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('## Restore-to-test guide fields')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('Each platform in `hardware-platforms.json` carries a `resume` object:')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('- `requiredHardware` - the device or GPU that must be present;')
$hardwareReadmeLines.Add('- `requiredSdk` - the SDK/runtime to install;')
$hardwareReadmeLines.Add('- `hostRequirement` - the host OS/architecture the build needs;')
$hardwareReadmeLines.Add('- `buildEntry` - the checked-in build script for the platform;')
$hardwareReadmeLines.Add('- `restoreSteps` - the ordered steps to bring the platform to a run;')
$hardwareReadmeLines.Add('- `evidenceToCollect` - the receipts that would move it off BLOCKED/UNVERIFIED.')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('BLOCKED means no hardware exists. UNVERIFIED means it compiles but has')
$hardwareReadmeLines.Add('never run on that hardware. Neither is device, parity or performance')
$hardwareReadmeLines.Add('evidence; do not copy an expectation into a result.')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('## Profiling gate for the two machines on hand')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('The dual-machine profiling gate (A06) is a separate step, not part of')
$hardwareReadmeLines.Add('packaging:')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('- Windows RTX 4070 Ti: `scripts/profile_rtx4070ti.ps1 -SamplesPath <frames.json>`')
$hardwareReadmeLines.Add('- macOS Apple M2: `scripts/profile_apple_m2.sh --samples <frames.json>`')
$hardwareReadmeLines.Add('')
$hardwareReadmeLines.Add('Both require at least 100 warm samples for a PASS and 300 for a')
$hardwareReadmeLines.Add('stable P99. Missing input/coalesce/cancel/drop counters are a FAIL.')
$hardwareReadmeLines.Add('Cancelled or dropped requests keep the run CONDITIONAL at best, and')
$hardwareReadmeLines.Add('-StrictNoDrops / --strict-no-drops turns them into a FAIL, so a low')
$hardwareReadmeLines.Add('latency cannot be produced by silently discarding requests.')
Write-TextFile -Path (Join-Path $bundleDir 'hardware-platforms.md') -Text (($hardwareReadmeLines -join "`n") + "`n")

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
        files = @(if ($included) { "bin/$($artifact.File)" })
        expectedFiles = @("bin/$($artifact.File)")
        description = $artifact.Description
        reason = $(if ($included) { '' } else { $artifact.Reason })
    })
}
$toolComponents = New-Object System.Collections.Generic.List[object]
foreach ($tool in $diagnosticTools) {
    $toolComponents.Add([ordered]@{
        name = $tool.name
        role = 'diagnostic-tool'
        status = $tool.status
        required = $false
        files = @(if ($tool.status -eq 'included') { $tool.expectedFile })
        expectedFiles = @($tool.expectedFile)
        description = $tool.description
        reason = $tool.reason
    })
}
$deviceComponentsList = New-Object System.Collections.Generic.List[object]
foreach ($component in $deviceComponents) {
    $deviceComponentsList.Add([ordered]@{
        name = $component.Id
        role = 'device-entry-point'
        status = $component.Status
        required = $false
        files = @(if ($component.Status -eq 'included') { $component.ExpectedFile })
        expectedFiles = @($component.ExpectedFile)
        description = $component.Description
        entry = $component.Entry
        requiredSymbols = @($component.RequiredSymbols)
        reason = $component.Reason
    })
}

$createdAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')

$backendFacts = Get-BackendFacts -Definition $definition
$kernelHashes = Get-KernelHashes
$modelAllowlist = Get-ModelAllowlistFacts
$runtimeDependencies = Get-RuntimeDependencyFacts -Definition $definition

$rootFull = (Resolve-Path -LiteralPath $bundleDir).Path
$prefix = $rootFull
if (-not $prefix.EndsWith([string][System.IO.Path]::DirectorySeparatorChar)) {
    $prefix += [System.IO.Path]::DirectorySeparatorChar
}
# Sort by full path with ordinal (byte) comparison so the file order matches the
# `LC_ALL=C sort` used by package_test_bundle.sh on every host culture.
function Get-OrdinalSortedFiles {
    param([string]$Root, [string[]]$ExcludedNames)
    $names = New-Object System.Collections.Generic.List[string]
    foreach ($item in (Get-ChildItem -LiteralPath $Root -Recurse -File)) {
        if ($ExcludedNames -notcontains $item.Name) { $names.Add($item.FullName) }
    }
    $ordered = $names.ToArray()
    [System.Array]::Sort($ordered, [System.StringComparer]::Ordinal)
    return $ordered
}
$payloadFiles = @(
    foreach ($fullName in (Get-OrdinalSortedFiles -Root $bundleDir -ExcludedNames @('bundle-manifest.json', 'SHA256SUMS.txt'))) {
        $item = Get-Item -LiteralPath $fullName
        [ordered]@{
            path = $item.FullName.Substring($prefix.Length).Replace('\', '/')
            bytes = $item.Length
            sha256 = (Get-FileSha256 -Path $item.FullName)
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
    toolchain = $toolchainFacts
    sections = [ordered]@{
        bin = 'bin/README.txt'
        autotune = 'autotune/autotune-slot.json'
        assets = 'assets/assets-manifest.json'
        candidates = $candidateManifestPath
        dotAape = $dotAapeFile
        deviceSupport = 'device-support.json'
        hardwarePlatforms = 'hardware-platforms.json'
        testChecklists = 'test-checklists/'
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
    backends = $backendFacts
    kernelHashes = [ordered]@{
        algorithm = 'SHA256'
        scope = 'checked-in kernel sources compiled into or loaded by the binary'
        count = $kernelHashes.Count
        files = @($kernelHashes)
        note = 'A hash proves which kernel text this bundle corresponds to. It is not evidence that a backend ran, matched a reference, or met a performance target.'
    }
    modelAllowlist = $modelAllowlist
    runtimeDependencies = $runtimeDependencies
    diagnosticTools = @($diagnosticTools)
    deviceSupport = $deviceSupport
    hardwarePlatforms = [ordered]@{
        file = 'hardware-platforms.json'
        guide = 'hardware-platforms.md'
        hardwareOnHand = @($hardwarePlatforms.hardwareOnHand)
        blocked = $hardwareBlocked
        unverified = $hardwareUnverified
        total = $hardwarePlatforms.platforms.Count
        claimedAsRun = 0
        note = $hardwarePlatforms.note
    }
    deviceEntryPoints = [ordered]@{
        file = 'device-support.json'
        included = $deviceIncluded
        total = $deviceComponents.Count
        ffiHeaderPresent = $ffiSymbols.Present
        ffiHeaderPath = $ffiSymbols.Path
        note = 'Entry points are named with the C ABI symbols they must reach. An entry point that was not built is reserved; no stub is shipped.'
    }
    testChecklists = [ordered]@{
        directory = 'test-checklists/'
        files = @('thermal.json', 'lowMemory.json', 'longRun.json', 'cancellation.json')
        counts = [ordered]@{
            thermal = $testChecklists['thermal'].Count
            lowMemory = $testChecklists['lowMemory'].Count
            longRun = $testChecklists['longRun'].Count
            cancellation = $testChecklists['cancellation'].Count
        }
        executed = $false
        note = 'Checklists only. The packager runs nothing on a device and marks no item passed.'
    }
    testAssets = [ordered]@{
        manifest = 'assets/assets-manifest.json'
        count = $assetEntries.Count
        synthetic = $true
        source = 'generated deterministically by this packaging script'
        files = @($assetEntries | ForEach-Object { [ordered]@{ path = ('assets/' + $_.Spec.Name); bytes = $_.Bytes.Length; sha256 = $_.Sha256 } })
    }
    dotAape = [ordered]@{
        status = $dotAapeState
        count = $dotAapeCount
        file = $dotAapeFile
        contractCrate = 'aurora-performance-contracts'
        contractVersion = $contractFacts.Version
        contractSource = 'crates/perf-contracts/src/lib.rs'
        note = $(if ($dotAapeState -eq 'included') { 'The supplied Dot export is copied verbatim; the packager does not validate its semantics.' } else { 'Reserved drop-in slot. Nothing is synthesized; supply the Dot AAPE export to include real data.' })
    }
    candidates = [ordered]@{
        status = $candidateState
        count = $(if ($candidateCountKnown) { $candidateCount } else { $null })
        file = $candidateManifestPath
    }
    components = $components.ToArray() + $toolComponents.ToArray() + $deviceComponentsList.ToArray()
    files = $payloadFiles
    notes = @(
        'No binary was launched while packaging; presence is not runtime or device evidence.'
        'Reserved components are slots: no stub executable or fabricated data is shipped.'
        'AutoTune, candidate and Dot AAPE files are integration slots; packaging does not reimplement them.'
        'Assets are synthetic ASCII Netpbm files generated deterministically by this script.'
        'Kernel hashes cover checked-in sources only; no compiled kernel was executed.'
        'The model allowlist names third-party ONNX models that are never bundled or downloaded.'
        'Device entry points and test checklists are data: no item was executed and none is marked passed.'
        'Other hardware platforms (AMD HIP/ROCm, Intel Level Zero/OpenVINO, Android Vulkan/QNN, iOS/iPadOS, HarmonyOS) are recorded as BLOCKED or UNVERIFIED; none is claimed as run.'
        'Manifest paths are relative; no host username, home directory or absolute path is recorded.'
        'Uploads are off by default; see PRIVACY-NOTICE.md.'
    )
}

Write-TextFile -Path (Join-Path $bundleDir 'bundle-manifest.json') -Text (($manifest | ConvertTo-Json -Depth 12) + "`n")

# SHA256SUMS.txt covers every file including bundle-manifest.json.
$sumLines = @(
    foreach ($fullName in (Get-OrdinalSortedFiles -Root $bundleDir -ExcludedNames @('SHA256SUMS.txt'))) {
        $relative = $fullName.Substring($prefix.Length).Replace('\', '/')
        "{0}  {1}" -f (Get-FileSha256 -Path $fullName), $relative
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
Write-Host ("  candidates  : {0} ({1})" -f $candidateState, $candidateCountLabel)
Write-Host '  autotune    : reserved slot'
Write-Host ("  dot-aape    : {0} (contract {1})" -f $dotAapeState, $contractFacts.Version)
Write-Host ("  kernels     : {0} checked-in source(s) hashed" -f $kernelHashes.Count)
Write-Host ("  models      : {0} name(s) allowlisted; 0 bundled" -f $modelAllowlist.allowlist.Count)
Write-Host ("  diagnostics : {0}/{1} included" -f $toolFilesIncluded, $diagnosticTools.Count)
Write-Host ("  device      : {0}/{1} entry point(s) included; FFI header {2}" -f $deviceIncluded, $deviceComponents.Count, $(if ($ffiSymbols.Present) { 'present' } else { 'missing' }))
Write-Host ("  hardware    : {0} BLOCKED, {1} UNVERIFIED, 0 claimed as run (hardware on hand: {2})" -f $hardwareBlocked, $hardwareUnverified, ($hardwarePlatforms.hardwareOnHand -join '; '))
Write-Host ("  checklists  : thermal {0}, low-memory {1}, long-run {2}, cancellation {3} item(s) (not executed)" -f `
    $testChecklists['thermal'].Count, $testChecklists['lowMemory'].Count, $testChecklists['longRun'].Count, $testChecklists['cancellation'].Count)
Write-Host ("  toolchain   : {0} / {1}" -f $toolchainFacts.rustc, $toolchainFacts.cargo)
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
