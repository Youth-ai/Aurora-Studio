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
      bundle-manifest.json  Version, Git SHA, target, component statuses, the
                            SHA256 of every payload file, the packaging
                            toolchain, the AAPE backend vocabulary, the SHA256
                            of every checked-in kernel source, the legal model
                            allowlist, runtime dependencies, diagnostic tools,
                            test assets, the privacy summary and the Dot AAPE
                            slot state.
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
    } elseif ($Definition.Platform -eq 'macos' -or $Definition.Platform -eq 'ios') {
        $dependencies.Add([ordered]@{
            name = 'libonnxruntime*.dylib'; role = 'AI inference runtime'
            source = 'operator-supplied; discovered via the libonnxruntime search list'
            shippedInBundle = $false
        })
        $dependencies.Add([ordered]@{
            name = 'Metal / Metal Performance Shaders'; role = 'GPU compute'
            source = 'ships with macOS / iOS'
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
    Write-Host '  PRIVACY-NOTICE.md       would be written (uploads off by default)'
    Write-Host '  bundle-manifest.json    would be written (version, Git SHA, toolchain, backends,'
    Write-Host '                          kernel hashes, model allowlist, runtime deps, diagnostics,'
    Write-Host '                          Dot AAPE slot, target, SHA256)'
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
foreach ($directory in @($bundleDir, $binDirPath, $toolsDirPath, $autotuneDirPath, $dotAapeDirPath, $assetsDirPath, $candidatesDirPath)) {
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
$binLines.Add('Reserved entries are slots only. This packager never creates stub')
$binLines.Add('executables or fake data. Build a component, place the artifact in a')
$binLines.Add('search directory (or pass a bin-dir option), then rerun packaging.')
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
    components = $components.ToArray() + $toolComponents.ToArray()
    files = $payloadFiles
    notes = @(
        'No binary was launched while packaging; presence is not runtime or device evidence.'
        'Reserved components are slots: no stub executable or fabricated data is shipped.'
        'AutoTune, candidate and Dot AAPE files are integration slots; packaging does not reimplement them.'
        'Assets are synthetic ASCII Netpbm files generated deterministically by this script.'
        'Kernel hashes cover checked-in sources only; no compiled kernel was executed.'
        'The model allowlist names third-party ONNX models that are never bundled or downloaded.'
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
