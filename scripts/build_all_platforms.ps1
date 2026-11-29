#requires -Version 5.1
# All user-visible text is ASCII so Windows PowerShell 5.1 reads this file
# correctly regardless of the host's ANSI code page.
<#
.SYNOPSIS
    Builds every Aurora Studio platform target this host can actually build,
    and reports the exact missing toolchain for the rest.

.DESCRIPTION
    The script is an orchestrator, not a new build system. It:

      1. resolves the host OS/architecture and the selected target list;
      2. probes the toolchain each target needs:

           windows-*     MSVC (cl.exe for the requested architecture), rustup
                         target, fxc.exe (warning only: without it the release
                         profile compiles HLSL at runtime, which is fine on the
                         build machine but not a self-contained executable);
           macos-arm64   Xcode/xcrun, the macOS SDK, the Metal compiler, rustup;
           linux-*       a Linux host, a C linker (or aarch64 cross gcc), rustup;
           android-arm64 Android NDK (arm64 clang), rustup target;
           ios           macOS host, Xcode/iphoneos SDK, rustup target;
           harmonyos     OHOS Native SDK (node_api.h), PowerShell, rustup target;
                         the build itself is delegated to the existing
                         scripts/build_ohos_native.ps1 so the OHOS ABI/ELF probe
                         logic is not duplicated;

      3. builds a ready target with cargo, or stops with a BLOCKED status whose
         reason and next command are printed, not guessed;

      4. copies the produced artifact into <OutDir>/<target>/ and writes
         BUILD-INFO.txt plus build-report.json / build-report.txt.

    Status vocabulary:

      BUILT         cargo or the OHOS script succeeded and the artifact exists.
      WOULD_BUILD   -DryRun: every required check passed; nothing was executed.
      BLOCKED       a required toolchain check is missing (including a wrong
                    host OS). The report lists each blocker and a hint.
      FAILED        the build was attempted and failed, or it reported success
                    but the expected artifact is absent.

    This script builds only. It does not launch the produced binaries, does not
    run tests, and a BUILT status is not device, parity or performance evidence.

.PARAMETER Target
    windows-x64, windows-arm64, macos-arm64, linux-x64, linux-arm64,
    android-arm64, ios, harmonyos, or all (default).

.PARAMETER DryRun
    Resolve and print the toolchain checks and exact command lines without
    creating directories, invoking cargo or writing a report.

.PARAMETER OutDir
    Publish directory. Defaults to <repo>/target/platforms.

.PARAMETER RequireAll
    Exit 1 when any selected target is BLOCKED, not only when a build FAILED.
    By default BLOCKED is reported and exits 0.

.PARAMETER Jobs
    cargo parallelism; defaults to cargo's own default.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_all_platforms.ps1 -DryRun

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_all_platforms.ps1 -Target windows-x64

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_all_platforms.ps1 -Target all -RequireAll
#>
[CmdletBinding()]
param(
    [ValidateSet('windows-x64', 'windows-arm64', 'macos-arm64', 'linux-x64', 'linux-arm64', 'android-arm64', 'ios', 'harmonyos', 'all')]
    [string]$Target = 'all',

    [switch]$DryRun,

    [string]$OutDir = '',

    [switch]$RequireAll,

    [int]$Jobs = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# Host and target table
# ---------------------------------------------------------------------------
$script:Repo = Split-Path -Parent $PSScriptRoot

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
        Id = 'windows-x64'; Triple = 'x86_64-pc-windows-msvc'; Platform = 'windows'
        Arch = 'x64'; Kind = 'desktop'; HostOs = @('windows'); Artifact = 'aurora-studio.exe'
        RequiredArtifact = 'aurora-studio.exe'
    }
    'windows-arm64' = [pscustomobject]@{
        Id = 'windows-arm64'; Triple = 'aarch64-pc-windows-msvc'; Platform = 'windows'
        Arch = 'arm64'; Kind = 'desktop'; HostOs = @('windows'); Artifact = 'aurora-studio.exe'
        RequiredArtifact = 'aurora-studio.exe'
    }
    'macos-arm64' = [pscustomobject]@{
        Id = 'macos-arm64'; Triple = 'aarch64-apple-darwin'; Platform = 'macos'
        Arch = 'arm64'; Kind = 'desktop'; HostOs = @('macos'); Artifact = 'aurora-studio'
        RequiredArtifact = 'aurora-studio'
    }
    'linux-x64' = [pscustomobject]@{
        Id = 'linux-x64'; Triple = 'x86_64-unknown-linux-gnu'; Platform = 'linux'
        Arch = 'x64'; Kind = 'desktop'; HostOs = @('linux'); Artifact = 'aurora-studio'
        RequiredArtifact = 'aurora-studio'
    }
    'linux-arm64' = [pscustomobject]@{
        Id = 'linux-arm64'; Triple = 'aarch64-unknown-linux-gnu'; Platform = 'linux'
        Arch = 'arm64'; Kind = 'desktop'; HostOs = @('linux'); Artifact = 'aurora-studio'
        RequiredArtifact = 'aurora-studio'
    }
    'android-arm64' = [pscustomobject]@{
        Id = 'android-arm64'; Triple = 'aarch64-linux-android'; Platform = 'android'
        Arch = 'arm64'; Kind = 'staticlib'; HostOs = @('windows', 'macos', 'linux'); Artifact = 'libaurora_portrait.a'
        RequiredArtifact = 'libaurora_portrait.a'
    }
    'ios' = [pscustomobject]@{
        Id = 'ios'; Triple = 'aarch64-apple-ios'; Platform = 'ios'
        Arch = 'arm64'; Kind = 'staticlib'; HostOs = @('macos'); Artifact = 'libaurora_portrait.a'
        RequiredArtifact = 'libaurora_portrait.a'
    }
    'harmonyos' = [pscustomobject]@{
        Id = 'harmonyos'; Triple = 'aarch64-unknown-linux-ohos'; Platform = 'harmonyos'
        Arch = 'arm64'; Kind = 'ohos'; HostOs = @('windows', 'macos', 'linux'); Artifact = 'libaurora_portrait_ohos.so'
        RequiredArtifact = 'libaurora_portrait_ohos.so'
    }
}

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
function New-Check {
    param(
        [string]$Name,
        [string]$Status,
        [string]$Detail,
        [string]$Hint = ''
    )
    return [pscustomobject]@{
        Name = $Name
        Status = $Status
        Detail = $Detail
        Hint = $Hint
    }
}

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
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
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
    if (-not (Test-Path -LiteralPath $cargoToml)) { return 'unknown' }
    $text = Get-Content -LiteralPath $cargoToml -Raw
    $match = [regex]::Match($text, '(?ms)^\[workspace\.package\].*?^version\s*=\s*"([^"]+)"')
    if ($match.Success) { return $match.Groups[1].Value }
    return 'unknown'
}

function Get-GitRevision {
    $git = Find-Executable 'git'
    if (-not $git) { return 'unknown (no git on PATH)' }
    $previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $rev = (& $git -C $script:Repo rev-parse HEAD 2>$null | Out-String).Trim()
        $ErrorActionPreference = $previous
    } catch {
        $ErrorActionPreference = $previous
        return 'unknown (no git repository)'
    }
    if (-not $rev) { return 'unknown (no git repository)' }
    return $rev
}

$script:GitRev = Get-GitRevision
$script:WorkspaceVersion = Get-WorkspaceVersion

$script:Rustup = Find-Executable 'rustup'
$script:RustTargets = @()
$script:RustTargetsKnown = $false
if ($script:Rustup) {
    $installed = Invoke-Capture $script:Rustup @('target', 'list', '--installed')
    if ($null -ne $installed) {
        $script:RustTargets = @($installed -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        $script:RustTargetsKnown = $true
    }
}

# ---------------------------------------------------------------------------
# Toolchain probes
# ---------------------------------------------------------------------------
function Get-CargoCheck {
    $cargo = Find-Executable 'cargo'
    if (-not $cargo) {
        return New-Check 'cargo' 'missing' 'cargo not found on PATH' 'install a Rust toolchain: https://rustup.rs'
    }
    $version = Invoke-Capture $cargo @('--version')
    if (-not $version) {
        return New-Check 'cargo' 'warn' 'cargo is on PATH but --version failed' 'check the Rust installation'
    }
    return New-Check 'cargo' 'ok' $version ''
}

function Get-RustTargetCheck {
    param([string]$Triple)
    if (-not $script:Rustup) {
        return New-Check 'rustup target' 'unknown' "rustup not found; cannot confirm $Triple" "install rustup and run: rustup target add $Triple"
    }
    if (-not $script:RustTargetsKnown) {
        return New-Check 'rustup target' 'unknown' 'rustup target list --installed failed' "run: rustup target add $Triple"
    }
    if ($script:RustTargets -contains $Triple) {
        return New-Check 'rustup target' 'ok' $Triple ''
    }
    return New-Check 'rustup target' 'missing' "$Triple is not installed" "rustup target add $Triple"
}

function Get-MsvcCheck {
    param([string]$Arch)
    $vswhere = $null
    if (${env:ProgramFiles(x86)}) {
        $candidate = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
        if (Test-Path -LiteralPath $candidate) { $vswhere = $candidate }
    }

    $install = $null
    if ($vswhere) {
        $install = Invoke-Capture $vswhere @('-latest', '-products', '*', '-property', 'installationPath')
        if ($install) {
            $install = ($install -split "`r?`n")[0].Trim()
            if (-not (Test-Path -LiteralPath $install)) { $install = $null }
        }
    }

    if ($install) {
        $patterns = @()
        if ($Arch -eq 'arm64') {
            $patterns += (Join-Path $install 'VC/Tools/MSVC/*/bin/Hostx64/arm64/cl.exe')
            $patterns += (Join-Path $install 'VC/Tools/MSVC/*/bin/Hostx86/arm64/cl.exe')
        } else {
            $patterns += (Join-Path $install 'VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe')
            $patterns += (Join-Path $install 'VC/Tools/MSVC/*/bin/Hostx86/x64/cl.exe')
        }
        foreach ($pattern in $patterns) {
            $hit = Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending | Select-Object -First 1
            if ($hit) {
                return New-Check 'MSVC' 'ok' ("{0} ({1})" -f $hit.FullName, $Arch) ''
            }
        }
    }

    $cl = Find-Executable 'cl.exe'
    if ($cl -and $Arch -eq 'x64') {
        return New-Check 'MSVC' 'ok' $cl ''
    }
    if ($cl -and $Arch -eq 'arm64') {
        return New-Check 'MSVC' 'warn' "cl.exe is on PATH but the ARM64 target is not confirmed" 'open an ARM64 cross-tools prompt or install the MSVC ARM64 build tools'
    }

    $hint = if ($Arch -eq 'arm64') {
        'install Visual Studio Build Tools with "MSVC v143 C++ ARM64 build tools"'
    } else {
        'install Visual Studio Build Tools with the "Desktop development with C++" workload'
    }
    return New-Check 'MSVC' 'missing' "no $Arch cl.exe found" $hint
}

function Get-FxcCheck {
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($env:GPUI_FXC_PATH) { $candidates.Add($env:GPUI_FXC_PATH) }
    if (${env:ProgramFiles(x86)}) {
        $hits = Get-ChildItem -Path (Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10/bin/*/x64/fxc.exe') -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1
        if ($hits) { $candidates.Add($hits.FullName) }
    }
    $onPath = Find-Executable 'fxc.exe'
    if ($onPath) { $candidates.Add($onPath) }

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return New-Check 'fxc (shader)' 'warn' $candidate 'set GPUI_FXC_PATH for a self-contained release; otherwise the exe compiles HLSL at runtime from the cargo registry path'
        }
    }
    return New-Check 'fxc (shader)' 'warn' 'fxc.exe not found' 'the workspace profile keeps runtime HLSL compilation; the build works on this Windows host but the exe is not self-contained'
}

function Get-XcodeCheck {
    param([string]$Sdk)
    if ($script:HostOs -ne 'macos') {
        return New-Check 'Xcode' 'missing' 'macOS host required for Xcode' 'run on macOS with Xcode installed'
    }
    $xcrun = Find-Executable 'xcrun'
    if (-not $xcrun) {
        return New-Check 'Xcode' 'missing' 'xcrun not found' 'install Xcode and run: sudo xcode-select -s /Applications/Xcode.app/Contents/Developer'
    }
    $clang = Invoke-Capture $xcrun @('--sdk', $Sdk, '--find', 'clang')
    if (-not $clang) {
        return New-Check 'Xcode' 'missing' "no clang in the $Sdk SDK" 'install the matching Xcode platform and SDK'
    }
    return New-Check 'Xcode' 'ok' ("{0} clang: {1}" -f $Sdk, $clang) ''
}

function Get-MetalCheck {
    if ($script:HostOs -ne 'macos') {
        return New-Check 'Metal compiler' 'missing' 'macOS host required for the Metal compiler' 'run on macOS with full Xcode installed'
    }
    $xcrun = Find-Executable 'xcrun'
    if (-not $xcrun) {
        return New-Check 'Metal compiler' 'missing' 'xcrun not found' 'install Xcode'
    }
    $metal = Invoke-Capture $xcrun @('--sdk', 'macosx', '--find', 'metal')
    if (-not $metal) {
        return New-Check 'Metal compiler' 'missing' 'metal not found in the macOS SDK' 'install full Xcode; the plain Command Line Tools may not ship metal'
    }
    return New-Check 'Metal compiler' 'ok' $metal ''
}

function Get-LinuxLinkerCheck {
    param([string]$Arch)
    if ($script:HostOs -ne 'linux') {
        return New-Check 'Linux host' 'missing' 'Linux host required for glibc linking' 'build on Linux or in a Linux CI job'
    }
    if ($Arch -eq 'arm64' -and $script:HostArch -ne 'arm64') {
        $gcc = Find-Executable 'aarch64-linux-gnu-gcc'
        if ($gcc) { return New-Check 'cross linker' 'ok' $gcc '' }
        return New-Check 'cross linker' 'missing' 'aarch64-linux-gnu-gcc not found' 'install it (Debian/Ubuntu: apt install gcc-aarch64-linux-gnu)'
    }
    foreach ($name in @('cc', 'gcc', 'clang')) {
        $tool = Find-Executable $name
        if ($tool) { return New-Check 'C linker' 'ok' $tool '' }
    }
    return New-Check 'C linker' 'missing' 'no cc/gcc/clang found' 'install build-essential or the platform C toolchain'
}

function Get-AndroidNdkCheck {
    $roots = New-Object System.Collections.Generic.List[string]
    foreach ($name in @('AURORA_ANDROID_NDK', 'ANDROID_NDK_HOME', 'ANDROID_NDK_ROOT')) {
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($value) { $roots.Add($value) }
    }
    foreach ($name in @('ANDROID_HOME', 'ANDROID_SDK_ROOT')) {
        $value = [Environment]::GetEnvironmentVariable($name)
        if (-not $value) { continue }
        $ndkDir = Join-Path $value 'ndk'
        if (Test-Path -LiteralPath $ndkDir) {
            Get-ChildItem -LiteralPath $ndkDir -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending |
                ForEach-Object { $roots.Add($_.FullName) }
        }
    }
    $localNdk = Join-Path $script:Repo 'toolchain/android-ndk'
    if (Test-Path -LiteralPath $localNdk) { $roots.Add($localNdk) }

    foreach ($root in $roots) {
        if (-not $root -or -not (Test-Path -LiteralPath $root)) { continue }
        $prebuilt = Join-Path $root 'toolchains/llvm/prebuilt'
        if (-not (Test-Path -LiteralPath $prebuilt)) { continue }
        $clang = Get-ChildItem -LiteralPath $prebuilt -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^aarch64-linux-android[0-9]+-clang(\.exe|\.cmd)?$' } |
            Select-Object -First 1
        if ($clang) {
            return New-Check 'Android NDK' 'ok' ("{0} ({1})" -f $root, $clang.Name) ''
        }
        return New-Check 'Android NDK' 'warn' "$root has no aarch64 clang" 'install an NDK r26+ with the arm64 toolchain'
    }
    return New-Check 'Android NDK' 'missing' 'Android NDK not found' 'set ANDROID_NDK_HOME (NDK r26+, arm64-v8a) or ANDROID_HOME/ndk/<version>'
}

function Get-OhosNdkPath {
    $roots = @(
        $env:AURORA_OHOS_SDK_ROOT,
        $env:OHOS_SDK_ROOT,
        $env:DEVECO_SDK_HOME,
        (Join-Path $script:Repo 'toolchain/ohos')
    ) | Where-Object { $_ }

    foreach ($root in $roots) {
        if (-not (Test-Path -LiteralPath $root)) { continue }
        $direct = Join-Path $root 'native'
        if (Test-Path -LiteralPath (Join-Path $direct 'sysroot/usr/include/node_api.h')) { return $direct }
        # No -Depth: Windows PowerShell 5.1 does not support it.
        $hit = Get-ChildItem -LiteralPath $root -Recurse -Filter 'node_api.h' -File -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '[\\/]sysroot[\\/]usr[\\/]include[\\/]node_api\.h$' } |
            Select-Object -First 1
        if ($hit) {
            $ndk = $hit.FullName
            foreach ($step in 1..4) { $ndk = Split-Path -LiteralPath $ndk -Parent }
            return $ndk
        }
    }
    return $null
}

function Get-OhosChecks {
    $checks = New-Object System.Collections.Generic.List[object]

    $scriptPath = Join-Path $script:Repo 'scripts/build_ohos_native.ps1'
    if (Test-Path -LiteralPath $scriptPath) {
        $checks.Add((New-Check 'OHOS build script' 'ok' 'scripts/build_ohos_native.ps1' ''))
    } else {
        $checks.Add((New-Check 'OHOS build script' 'missing' 'scripts/build_ohos_native.ps1 not found' 'restore the repository script that owns the OHOS ABI/ELF probes'))
    }

    $ndk = Get-OhosNdkPath
    if ($ndk) {
        $checks.Add((New-Check 'OHOS NDK' 'ok' $ndk ''))
    } else {
        $checks.Add((New-Check 'OHOS NDK' 'missing' 'sysroot/usr/include/node_api.h not found' 'set AURORA_OHOS_SDK_ROOT, OHOS_SDK_ROOT or DEVECO_SDK_HOME'))
    }

    $powerShell = Find-Executable 'pwsh'
    if (-not $powerShell) { $powerShell = Find-Executable 'powershell.exe' }
    if ($powerShell) {
        $checks.Add((New-Check 'PowerShell' 'ok' $powerShell ''))
    } else {
        $checks.Add((New-Check 'PowerShell' 'missing' 'neither pwsh nor powershell.exe found' 'install PowerShell 7'))
    }
    return $checks
}

function Get-TargetChecks {
    param($Definition)

    $checks = New-Object System.Collections.Generic.List[object]
    $hostOk = $Definition.HostOs -contains $script:HostOs
    if ($hostOk) {
        $checks.Add((New-Check 'host' 'ok' $script:HostOs ''))
    } else {
        $checks.Add((New-Check 'host' 'missing' ("requires {0}; current host is {1}" -f ($Definition.HostOs -join '/'), $script:HostOs) 'run this target on a matching host or CI runner'))
    }

    $checks.Add((Get-RustTargetCheck $Definition.Triple))

    if ($hostOk) {
        switch ($Definition.Platform) {
            'windows' {
                $checks.Add((Get-MsvcCheck $Definition.Arch))
                $checks.Add((Get-FxcCheck))
            }
            'macos' {
                $checks.Add((Get-XcodeCheck 'macosx'))
                $checks.Add((Get-MetalCheck))
            }
            'ios' {
                $checks.Add((Get-XcodeCheck 'iphoneos'))
            }
            'linux' {
                $checks.Add((Get-LinuxLinkerCheck $Definition.Arch))
            }
            'android' {
                $checks.Add((Get-AndroidNdkCheck))
            }
            'harmonyos' {
                foreach ($check in (Get-OhosChecks)) { $checks.Add($check) }
            }
        }
    } elseif ($Definition.Platform -eq 'android') {
        $checks.Add((Get-AndroidNdkCheck))
    }

    return $checks
}

# ---------------------------------------------------------------------------
# Build commands
# ---------------------------------------------------------------------------
function Get-CargoArguments {
    param($Definition)
    if ($Definition.Kind -eq 'desktop') {
        $arguments = @('build', '-p', 'portrait-app', '--release', '--locked', '--target', $Definition.Triple, '--message-format=short')
    } else {
        $arguments = @('rustc', '-p', 'aurora-portrait', '--lib', '--release', '--locked', '--target', $Definition.Triple, '--message-format=short')
    }
    if ($Jobs -gt 0) { $arguments += @('-j', "$Jobs") }
    if ($Definition.Kind -ne 'desktop') { $arguments += @('--', '--crate-type', 'staticlib') }
    return $arguments
}

function Get-HarmonyArguments {
    param([string]$TargetOut)
    $powerShell = Find-Executable 'pwsh'
    if (-not $powerShell) { $powerShell = Find-Executable 'powershell.exe' }
    $arguments = @('-NoProfile')
    if ($powerShell -and (Split-Path -Leaf $powerShell) -like 'powershell*') {
        $arguments += @('-ExecutionPolicy', 'Bypass')
    }
    $arguments += @('-File', (Join-Path $script:Repo 'scripts/build_ohos_native.ps1'), '-OutDir', (Join-Path $TargetOut 'ohos-dist'))
    return [pscustomobject]@{ File = $powerShell; Arguments = $arguments }
}

function Get-CommandDisplay {
    param($Definition, [string]$TargetOut)
    if ($Definition.Kind -eq 'ohos') {
        $invocation = Get-HarmonyArguments -TargetOut $TargetOut
        $leaf = if ($invocation.File) { Split-Path -Leaf $invocation.File } else { 'powershell' }
        return ($leaf + ' ' + ($invocation.Arguments -join ' '))
    }
    return ('cargo ' + ((Get-CargoArguments $Definition) -join ' '))
}

function Invoke-NativeBuild {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$LogPath,
        [string]$What
    )
    if (-not $FilePath) { throw "$What cannot run: the executable was not found" }
    $previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $FilePath @Arguments 2>&1 | Tee-Object -FilePath $LogPath
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($code -ne 0) { throw "$What failed with exit code $code (log: $LogPath)" }
}

function Get-TargetArtifacts {
    param($Definition)

    if ($Definition.Kind -eq 'ohos') {
        $base = Join-Path $script:Repo 'target/ohos/dist'
        $names = @('libaurora_portrait_ohos.so', 'libaurora_portrait.a', 'pixel_fusion_ohos.spv')
    } else {
        $base = Join-Path $script:TargetRoot (Join-Path $Definition.Triple 'release')
        $names = if ($Definition.Kind -eq 'desktop') { @($Definition.Artifact) } else { @('libaurora_portrait.a') }
    }

    $found = @()
    foreach ($name in $names) {
        $path = Join-Path $base $name
        if (Test-Path -LiteralPath $path -PathType Leaf) { $found += $path }
    }
    return [pscustomobject]@{
        Base = $base
        RequiredPath = (Join-Path $base $Definition.RequiredArtifact)
        Found = $found
        FoundNames = @($found | ForEach-Object { Split-Path -Leaf $_ })
    }
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if (-not $OutDir) {
    $OutDir = Join-Path $script:Repo 'target/platforms'
} else {
    $OutDir = [System.IO.Path]::GetFullPath($OutDir)
}

if ($env:CARGO_TARGET_DIR) {
    $rootCandidate = $env:CARGO_TARGET_DIR
    if (-not [System.IO.Path]::IsPathRooted($rootCandidate)) {
        $rootCandidate = Join-Path $script:Repo $rootCandidate
    }
    $script:TargetRoot = [System.IO.Path]::GetFullPath($rootCandidate)
} else {
    $script:TargetRoot = Join-Path $script:Repo 'target'
}

$selected = if ($Target -eq 'all') { @($targetTable.Keys) } else { @($Target) }

Write-Host 'Aurora Studio - cross-platform build matrix'
Write-Host ("  host      : {0} {1}" -f $script:HostOs, $script:HostArch)
Write-Host ("  repo      : {0}" -f $script:Repo)
Write-Host ("  version   : {0}" -f $script:WorkspaceVersion)
Write-Host ("  git       : {0}" -f $script:GitRev)
Write-Host ("  targets   : {0}" -f ($selected -join ', '))
Write-Host ("  mode      : {0}" -f $(if ($DryRun) { 'dry-run (no directories, no builds, no report)' } else { 'build' }))
Write-Host '  note      : a BUILT status proves compilation only; no runtime, device, parity or performance claim.'
Write-Host ''

$cargoCheck = Get-CargoCheck
$results = New-Object System.Collections.Generic.List[object]

foreach ($targetId in $selected) {
    $definition = $targetTable[$targetId]
    Write-Host ("== {0} ({1}) ==" -f $definition.Id, $definition.Triple)

    $checks = @(Get-TargetChecks $definition)
    if ($cargoCheck.Status -eq 'missing') { $checks += $cargoCheck }

    foreach ($check in $checks) {
        Write-Host ("   {0,-20} {1,-8} {2}" -f $check.Name, $check.Status.ToUpperInvariant(), $check.Detail)
        if ($check.Hint) { Write-Host ("   {0,-20} {1,-8} {2}" -f '', '', $check.Hint) }
    }

    $missing = @($checks | Where-Object { $_.Status -eq 'missing' })
    $warnings = @($checks | Where-Object { $_.Status -in @('warn', 'unknown') })

    $targetOut = Join-Path $OutDir $definition.Id
    $logPath = Join-Path $targetOut 'build.log'
    $command = Get-CommandDisplay -Definition $definition -TargetOut $targetOut
    Write-Host ("   {0,-20} {1,-8} {2}" -f 'command', 'PLAN', $command)

    $status = 'BLOCKED'
    $failure = ''
    $artifacts = @()
    $reason = ''

    if ($missing.Count -gt 0) {
        $status = 'BLOCKED'
        $reason = (($missing | ForEach-Object { "$($_.Name): $($_.Detail)" }) -join '; ')
        Write-Host ("   {0,-20} {1,-8} {2}" -f 'result', $status, $reason)
    } elseif ($DryRun) {
        $status = 'WOULD_BUILD'
        Write-Host ("   {0,-20} {1,-8} {2}" -f 'result', $status, 'all required checks passed; nothing executed')
    } else {
        New-Item -ItemType Directory -Force -Path $targetOut | Out-Null
        try {
            if ($definition.Kind -eq 'ohos') {
                $invocation = Get-HarmonyArguments -TargetOut $targetOut
                Invoke-NativeBuild -FilePath $invocation.File -Arguments $invocation.Arguments -LogPath $logPath -What 'OHOS build'
            } else {
                $cargo = Find-Executable 'cargo'
                Invoke-NativeBuild -FilePath $cargo -Arguments (Get-CargoArguments $definition) -LogPath $logPath -What 'cargo build'
            }

            $found = Get-TargetArtifacts -Definition $definition
            if (-not (Test-Path -LiteralPath $found.RequiredPath -PathType Leaf)) {
                throw ("build reported success but the required artifact is missing: {0}" -f $found.RequiredPath)
            }

            $hashLines = @()
            foreach ($path in $found.Found) {
                $leaf = Split-Path -Leaf $path
                Copy-Item -LiteralPath $path -Destination (Join-Path $targetOut $leaf) -Force
                $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
                $hashLines += ("{0}  {1}" -f $hash, $leaf)
                $artifacts += $leaf
            }

            $info = @(
                ("target        : {0} ({1})" -f $definition.Id, $definition.Triple)
                ("status        : BUILT (compilation only; no runtime verification)")
                ("built at      : {0}" -f (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))
                ("git revision  : {0}" -f $script:GitRev)
                ("workspace ver : {0}" -f $script:WorkspaceVersion)
                ("command       : {0}" -f $command)
                ("artifact base : {0}" -f $found.Base)
                ("checksums     :")
                ($hashLines | ForEach-Object { "  $_" })
                ("warnings      : {0}" -f $(if ($warnings.Count -gt 0) { (($warnings | ForEach-Object { $_.Name }) -join ', ') } else { 'none' }))
            )
            $infoPath = Join-Path $targetOut 'BUILD-INFO.txt'
            $utf8 = New-Object 'System.Text.UTF8Encoding' -ArgumentList $false
            [System.IO.File]::WriteAllText($infoPath, (($info -join "`n") + "`n"), $utf8)

            $status = 'BUILT'
            Write-Host ("   {0,-20} {1,-8} {2}" -f 'result', $status, ("{0} artifact(s): {1}" -f $artifacts.Count, ($artifacts -join ', ')))
        } catch {
            $status = 'FAILED'
            $failure = $_.Exception.Message
            Write-Host ("   {0,-20} {1,-8} {2}" -f 'result', $status, $failure)
        }
    }

    Write-Host ''

    $results.Add([pscustomobject]@{
        target = $definition.Id
        triple = $definition.Triple
        platform = $definition.Platform
        kind = $definition.Kind
        status = $status
        command = $command
        reason = $reason
        failure = $failure
        artifacts = @($artifacts)
        log = $(if ($DryRun) { '' } else { $logPath })
        checks = @($checks)
        warnings = @($warnings | ForEach-Object { "$($_.Name): $($_.Detail)" })
    })
}

# ---------------------------------------------------------------------------
# Summary and report
# ---------------------------------------------------------------------------
Write-Host '== summary =='
foreach ($result in $results) {
    Write-Host ("   {0,-18} {1,-12} {2}" -f $result.target, $result.status, $result.triple)
}
Write-Host ''

$built = @($results | Where-Object { $_.status -eq 'BUILT' })
$wouldBuild = @($results | Where-Object { $_.status -eq 'WOULD_BUILD' })
$blocked = @($results | Where-Object { $_.status -eq 'BLOCKED' })
$failed = @($results | Where-Object { $_.status -eq 'FAILED' })

if ($DryRun) {
    Write-Host 'dry-run: no directories, log files or reports were written.'
} else {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $utf8 = New-Object 'System.Text.UTF8Encoding' -ArgumentList $false

    $report = [ordered]@{
        schema = 'aurora-studio-platform-build-report/1'
        generatedAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        dryRun = $false
        host = [ordered]@{ os = $script:HostOs; arch = $script:HostArch }
        version = $script:WorkspaceVersion
        gitRevision = $script:GitRev
        targets = @($results)
        evidence = 'Compilation only. No binary was launched; no device, parity or performance result is claimed.'
    }
    $jsonPath = Join-Path $OutDir 'build-report.json'
    [System.IO.File]::WriteAllText($jsonPath, (($report | ConvertTo-Json -Depth 10) + "`n"), $utf8)

    $textLines = @(
        'Aurora Studio - cross-platform build report'
        ("host      : {0} {1}" -f $script:HostOs, $script:HostArch)
        ("version   : {0}" -f $script:WorkspaceVersion)
        ("git       : {0}" -f $script:GitRev)
        ("generated : {0}" -f (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))
        ''
    )
    foreach ($result in $results) {
        $textLines += ("[{0}] {1} ({2})" -f $result.status, $result.target, $result.triple)
        if ($result.reason) { $textLines += ("  blocked: {0}" -f $result.reason) }
        if ($result.failure) { $textLines += ("  failed : {0}" -f $result.failure) }
        $textLines += ("  command: {0}" -f $result.command)
        if ($result.artifacts.Count -gt 0) { $textLines += ("  files  : {0}" -f ($result.artifacts -join ', ')) }
        if ($result.log) { $textLines += ("  log    : {0}" -f $result.log) }
        $textLines += ''
    }
    $textLines += 'A BUILT status proves compilation only; no runtime, device, parity or performance claim is made.'
    $textPath = Join-Path $OutDir 'build-report.txt'
    [System.IO.File]::WriteAllText($textPath, (($textLines -join "`n") + "`n"), $utf8)

    Write-Host ("report: {0}" -f $jsonPath)
    Write-Host ("report: {0}" -f $textPath)
}

Write-Host ("BUILT {0} | WOULD_BUILD {1} | BLOCKED {2} | FAILED {3}" -f $built.Count, $wouldBuild.Count, $blocked.Count, $failed.Count)

if ($failed.Count -gt 0) { exit 1 }
if ($RequireAll -and $blocked.Count -gt 0) { exit 1 }
exit 0
