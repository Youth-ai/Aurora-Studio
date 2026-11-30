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
           android-arm64 Android NDK (arm64 clang and clang++), rustup target;
                         after the Rust static library is built, the minimal
                         JNI bridge in crates/portrait/native/android is linked
                         with the NDK clang++ into libaurora_portrait_ffi.so
                         (the library name System.loadLibrary expects);
           ios           macOS host, Xcode/iphoneos SDK, rustup target, and the
                         checked-in SwiftPM/FFI wiring;
           ipados        the same aarch64-apple-ios static library: iPadOS has
                         no separate Rust triple, the tablet device family is
                         selected by the app bundle. Reported as its own target
                         so the mobile matrix is explicit, but it is not a
                         second compilation;
           harmonyos     OHOS Native SDK (node_api.h), PowerShell, rustup target;
                         the build itself is delegated to the existing
                         scripts/build_ohos_native.ps1 so the OHOS ABI/ELF probe
                         logic is not duplicated;

      3. builds a ready target with cargo, or stops with a BLOCKED status whose
         reason and next command are printed, not guessed;

      4. builds the companion deliverables that ship with a desktop target in
         the same pass:

           aurora-hardware-registry   the aurora-engine report collector that
                                      serves the read-only Dot AutoTune export.
                                      Desktop targets only; mobile and OHOS
                                      targets are not given a cross-built host
                                      binary, so the companion is reported
                                      NOT_APPLICABLE there instead of faked;
           aurora-performance-contracts  the AAPE contract vocabulary
                                      (crates/perf-contracts). Compiled for the
                                      target so its "Compiled" evidence is real
                                      for this triple, not inferred;

      5. writes <OutDir>/<target>/aape/aape-slot.json: a reserved drop-in slot
         for Dot AAPE data. The file names the contract version and the expected
         inputs. This script never invents an envelope or a measurement;

      6. copies the produced artifact into <OutDir>/<target>/ and writes
         BUILD-INFO.txt plus build-report.json / build-report.txt.

    The hardware registry is a desktop-side server. On android-arm64, ios,
    ipados and harmonyos the script reports NOT_APPLICABLE with the reason; it
    neither cross-builds a host binary for those targets nor emits a placeholder.

    Minimum mobile artifacts:

      android-arm64  libaurora_portrait.a (cargo staticlib) plus
                     libaurora_portrait_ffi.so, linked from the checked-in JNI
                     bridge with the NDK clang++ (the name
                     System.loadLibrary("aurora_portrait_ffi") expects);
      ios/ipados     libaurora_portrait.a, consumed by the checked-in SwiftPM
                     manifest; the app bundle selects the device family;
      harmonyos      delegated to scripts/build_ohos_native.ps1, which also
                     runs its own source-ABI and ELF probes.

    Status vocabulary:

      BUILT         cargo or the OHOS script succeeded and the artifact exists.
      WOULD_BUILD   -DryRun: every required check passed; nothing was executed.
      BLOCKED       a required toolchain check is missing (including a wrong
                    host OS). The report lists each blocker and a hint.
      FAILED        the build was attempted and failed, or it reported success
                    but the expected artifact is absent.

    This script builds only. It does not launch the produced binaries, does not
    install them on a device, does not run tests, and a BUILT status is not
    device, parity or performance evidence. Performance is gated separately by
    scripts/profile_rtx4070ti.ps1 (Windows RTX 4070 Ti) and
    scripts/profile_apple_m2.sh (macOS Apple M2).

.PARAMETER Target
    windows-x64, windows-arm64, macos-arm64, linux-x64, linux-arm64,
    android-arm64, ios, ipados, harmonyos, or all (default).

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
    [ValidateSet('windows-x64', 'windows-arm64', 'macos-arm64', 'linux-x64', 'linux-arm64', 'android-arm64', 'ios', 'ipados', 'harmonyos', 'all')]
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
    # iPadOS is not a separate Rust target: both device families consume the
    # aarch64-apple-ios static library, and the app bundle selects the tablet
    # device family. Listing it here keeps the mobile matrix explicit without
    # pretending a second compilation exists.
    'ipados' = [pscustomobject]@{
        Id = 'ipados'; Triple = 'aarch64-apple-ios'; Platform = 'ipados'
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

function Get-ContractInfo {
    # The AAPE vocabulary lives in a workspace crate. Read the wire version from
    # the source of truth instead of hard-coding it here.
    $crateDir = Join-Path $script:Repo 'crates/perf-contracts'
    $libPath = Join-Path $crateDir 'src/lib.rs'
    $tomlPath = Join-Path $crateDir 'Cargo.toml'
    $present = (Test-Path -LiteralPath $libPath) -and (Test-Path -LiteralPath $tomlPath)
    $version = 'unknown'
    if (Test-Path -LiteralPath $libPath) {
        $text = Get-Content -LiteralPath $libPath -Raw
        $match = [regex]::Match($text, 'CONTRACT_VERSION\s*:\s*&str\s*=\s*"([^"]+)"')
        if ($match.Success) { $version = $match.Groups[1].Value }
    }
    return [pscustomobject]@{
        Present = $present
        Version = $version
        CrateDir = 'crates/perf-contracts'
    }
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
$script:ContractInfo = Get-ContractInfo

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

$script:AndroidNdkFacts = $null
$script:AndroidNdkProbed = $false

function Get-AndroidNdkFacts {
    # Resolve the arm64 NDK toolchain once. The JNI link step needs the same
    # facts (clang++, sysroot, API level), so the probe returns them instead of
    # printing a check and throwing the paths away. The probe is read-only, so
    # the result is cached: the matrix asks for it for checks, the plan line and
    # the link itself.
    if ($script:AndroidNdkProbed) { return $script:AndroidNdkFacts }
    $script:AndroidNdkProbed = $true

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

    $expectedHost = switch ($script:HostOs) {
        'windows' { 'windows' }
        'macos' { 'darwin' }
        default { 'linux' }
    }
    $candidates = New-Object System.Collections.Generic.List[object]

    foreach ($root in $roots) {
        if (-not $root -or -not (Test-Path -LiteralPath $root)) { continue }
        $prebuilt = Join-Path $root 'toolchains/llvm/prebuilt'
        if (-not (Test-Path -LiteralPath $prebuilt)) { continue }
        foreach ($hostDir in @(Get-ChildItem -LiteralPath $prebuilt -Directory -ErrorAction SilentlyContinue)) {
            $bin = Join-Path $hostDir.FullName 'bin'
            if (-not (Test-Path -LiteralPath $bin)) { continue }
            $clangs = @(Get-ChildItem -LiteralPath $bin -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -match '^aarch64-linux-android([0-9]+)-clang(\.exe|\.cmd)?$' })
            if ($clangs.Count -eq 0) { continue }
            # Highest API level, not highest name: a plain name sort puts
            # android9 above android31.
            $clang = @($clangs | Sort-Object -Property @{ Expression = {
                $match = [regex]::Match($_.Name, '^aarch64-linux-android([0-9]+)-clang')
                if ($match.Success) { [int]$match.Groups[1].Value } else { -1 }
            } })[-1]
            $apiMatch = [regex]::Match($clang.Name, '^aarch64-linux-android([0-9]+)-clang')
            $api = if ($apiMatch.Success) { $apiMatch.Groups[1].Value } else { '' }
            $suffix = ''
            if ($clang.Name -match '\.exe$') { $suffix = '.exe' } elseif ($clang.Name -match '\.cmd$') { $suffix = '.cmd' }
            $clangxx = Join-Path $bin ('aarch64-linux-android' + $api + '-clang++' + $suffix)
            $sysroot = Join-Path $hostDir.FullName 'sysroot'
            $candidates.Add([pscustomobject]@{
                Root = $root
                HostDir = $hostDir.Name
                Bin = $bin
                Clang = $clang.FullName
                Clangxx = $(if (Test-Path -LiteralPath $clangxx) { $clangxx } else { '' })
                ApiLevel = $api
                Sysroot = $(if (Test-Path -LiteralPath $sysroot) { $sysroot } else { '' })
                # CMakeLists.txt default; c++_shared would need the runtime
                # shipped beside the .so, which a test bundle does not carry.
                Stl = 'c++_static'
                # Which android-<api> platform directories this sysroot has, so
                # the link uses a level the NDK actually ships.
                Platforms = @(Get-ChildItem -LiteralPath (Join-Path $sysroot 'usr/lib/aarch64-linux-android') -Directory -ErrorAction SilentlyContinue |
                    ForEach-Object { $_.Name } |
                    Where-Object { $_ -match '^[0-9]+$' } |
                    ForEach-Object { [int]$_ } |
                    Sort-Object)
            })
        }
    }

    if ($candidates.Count -eq 0) { return $null }
    foreach ($candidate in $candidates) {
        if ($candidate.HostDir -like ($expectedHost + '*')) {
            $script:AndroidNdkFacts = $candidate
            return $candidate
        }
    }
    $script:AndroidNdkFacts = $candidates[0]
    return $candidates[0]
}

function Get-AndroidNdkCheck {
    $facts = Get-AndroidNdkFacts
    if (-not $facts) {
        return New-Check 'Android NDK' 'missing' 'Android NDK not found' 'set ANDROID_NDK_HOME (NDK r26+, arm64-v8a) or ANDROID_HOME/ndk/<version>'
    }
    $detail = ("{0} ({1}, API {2})" -f $facts.Root, $facts.HostDir, $facts.ApiLevel)
    if (-not $facts.Clangxx) {
        return New-Check 'Android NDK' 'missing' "$detail has no aarch64 clang++" 'install an NDK r26+ whose llvm toolchain contains clang++ for arm64'
    }
    if (-not $facts.Sysroot) {
        return New-Check 'Android NDK' 'missing' "$detail has no sysroot" 'reinstall the NDK; the JNI link needs toolchains/llvm/prebuilt/<host>/sysroot'
    }
    return New-Check 'Android NDK' 'ok' $detail ''
}

function Get-AndroidLinkerCheck {
    # The JNI link needs a shared-object linker for the device ABI. The NDK
    # ships llvm-ar/ld in the same bin/ directory as clang++; check that pair so
    # a stripped NDK fails here instead of halfway through the link.
    $facts = Get-AndroidNdkFacts
    if (-not $facts) {
        return New-Check 'Android linker' 'missing' 'Android NDK not found' 'set ANDROID_NDK_HOME or ANDROID_HOME/ndk/<version>'
    }
    # ld.lld OR lld satisfies the link; llvm-ar is needed for the archive step.
    # Each group needs at least one member, not every spelling.
    $groups = @(
        @('ld.lld', 'lld'),
        @('llvm-ar')
    )
    $missing = @()
    foreach ($group in $groups) {
        $found = $false
        foreach ($name in $group) {
            if ((Test-Path -LiteralPath (Join-Path $facts.Bin $name)) -or
                (Test-Path -LiteralPath (Join-Path $facts.Bin ($name + '.exe')))) {
                $found = $true
                break
            }
        }
        if (-not $found) { $missing += ($group -join ' or ') }
    }
    if ($missing.Count -gt 0) {
        return New-Check 'Android linker' 'missing' ("missing under {0}: {1}" -f $facts.Bin, ($missing -join ', ')) 'install the complete NDK LLVM toolchain (r26+); the JNI shared object cannot be linked without it'
    }
    return New-Check 'Android linker' 'ok' $facts.Bin ''
}

function Get-AndroidJniSourceCheck {
    $source = 'crates/portrait/native/android/aurora_jni.cpp'
    $header = 'crates/portrait/native/include/aurora_portrait_ffi.h'
    foreach ($relative in @($source, $header)) {
        if (-not (Test-Path -LiteralPath (Join-Path $script:Repo $relative))) {
            return New-Check 'Android JNI source' 'missing' "$relative not found" 'restore the checked-in JNI bridge and FFI header'
        }
    }
    return New-Check 'Android JNI source' 'ok' ($source + ' + FFI header') ''
}

function Get-AppleMobileWiringCheck {
    param([string]$Label)
    $manifest = 'crates/portrait/native/apple/Package.swift'
    $header = 'crates/portrait/native/include/aurora_portrait_ffi.h'
    foreach ($relative in @($manifest, $header)) {
        if (-not (Test-Path -LiteralPath (Join-Path $script:Repo $relative))) {
            return New-Check "$Label wiring" 'missing' "$relative not found" 'restore the checked-in SwiftPM manifest and FFI header that consume the static library'
        }
    }
    return New-Check "$Label wiring" 'ok' ($manifest + ' + FFI header') ''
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
                $checks.Add((Get-AppleMobileWiringCheck -Label 'iOS'))
            }
            'ipados' {
                $checks.Add((Get-XcodeCheck 'iphoneos'))
                $checks.Add((Get-AppleMobileWiringCheck -Label 'iPadOS'))
            }
            'linux' {
                $checks.Add((Get-LinuxLinkerCheck $Definition.Arch))
            }
            'android' {
                $checks.Add((Get-AndroidNdkCheck))
                $checks.Add((Get-AndroidLinkerCheck))
                $checks.Add((Get-AndroidJniSourceCheck))
            }
            'harmonyos' {
                foreach ($check in (Get-OhosChecks)) { $checks.Add($check) }
            }
        }
    } elseif ($Definition.Platform -eq 'android') {
        # Wrong host OS: still report what the NDK/JNI side needs, so the
        # blocker list is complete instead of hiding the missing pieces.
        $checks.Add((Get-AndroidNdkCheck))
        $checks.Add((Get-AndroidLinkerCheck))
        $checks.Add((Get-AndroidJniSourceCheck))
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

# ---------------------------------------------------------------------------
# Android JNI link
#
# The Rust static library is the portable core, but an Android host loads
# System.loadLibrary("aurora_portrait_ffi"), which needs a shared object. The
# checked-in CMakeLists.txt and aurora_jni.cpp define that link; this script
# performs the same link with the NDK clang++ so the target produces the pair
# the test bundle expects. The link result is a build-assisted artifact only:
# nothing is installed on a device and no runtime claim is made.
# ---------------------------------------------------------------------------
function Get-AndroidJniPaths {
    param($Definition, [string]$TargetOut)
    $base = Join-Path $script:TargetRoot (Join-Path $Definition.Triple 'release')
    return [pscustomobject]@{
        Source = Join-Path $script:Repo 'crates/portrait/native/android/aurora_jni.cpp'
        Include = Join-Path $script:Repo 'crates/portrait/native/include'
        StaticLib = Join-Path $base 'libaurora_portrait.a'
        Output = Join-Path $TargetOut 'libaurora_portrait_ffi.so'
    }
}

function Get-AndroidApiLevel {
    # Never ask for a platform level the sysroot does not carry: the wrapper
    # clang would silently fall back to a lower one, or fail to link. Prefer 31
    # (the CMakeLists.txt default) when available, otherwise the highest level
    # at or below it, otherwise the lowest installed level.
    param($Facts)
    if (-not $Facts -or -not $Facts.Platforms -or $Facts.Platforms.Count -eq 0) { return '31' }
    $requested = 31
    if ($Facts.ApiLevel -match '^[0-9]+$') { $requested = [int]$Facts.ApiLevel }
    $eligible = @($Facts.Platforms | Where-Object { $_ -le $requested })
    if ($eligible.Count -gt 0) { return "$($eligible[-1])" }
    return "$($Facts.Platforms[0])"
}

function Get-AndroidJniArguments {
    param($Definition, [string]$TargetOut, $Facts)
    $paths = Get-AndroidJniPaths -Definition $Definition -TargetOut $TargetOut
    $api = Get-AndroidApiLevel -Facts $Facts
    $sysroot = '<ndk>/toolchains/llvm/prebuilt/<host>/sysroot'
    if ($Facts -and $Facts.Sysroot) { $sysroot = $Facts.Sysroot }
    # Match CMakeLists.txt's AURORA_ANDROID_STL default (c++_static). The NDK
    # toolchain maps c++_static onto -static-libstdc++ and c++_shared onto
    # -lc++_shared, so use those driver spellings rather than a raw archive name.
    $arguments = @(
        '-shared', '-fPIC', '-O2', '-std=c++17', '-fvisibility=hidden',
        ('--target=aarch64-linux-android' + $api),
        ('--sysroot=' + $sysroot),
        ('-I' + $paths.Include),
        $paths.Source,
        '-Wl,--whole-archive', $paths.StaticLib, '-Wl,--no-whole-archive',
        '-Wl,-soname,libaurora_portrait_ffi.so',
        '-llog', '-ldl', '-lm'
    )
    $stl = 'c++_static'
    if ($Facts -and $Facts.Stl) { $stl = $Facts.Stl }
    if ($stl -eq 'c++_shared') {
        $arguments += '-lc++_shared'
    } else {
        $arguments += '-static-libstdc++'
    }
    $arguments += @('-o', $paths.Output)
    return $arguments
}

function Get-AndroidJniCommandDisplay {
    param($Definition, [string]$TargetOut)
    $facts = Get-AndroidNdkFacts
    $leaf = 'clang++'
    if ($facts -and $facts.Clangxx) { $leaf = Split-Path -Leaf $facts.Clangxx }
    return ($leaf + ' ' + ((Get-AndroidJniArguments -Definition $Definition -TargetOut $TargetOut -Facts $facts) -join ' '))
}

function Invoke-AndroidJniLink {
    param($Definition, [string]$TargetOut)
    $facts = Get-AndroidNdkFacts
    if (-not $facts) { throw 'the Android NDK is not resolved; the JNI shared object cannot be linked' }
    if (-not $facts.Clangxx) { throw ("the Android NDK has no aarch64 clang++ under {0}" -f $facts.Bin) }

    $paths = Get-AndroidJniPaths -Definition $Definition -TargetOut $TargetOut
    if (-not (Test-Path -LiteralPath $paths.StaticLib -PathType Leaf)) {
        throw ("the Rust static library is missing before the JNI link: {0}" -f $paths.StaticLib)
    }
    $arguments = Get-AndroidJniArguments -Definition $Definition -TargetOut $TargetOut -Facts $facts
    Invoke-NativeBuild -FilePath $facts.Clangxx -Arguments $arguments -LogPath (Join-Path $TargetOut 'jni-link.log') -What 'Android JNI link'
    if (-not (Test-Path -LiteralPath $paths.Output -PathType Leaf)) {
        throw ("the JNI link reported success but produced no file: {0}" -f $paths.Output)
    }
    return [pscustomobject]@{
        Output = $paths.Output
        Compiler = $facts.Clangxx
        ApiLevel = (Get-AndroidApiLevel -Facts $facts)
    }
}

function Invoke-NativeBuild {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$LogPath,
        [string]$What,
        [string]$WorkingDirectory = ''
    )
    if (-not $FilePath) { throw "$What cannot run: the executable was not found" }

    # cargo resolves Cargo.toml from the current directory, and this script is
    # often launched from elsewhere, so run every native build from the
    # workspace root unless the caller asked for a different directory.
    if (-not $WorkingDirectory) { $WorkingDirectory = $script:Repo }
    $previous = $ErrorActionPreference
    $location = Get-Location
    $changed = $false
    try {
        if ($WorkingDirectory -and ($location.Path -ne $WorkingDirectory)) {
            Push-Location -LiteralPath $WorkingDirectory
            $changed = $true
        }
        $ErrorActionPreference = 'Continue'
        & $FilePath @Arguments 2>&1 | Tee-Object -FilePath $LogPath
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
        if ($changed) { Pop-Location }
    }
    if ($code -ne 0) { throw "$What failed with exit code $code (log: $LogPath)" }
}

function Get-TargetArtifacts {
    param($Definition, [string]$TargetOut)

    if ($Definition.Kind -eq 'ohos') {
        # build_ohos_native.ps1 is invoked with -OutDir <TargetOut>/ohos-dist,
        # so the published shared object, static library and SPIR-V blob live
        # there, not in the repository target/ohos/dist default.
        $base = Join-Path $TargetOut 'ohos-dist'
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

    $requiredPaths = @((Join-Path $base $Definition.RequiredArtifact))
    if ($Definition.Platform -eq 'android') {
        # The JNI shared object is linked into TargetOut, not the cargo base.
        $jni = Join-Path $TargetOut 'libaurora_portrait_ffi.so'
        if (Test-Path -LiteralPath $jni -PathType Leaf) { $found += $jni }
        $requiredPaths += $jni
    }

    return [pscustomobject]@{
        Base = $base
        RequiredPaths = $requiredPaths
        Found = $found
        FoundNames = @($found | ForEach-Object { Split-Path -Leaf $_ })
    }
}

# ---------------------------------------------------------------------------
# Companion deliverables
#
# Companions ship with the primary build but are not the primary artifact:
#
#   aurora-performance-contracts  AAPE vocabulary (crates/perf-contracts).
#                                 Built for every cargo target as an rlib; it
#                                 has no executable and nothing is copied into
#                                 the publish directory.
#   aurora-hardware-registry      aurora-engine report collector. Desktop only;
#                                 copied next to the application binary.
#
# A companion that does not apply is reported NOT_APPLICABLE with its reason.
# No placeholder binary is ever produced for it.
# ---------------------------------------------------------------------------
function Get-CompanionSpecs {
    param($Definition)

    $specs = New-Object System.Collections.Generic.List[object]

    $contractsApplies = $script:ContractInfo.Present -and $Definition.Kind -ne 'ohos'
    $contractsReason = ''
    if (-not $script:ContractInfo.Present) {
        $contractsReason = 'crates/perf-contracts is not present in this checkout'
    } elseif ($Definition.Kind -eq 'ohos') {
        $contractsReason = 'the OHOS pipeline is delegated to scripts/build_ohos_native.ps1, which owns its own cargo and toolchain environment; this orchestrator does not build the contracts crate for OHOS'
    }
    $specs.Add([pscustomobject]@{
        Id = 'aurora-performance-contracts'
        Kind = 'contracts'
        Package = 'aurora-performance-contracts'
        Bin = ''
        Artifact = 'libaurora_performance_contracts.rlib'
        Applies = $contractsApplies
        Reason = $contractsReason
        Description = 'AAPE contract vocabulary compiled for this target; no runtime artifact is shipped.'
    })

    $registryApplies = $Definition.Kind -eq 'desktop'
    $specs.Add([pscustomobject]@{
        Id = 'aurora-hardware-registry'
        Kind = 'registry'
        Package = 'aurora-engine'
        Bin = 'aurora-hardware-registry'
        Artifact = $(if ($Definition.Platform -eq 'windows') { 'aurora-hardware-registry.exe' } else { 'aurora-hardware-registry' })
        Applies = $registryApplies
        Reason = $(if ($registryApplies) { '' } else { 'the hardware registry is a desktop-side report collector; mobile and OHOS targets do not ship it' })
        Description = 'Performance-report collector; serves the read-only Dot AutoTune export.'
    })

    return $specs
}

function Get-CompanionArguments {
    param($Definition, $Companion)
    if ($Companion.Kind -eq 'registry') {
        $arguments = @('build', '-p', $Companion.Package, '--bin', $Companion.Bin)
    } else {
        $arguments = @('build', '-p', $Companion.Package)
    }
    $arguments += @('--release', '--locked', '--target', $Definition.Triple, '--message-format=short')
    if ($Jobs -gt 0) { $arguments += @('-j', "$Jobs") }
    return $arguments
}

function Get-CompanionPlan {
    param($Definition, [string]$State)
    $results = New-Object System.Collections.Generic.List[object]
    foreach ($companion in (Get-CompanionSpecs $Definition)) {
        if (-not $companion.Applies) {
            $results.Add([pscustomobject]@{
                id = $companion.Id; kind = $companion.Kind; status = 'NOT_APPLICABLE'
                detail = $companion.Reason; command = ''
                artifact = ''; sha256 = ''; log = ''; copied = $false
            })
        } else {
            $results.Add([pscustomobject]@{
                id = $companion.Id; kind = $companion.Kind; status = $State
                detail = $companion.Description
                command = ('cargo ' + ((Get-CompanionArguments $Definition $companion) -join ' '))
                artifact = ''; sha256 = ''; log = ''; copied = $false
            })
        }
    }
    return $results
}

function Invoke-CompanionBuilds {
    param($Definition, [string]$TargetOut, [string]$Base)

    $results = New-Object System.Collections.Generic.List[object]
    foreach ($companion in (Get-CompanionSpecs $Definition)) {
        if (-not $companion.Applies) {
            Write-Host ("   {0,-30} {1,-14} {2}" -f $companion.Id, 'NOT_APPLICABLE', $companion.Reason)
            $results.Add([pscustomobject]@{
                id = $companion.Id; kind = $companion.Kind; status = 'NOT_APPLICABLE'
                detail = $companion.Reason; command = ''
                artifact = ''; sha256 = ''; log = ''; copied = $false
            })
            continue
        }

        $arguments = Get-CompanionArguments $Definition $companion
        $command = 'cargo ' + ($arguments -join ' ')
        $log = Join-Path $TargetOut ("companion-" + $companion.Id + ".log")
        $artifact = ''
        $hash = ''
        $copied = $false
        $status = 'FAILED'
        $detail = ''
        try {
            $cargo = Find-Executable 'cargo'
            Invoke-NativeBuild -FilePath $cargo -Arguments $arguments -LogPath $log -What ("cargo build (" + $companion.Id + ")")

            $candidate = Join-Path $Base $companion.Artifact
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                $hash = (Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash.ToLowerInvariant()
                $artifact = $companion.Artifact
                if ($companion.Kind -eq 'registry') {
                    Copy-Item -LiteralPath $candidate -Destination (Join-Path $TargetOut $companion.Artifact) -Force
                    $copied = $true
                    $detail = $companion.Artifact
                } else {
                    $detail = 'rlib compiled for ' + $Definition.Triple + ' (not copied)'
                }
            } elseif ($companion.Kind -eq 'registry') {
                throw ("{0} reported success but the artifact is missing: {1}" -f $companion.Id, $candidate)
            } else {
                $detail = 'compiled for ' + $Definition.Triple + ' (cargo placed no top-level rlib; the build log is authoritative)'
            }
            $status = 'BUILT'
        } catch {
            $status = 'FAILED'
            $detail = $_.Exception.Message
        }

        Write-Host ("   {0,-30} {1,-14} {2}" -f $companion.Id, $status, $detail)
        $results.Add([pscustomobject]@{
            id = $companion.Id; kind = $companion.Kind; status = $status
            detail = $detail; command = $command
            artifact = $artifact; sha256 = $hash; log = $log; copied = $copied
        })
    }
    return $results
}

function Write-AapeSlot {
    param($Definition, [string]$TargetOut)

    $slotDir = Join-Path $TargetOut 'aape'
    New-Item -ItemType Directory -Force -Path $slotDir | Out-Null

    $slot = [ordered]@{
        schema = 'aurora-studio-aape-slot/1'
        status = 'reserved'
        implementationIncluded = $false
        target = $Definition.Id
        targetTriple = $Definition.Triple
        contractCrate = 'aurora-performance-contracts'
        contractVersion = $script:ContractInfo.Version
        contractSource = 'crates/perf-contracts/src/lib.rs'
        expectedDropIn = @(
            'hardware-capabilities.json',
            'runtime-pressure.json',
            'resource-budget.json',
            'workload.json',
            'execution-policy.json',
            'dispatch-receipts/'
        )
        consumers = @(
            'aurora_engine::resource_governor',
            'aurora_portrait::platform_runtime',
            'Dot AutoTune'
        )
        notProvided = @(
            'Dot tuning profile',
            'measured hardware capabilities',
            'runtime pressure samples',
            'dispatch receipts'
        )
        note = 'Reserved drop-in slot for Dot AAPE data. This build script does not invent envelopes, measurements or receipts; a missing file means no producer has run for this target yet.'
    }
    $utf8 = New-Object 'System.Text.UTF8Encoding' -ArgumentList $false
    $path = Join-Path $slotDir 'aape-slot.json'
    [System.IO.File]::WriteAllText($path, (($slot | ConvertTo-Json -Depth 6) + "`n"), $utf8)
    return $path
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
Write-Host '  profile   : performance is gated separately by scripts/profile_rtx4070ti.ps1 (Windows)'
Write-Host '              and scripts/profile_apple_m2.sh (macOS); a build here is not a profile run.'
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
    $jniCommand = ''
    if ($definition.Platform -eq 'android') {
        if ($missing.Count -eq 0) {
            $jniCommand = Get-AndroidJniCommandDisplay -Definition $definition -TargetOut $targetOut
            Write-Host ("   {0,-20} {1,-8} {2}" -f 'jni link', 'PLAN', $jniCommand)
        } else {
            Write-Host ("   {0,-20} {1,-8} {2}" -f 'jni link', 'SKIP', 'needs the Android NDK clang++ check')
        }
    }
    if ($definition.Id -eq 'ipados') {
        Write-Host ("   {0,-20} {1,-8} {2}" -f 'device family', 'NOTE', 'tablet; shares the aarch64-apple-ios static library (no separate compilation)')
    }
    $companionPlanState = if ($missing.Count -gt 0) { 'SKIP' } else { 'PLAN' }
    foreach ($companion in (Get-CompanionSpecs $definition)) {
        if ($companion.Applies) {
            $companionCommand = 'cargo ' + ((Get-CompanionArguments $definition $companion) -join ' ')
            Write-Host ("   {0,-20} {1,-8} {2}" -f ($companion.Id + ' (companion)'), $companionPlanState, $companionCommand)
        } else {
            Write-Host ("   {0,-20} {1,-8} {2}" -f ($companion.Id + ' (companion)'), 'N/A', $companion.Reason)
        }
    }
    $aapePlanState = if ($missing.Count -gt 0) { 'SKIP' } else { 'PLAN' }
    Write-Host ("   {0,-20} {1,-8} {2}" -f 'aape slot', $aapePlanState, ('aape/aape-slot.json reserved drop-in (contract {0}; no Dot data is invented)' -f $script:ContractInfo.Version))

    $status = 'BLOCKED'
    $failure = ''
    $artifacts = @()
    $reason = ''
    $companions = @()
    $jniLink = $null

    if ($missing.Count -gt 0) {
        $status = 'BLOCKED'
        $reason = (($missing | ForEach-Object { "$($_.Name): $($_.Detail)" }) -join '; ')
        $companions = @(Get-CompanionPlan -Definition $definition -State 'SKIPPED')
        Write-Host ("   {0,-20} {1,-8} {2}" -f 'result', $status, $reason)
    } elseif ($DryRun) {
        $status = 'WOULD_BUILD'
        $companions = @(Get-CompanionPlan -Definition $definition -State 'WOULD_BUILD')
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
                if ($definition.Platform -eq 'android') {
                    # The static library is the cargo output; the JNI shared
                    # object is linked from it with the NDK clang++.
                    $jniLink = Invoke-AndroidJniLink -Definition $definition -TargetOut $targetOut
                }
            }

            $found = Get-TargetArtifacts -Definition $definition -TargetOut $targetOut
            foreach ($requiredPath in $found.RequiredPaths) {
                if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
                    throw ("build reported success but the required artifact is missing: {0}" -f $requiredPath)
                }
            }

            # <OutDir>/<target> is a flat publish directory: copy every found
            # artifact next to BUILD-INFO.txt. The Android JNI shared object is
            # linked straight into that directory, so copying it onto itself is
            # skipped; the hash still covers it.
            $hashLines = @()
            foreach ($path in $found.Found) {
                $leaf = Split-Path -Leaf $path
                $destination = Join-Path $targetOut $leaf
                if ([System.IO.Path]::GetFullPath($path) -ne [System.IO.Path]::GetFullPath($destination)) {
                    Copy-Item -LiteralPath $path -Destination $destination -Force
                }
                $hash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
                $hashLines += ("{0}  {1}" -f $hash, $leaf)
                $artifacts += $leaf
            }

            # Companions run only after the primary artifact exists, so a failed
            # companion cannot hide a failed primary build.
            $companionBase = Join-Path $script:TargetRoot (Join-Path $definition.Triple 'release')
            $companions = @(Invoke-CompanionBuilds -Definition $definition -TargetOut $targetOut -Base $companionBase)
            foreach ($companion in $companions) {
                if ($companion.copied) { $artifacts += $companion.artifact }
            }
            $failedCompanions = @($companions | Where-Object { $_.status -eq 'FAILED' })

            $aapeSlotPath = Write-AapeSlot -Definition $definition -TargetOut $targetOut

            $companionLines = @(
                foreach ($companion in $companions) {
                    "  {0}  {1}  {2}" -f $companion.id, $companion.status, $companion.detail
                }
            )

            $extraInfoLines = @()
            if ($jniCommand) { $extraInfoLines += ("jni command   : {0}" -f $jniCommand) }
            if ($jniLink) { $extraInfoLines += ("jni link      : {0} (NDK API {1})" -f $jniLink.Output, $jniLink.ApiLevel) }
            if ($definition.Id -eq 'ipados') { $extraInfoLines += 'device family : tablet; shares the aarch64-apple-ios static library (no separate compilation)' }

            $info = @(
                ("target        : {0} ({1})" -f $definition.Id, $definition.Triple)
                ("status        : BUILT (compilation only; no runtime verification)")
                ("built at      : {0}" -f (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))
                ("git revision  : {0}" -f $script:GitRev)
                ("workspace ver : {0}" -f $script:WorkspaceVersion)
                ("aape contract : {0} (crates/perf-contracts)" -f $script:ContractInfo.Version)
                ("aape slot     : aape/aape-slot.json (reserved; no Dot data provided)")
                ("command       : {0}" -f $command)
                $extraInfoLines
                ("artifact base : {0}" -f $found.Base)
                ("companions    :")
                $companionLines
                ("checksums     :")
                ($hashLines | ForEach-Object { "  $_" })
                ("warnings      : {0}" -f $(if ($warnings.Count -gt 0) { (($warnings | ForEach-Object { $_.Name }) -join ', ') } else { 'none' }))
            )
            $infoPath = Join-Path $targetOut 'BUILD-INFO.txt'
            $utf8 = New-Object 'System.Text.UTF8Encoding' -ArgumentList $false
            [System.IO.File]::WriteAllText($infoPath, (($info -join "`n") + "`n"), $utf8)

            if ($failedCompanions.Count -gt 0) {
                $status = 'FAILED'
                $failure = ("primary artifact built, but companion build(s) failed: {0}" -f (($failedCompanions | ForEach-Object { $_.id }) -join ', '))
                Write-Host ("   {0,-20} {1,-8} {2}" -f 'result', $status, $failure)
            } else {
                $status = 'BUILT'
                Write-Host ("   {0,-20} {1,-8} {2}" -f 'result', $status, ("{0} artifact(s): {1}" -f $artifacts.Count, ($artifacts -join ', ')))
            }
        } catch {
            $status = 'FAILED'
            $failure = $_.Exception.Message
            if ($companions.Count -eq 0) {
                $companions = @(Get-CompanionPlan -Definition $definition -State 'SKIPPED')
            }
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
        jniCommand = $jniCommand
        jniLinked = [bool]($null -ne $jniLink)
        reason = $reason
        failure = $failure
        artifacts = @($artifacts)
        log = $(if ($DryRun) { '' } else { $logPath })
        companions = @($companions)
        aape = [ordered]@{
            contractCrate = 'aurora-performance-contracts'
            contractVersion = $script:ContractInfo.Version
            slot = 'aape/aape-slot.json'
            status = 'reserved'
        }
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
        aape = [ordered]@{
            contractCrate = 'aurora-performance-contracts'
            contractVersion = $script:ContractInfo.Version
            contractPresent = $script:ContractInfo.Present
            contractSource = 'crates/perf-contracts/src/lib.rs'
            slotSchema = 'aurora-studio-aape-slot/1'
            slotStatus = 'reserved'
            note = 'Per-target aape/aape-slot.json is a reserved drop-in. No Dot envelope or measurement is fabricated here.'
        }
        targets = $results.ToArray()
        evidence = 'Compilation only. No binary was launched; no device, parity or performance result is claimed.'
    }
    $jsonPath = Join-Path $OutDir 'build-report.json'
    [System.IO.File]::WriteAllText($jsonPath, (($report | ConvertTo-Json -Depth 12) + "`n"), $utf8)

    $textLines = @(
        'Aurora Studio - cross-platform build report'
        ("host      : {0} {1}" -f $script:HostOs, $script:HostArch)
        ("version   : {0}" -f $script:WorkspaceVersion)
        ("git       : {0}" -f $script:GitRev)
        ("aape      : {0} ({1})" -f $script:ContractInfo.Version, 'crates/perf-contracts')
        ("generated : {0}" -f (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))
        ''
    )
    foreach ($result in $results) {
        $textLines += ("[{0}] {1} ({2})" -f $result.status, $result.target, $result.triple)
        if ($result.reason) { $textLines += ("  blocked: {0}" -f $result.reason) }
        if ($result.failure) { $textLines += ("  failed : {0}" -f $result.failure) }
        $textLines += ("  command: {0}" -f $result.command)
        if ($result.jniCommand) { $textLines += ("  jni    : {0}" -f $result.jniCommand) }
        foreach ($companion in $result.companions) {
            $textLines += ("  companion: {0} = {1}" -f $companion.id, $companion.status)
        }
        if ($result.artifacts.Count -gt 0) { $textLines += ("  files  : {0}" -f ($result.artifacts -join ', ')) }
        if ($result.log) { $textLines += ("  log    : {0}" -f $result.log) }
        $textLines += ''
    }
    $textLines += 'A BUILT status proves compilation only; no runtime, device, parity or performance claim is made.'
    $textLines += 'Companions marked NOT_APPLICABLE are not built for that target; no stub is produced.'
    $textLines += 'aape/aape-slot.json is a reserved drop-in: its contents are not evidence that Dot data exists.'
    $textPath = Join-Path $OutDir 'build-report.txt'
    [System.IO.File]::WriteAllText($textPath, (($textLines -join "`n") + "`n"), $utf8)

    Write-Host ("report: {0}" -f $jsonPath)
    Write-Host ("report: {0}" -f $textPath)
}

Write-Host ("BUILT {0} | WOULD_BUILD {1} | BLOCKED {2} | FAILED {3}" -f $built.Count, $wouldBuild.Count, $blocked.Count, $failed.Count)

if ($failed.Count -gt 0) { exit 1 }
if ($RequireAll -and $blocked.Count -gt 0) { exit 1 }
exit 0
