<#
.SYNOPSIS
    Builds the HarmonyOS NEXT (OHOS) native artifacts for aurora-portrait and
    probes every ABI boundary they expose.

.DESCRIPTION
    Steps:

      1. resolve the OHOS Native SDK (NDK) and its clang/LLVM tools;
      2. probe the source ABI: the 336-byte `PixelFusionUniforms` block, the
         std430 declaration, the 64-invocation local size, and the absence of
         Android/QNN symbols in the scanned OHOS sources;
      3. compile crates/portrait/native/vulkan/pixel_fusion_ohos.comp to SPIR-V
         with glslc and validate the SPIR-V magic number;
      4. run the host `harmony_ohos` unit tests (four execution states, NNRt
         worker isolation, XComponent lifecycle, bounded staging);
      5. build aurora-portrait for aarch64-unknown-linux-ohos as a static
         library (`cargo rustc -- --crate-type staticlib`);
      6. link native/harmony/aurora_napi.cpp plus that static library into
         libaurora_portrait_ohos.so with the OHOS clang;
      7. probe the ELF: ELF64/AArch64, exported FFI symbols, and no Android or
         QNN shared-library dependencies;
      8. write BUILD-INFO.txt and SHA256SUMS.txt.

    The script never runs anything on an OHOS device. Every check is a source,
    ABI or ELF probe; no device execution, parity or performance is claimed.

.PARAMETER OhosSdkRoot
    DevEco/OHOS SDK root (contains native/ or default/openharmony/native/).
    Falls back to AURORA_OHOS_SDK_ROOT, OHOS_SDK_ROOT, DEVECO_SDK_HOME.

.PARAMETER OhosNdkRoot
    Explicit OHOS NDK root: the directory that contains sysroot/ and llvm/.

.PARAMETER RustTarget
    Rust target triple; defaults to aarch64-unknown-linux-ohos.

.PARAMETER BuildProfile
    debug or release (default release).

.PARAMETER GlslcPath
    glslc executable. Falls back to AURORA_GLSLC/GLSLC, the NDK llvm/bin, the
    Vulkan SDK and PATH.

.PARAMETER TargetDir
    CARGO_TARGET_DIR for this build (default: <repo>/target/ohos).

.PARAMETER OutDir
    Publish directory (default: <repo>/target/ohos/dist).

.PARAMETER Jobs
    cargo parallelism; defaults to cargo's own default.

.PARAMETER BuildStd
    Use `cargo +nightly -Z build-std=std,panic_abort`, for targets that ship no
    prebuilt std.

.PARAMETER SkipShader
    Do not invoke glslc. The source ABI checks still run.

.PARAMETER SkipNativeLink
    Build only the Rust static library and skip the NAPI shared object.

.PARAMETER SkipHostTests
    Do not run the host harmony_ohos unit tests.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_ohos_native.ps1 `
        -OhosSdkRoot 'D:\OpenHarmony\Sdk'
#>
[CmdletBinding()]
param(
    [string]$OhosSdkRoot = '',
    [string]$OhosNdkRoot = '',
    [string]$RustTarget = 'aarch64-unknown-linux-ohos',
    [ValidateSet('debug', 'release')]
    [string]$BuildProfile = 'release',
    [string]$GlslcPath = '',
    [string]$TargetDir = '',
    [string]$OutDir = '',
    [int]$Jobs = 0,
    [switch]$BuildStd,
    [switch]$SkipShader,
    [switch]$SkipNativeLink,
    [switch]$SkipHostTests
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
if (-not $TargetDir) { $TargetDir = Join-Path $repo 'target/ohos' }
if (-not $OutDir) { $OutDir = Join-Path $repo 'target/ohos/dist' }
$logDir = Join-Path $TargetDir 'logs'
New-Item -ItemType Directory -Force -Path @($TargetDir, $OutDir, $logDir) | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$script:Log = Join-Path $logDir "ohos-build-$stamp.log"

function Write-Step {
    param([string]$Message)
    Write-Host "== $Message =="
    Add-Content -LiteralPath $script:Log -Value "== $Message =="
}

function Invoke-Native {
    param([string]$FilePath, [string[]]$Arguments, [string]$What)
    Write-Step $What
    Add-Content -LiteralPath $script:Log -Value ("   " + $FilePath + " " + ($Arguments -join ' '))
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $FilePath @Arguments 2>&1 | Tee-Object -FilePath $script:Log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    if ($code -ne 0) { throw "$What failed with exit code $code (log: $script:Log)" }
}

function Invoke-Capture {
    param([string]$FilePath, [string[]]$Arguments, [string]$What)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $output = & $FilePath @Arguments 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    if ($code -ne 0) { throw "$What failed with exit code $code" }
    return ($output -join "`n")
}

function Resolve-OhosNdk {
    param([string]$SdkRoot, [string]$NdkRoot)
    if ($NdkRoot) {
        $probe = Join-Path $NdkRoot 'sysroot/usr/include/node_api.h'
        if (-not (Test-Path -LiteralPath $probe)) {
            throw "OHOS NDK does not contain sysroot/usr/include/node_api.h: $NdkRoot"
        }
        return (Resolve-Path -LiteralPath $NdkRoot).Path
    }
    $roots = @()
    foreach ($candidate in @($SdkRoot, $env:AURORA_OHOS_SDK_ROOT, $env:OHOS_SDK_ROOT, $env:DEVECO_SDK_HOME)) {
        if ($candidate) { $roots += $candidate }
    }
    if ($roots.Count -eq 0) {
        throw 'No OHOS SDK root supplied. Pass -OhosNdkRoot/-OhosSdkRoot or set AURORA_OHOS_SDK_ROOT/OHOS_SDK_ROOT/DEVECO_SDK_HOME.'
    }
    foreach ($root in $roots) {
        if (-not (Test-Path -LiteralPath $root)) { continue }
        $resolved = (Resolve-Path -LiteralPath $root).Path
        $direct = Join-Path $resolved 'native'
        if (Test-Path -LiteralPath (Join-Path $direct 'sysroot/usr/include/node_api.h')) { return $direct }
        # DevEco layouts: <sdk>/default/openharmony/native, <sdk>/default/hms/native
        $hit = Get-ChildItem -LiteralPath $resolved -Recurse -Filter 'node_api.h' -File -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '[\\/]sysroot[\\/]usr[\\/]include[\\/]node_api\.h$' } |
            Select-Object -First 1
        if ($hit) {
            $ndk = $hit.FullName
            foreach ($step in 1..4) { $ndk = Split-Path -LiteralPath $ndk -Parent }
            return $ndk
        }
    }
    throw 'OHOS Native SDK (sysroot/usr/include/node_api.h) not found under the supplied roots.'
}

function Resolve-Tool {
    param([string]$NdkRoot, [string]$Name)
    if (-not $NdkRoot) { return $null }
    foreach ($dir in @((Join-Path $NdkRoot 'llvm/bin'), (Join-Path $NdkRoot 'build-tools/cmake/bin'))) {
        foreach ($candidate in @((Join-Path $dir "$Name.exe"), (Join-Path $dir $Name))) {
            if (Test-Path -LiteralPath $candidate) { return $candidate }
        }
    }
    $command = Get-Command $Name -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    return $null
}

function Resolve-Glslc {
    param([string]$Explicit, [string]$NdkRoot)
    if ($Explicit) {
        if (-not (Test-Path -LiteralPath $Explicit)) { throw "glslc not found: $Explicit" }
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    foreach ($name in @('AURORA_GLSLC', 'GLSLC')) {
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($value -and (Test-Path -LiteralPath $value)) { return (Resolve-Path -LiteralPath $value).Path }
    }
    $fromNdk = Resolve-Tool -NdkRoot $NdkRoot -Name 'glslc'
    if ($fromNdk) { return $fromNdk }
    if ($env:VULKAN_SDK) {
        foreach ($candidate in @((Join-Path $env:VULKAN_SDK 'Bin/glslc.exe'), (Join-Path $env:VULKAN_SDK 'bin/glslc'))) {
            if (Test-Path -LiteralPath $candidate) { return $candidate }
        }
    }
    $command = Get-Command glslc -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    return $null
}

$harmonySource = Join-Path $repo 'crates/portrait/src/harmony_ohos.rs'
$shaderSource = Join-Path $repo 'crates/portrait/native/vulkan/pixel_fusion_ohos.comp'
$napiSource = Join-Path $repo 'crates/portrait/native/harmony/aurora_napi.cpp'
$spvPath = Join-Path $OutDir 'pixel_fusion_ohos.spv'
$soPath = Join-Path $OutDir 'libaurora_portrait_ohos.so'
$staticLib = ''
$elfProbed = $false

Write-Step "OHOS native build ($RustTarget, $BuildProfile)"
Add-Content -LiteralPath $script:Log -Value ("repo: " + $repo)

# ---------------------------------------------------------------------------
# 1. Toolchain resolution
# ---------------------------------------------------------------------------
$ndk = Resolve-OhosNdk -SdkRoot $OhosSdkRoot -NdkRoot $OhosNdkRoot
$sysroot = Join-Path $ndk 'sysroot'
$clang = Resolve-Tool -NdkRoot $ndk -Name 'clang++'
if (-not $clang) { throw "OHOS NDK clang++ not found under $ndk/llvm/bin" }
$cargo = (Get-Command cargo -ErrorAction Stop).Source
$glslc = $null
if (-not $SkipShader) {
    $glslc = Resolve-Glslc -Explicit $GlslcPath -NdkRoot $ndk
    if (-not $glslc) {
        throw 'glslc not found. Pass -GlslcPath, set AURORA_GLSLC, or pass -SkipShader (the Rust build does not need SPIR-V).'
    }
}
Add-Content -LiteralPath $script:Log -Value ("ndk: " + $ndk)
Add-Content -LiteralPath $script:Log -Value ("clang++: " + $clang)

Write-Step 'Rust target availability'
$rustup = Get-Command rustup -ErrorAction SilentlyContinue
$installedTargets = @()
if ($rustup) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $installedTargets = @(& rustup target list --installed 2>&1)
    $ErrorActionPreference = $previous
}
if ($installedTargets -contains $RustTarget) {
    Write-Host "   $RustTarget is installed"
} elseif ($BuildStd) {
    Write-Host "   $RustTarget is not installed; -BuildStd builds std with nightly"
} else {
    Write-Warning "$RustTarget is not installed. Run 'rustup target add $RustTarget', or pass -BuildStd with a nightly toolchain."
}

# ---------------------------------------------------------------------------
# 2. Source ABI and strict-independence probes
# ---------------------------------------------------------------------------
Write-Step 'source ABI probe (336-byte block, std430, local_size 64)'
$required = @(
    @{ Path = $harmonySource; Pattern = 'const _: \(\) = assert!\(OHOS_PIXEL_FUSION_UNIFORMS_BYTES == 336\);'; What = '336-byte compile-time uniform assertion' };
    @{ Path = $harmonySource; Pattern = 'OHOS_VK_LOCAL_SIZE_X: u32 = 64'; What = '64-invocation local size constant' };
    @{ Path = $harmonySource; Pattern = 'OHOS_PIXEL_FUSION_ENTRY: &str = "aurora_fused_rgba8_ohos"'; What = 'logical kernel entry' };
    @{ Path = $shaderSource; Pattern = '#define PIXEL_FUSION_MAX_OPS 16'; What = 'shader op ceiling 16' };
    @{ Path = $shaderSource; Pattern = 'layout\(std430, set = 0, binding = 0\) readonly buffer PixelFusionUniformsBlock'; What = 'std430 uniform block' };
    @{ Path = $shaderSource; Pattern = 'PixelFusionOp ops\[PIXEL_FUSION_MAX_OPS\]'; What = 'ordered descriptor array' };
    @{ Path = $shaderSource; Pattern = 'aurora_fused_rgba8_ohos'; What = 'per-pixel entry function' }
)
foreach ($check in $required) {
    if (-not (Test-Path -LiteralPath $check.Path)) { throw "missing source file: $($check.Path)" }
    $text = Get-Content -LiteralPath $check.Path -Raw
    if ($text -notmatch $check.Pattern) {
        throw "source ABI probe failed: $($check.What) missing from $($check.Path)"
    }
}
$shaderText = Get-Content -LiteralPath $shaderSource -Raw
if ($shaderText -match '#extension') {
    throw 'source ABI probe failed: the OHOS shader must stay core Vulkan (found a GLSL extension directive)'
}

Write-Step 'strict-independence probe (no Android/QNN symbols)'
$forbidden = @(
    '#include <android/',
    '#include <jni.h>',
    'AHardwareBuffer_',
    'ANativeWindow_',
    'JNIEnv',
    'jobject',
    'QnnBackend_create',
    'QnnGraph_execute',
    'libQnnHtp',
    'AThermal_',
    'APerformanceHint_',
    'dlopen(',
    'dlsym('
)
foreach ($file in @($harmonySource, $shaderSource, $napiSource)) {
    if (-not (Test-Path -LiteralPath $file)) { throw "missing source file: $file" }
    $text = Get-Content -LiteralPath $file -Raw
    foreach ($token in $forbidden) {
        if ($text.Contains($token)) {
            throw "strict-independence probe failed: '$token' found in $file"
        }
    }
}
Write-Host '   no Android/QNN symbols in the scanned OHOS sources'

# ---------------------------------------------------------------------------
# 3. SPIR-V compilation
# ---------------------------------------------------------------------------
if (-not $SkipShader) {
    Write-Step 'compile OHOS Vulkan compute shader'
    Invoke-Native $glslc @('--target-env', 'vulkan1.0', '-o', $spvPath, $shaderSource) 'glslc --target-env vulkan1.0'
    $bytes = [System.IO.File]::ReadAllBytes($spvPath)
    if ($bytes.Length -lt 20) { throw "SPIR-V output is too short: $spvPath" }
    $magic = [System.BitConverter]::ToUInt32($bytes, 0)
    if ($magic -ne 0x07230203) { throw ("SPIR-V magic mismatch: 0x{0:X8}" -f $magic) }
    Write-Host ("   SPIR-V magic OK, {0} bytes" -f $bytes.Length)
} else {
    Write-Host '   shader compilation skipped (-SkipShader)'
}

# ---------------------------------------------------------------------------
# 4. Host ABI tests
# ---------------------------------------------------------------------------
if (-not $SkipHostTests) {
    Invoke-Native $cargo @('test', '-p', 'aurora-portrait', '--lib', '--locked', 'harmony_ohos', '--', '--test-threads=1') 'host harmony_ohos unit tests'
} else {
    Write-Host '   host tests skipped (-SkipHostTests)'
}

# ---------------------------------------------------------------------------
# 5. Rust static library for the OHOS target
# ---------------------------------------------------------------------------
$env:CARGO_TARGET_DIR = $TargetDir
$buildArgs = @()
if ($BuildStd) { $buildArgs += @('+nightly', '-Z', 'build-std=std,panic_abort') }
$buildArgs += @('rustc', '-p', 'aurora-portrait', '--lib', '--target', $RustTarget, '--locked', '--message-format=short')
if ($BuildProfile -eq 'release') { $buildArgs += '--release' }
if ($Jobs -gt 0) { $buildArgs += @('-j', "$Jobs") }
$buildArgs += @('--', '--crate-type', 'staticlib')
Invoke-Native $cargo $buildArgs 'cargo rustc --crate-type staticlib'

$profileDir = if ($BuildProfile -eq 'release') { 'release' } else { 'debug' }
$staticLib = Join-Path $TargetDir (Join-Path $RustTarget (Join-Path $profileDir 'libaurora_portrait.a'))
if (-not (Test-Path -LiteralPath $staticLib)) {
    $hit = Get-ChildItem -LiteralPath $TargetDir -Recurse -Filter 'libaurora_portrait.a' -File -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($hit) {
        $staticLib = $hit.FullName
    } else {
        throw "static library not produced: expected $staticLib"
    }
}
Write-Host ("   static library: {0} ({1} bytes)" -f $staticLib, (Get-Item -LiteralPath $staticLib).Length)

# ---------------------------------------------------------------------------
# 6. NAPI shared object
# ---------------------------------------------------------------------------
if (-not $SkipNativeLink) {
    Write-Step 'link libaurora_portrait_ohos.so'
    if (-not (Test-Path -LiteralPath $napiSource)) { throw "missing NAPI source: $napiSource" }
    $napiLibs = @(Get-ChildItem -LiteralPath (Join-Path $sysroot 'usr/lib') -Recurse -Filter 'libace_napi*.so' -File -ErrorAction SilentlyContinue)
    $linkArgs = @(
        '-shared', '-fPIC', '-O2', '-std=c++17',
        '--target=aarch64-linux-ohos',
        "--sysroot=$sysroot",
        "-I$(Join-Path $sysroot 'usr/include')",
        "-I$(Join-Path $repo 'crates/portrait/native/include')",
        $napiSource,
        '-Wl,--whole-archive', $staticLib, '-Wl,--no-whole-archive',
        '-Wl,-soname,libaurora_portrait_ohos.so'
    )
    if ($napiLibs.Count -gt 0) {
        $napiDir = Split-Path -LiteralPath ($napiLibs[0].FullName) -Parent
        $linkArgs += @("-L$napiDir", '-lace_napi.z')
    } else {
        Write-Warning 'libace_napi.z.so not found in the NDK sysroot; NAPI symbols stay undefined until load time.'
    }
    $linkArgs += @('-lm', '-ldl', '-lpthread', '-o', $soPath)
    Invoke-Native $clang $linkArgs 'OHOS clang++ link'
    if (-not (Test-Path -LiteralPath $soPath)) { throw "shared object not produced: $soPath" }
    Write-Host ("   shared object: {0} ({1} bytes)" -f $soPath, (Get-Item -LiteralPath $soPath).Length)
} else {
    Write-Host '   native link skipped (-SkipNativeLink)'
}

# ---------------------------------------------------------------------------
# 7. ELF / symbol probe
# ---------------------------------------------------------------------------
if (-not $SkipNativeLink) {
    $readelf = Resolve-Tool -NdkRoot $ndk -Name 'llvm-readelf'
    if ($readelf) {
        Write-Step 'ELF probe'
        $header = Invoke-Capture $readelf @('-h', $soPath) 'llvm-readelf -h'
        if ($header -notmatch 'Class:\s+ELF64') { throw "OHOS artifact is not ELF64:`n$header" }
        if ($header -notmatch 'Machine:\s+AArch64') { throw "OHOS artifact is not AArch64:`n$header" }
        $dynamic = Invoke-Capture $readelf @('-d', $soPath) 'llvm-readelf -d'
        foreach ($bad in @('libandroid.so', 'liblog.so', 'libQnn', 'libcdsprpc')) {
            if ($dynamic.Contains($bad)) {
                throw "ELF probe failed: OHOS artifact depends on Android/vendor library '$bad'"
            }
        }
        $nm = Resolve-Tool -NdkRoot $ndk -Name 'llvm-nm'
        if ($nm) {
            $symbols = Invoke-Capture $nm @('-D', '--defined-only', $soPath) 'llvm-nm -D'
            foreach ($symbol in @('aurora_session_create', 'aurora_process_rgba8', 'aurora_capabilities_json')) {
                if ($symbols -notmatch ("\b" + [regex]::Escape($symbol) + "\b")) {
                    throw "ELF probe failed: FFI symbol '$symbol' is not exported by $soPath"
                }
            }
            Write-Host '   ELF64 AArch64, FFI symbols exported, no Android NEEDED libraries'
        } else {
            Write-Warning 'llvm-nm not found; exported-symbol probe skipped.'
        }
        $elfProbed = $true
    } else {
        Write-Warning 'llvm-readelf not found; ELF probe skipped.'
    }
}

# ---------------------------------------------------------------------------
# 8. Report
# ---------------------------------------------------------------------------
$clangVersion = (Invoke-Capture $clang @('--version') 'clang++ --version').Split("`n")[0]
$glslcVersion = 'skipped'
if ($glslc) { $glslcVersion = (Invoke-Capture $glslc @('--version') 'glslc --version').Split("`n")[0] }

$hashLines = @()
foreach ($artifact in @($spvPath, $soPath, $staticLib)) {
    if ($artifact -and (Test-Path -LiteralPath $artifact)) {
        $item = Get-Item -LiteralPath $artifact
        $hashLines += ((Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash + '  ' + $item.Name)
    }
}
$hashPath = Join-Path $OutDir 'SHA256SUMS.txt'
$hashLines | Set-Content -LiteralPath $hashPath -Encoding UTF8

$gitRev = try { (& git -C $repo rev-parse HEAD 2>$null) } catch { $null }
if (-not $gitRev) { $gitRev = 'unknown (no git repository)' }
$hostTests = if ($SkipHostTests) { 'SKIPPED' } else { 'PASS (cargo test --lib harmony_ohos)' }
$elfResult = if ($elfProbed) { 'PASS (ELF64 AArch64, FFI symbols exported, no Android NEEDED libraries)' } else { 'SKIPPED' }
$info = @(
    "artifacts         : see SHA256SUMS.txt in $(Split-Path -LiteralPath $hashPath -Parent)"
    "git revision      : $gitRev"
    "built at          : $(Get-Date -Format o)"
    "rust target       : $RustTarget ($BuildProfile)"
    "host toolchain    : $((& rustc -vV) -join ' ')"
    "ohos ndk          : $ndk"
    "clang++           : $clangVersion"
    "glslc             : $glslcVersion"
    "static library    : $staticLib"
    "shared object     : $(if ($SkipNativeLink) { 'SKIPPED' } else { $soPath })"
    "spir-v            : $(if ($SkipShader) { 'SKIPPED' } else { $spvPath })"
    "source abi probe  : PASS (336-byte PixelFusionUniforms, std430, local_size 64)"
    "independence probe: PASS (no Android/QNN symbols in the scanned OHOS sources)"
    "host tests        : $hostTests"
    "elf probe         : $elfResult"
    "evidence          : build/ABI probe only; no OHOS device execution, pixel parity or performance is claimed"
)
$infoPath = Join-Path $OutDir 'BUILD-INFO.txt'
$info | Set-Content -LiteralPath $infoPath -Encoding UTF8
$info | ForEach-Object { Write-Host $_ }
Write-Host ''
Write-Host "report: $infoPath"
Write-Host "hashes: $hashPath"
