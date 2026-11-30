#requires -Version 5.1
<#
.SYNOPSIS
    Collects and gates interactive latency on the Windows RTX 4070 Ti machine.

.DESCRIPTION
    This script is the Windows half of the A06 dual-machine profiling gate. It
    does two things and never confuses them:

      1. capture (optional)  runs a per-frame harness you supply and samples
         nvidia-smi telemetry while it runs. The harness must write the frame
         evidence itself; this script does not invent timings. A harness that
         exits non-zero, exceeds -HarnessTimeoutSeconds, or exits 0 without
         refreshing the samples file is a FAIL: a stale evidence file from an
         earlier run is never accepted as this run.
      2. gate                reads the frame evidence, computes nearest-rank
         P50/P95/P99 and enforces the sample and request-accounting rules.

    The gate refuses to call a run clean when the request ledger is incomplete.
    Input, coalesce, cancel and drop counters are mandatory, not optional, so a
    low P95 cannot be manufactured by silently throwing requests away:

      * wall-clock warm samples must be >= 100 (-WarmSamples);
      * P99 needs >= 300 warm samples (-P99Samples); between 100 and 299 the
        run is CONDITIONAL and p99Sufficient is false, never silently PASS;
      * input_events, queued_requests, coalesced_inputs, cancelled_requests,
        dropped_results and recorded_frames must all be present;
      * recorded + cancelled + dropped must equal queued (unaccounted = 0);
      * a run with any cancelled or dropped request is CONDITIONAL at best, and
        FAIL when -StrictNoDrops is set;
      * presentation latency requires a measured present. Proxy frames are
        summarised separately and can only produce CONDITIONAL.

    Accepted evidence shapes (JSON):

      A. { "frames": [FrameTrace...], "counters": { ... } }
         Preferred. FrameTrace is the serde shape of
         crates/engine/src/perf_report.rs: frame_id, request, marks_nanos,
         present. counters uses InteractionCounters field names.
      B. { "latency_ms": [ ... ], "counters": { ... },
           "warmup_frames": 10, "present_source": "measured" }
         A flat list already reduced by a harness.
      C. { "schema_version": "aurora.interaction_frame.v1", "summary": {...} }
         A FrameInteractionReport. Accepted for analysis, but a summary cannot
         prove the warm sample count, so it is CONDITIONAL at best.

    Device attestation: nvidia-smi must report an RTX 4070 Ti. Without that the
    gate is BLOCKED (exit 2) unless -SkipDeviceCheck is passed, in which case
    the result records that device attestation was skipped.

    Exit codes: 0 PASS, 1 FAIL, 2 BLOCKED, 3 CONDITIONAL.

.PARAMETER SamplesPath
    Frame evidence JSON. Required unless -Harness is supplied and writes it.

.PARAMETER Harness
    Executable that produces SamplesPath. Optional; when present it is launched
    before the evidence is read.

.PARAMETER HarnessArgumentLine
    Raw argument string for -Harness. Quoting is the caller's responsibility.

.PARAMETER PresentMonCsv
    Optional PresentMon CSV. Its MsBetweenPresents column is summarised as
    display-cadence corroboration only; it is never used as input-to-present
    latency and never affects the gate verdict.

.PARAMETER OutDir
    Directory for profile-rtx4070ti.json, profile-rtx4070ti.txt and optional
    telemetry.csv. Defaults to <repo>/target/profiles/rtx4070ti.

.PARAMETER WarmSamples
    Minimum warm samples for a PASS. Default 100.

.PARAMETER P99Samples
    Minimum warm samples for a stable P99. Default 300.

.PARAMETER WarmupFrames
    Leading samples discarded as cold. Default 10. Use 0 for a pre-warmed list.

.PARAMETER MaxP95Ms / MaxP99Ms
    Optional absolute ceilings. 0 disables the check.

.PARAMETER BaselinePath
    Earlier profile-rtx4070ti.json. Warm P95/P99 regression above
    -MaxRegressionPercent fails the gate.

.PARAMETER MaxRegressionPercent
    Allowed regression against -BaselinePath. Default 10.

.PARAMETER StrictNoDrops
    Fail instead of CONDITIONAL when any request was cancelled or dropped.

.PARAMETER AssumeMeasuredPresent
    Flat evidence without a present_source is treated as measured. Without this
    switch such evidence is CONDITIONAL because the presentation boundary is
    unattested.

.PARAMETER SkipDeviceCheck
    Analyse even when nvidia-smi does not report an RTX 4070 Ti. Recorded.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/profile_rtx4070ti.ps1 `
        -SamplesPath target/profiles/rtx4070ti/frames.json -StrictNoDrops

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/profile_rtx4070ti.ps1 `
        -Harness target/release/examples/profile_harness.exe `
        -HarnessArgumentLine "--frames 400 --out target/profiles/rtx4070ti/frames.json" `
        -SamplesPath target/profiles/rtx4070ti/frames.json
#>
[CmdletBinding()]
param(
    [string]$SamplesPath = '',
    [string]$Harness = '',
    [string]$HarnessArgumentLine = '',
    [string]$PresentMonCsv = '',
    [string]$OutDir = '',
    [int]$WarmSamples = 100,
    [int]$P99Samples = 300,
    [int]$WarmupFrames = 10,
    [double]$MaxP95Ms = 0,
    [double]$MaxP99Ms = 0,
    [string]$BaselinePath = '',
    [double]$MaxRegressionPercent = 10,
    [switch]$StrictNoDrops,
    [switch]$AssumeMeasuredPresent,
    [switch]$SkipDeviceCheck,
    [int]$HarnessTimeoutSeconds = 900
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# All output is 7-bit ASCII so Windows PowerShell 5.1 reads this file the same
# way under any ANSI code page. Evidence is written UTF-8 without BOM.
$script:Repo = Split-Path -Parent $PSScriptRoot
$script:Utf8NoBom = New-Object 'System.Text.UTF8Encoding' -ArgumentList $false
$script:ProfileSchema = 'aurora-studio-profile-run/1'
$script:RequiredCounters = @(
    'input_events', 'queued_requests', 'coalesced_inputs',
    'cancelled_requests', 'dropped_results', 'recorded_frames'
)

if ($WarmSamples -lt 1) { throw '-WarmSamples must be at least 1' }
if ($P99Samples -lt 1) { throw '-P99Samples must be at least 1' }
if ($P99Samples -lt $WarmSamples) { throw '-P99Samples must be >= -WarmSamples' }
if ($WarmupFrames -lt 0) { throw '-WarmupFrames must be >= 0' }
if ($MaxRegressionPercent -lt 0) { throw '-MaxRegressionPercent must be >= 0' }
if (-not $OutDir) { $OutDir = Join-Path $script:Repo 'target/profiles/rtx4070ti' }

# ---------------------------------------------------------------------------
# Small helpers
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

function Write-Utf8File {
    param([string]$Path, [string]$Text)
    $parent = Split-Path -Parent $Path
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    [System.IO.File]::WriteAllText($Path, $Text, $script:Utf8NoBom)
}

function Get-NearestRankPercentile {
    param([double[]]$Sorted, [double]$Percent)
    $count = $Sorted.Count
    if ($count -eq 0) { return $null }
    $rank = [int][math]::Ceiling(($Percent / 100.0) * $count)
    if ($rank -lt 1) { $rank = 1 }
    if ($rank -gt $count) { $rank = $count }
    return [double]$Sorted[$rank - 1]
}

function Get-Statistics {
    param([double[]]$Values)
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    $sorted = [double[]]$Values.Clone()
    [System.Array]::Sort($sorted)
    $sum = 0.0
    foreach ($value in $sorted) { $sum += $value }
    return [ordered]@{
        count = $sorted.Count
        minMs = [double]$sorted[0]
        maxMs = [double]$sorted[$sorted.Count - 1]
        meanMs = ($sum / $sorted.Count)
        p50Ms = (Get-NearestRankPercentile -Sorted $sorted -Percent 50)
        p95Ms = (Get-NearestRankPercentile -Sorted $sorted -Percent 95)
        p99Ms = (Get-NearestRankPercentile -Sorted $sorted -Percent 99)
        percentileMethod = 'nearest-rank: index = ceil(p/100 * n) - 1'
    }
}

function Add-Check {
    param($List, [string]$Id, [string]$Status, [string]$Detail)
    $List.Add([ordered]@{ id = $Id; status = $Status; detail = $Detail })
}

function Get-PropertyValue {
    param($Object, [string]$Name)
    if ($null -eq $Object) { return $null }
    if ($Object -is [System.Collections.IDictionary]) {
        if ($Object.Contains($Name)) { return $Object[$Name] }
        return $null
    }
    # Index the member collection instead of enumerating .Name. A JSON scalar
    # (number/boolean) and an empty object {} have no members, and enumerating
    # .Name on them throws PropertyNotFoundStrict under Set-StrictMode. The
    # indexer returns $null for a missing member, so malformed counters become
    # 'missing' (a FAIL with evidence) rather than an uncaught exception.
    $property = $Object.PSObject.Properties[$Name]
    if ($null -ne $property) { return $property.Value }
    return $null
}

function Convert-ToDoubleOrNull {
    param($Value)
    if ($null -eq $Value) { return $null }
    try { return [double]$Value } catch { return $null }
}

function ConvertToCountOrNull {
    # Counts must be JSON integers. A bare [int64] cast would accept the string
    # "320" and round 320.9 to 321, which the POSIX gate (as_count: isinstance
    # int, not bool) rejects; mirror that strictness so both scripts agree.
    param($Value)
    if ($null -eq $Value) { return $null }
    if ($Value -is [bool]) { return $null }
    if ($Value -is [string]) { return $null }
    if ($Value -is [double] -or $Value -is [single] -or $Value -is [decimal]) { return $null }
    if (-not $Value.GetType().IsPrimitive) { return $null }
    try {
        $number = [int64]$Value
    } catch {
        return $null
    }
    if ($number -lt 0) { return $null }
    return $number
}

function Format-CountOrUnknown {
    param($Value)
    if ($null -eq $Value) { return 'unknown' }
    return $Value
}

function Format-CountedSumOrUnknown {
    param($Left, $Right)
    if ($null -eq $Left -or $null -eq $Right) { return 'unknown (counters incomplete)' }
    return ([int64]$Left + [int64]$Right)
}

# ---------------------------------------------------------------------------
# Device attestation
# ---------------------------------------------------------------------------
function Get-NvidiaFacts {
    $facts = [ordered]@{
        available = $false
        name = ''
        driver = ''
        memoryTotalMiB = $null
        gpuMatches = $false
        error = ''
    }
    $smi = Find-Executable 'nvidia-smi'
    if (-not $smi) {
        $facts.error = 'nvidia-smi not found on PATH'
        return $facts
    }
    $previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $raw = & $smi '--query-gpu=name,driver_version,memory.total' '--format=csv,noheader' 2>$null
        if ($LASTEXITCODE -ne 0 -or $null -eq $raw) {
            $facts.error = 'nvidia-smi query failed'
            return $facts
        }
        $facts.available = $true
        $lines = @($raw | Where-Object { $_ -and $_.Trim() })
        $chosen = $null
        foreach ($line in $lines) {
            if ($line -match 'RTX\s*4070\s*Ti') { $chosen = $line; break }
        }
        if ($null -eq $chosen -and $lines.Count -gt 0) { $chosen = $lines[0] }
        if ($chosen) {
            $parts = @($chosen -split ',')
            if ($parts.Count -ge 1) { $facts.name = $parts[0].Trim() }
            if ($parts.Count -ge 2) { $facts.driver = $parts[1].Trim() }
            if ($parts.Count -ge 3) {
                $mem = [regex]::Match($parts[2], '([0-9]+)')
                if ($mem.Success) { $facts.memoryTotalMiB = [int]$mem.Groups[1].Value }
            }
            $facts.gpuMatches = ($facts.name -match 'RTX\s*4070\s*Ti')
        }
        return $facts
    } catch {
        $facts.error = $_.Exception.Message
        return $facts
    } finally {
        $ErrorActionPreference = $previous
    }
}

# ---------------------------------------------------------------------------
# Optional capture: run the harness and sample GPU telemetry
# ---------------------------------------------------------------------------
function Invoke-HarnessWithTelemetry {
    param([string]$Executable, [string]$ArgumentLine, [string]$TelemetryPath, [int]$TimeoutSeconds)
    $started = Get-Date
    # System.Diagnostics.Process is used instead of Start-Process: on Windows
    # PowerShell 5.1 Start-Process -PassThru without -Wait leaves ExitCode null,
    # and its -ArgumentList rejects an empty string. UseShellExecute=$false
    # keeps the child attached to this console.
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $Executable
    $startInfo.Arguments = $ArgumentLine
    $startInfo.UseShellExecute = $false
    $process = [System.Diagnostics.Process]::Start($startInfo)
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add('timestamp,name,temperature_gpu,power_draw_w,clock_sm_mhz,utilization_gpu_percent,memory_used_mib')
    $smi = Find-Executable 'nvidia-smi'
    $timedOut = $false
    while (-not $process.HasExited) {
        if ($smi) {
            $previous = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                $sample = & $smi '--query-gpu=timestamp,name,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used' '--format=csv,noheader,nounits' 2>$null
                if ($LASTEXITCODE -eq 0 -and $sample) {
                    foreach ($line in @($sample)) {
                        if ($line -and $line.Trim()) {
                            $lines.Add(($line -replace ',\s+', ','))
                        }
                    }
                }
            } catch {
                # Telemetry is corroboration only; a sampling failure must not
                # invalidate the frame evidence.
            } finally {
                $ErrorActionPreference = $previous
            }
        }
        if (((Get-Date) - $started).TotalSeconds -gt $TimeoutSeconds) {
            $timedOut = $true
            # .NET Framework has no Kill(entireProcessTree). taskkill /T /F is
            # the reliable way to stop a batch/launcher harness together with
            # the child it spawned, otherwise the timeout returns but the tree
            # keeps running and skews the machine.
            try {
                $killer = Start-Process -FilePath 'taskkill.exe' -ArgumentList ('/PID {0} /T /F' -f $process.Id) -NoNewWindow -PassThru -Wait
                if ($killer.ExitCode -ne 0) { try { $process.Kill() } catch { } }
            } catch {
                try { $process.Kill() } catch { }
            }
            break
        }
        Start-Sleep -Milliseconds 500
    }
    $process.WaitForExit()
    $exitCode = $null
    try { $exitCode = $process.ExitCode } catch { $exitCode = $null }
    if ($TelemetryPath -and $lines.Count -gt 1) {
        Write-Utf8File -Path $TelemetryPath -Text (($lines -join "`n") + "`n")
    }
    return [ordered]@{
        exitCode = $exitCode
        timedOut = $timedOut
        telemetrySamples = [math]::Max(0, $lines.Count - 1)
    }
}

# ---------------------------------------------------------------------------
# PresentMon corroboration (display cadence only)
# ---------------------------------------------------------------------------
function Get-PresentMonFacts {
    param([string]$Path)
    if (-not $Path) { return $null }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return [ordered]@{ status = 'missing'; path = $Path; note = 'file not found' }
    }
    try {
        $rows = @(Import-Csv -LiteralPath $Path)
    } catch {
        return [ordered]@{ status = 'unreadable'; path = $Path; note = $_.Exception.Message }
    }
    if ($rows.Count -eq 0) {
        return [ordered]@{ status = 'empty'; path = $Path; note = 'no rows' }
    }
    $column = $null
    foreach ($name in $rows[0].PSObject.Properties.Name) {
        if ($name -match 'MsBetweenPresents') { $column = $name; break }
    }
    if (-not $column) {
        return [ordered]@{ status = 'missing-column'; path = $Path; note = 'MsBetweenPresents column not found' }
    }
    $values = New-Object System.Collections.Generic.List[double]
    foreach ($row in $rows) {
        $value = Convert-ToDoubleOrNull (Get-PropertyValue $row $column)
        if ($null -ne $value -and $value -ge 0) { $values.Add($value) }
    }
    $stats = Get-Statistics -Values $values.ToArray()
    return [ordered]@{
        status = 'parsed'
        path = $Path
        column = $column
        stats = $stats
        note = 'Display cadence corroboration only. This is not input-to-present latency and it never affects the gate verdict.'
    }
}

# ---------------------------------------------------------------------------
# Evidence parsing
# ---------------------------------------------------------------------------
function Read-Evidence {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "evidence file not found: $Path"
    }
    $text = Get-Content -LiteralPath $Path -Raw
    if (-not $text -or -not $text.Trim()) { throw "evidence file is empty: $Path" }
    return ($text | ConvertFrom-Json)
}

function Get-FrameLatencyMs {
    param($Frame)
    $marks = @(Get-PropertyValue $Frame 'marks_nanos')
    if ($marks.Count -lt 10) { return $null }
    $present = [string](Get-PropertyValue $Frame 'present')
    $endIndex = -1
    if ($present -eq 'measured') { $endIndex = 9 }
    elseif ($present -eq 'present_proxy') { $endIndex = 8 }
    else { return $null }
    $start = Convert-ToDoubleOrNull $marks[0]
    $end = Convert-ToDoubleOrNull $marks[$endIndex]
    if ($null -eq $start -or $null -eq $end) { return $null }
    if ($end -lt $start) { return $null }
    return (($end - $start) / 1000000.0)
}

function Test-CounterObject {
    # Only a JSON object can carry counters. A number, boolean, string or array
    # is not an empty counters object: the POSIX gate treats it as 'no counters
    # object', and both scripts must report the same shape.
    param($Object)
    if ($null -eq $Object) { return $false }
    if ($Object -is [System.Collections.IDictionary]) { return $true }
    if ($Object -is [System.Management.Automation.PSCustomObject]) { return $true }
    return $false
}

function Get-CountersFromObject {
    param($Object)
    $result = [ordered]@{}
    $missing = New-Object System.Collections.Generic.List[string]
    foreach ($key in $script:RequiredCounters) {
        $number = ConvertToCountOrNull (Get-PropertyValue $Object $key)
        if ($null -eq $number) {
            $missing.Add($key)
            $result[$key] = $null
        } else {
            $result[$key] = $number
        }
    }
    return [pscustomobject]@{ Counters = $result; Missing = $missing.ToArray() }
}

# ---------------------------------------------------------------------------
# Resolve output and run the optional capture first
# ---------------------------------------------------------------------------
$telemetryPath = Join-Path $OutDir 'telemetry.csv'
$capture = $null
$samplesStampBeforeCapture = $null
if ($Harness) {
    if (-not (Test-Path -LiteralPath $Harness -PathType Leaf)) {
        throw "-Harness not found: $Harness"
    }
    if ($SamplesPath -and (Test-Path -LiteralPath $SamplesPath -PathType Leaf)) {
        $samplesStampBeforeCapture = (Get-Item -LiteralPath $SamplesPath).LastWriteTimeUtc
    }
    Write-Host ("capture: launching {0}" -f $Harness)
    $capture = Invoke-HarnessWithTelemetry -Executable $Harness -ArgumentLine $HarnessArgumentLine -TelemetryPath $telemetryPath -TimeoutSeconds $HarnessTimeoutSeconds
    Write-Host ("capture: exit {0}, telemetry samples {1}, timed out {2}" -f $capture.exitCode, $capture.telemetrySamples, $capture.timedOut)
}

$nvidia = Get-NvidiaFacts
$deviceBlocked = $false
if (-not $SkipDeviceCheck) {
    if (-not $nvidia.available -or -not $nvidia.gpuMatches) {
        $deviceBlocked = $true
    }
}

$checks = New-Object System.Collections.Generic.List[object]
$notes = New-Object System.Collections.Generic.List[string]
$gateStatus = 'PASS'

if ($deviceBlocked) {
    Add-Check $checks 'device-attestation' 'FAIL' ("nvidia-smi reports '{0}', not an RTX 4070 Ti" -f $nvidia.name)
} elseif ($SkipDeviceCheck) {
    Add-Check $checks 'device-attestation' 'SKIP' 'device attestation skipped by -SkipDeviceCheck'
    $notes.Add('Device attestation was skipped; this run is not attributable to the RTX 4070 Ti machine.')
} else {
    Add-Check $checks 'device-attestation' 'PASS' ("{0}, driver {1}" -f $nvidia.name, $nvidia.driver)
}

# ---------------------------------------------------------------------------
# Load evidence
# ---------------------------------------------------------------------------
$evidence = $null
$evidenceError = ''
if ($SamplesPath) {
    try {
        $evidence = Read-Evidence -Path $SamplesPath
    } catch {
        $evidenceError = $_.Exception.Message
    }
} else {
    $evidenceError = 'no -SamplesPath supplied'
}

$shape = 'none'
$frames = @()
$flatValues = @()
$summary = $null
$countersObject = $null
$presentSource = 'unspecified'
$warmup = $WarmupFrames
$measuredValues = New-Object System.Collections.Generic.List[double]
$proxyValues = New-Object System.Collections.Generic.List[double]
$counterSource = 'none'
$warmCountKnown = $true
$p99FromAllFrames = $false

if ($null -ne $evidence) {
    if ($evidence -is [System.Array]) {
        $shape = 'frames'
        $frames = @($evidence)
    } elseif ($null -ne (Get-PropertyValue $evidence 'frames')) {
        $shape = 'frames+counters'
        $frames = @(Get-PropertyValue $evidence 'frames')
        $countersObject = Get-PropertyValue $evidence 'counters'
    } elseif ($null -ne (Get-PropertyValue $evidence 'summary')) {
        $shape = 'interaction-summary'
        $summary = Get-PropertyValue $evidence 'summary'
        $countersObject = Get-PropertyValue $summary 'counters'
    } elseif ($null -ne (Get-PropertyValue $evidence 'latency_ms')) {
        $shape = 'flat'
        $flatValues = @(Get-PropertyValue $evidence 'latency_ms')
        $countersObject = Get-PropertyValue $evidence 'counters'
        $sourceValue = Get-PropertyValue $evidence 'present_source'
        if ($null -eq $sourceValue) { $sourceValue = Get-PropertyValue $evidence 'present' }
        if ($null -ne $sourceValue) { $presentSource = [string]$sourceValue }
        $warmupValue = Get-PropertyValue $evidence 'warmup_frames'
        if ($null -ne $warmupValue) {
            try {
                $candidate = [int]$warmupValue
                if ($candidate -ge 0) { $warmup = $candidate }
            } catch { }
        }
    } else {
        $evidenceError = 'unrecognised evidence shape: expected frames+counters, latency_ms+counters or an aurora.interaction_frame.v1 summary'
    }
}

# ---------------------------------------------------------------------------
# Turn the evidence into measured / proxy sample vectors
# ---------------------------------------------------------------------------
if ($shape -eq 'frames' -or $shape -eq 'frames+counters') {
    foreach ($frame in $frames) {
        $present = [string](Get-PropertyValue $frame 'present')
        $latency = Get-FrameLatencyMs -Frame $frame
        if ($null -eq $latency) { continue }
        if ($present -eq 'measured') { $measuredValues.Add($latency) }
        elseif ($present -eq 'present_proxy') { $proxyValues.Add($latency) }
    }
    $presentSource = 'measured'
    if ($proxyValues.Count -gt 0) { $presentSource = 'measured+proxy' }
    if ($measuredValues.Count -eq 0 -and $proxyValues.Count -gt 0) { $presentSource = 'proxy' }
    if ($measuredValues.Count -eq 0 -and $proxyValues.Count -eq 0) { $presentSource = 'none-observable' }
    if ($null -eq $countersObject) {
        # Derive what the per-frame request records can prove. dropped_results
        # is not in a frame record, so the ledger cannot be attested. A supplied
        # value that is not an object (a number, boolean, string or array) is
        # not derived here either: it stays 'supplied' and fails the counter
        # check, matching the POSIX gate.
        $derived = [ordered]@{
            input_events = [int64]0; queued_requests = [int64]0; coalesced_inputs = [int64]0
            cancelled_requests = [int64]0; dropped_results = $null; recorded_frames = [int64]$frames.Count
        }
        foreach ($frame in $frames) {
            $request = Get-PropertyValue $frame 'request'
            if ($null -eq $request) { continue }
            $input = Convert-ToDoubleOrNull (Get-PropertyValue $request 'input_events')
            $cancelledInputs = Convert-ToDoubleOrNull (Get-PropertyValue $request 'cancelled_input_events')
            $queueEntries = Convert-ToDoubleOrNull (Get-PropertyValue $request 'queue_entries')
            $cancelled = Convert-ToDoubleOrNull (Get-PropertyValue $request 'cancelled_requests')
            $coalesced = Convert-ToDoubleOrNull (Get-PropertyValue $request 'coalesced_inputs')
            if ($null -ne $input) { $derived.input_events += [int64]$input }
            if ($null -ne $cancelledInputs) { $derived.input_events += [int64]$cancelledInputs }
            if ($null -ne $queueEntries) { $derived.queued_requests += [int64]$queueEntries }
            if ($null -ne $cancelled) {
                $derived.queued_requests += [int64]$cancelled
                $derived.cancelled_requests += [int64]$cancelled
            }
            if ($null -ne $coalesced) { $derived.coalesced_inputs += [int64]$coalesced }
        }
        $countersObject = [pscustomobject]$derived
        $counterSource = 'derived-from-frames'
        $notes.Add('No top-level counters object was supplied. input/queued/coalesce/cancel were derived from per-frame records, but dropped_results cannot be derived, so the ledger is not attested.')
    } else {
        $counterSource = 'supplied'
    }
} elseif ($shape -eq 'interaction-summary') {
    $presentSource = 'measured'
    $measuredCount = Convert-ToDoubleOrNull (Get-PropertyValue $summary 'measured_present_frames')
    $proxyCount = Convert-ToDoubleOrNull (Get-PropertyValue $summary 'present_proxy_frames')
    if ($null -ne $proxyCount -and $proxyCount -gt 0) { $presentSource = 'measured+proxy' }
    if (($null -eq $measuredCount -or $measuredCount -le 0) -and $null -ne $proxyCount -and $proxyCount -gt 0) { $presentSource = 'proxy' }
    $counterSource = 'supplied'
    $warmCountKnown = $false
    $p99FromAllFrames = $true
    $notes.Add('Summary-only evidence cannot prove how many samples were warm; the measured frame count is an upper bound. This is CONDITIONAL at best.')
} elseif ($shape -eq 'flat') {
    foreach ($value in $flatValues) {
        $number = Convert-ToDoubleOrNull $value
        if ($null -ne $number -and $number -ge 0) {
            if ($presentSource -eq 'present_proxy') { $proxyValues.Add($number) }
            else { $measuredValues.Add($number) }
        }
    }
    if ($presentSource -eq 'unspecified') {
        if ($AssumeMeasuredPresent) {
            $presentSource = 'measured'
            $notes.Add('present_source was absent; -AssumeMeasuredPresent treated the flat list as measured. This is an explicit assumption, not an observation.')
        } else {
            $notes.Add('present_source was absent; the flat list is analysed but cannot be called presentation latency.')
        }
    }
    $counterSource = 'supplied'
}

# ---------------------------------------------------------------------------
# Counters and anti-cheat
# ---------------------------------------------------------------------------
$counters = $null
$countersMissing = @()
if (Test-CounterObject $countersObject) {
    $parsed = Get-CountersFromObject -Object $countersObject
    $counters = $parsed.Counters
    $countersMissing = @($parsed.Missing)
}

$unaccounted = $null
$ledgerOverflow = $null
$ledgerStatus = 'unknown'
if ($null -ne $counters -and $countersMissing.Count -eq 0) {
    $accounted = [int64]$counters.recorded_frames + [int64]$counters.cancelled_requests + [int64]$counters.dropped_results
    $unaccounted = if ([int64]$counters.queued_requests -gt $accounted) { [int64]$counters.queued_requests - $accounted } else { [int64]0 }
    $ledgerOverflow = if ($accounted -gt [int64]$counters.queued_requests) { $accounted - [int64]$counters.queued_requests } else { [int64]0 }
    if ($unaccounted -eq 0 -and $ledgerOverflow -eq 0) { $ledgerStatus = 'fully-accounted' }
    else { $ledgerStatus = 'inconsistent' }
}

$warmMeasured = New-Object System.Collections.Generic.List[double]
$coldMeasured = New-Object System.Collections.Generic.List[double]
for ($index = 0; $index -lt $measuredValues.Count; $index++) {
    if ($index -lt $warmup) { $coldMeasured.Add($measuredValues[$index]) }
    else { $warmMeasured.Add($measuredValues[$index]) }
}
$warmProxy = New-Object System.Collections.Generic.List[double]
for ($index = 0; $index -lt $proxyValues.Count; $index++) {
    if ($index -ge $warmup) { $warmProxy.Add($proxyValues[$index]) }
}

$warmCount = $warmMeasured.Count
if (-not $warmCountKnown) {
    # Summary-only: measured_present_frames is the upper bound on warm samples.
    $upper = Convert-ToDoubleOrNull (Get-PropertyValue $summary 'measured_present_frames')
    if ($null -ne $upper) { $warmCount = [int]$upper }
}
$p99SampleCount = if ($p99FromAllFrames) { $warmCount } else { $warmCount }
$warmStats = Get-Statistics -Values $warmMeasured.ToArray()
$coldStats = Get-Statistics -Values $coldMeasured.ToArray()
$proxyStats = Get-Statistics -Values $warmProxy.ToArray()

# Summary-only percentiles come from the report itself; there are no raw
# samples to recompute independently.
if ($shape -eq 'interaction-summary') {
    $measuredSummary = Get-PropertyValue $summary 'perceived_measured_ms'
    if ($null -ne $measuredSummary) {
        $warmStats = [ordered]@{
            count = $warmCount
            minMs = (Convert-ToDoubleOrNull (Get-PropertyValue $measuredSummary 'min_ms'))
            maxMs = (Convert-ToDoubleOrNull (Get-PropertyValue $measuredSummary 'max_ms'))
            meanMs = (Convert-ToDoubleOrNull (Get-PropertyValue $measuredSummary 'mean_ms'))
            p50Ms = (Convert-ToDoubleOrNull (Get-PropertyValue $measuredSummary 'p50_ms'))
            p95Ms = (Convert-ToDoubleOrNull (Get-PropertyValue $measuredSummary 'p95_ms'))
            p99Ms = (Convert-ToDoubleOrNull (Get-PropertyValue $measuredSummary 'p99_ms'))
            percentileMethod = 'nearest-rank from the harness summary (not recomputed; no raw samples were supplied)'
        }
    }
    $proxySummary = Get-PropertyValue $summary 'perceived_proxy_ms'
    if ($null -ne $proxySummary) {
        $proxyStats = [ordered]@{
            count = (Convert-ToDoubleOrNull (Get-PropertyValue $summary 'present_proxy_frames'))
            p50Ms = (Convert-ToDoubleOrNull (Get-PropertyValue $proxySummary 'p50_ms'))
            p95Ms = (Convert-ToDoubleOrNull (Get-PropertyValue $proxySummary 'p95_ms'))
            p99Ms = (Convert-ToDoubleOrNull (Get-PropertyValue $proxySummary 'p99_ms'))
            percentileMethod = 'nearest-rank from the harness summary'
        }
    }
}

$warmSufficient = ($warmCount -ge $WarmSamples) -and $warmCountKnown
$p99Sufficient = ($warmCount -ge $P99Samples) -and $warmCountKnown

# ---------------------------------------------------------------------------
# Gate checks
# ---------------------------------------------------------------------------
if ($evidenceError) {
    Add-Check $checks 'evidence' 'FAIL' $evidenceError
} else {
    Add-Check $checks 'evidence' 'PASS' ("shape={0}, measured={1}, proxy={2}" -f $shape, $measuredValues.Count, $proxyValues.Count)
}

# A harness that failed, timed out or never wrote the evidence must not be
# papered over by a stale samples file left from an earlier run.
if ($null -ne $capture) {
    $captureFresh = $true
    if ($SamplesPath) {
        if (-not (Test-Path -LiteralPath $SamplesPath -PathType Leaf)) {
            $captureFresh = $false
        } elseif ($null -ne $samplesStampBeforeCapture -and (Get-Item -LiteralPath $SamplesPath).LastWriteTimeUtc -le $samplesStampBeforeCapture) {
            $captureFresh = $false
        }
    }
    if ($capture.timedOut) {
        Add-Check $checks 'capture' 'FAIL' ("the harness did not finish within {0}s" -f $HarnessTimeoutSeconds)
    } elseif ($null -eq $capture.exitCode) {
        Add-Check $checks 'capture' 'WARN' 'the harness exit code could not be read'
    } elseif ([int]$capture.exitCode -ne 0) {
        Add-Check $checks 'capture' 'FAIL' ("the harness exited with code {0}; its evidence is not trusted" -f $capture.exitCode)
    } elseif (-not $captureFresh) {
        Add-Check $checks 'capture' 'FAIL' ("the harness exited 0 but did not write {0}" -f $SamplesPath)
    } else {
        Add-Check $checks 'capture' 'PASS' ("harness exit 0, telemetry samples {0}" -f $capture.telemetrySamples)
    }
}

if ($null -eq $counters) {
    Add-Check $checks 'request-counters' 'FAIL' 'no counters object: input/coalesce/cancel/drop cannot be attested'
} elseif ($countersMissing.Count -gt 0) {
    Add-Check $checks 'request-counters' 'FAIL' ("missing or invalid counters: {0}" -f ($countersMissing -join ', '))
} else {
    Add-Check $checks 'request-counters' 'PASS' ("input={0}, queued={1}, coalesced={2}, cancelled={3}, dropped={4}, recorded={5}" -f `
        $counters.input_events, $counters.queued_requests, $counters.coalesced_inputs, `
        $counters.cancelled_requests, $counters.dropped_results, $counters.recorded_frames)
}

if ($null -ne $counters -and $countersMissing.Count -eq 0) {
    if ([int64]$counters.coalesced_inputs -gt [int64]$counters.input_events) {
        Add-Check $checks 'ledger-coalesce' 'FAIL' 'coalesced_inputs exceeds input_events'
    } else {
        Add-Check $checks 'ledger-coalesce' 'PASS' 'coalesced inputs are counted and do not exceed input events'
    }
    if ([int64]$counters.recorded_frames -gt [int64]$counters.queued_requests) {
        Add-Check $checks 'ledger-recorded' 'FAIL' 'recorded_frames exceeds queued_requests'
    } else {
        Add-Check $checks 'ledger-recorded' 'PASS' 'recorded frames fit inside queued requests'
    }
    if ($unaccounted -ne 0) {
        Add-Check $checks 'ledger-unaccounted' 'FAIL' ("{0} queued request(s) are neither recorded, cancelled nor dropped" -f $unaccounted)
    } elseif ($ledgerOverflow -ne 0) {
        Add-Check $checks 'ledger-unaccounted' 'FAIL' ("recorded+cancelled+dropped exceed queued_requests by {0}" -f $ledgerOverflow)
    } else {
        Add-Check $checks 'ledger-unaccounted' 'PASS' 'every queued request is accounted for'
    }
    if ($measuredValues.Count -gt [int64]$counters.recorded_frames) {
        Add-Check $checks 'ledger-samples' 'FAIL' ("{0} measured samples exceed {1} recorded frames" -f $measuredValues.Count, $counters.recorded_frames)
    } else {
        Add-Check $checks 'ledger-samples' 'PASS' 'measured sample count is within the recorded frame count'
    }
    $discarded = [int64]$counters.cancelled_requests + [int64]$counters.dropped_results
    if ($discarded -gt 0) {
        if ($StrictNoDrops) {
            Add-Check $checks 'discarded-requests' 'FAIL' ("{0} request(s) were cancelled or dropped; -StrictNoDrops forbids that" -f $discarded)
        } else {
            Add-Check $checks 'discarded-requests' 'WARN' ("{0} request(s) were cancelled or dropped; the counts are retained and the run is CONDITIONAL" -f $discarded)
        }
        $notes.Add('Cancelled/dropped request counts are printed with the latency so a low percentile is never read without them.')
    } else {
        Add-Check $checks 'discarded-requests' 'PASS' 'no request was cancelled or dropped'
    }
}

if (-not $warmCountKnown) {
    Add-Check $checks 'warm-samples' 'WARN' ("warm sample count is not provable from a summary; measured frame upper bound is {0}" -f $warmCount)
} elseif ($warmCount -lt $WarmSamples) {
    Add-Check $checks 'warm-samples' 'FAIL' ("{0} warm sample(s); need at least {1}" -f $warmCount, $WarmSamples)
} else {
    Add-Check $checks 'warm-samples' 'PASS' ("{0} warm sample(s) (minimum {1})" -f $warmCount, $WarmSamples)
}

if ($warmCountKnown) {
    if ($warmCount -lt $P99Samples) {
        Add-Check $checks 'p99-samples' 'WARN' ("{0} warm sample(s); P99 needs at least {1} and is marked insufficient" -f $warmCount, $P99Samples)
    } else {
        Add-Check $checks 'p99-samples' 'PASS' ("{0} warm sample(s) support P99 (minimum {1})" -f $warmCount, $P99Samples)
    }
} else {
    Add-Check $checks 'p99-samples' 'WARN' 'P99 sample sufficiency cannot be proven from a summary'
}

if ($presentSource -eq 'measured' -or $presentSource -eq 'measured+proxy') {
    Add-Check $checks 'present-source' 'PASS' ("present source: {0}" -f $presentSource)
} elseif ($presentSource -eq 'proxy') {
    Add-Check $checks 'present-source' 'WARN' 'only proxy presentation is observable; proxy latency is not presentation latency'
} else {
    Add-Check $checks 'present-source' 'WARN' ("present source '{0}' is not an observed measured present" -f $presentSource)
}

if ($null -ne $warmStats -and $null -ne (Get-PropertyValue $warmStats 'p95Ms') -and $MaxP95Ms -gt 0) {
    $measuredP95 = [double](Get-PropertyValue $warmStats 'p95Ms')
    if ($measuredP95 -gt $MaxP95Ms) {
        Add-Check $checks 'ceiling-p95' 'FAIL' ("warm P95 {0:N3} ms exceeds the {1:N3} ms ceiling" -f $measuredP95, $MaxP95Ms)
    } else {
        Add-Check $checks 'ceiling-p95' 'PASS' ("warm P95 {0:N3} ms <= {1:N3} ms" -f $measuredP95, $MaxP95Ms)
    }
}
if ($null -ne $warmStats -and $null -ne (Get-PropertyValue $warmStats 'p99Ms') -and $MaxP99Ms -gt 0) {
    $measuredP99 = [double](Get-PropertyValue $warmStats 'p99Ms')
    if ($measuredP99 -gt $MaxP99Ms) {
        Add-Check $checks 'ceiling-p99' 'FAIL' ("warm P99 {0:N3} ms exceeds the {1:N3} ms ceiling" -f $measuredP99, $MaxP99Ms)
    } else {
        Add-Check $checks 'ceiling-p99' 'PASS' ("warm P99 {0:N3} ms <= {1:N3} ms" -f $measuredP99, $MaxP99Ms)
    }
}

$baselineFacts = $null
if ($BaselinePath) {
    try {
        $baseline = Read-Evidence -Path $BaselinePath
        $baselineGate = Get-PropertyValue $baseline 'gate'
        $baselineStats = Get-PropertyValue $baseline 'latencyMs'
        $baselineWarm = if ($null -ne $baselineStats) { Get-PropertyValue $baselineStats 'warm' } else { $null }
        $baselineP95 = Convert-ToDoubleOrNull (Get-PropertyValue $baselineWarm 'p95Ms')
        $baselineP99 = Convert-ToDoubleOrNull (Get-PropertyValue $baselineWarm 'p99Ms')
        $currentP95 = if ($null -ne $warmStats) { Convert-ToDoubleOrNull (Get-PropertyValue $warmStats 'p95Ms') } else { $null }
        $currentP99 = if ($null -ne $warmStats) { Convert-ToDoubleOrNull (Get-PropertyValue $warmStats 'p99Ms') } else { $null }
        $baselineFacts = [ordered]@{
            path = $BaselinePath
            p95Ms = $baselineP95
            p99Ms = $baselineP99
            p95RegressionPercent = $(if ($null -ne $baselineP95 -and $null -ne $currentP95 -and $baselineP95 -gt 0) { (($currentP95 - $baselineP95) / $baselineP95) * 100.0 } else { $null })
            p99RegressionPercent = $(if ($null -ne $baselineP99 -and $null -ne $currentP99 -and $baselineP99 -gt 0) { (($currentP99 - $baselineP99) / $baselineP99) * 100.0 } else { $null })
        }
        $regressed = $false
        foreach ($key in @('p95RegressionPercent', 'p99RegressionPercent')) {
            $value = $baselineFacts[$key]
            if ($null -ne $value -and $value -gt $MaxRegressionPercent) { $regressed = $true }
        }
        if ($regressed) {
            Add-Check $checks 'baseline-regression' 'FAIL' ("warm percentile regression exceeds {0}%" -f $MaxRegressionPercent)
        } else {
            Add-Check $checks 'baseline-regression' 'PASS' ("warm percentile regression is within {0}%" -f $MaxRegressionPercent)
        }
    } catch {
        Add-Check $checks 'baseline-regression' 'FAIL' ("baseline unreadable: {0}" -f $_.Exception.Message)
    }
}

# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
$failCount = @($checks | Where-Object { $_.status -eq 'FAIL' }).Count
$warnCount = @($checks | Where-Object { $_.status -eq 'WARN' }).Count
if ($deviceBlocked) {
    $gateStatus = 'BLOCKED'
} elseif ($failCount -gt 0) {
    $gateStatus = 'FAIL'
} elseif ($warnCount -gt 0) {
    $gateStatus = 'CONDITIONAL'
} else {
    $gateStatus = 'PASS'
}

$exitCode = switch ($gateStatus) {
    'PASS' { 0 }
    'FAIL' { 1 }
    'BLOCKED' { 2 }
    'CONDITIONAL' { 3 }
    default { 1 }
}

# ---------------------------------------------------------------------------
# Write evidence
# ---------------------------------------------------------------------------
$result = [ordered]@{
    schema = $script:ProfileSchema
    generatedAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    machine = [ordered]@{
        id = 'windows-rtx4070ti'
        hostOs = 'windows'
        expectedGpu = 'NVIDIA GeForce RTX 4070 Ti'
        gpuName = $nvidia.name
        gpuMatches = $nvidia.gpuMatches
        driver = $nvidia.driver
        memoryTotalMiB = $nvidia.memoryTotalMiB
        attestationSkipped = [bool]$SkipDeviceCheck
        nvidiaSmiAvailable = $nvidia.available
        error = $nvidia.error
    }
    tool = [ordered]@{
        name = 'scripts/profile_rtx4070ti.ps1'
        capture = $capture
        presentMon = (Get-PresentMonFacts -Path $PresentMonCsv)
        telemetryCsv = $(if ($capture -and $capture.telemetrySamples -gt 0) { $telemetryPath } else { '' })
    }
    input = [ordered]@{
        path = $SamplesPath
        shape = $shape
        presentSource = $presentSource
        warmupFrames = $warmup
        counterSource = $counterSource
        error = $evidenceError
    }
    requirements = [ordered]@{
        warmSamplesMin = $WarmSamples
        p99SamplesMin = $P99Samples
        percentileMethod = 'nearest-rank: index = ceil(p/100 * n) - 1'
        requiredCounters = $script:RequiredCounters
        strictNoDrops = [bool]$StrictNoDrops
    }
    samples = [ordered]@{
        measured = $measuredValues.Count
        proxy = $proxyValues.Count
        cold = $coldMeasured.Count
        warm = $warmCount
        warmCountKnown = $warmCountKnown
        warmSufficient = $warmSufficient
        p99SampleCount = $p99SampleCount
        p99Sufficient = $p99Sufficient
        p99ComputedFromAllFrames = $p99FromAllFrames
    }
    latencyMs = [ordered]@{
        cold = $coldStats
        warm = $warmStats
        warmProxy = $proxyStats
    }
    counters = $counters
    ledger = [ordered]@{
        status = $ledgerStatus
        unaccountedRequests = $unaccounted
        accountedOverflow = $ledgerOverflow
        cancelledOrDropped = $(if ($null -ne $counters -and $countersMissing.Count -eq 0) { [int64]$counters.cancelled_requests + [int64]$counters.dropped_results } else { $null })
        notes = @($notes)
    }
    antiCheat = [ordered]@{
        countersMandatory = $true
        coalesceIsCountedNotDropped = $true
        dropsMustBeDisclosed = $true
        strictModeFailsOnDrops = [bool]$StrictNoDrops
        measuredSamplesWithinRecordedFrames = $(if ($null -ne $counters -and $countersMissing.Count -eq 0) { $measuredValues.Count -le [int64]$counters.recorded_frames } else { $null })
        lowLatencyWithDiscardedRequestsIsNotPASS = $true
    }
    baseline = $baselineFacts
    gate = [ordered]@{
        status = $gateStatus
        exitCode = $exitCode
        metric = 'perceived user-input-to-present latency (ms)'
        checks = $checks.ToArray()
        notes = @($notes)
    }
    notes = @(
        'The gate never launches the product under test by itself; -Harness is an explicit opt-in.'
        'PresentMon MsBetweenPresents is display cadence corroboration, not input-to-present latency.'
        'A summary-only report cannot prove warm-sample sufficiency, so it is CONDITIONAL at best.'
        'No P99 is claimed when fewer than the required warm samples exist; p99Sufficient records that explicitly.'
    )
}

$jsonText = ($result | ConvertTo-Json -Depth 14) + "`n"
$jsonPath = Join-Path $OutDir 'profile-rtx4070ti.json'
$txtPath = Join-Path $OutDir 'profile-rtx4070ti.txt'
Write-Utf8File -Path $jsonPath -Text $jsonText

$warmP50 = if ($null -ne $warmStats) { Get-PropertyValue $warmStats 'p50Ms' } else { $null }
$warmP95 = if ($null -ne $warmStats) { Get-PropertyValue $warmStats 'p95Ms' } else { $null }
$warmP99 = if ($null -ne $warmStats) { Get-PropertyValue $warmStats 'p99Ms' } else { $null }
$textLines = New-Object System.Collections.Generic.List[string]
$textLines.Add('Aurora Studio - RTX 4070 Ti profiling gate')
$textLines.Add('')
$textLines.Add(("gate        : {0} (exit {1})" -f $gateStatus, $exitCode))
$textLines.Add(("device      : {0} (match: {1}; driver {2})" -f $nvidia.name, $nvidia.gpuMatches, $nvidia.driver))
$textLines.Add(("evidence    : {0} ({1})" -f $SamplesPath, $shape))
$textLines.Add(("samples     : measured {0}, cold {1}, warm {2} (min {3}), P99 needs {4} -> sufficient: {5}" -f `
    $measuredValues.Count, $coldMeasured.Count, $warmCount, $WarmSamples, $P99Samples, $p99Sufficient))
$textLines.Add(("warm latency: P50 {0} ms, P95 {1} ms, P99 {2} ms" -f $warmP50, $warmP95, $warmP99))
if ($null -ne $proxyStats) {
    $textLines.Add(("proxy warm  : {0} sample(s), P95 {1} ms (not presentation latency)" -f `
        (Get-PropertyValue $proxyStats 'count'), (Get-PropertyValue $proxyStats 'p95Ms')))
}
$textLines.Add('counters    :')
if ($null -ne $counters) {
    foreach ($key in $script:RequiredCounters) {
        $textLines.Add(("  {0,-20} {1}" -f $key, (Format-CountOrUnknown $counters[$key])))
    }
    $unaccountedText = if ($null -ne $unaccounted) { $unaccounted } else { 'unknown' }
    $textLines.Add(("  {0,-20} {1}" -f 'unaccounted', $unaccountedText))
    $textLines.Add(("  {0,-20} {1}" -f 'cancelled+dropped', (Format-CountedSumOrUnknown $counters.cancelled_requests $counters.dropped_results)))
} else {
    $textLines.Add('  absent: counters are mandatory')
}
$textLines.Add('checks      :')
foreach ($check in $checks) {
    $textLines.Add(("  {0,-22} {1,-5} {2}" -f $check.id, $check.status, $check.detail))
}
if ($notes.Count -gt 0) {
    $textLines.Add('notes       :')
    foreach ($note in $notes) { $textLines.Add(("  - {0}" -f $note)) }
}
$textLines.Add('')
$textLines.Add(("json        : {0}" -f $jsonPath))
Write-Utf8File -Path $txtPath -Text (($textLines -join "`n") + "`n")

Write-Host ''
Write-Host ("RTX 4070 Ti profiling gate: {0} (exit {1})" -f $gateStatus, $exitCode)
Write-Host ("  warm P50/P95/P99 : {0} / {1} / {2} ms" -f $warmP50, $warmP95, $warmP99)
Write-Host ("  warm samples     : {0} (min {1}); P99 needs {2}; sufficient={3}" -f $warmCount, $WarmSamples, $P99Samples, $p99Sufficient)
if ($null -ne $counters) {
    $unaccountedConsole = if ($null -ne $unaccounted) { $unaccounted } else { 'unknown' }
    Write-Host ("  counters         : input={0} queued={1} coalesced={2} cancelled={3} dropped={4} recorded={5} unaccounted={6}" -f `
        (Format-CountOrUnknown $counters.input_events), (Format-CountOrUnknown $counters.queued_requests), `
        (Format-CountOrUnknown $counters.coalesced_inputs), (Format-CountOrUnknown $counters.cancelled_requests), `
        (Format-CountOrUnknown $counters.dropped_results), (Format-CountOrUnknown $counters.recorded_frames), $unaccountedConsole)
}
Write-Host ("  json             : {0}" -f $jsonPath)
foreach ($check in @($checks | Where-Object { $_.status -eq 'FAIL' -or $_.status -eq 'WARN' })) {
    Write-Host ("  {0,-5} {1}: {2}" -f $check.status, $check.id, $check.detail)
}
exit $exitCode
