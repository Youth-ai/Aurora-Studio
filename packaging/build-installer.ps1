param(
    [string]$StageDir = "..\..\05_deliverables\aurora-studio-20261129-v3-win-full",
    [string]$Version = "0.1.0"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ResolvedStage = Resolve-Path (Join-Path $ScriptDir $StageDir)

# Ensure standard presets directory exists in the stage layout
New-Item -ItemType Directory -Force -Path (Join-Path $ResolvedStage "presets") | Out-Null

$Iscc = Get-Command iscc.exe -ErrorAction SilentlyContinue
if (-not $Iscc) {
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) {
        $Iscc = Get-Item $DefaultIscc
    }
}

if (-not $Iscc) {
    Write-Warning "Inno Setup (iscc.exe) not found. Stage directory prepared at: $ResolvedStage"
    Write-Host "Install Inno Setup 6 and run: iscc /DAppVersion=`"$Version`" /DStageDir=`"$ResolvedStage`" `"$ScriptDir\aurora-studio.iss`""
    exit 0
}

& $Iscc.Source "/DAppVersion=$Version" "/DStageDir=$ResolvedStage" (Join-Path $ScriptDir "aurora-studio.iss")
