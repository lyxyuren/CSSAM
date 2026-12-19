[CmdletBinding()]
param(
    [switch]$FromScratch,
    [string]$PythonBin,
    [string]$Checkpoint,
    [Alias("SwinCheckpoint")][string]$InitialCheckpoint,
    [string]$WorkDir,
    [string]$Device,
    [int]$BatchSize,
    [int]$NumWorkers,
    [int]$MaxSamples,
    [int]$ValMaxSamples,
    [int]$MaxSteps,
    [int]$MaxEpochs,
    [double]$LearningRate,
    [int]$SaveEvery,
    [int]$ValInterval,
    [int]$ValEverySteps,
    [int]$ValMaxBatches,
    [int]$LogEvery,
    [switch]$SmokeTest
)

$ErrorActionPreference = "Stop"
$packageRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$scriptName = if ($FromScratch) { "train_CSSAM_from_scratch.ps1" } else { "train_CSSAM.ps1" }
$launcher = Join-Path $packageRoot ("project/delivery/scripts/" + $scriptName)
if ($FromScratch -and $PSBoundParameters.ContainsKey("Checkpoint")) {
    throw "Use -InitialCheckpoint with -FromScratch; -Checkpoint is for continued training."
}
if (-not $FromScratch -and $PSBoundParameters.ContainsKey("InitialCheckpoint")) {
    throw "-InitialCheckpoint requires -FromScratch."
}

$forward = @{}
foreach ($key in $PSBoundParameters.Keys) {
    if ($key -ne "FromScratch") { $forward[$key] = $PSBoundParameters[$key] }
}
$forward["DataRoot"] = Join-Path $packageRoot "data"
$forward["TrainAnnotationPath"] = Join-Path $PSScriptRoot "annotations/merged_train_trimmed.txt"
$forward["ValAnnotationPath"] = Join-Path $PSScriptRoot "annotations/merged_val_trimmed.txt"
$forward["AnnotationFormat"] = "txt"
$weightKey = if ($FromScratch) { "InitialCheckpoint" } else { "Checkpoint" }
if (-not $forward.ContainsKey($weightKey) -or -not $forward[$weightKey]) {
    $file = if ($FromScratch) { "M3RRSISD.initial.state_dict.pth" } else { "M3RRSISD.state_dict.pth" }
    $forward[$weightKey] = Join-Path $packageRoot "checkpoints/M3RRSISD/$file"
}
if (-not $forward.ContainsKey("WorkDir") -or -not $forward["WorkDir"]) {
    $mode = if ($FromScratch) { "from_scratch" } else { "continued" }
    $runTag = Get-Date -Format "yyyyMMdd_HHmmss_fff"
    $forward["WorkDir"] = Join-Path $packageRoot ("outputs/TXT_version/train_" + $mode + "_" + $runTag)
}
# Unspecified training hyperparameters retain the original launcher's defaults.
& $launcher @forward
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
