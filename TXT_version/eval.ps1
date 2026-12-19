[CmdletBinding()]
param(
    [ValidateSet("val", "M1", "M2", "M3", "L1", "L2", "L3", "L4", "L5")]
    [string]$Subset = "val",
    [ValidateRange(0, 2147483647)]
    [int]$MaxSamples = 0,
    [string]$PythonBin,
    [string]$Checkpoint,
    [string]$TextModel,
    [string]$Device,
    [double]$PredThreshold,
    [string]$OutputRoot
)

$ErrorActionPreference = "Stop"
$packageRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$annotationNames = @{
    "val" = "merged_val_trimmed.txt"
    "M1" = "M1_val_trimmed.txt"
    "M2" = "M2_val_trimmed.txt"
    "M3" = "M3_val_trimmed.txt"
    "L1" = "M3_L1_val_trimmed.txt"
    "L2" = "M3_L2_val_trimmed.txt"
    "L3" = "M3_L3_val_trimmed.txt"
    "L4" = "M3_L4_val_trimmed.txt"
    "L5" = "M3_L5_val_trimmed.txt"
}
$forward = @{}
foreach ($key in $PSBoundParameters.Keys) {
    if ($key -ne "Subset") { $forward[$key] = $PSBoundParameters[$key] }
}
$forward["DataRoot"] = Join-Path $packageRoot "data"
$forward["AnnotationPath"] = Join-Path $PSScriptRoot ("annotations/" + $annotationNames[$Subset])
$forward["AnnotationFormat"] = "txt"
$forward["MaxSamples"] = $MaxSamples
$pythonCandidate = if ($forward.ContainsKey("PythonBin") -and $forward["PythonBin"]) { $forward["PythonBin"] } else { "python" }
if (Test-Path -LiteralPath $pythonCandidate -PathType Leaf) {
    $forward["PythonBin"] = (Resolve-Path -LiteralPath $pythonCandidate).ProviderPath
} else {
    $forward["PythonBin"] = (Get-Command -Name $pythonCandidate -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
}
if (-not $forward.ContainsKey("Checkpoint") -or -not $forward["Checkpoint"]) {
    $forward["Checkpoint"] = Join-Path $packageRoot "checkpoints/M3RRSISD/M3RRSISD.state_dict.pth"
}
if (-not $forward.ContainsKey("TextModel") -or -not $forward["TextModel"]) {
    $forward["TextModel"] = Join-Path $packageRoot "checkpoints/bert-base-uncased"
}
if (-not $forward.ContainsKey("OutputRoot") -or -not $forward["OutputRoot"]) {
    $forward["OutputRoot"] = Join-Path $packageRoot ("outputs/TXT_version/eval_" + $Subset)
}
& (Join-Path $packageRoot "project/delivery/scripts/eval_CSSAM.ps1") @forward
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
