[CmdletBinding()]
param(
    [string]$PythonBin = "python",
    [string]$DataRoot = "",
    [string]$TrainAnnotationPath = "",
    [string]$ValAnnotationPath = "",
    [ValidateSet("auto", "txt", "json", "refcoco")]
    [string]$AnnotationFormat = "auto",
    [Alias("SwinCheckpoint")][string]$InitialCheckpoint = "",
    [string]$WorkDir = "",
    [string]$Device = "cuda:0",
    [int]$BatchSize = 1,
    [int]$NumWorkers = 0,
    [int]$MaxSamples = 0,
    [int]$ValMaxSamples = 0,
    [int]$MaxSteps = 1000000000,
    [int]$MaxEpochs = 40,
    [double]$LearningRate = 1e-5,
    [int]$SaveEvery = 0,
    [int]$ValInterval = 1,
    [int]$ValEverySteps = 0,
    [int]$ValMaxBatches = 0,
    [int]$LogEvery = 50,
    [switch]$SmokeTest
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
$releaseRoot = (Resolve-Path (Join-Path $projectRoot "..")).Path

if (-not $DataRoot) {
    $DataRoot = Join-Path $releaseRoot "refer_data_20250908"
}
if (-not $InitialCheckpoint) {
    $InitialCheckpoint = Join-Path $releaseRoot "checkpoints\M3RRSISD\M3RRSISD.initial.state_dict.pth"
}
if (-not $WorkDir) {
    $runTag = Get-Date -Format "yyyyMMdd_HHmmss"
    $WorkDir = Join-Path $releaseRoot "outputs\train_cssam_from_scratch_$runTag"
}

if (-not $TrainAnnotationPath) {
    $TrainAnnotationPath = Join-Path $DataRoot "en_txt\merged_train_trimmed.txt"
}
if (-not $ValAnnotationPath) {
    $ValAnnotationPath = Join-Path $DataRoot "en_txt\merged_val_trimmed.txt"
}
$textModel = Join-Path $releaseRoot "checkpoints\bert-base-uncased"

foreach ($path in @($TrainAnnotationPath, $ValAnnotationPath, $InitialCheckpoint, $textModel)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required path not found: $path"
    }
}

if ($Device.StartsWith("cuda")) {
    & $PythonBin -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "CUDA is not available in the selected Python environment."
    }
}

if ($SmokeTest) {
    $MaxSamples = 1
    $ValMaxSamples = 1
    $MaxSteps = 1
    $MaxEpochs = 1
    $SaveEvery = 1
    $ValInterval = 1
    $ValEverySteps = 0
    $ValMaxBatches = 1
    $LogEvery = 1
}

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

$config = @{
    infer_arch_from_checkpoint = $false
    initial_checkpoint_path = $InitialCheckpoint
    text_model_name = $textModel
    freeze_backbone = $true
    freeze_language_model = $false
    freeze_language_backbone = $true
    query_gate_cfg = @{
        enable = $true
        hidden_dim = 256
        gate_channels = 256
    }
} | ConvertTo-Json -Compress -Depth 5

$env:PYTHONNOUSERSITE = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:REFSEG_TRAIN_CONFIG_JSON = $config
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$projectRoot;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = $projectRoot
}

$arguments = @(
    "-m", "refseg_runtime.train",
    "--ann-path", $TrainAnnotationPath,
    "--ann-format", $AnnotationFormat,
    "--ann-split", "train",
    "--data-root", $DataRoot,
    "--img-prefix", "images",
    "--mask-prefix", "masked",
    "--val-ann-path", $ValAnnotationPath,
    "--val-ann-format", $AnnotationFormat,
    "--val-ann-split", "val",
    "--val-data-root", $DataRoot,
    "--val-img-prefix", "images",
    "--val-mask-prefix", "masked",
    "--val-max-samples", $ValMaxSamples,
    "--batch-size", $BatchSize,
    "--num-workers", $NumWorkers,
    "--max-samples", $MaxSamples,
    "--device", $Device,
    "--lr", $LearningRate,
    "--max-steps", $MaxSteps,
    "--max-epochs", $MaxEpochs,
    "--save-every", $SaveEvery,
    "--grad-clip-norm", "0.1",
    "--amp",
    "--val-interval", $ValInterval,
    "--val-every-steps", $ValEverySteps,
    "--val-max-batches", $ValMaxBatches,
    "--val-pred-threshold", "0.3",
    "--val-gt-mode", "gt_positive",
    "--val-iou-thresholds", "0.5,0.6,0.7,0.8,0.9",
    "--best-metric", "miou",
    "--log-every", $LogEvery,
    "--work-dir", $WorkDir
)

Write-Host "Project:        $projectRoot"
Write-Host "Data:           $DataRoot"
Write-Host "Initial state:  $InitialCheckpoint"
Write-Host "Output:         $WorkDir"
Write-Host "Device:         $Device"

Push-Location $projectRoot
try {
    & $PythonBin @arguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
