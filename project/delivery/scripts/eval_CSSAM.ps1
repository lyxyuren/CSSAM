[CmdletBinding()]
param(
    [string]$PythonBin = "",
    [string]$DataRoot = "",
    [string]$AnnotationPath = "",
    [ValidateSet("auto", "txt", "json", "refcoco")]
    [string]$AnnotationFormat = "auto",
    [string]$Checkpoint = "",
    [string]$TextModel = "",
    [string]$Device = "cuda:0",
    [int]$MaxSamples = 1,
    [double]$PredThreshold = 0.3,
    [string]$OutputRoot = ""
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptDir "..\.."))
$repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $projectRoot ".."))

if (-not $PythonBin) {
    $PythonBin = Join-Path $env:USERPROFILE "anaconda3\envs\CSSAM\python.exe"
}
if (-not $DataRoot) {
    $DataRoot = if ($env:REFSEG_REFER_DATA_ROOT) {
        $env:REFSEG_REFER_DATA_ROOT
    } else {
        Join-Path $repositoryRoot "refer_data_20250908"
    }
}
if (-not $Checkpoint) {
    $Checkpoint = if ($env:REFSEG_CHECKPOINT) {
        $env:REFSEG_CHECKPOINT
    } else {
        Join-Path $repositoryRoot "checkpoints\M3RRSISD\M3RRSISD.state_dict.pth"
    }
}
if (-not $TextModel) {
    $TextModel = if ($env:REFSEG_TEXT_MODEL_NAME) {
        $env:REFSEG_TEXT_MODEL_NAME
    } else {
        Join-Path $repositoryRoot "checkpoints\bert-base-uncased"
    }
}
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $repositoryRoot "outputs"
}

if (-not $AnnotationPath) {
    $AnnotationPath = Join-Path $DataRoot "en_txt\merged_val_trimmed.txt"
}
$runTag = Get-Date -Format "yyyyMMdd_HHmmss"
$profileDir = Join-Path $OutputRoot "eval_cssam_windows_$runTag"
$reportJson = Join-Path $profileDir "report.json"

foreach ($requiredPath in @($PythonBin, $Checkpoint)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Required file not found: $requiredPath"
    }
}
if (-not (Test-Path -LiteralPath $AnnotationPath)) {
    throw "Annotation path not found: $AnnotationPath"
}
if (-not (Test-Path -LiteralPath $TextModel -PathType Container)) {
    throw "Local BERT model directory not found: $TextModel"
}
if (-not $Device.StartsWith("cuda")) {
    throw "GPU validation requires a CUDA device, got: $Device"
}

New-Item -ItemType Directory -Force -Path $profileDir | Out-Null

$predictorConfig = @{
    device = $Device
    text_model_name = $TextModel
    query_gate_cfg = @{
        enable = $true
        hidden_dim = 256
        gate_channels = 256
    }
} | ConvertTo-Json -Compress -Depth 4

$evalArgs = @(
    "--ann-path", $AnnotationPath,
    "--ann-format", $AnnotationFormat,
    "--ann-split", "val",
    "--data-root", $DataRoot,
    "--img-prefix", "images",
    "--mask-prefix", "masked",
    "--checkpoint", $Checkpoint,
    "--pred-threshold", $PredThreshold.ToString([Globalization.CultureInfo]::InvariantCulture),
    "--gt-mode", "gt_positive",
    "--max-samples", $MaxSamples.ToString(),
    "--report-json", $reportJson
)

$env:PYTHONNOUSERSITE = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:REFSEG_PREDICTOR_CONFIG_JSON = $predictorConfig
$env:PYTHONPATH = if ($env:PYTHONPATH) {
    "$projectRoot;$env:PYTHONPATH"
} else {
    $projectRoot
}

Write-Host "Python: $PythonBin"
Write-Host "Data: $DataRoot"
Write-Host "Validation annotations: $AnnotationPath"
Write-Host "Annotation format: $AnnotationFormat"
Write-Host "Checkpoint: $Checkpoint"
Write-Host "Text model: $TextModel"
Write-Host "Device: $Device"
Write-Host "Max samples: $MaxSamples"
Write-Host "Report: $reportJson"

$cudaCheck = "import sys, torch; device=sys.argv[1]; assert torch.cuda.is_available(), 'CUDA is unavailable'; index=int(device.split(':')[1]) if ':' in device else 0; torch.cuda.set_device(index); print('CUDA runtime:', torch.version.cuda); print('CUDA device:', torch.cuda.get_device_name(index))"
& $PythonBin -c $cudaCheck $Device
if ($LASTEXITCODE -ne 0) {
    throw "CUDA preflight failed with exit code $LASTEXITCODE"
}

Push-Location $projectRoot
try {
    & $PythonBin -m refseg_runtime.eval @evalArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CSSAM evaluation failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Write-Host "CSSAM GPU validation completed successfully."
