# Parallel runner for E3 Code4Struct-style extraction with gpt-5.4-mini.
# Delegates to run_e3_code4struct_parallel.ps1 and keeps standard schemas.
#
# Default datasets match the existing E3 code4struct experiment.
#
# Fill one API key per dataset in this order, or pass -ApiKeys explicitly:
#   CASIE_p, data-speed++, en_fin, merged_genia, merged_genvea, merged_wiki, PHEE, RAMS_1.0c
#
# Examples:
#   .\run_e3_5.4mini_code4struct_parallel.ps1 -Limit 1
#   .\run_e3_5.4mini_code4struct_parallel.ps1 -Throttle 2 -MaxWorkers 2 -RequestInterval 1.0

param(
  [string]$Config = "evaluation_system\config\bench_config.json",
  [string]$DataDir = "..\dataset_inference",
  [string]$SchemaDir = "..\schemas",
  [string]$OutputRoot = "..\e3_5.4mini_code",
  [string]$BaseRunner = ".\run_e3_code4struct_parallel.ps1",
  [string]$Python = "python",
  [string]$Main = "evaluation_system\main.py",
  [string[]]$Datasets = @(
    "CASIE_p",
    "data-speed++",
    "en_fin",
    "merged_genia",
    "merged_genvea",
    "merged_wiki",
    "PHEE",
    "RAMS_1.0c"
  ),
  [string[]]$ApiKeys = @(
    "REPLACE_WITH_KEY_CASIE_p",
    "REPLACE_WITH_KEY_data_speed",
    "REPLACE_WITH_KEY_en_fin",
    "REPLACE_WITH_KEY_merged_genia",
    "REPLACE_WITH_KEY_merged_genvea",
    "REPLACE_WITH_KEY_merged_wiki",
    "REPLACE_WITH_KEY_PHEE",
    "REPLACE_WITH_KEY_RAMS_1_0c"
  ),
  [string]$Experiment = "E3",
  [int]$Throttle = 2,
  [int]$Limit = 0,
  [int]$ProgressRefreshSeconds = 30,
  [int]$MaxWorkers = 2,
  [double]$RequestInterval = 1.0,
  [int]$MaxTokens = 10000,
  [string]$Model = "gpt-5.4-mini",
  [string]$ApiBase = $env:LLM_API_BASE
)

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $utf8NoBom
[Console]::OutputEncoding = $utf8NoBom
$OutputEncoding = $utf8NoBom

function Resolve-FullPath {
  param([string]$PathValue)

  if ([System.IO.Path]::IsPathRooted($PathValue)) {
    return [System.IO.Path]::GetFullPath($PathValue)
  }

  return [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $PathValue))
}

$baseRunnerResolved = Resolve-FullPath $BaseRunner
if (-not (Test-Path -LiteralPath $baseRunnerResolved)) {
  Write-Error "BaseRunner not found: $baseRunnerResolved"
  exit 1
}

if (-not $ApiKeys -or $ApiKeys.Count -lt $Datasets.Count) {
  Write-Error "Need one API key per dataset. Datasets=$($Datasets.Count), ApiKeys=$($ApiKeys.Count)."
  exit 1
}

if (($ApiKeys | Where-Object { $_ -match "^REPLACE_WITH_KEY_" }).Count -gt 0) {
  Write-Error "Please replace the API key placeholders or pass -ApiKeys explicitly."
  exit 1
}

if (-not $ApiBase) {
  Write-Error "Please pass -ApiBase or set LLM_API_BASE."
  exit 1
}

$runnerArgs = @{
  Config = $Config
  DataDir = $DataDir
  SchemaDir = $SchemaDir
  OutputRoot = $OutputRoot
  Python = $Python
  Main = $Main
  Datasets = $Datasets
  ApiKeys = @($ApiKeys | Select-Object -First $Datasets.Count)
  Experiment = $Experiment
  Throttle = $Throttle
  Limit = $Limit
  ProgressRefreshSeconds = $ProgressRefreshSeconds
  MaxWorkers = $MaxWorkers
  RequestInterval = $RequestInterval
  MaxTokens = $MaxTokens
  Model = $Model
  ApiBase = $ApiBase
}

Write-Host "Running E3 Code4Struct with gpt-5.4-mini."
Write-Host ("Datasets: {0}" -f ($Datasets -join ", "))
Write-Host ("OutputRoot: {0}" -f $OutputRoot)
Write-Host ("Throttle={0}, MaxWorkers={1}, RequestInterval={2}s" -f $Throttle, $MaxWorkers, $RequestInterval)

& $baseRunnerResolved @runnerArgs
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
