# Rerun gpt-5.4-mini experiments for en_fin only:
#   1. E1 zero-shot with standard schema
#   2. E1 few-shot with standard schema
#   3. schema-enhanced few-shot with full schema
#
# Fill one API key per step in this order, or pass -ApiKeys explicitly:
#   zero-shot, few-shot, schema-e
#
# Examples:
#   .\run_54mini_enfin_0shot_fewshot_schemae_rerun.ps1 -Limit 1
#   .\run_54mini_enfin_0shot_fewshot_schemae_rerun.ps1 -CleanEnFinOutputs

param(
  [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot),
  [string]$Dataset = "en_fin",
  [string[]]$ApiKeys = @(
    "REPLACE_WITH_KEY_E1_ZERO",
    "REPLACE_WITH_KEY_E1_FEW",
    "REPLACE_WITH_KEY_SCHEMA_E"
  ),
  [int]$Limit = 0,
  [int]$FewShotDemoCount = 3,
  [int]$Throttle = 1,
  [int]$ProgressRefreshSeconds = 30,
  [int]$MaxWorkers = 2,
  [double]$RequestInterval = 1.0,
  [int]$MaxTokens = 10000,
  [string]$Model = "gpt-5.4-mini",
  [string]$ReasoningEffort = "none",
  [string]$ApiBase = $env:LLM_API_BASE,
  [switch]$CleanEnFinOutputs,
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $utf8NoBom
[Console]::OutputEncoding = $utf8NoBom
$OutputEncoding = $utf8NoBom

function Resolve-FullPath {
  param([string]$PathValue)

  if ([System.IO.Path]::IsPathRooted($PathValue)) {
    return [System.IO.Path]::GetFullPath($PathValue)
  }

  return [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $PathValue))
}

function Assert-UnderRoot {
  param(
    [string]$Root,
    [string]$PathValue
  )

  $rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd('\') + '\'
  $pathFull = [System.IO.Path]::GetFullPath($PathValue)
  if (-not $pathFull.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to operate outside project root: $pathFull"
  }
}

function Invoke-Step {
  param(
    [string]$Name,
    [scriptblock]$Body
  )

  Write-Host ""
  Write-Host ("==== {0} ====" -f $Name)
  if ($DryRun) {
    Write-Host "DryRun: skipped"
    return
  }

  & $Body
  if ($LASTEXITCODE -ne 0) {
    throw ("Step failed: {0}; exit={1}" -f $Name, $LASTEXITCODE)
  }
}

$projectRootFull = Resolve-FullPath $ProjectRoot
$runnerDir = Join-Path $projectRootFull "llm4ee"

if (-not (Test-Path -LiteralPath $runnerDir)) {
  throw "Runner directory not found: $runnerDir"
}

if ($ApiKeys.Count -ne 3) {
  throw "Expected exactly three API keys, got $($ApiKeys.Count)."
}

if (($ApiKeys | Where-Object { $_ -match "^REPLACE_WITH_KEY_" }).Count -gt 0) {
  throw "Please replace the API key placeholders or pass -ApiKeys explicitly."
}

if (-not $ApiBase) {
  throw "Please pass -ApiBase or set LLM_API_BASE."
}

$outputDirsToClean = @(
  (Join-Path $projectRootFull "e1_5.4mini_0shot_full\$Dataset"),
  (Join-Path $projectRootFull "e1_5.4mini_fewshot_full\$Dataset"),
  (Join-Path $projectRootFull "e1_5.4mini_richschema_no_enfin\$Dataset")
)

if ($CleanEnFinOutputs) {
  foreach ($dir in $outputDirsToClean) {
    Assert-UnderRoot -Root $projectRootFull -PathValue $dir
    if (Test-Path -LiteralPath $dir) {
      Write-Host ("Removing old output: {0}" -f $dir)
      if (-not $DryRun) {
        Remove-Item -LiteralPath $dir -Recurse -Force
      }
    }
  }
}

Push-Location $runnerDir
try {
  Invoke-Step "E1 zero-shot standard schema" {
    & ".\run_e1_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[0]) `
      -OutputRoot "..\e1_5.4mini_0shot_full" `
      -SchemaDir "..\schemas" `
      -Model $Model `
      -ReasoningEffort $ReasoningEffort `
      -ApiBase $ApiBase `
      -E1RunModes @("zero_shot") `
      -Throttle $Throttle `
      -Limit $Limit `
      -ProgressRefreshSeconds $ProgressRefreshSeconds `
      -MaxWorkers $MaxWorkers `
      -RequestInterval $RequestInterval `
      -MaxTokens $MaxTokens
  }

  Invoke-Step "E1 few-shot standard schema" {
    & ".\run_e1_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[1]) `
      -OutputRoot "..\e1_5.4mini_fewshot_full" `
      -SchemaDir "..\schemas" `
      -Model $Model `
      -ReasoningEffort $ReasoningEffort `
      -ApiBase $ApiBase `
      -E1RunModes @("few_shot") `
      -Throttle $Throttle `
      -Limit $Limit `
      -ProgressRefreshSeconds $ProgressRefreshSeconds `
      -MaxWorkers $MaxWorkers `
      -RequestInterval $RequestInterval `
      -MaxTokens $MaxTokens
  }

  Invoke-Step "schema-e full-schema few-shot" {
    & ".\run_e1_rich_inference_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[2]) `
      -OutputRoot "..\e1_5.4mini_richschema_no_enfin" `
      -SchemaDir "evaluation_system\data\schema_full" `
      -RunMode "few_shot" `
      -FewShotDemoCount $FewShotDemoCount `
      -Model $Model `
      -ReasoningEffort $ReasoningEffort `
      -ApiBase $ApiBase `
      -Throttle $Throttle `
      -Limit $Limit `
      -ProgressRefreshSeconds $ProgressRefreshSeconds `
      -MaxWorkers $MaxWorkers `
      -RequestInterval $RequestInterval `
      -MaxTokens $MaxTokens
  }
}
finally {
  Pop-Location
}

Write-Host ""
Write-Host "Done. Rerun outputs:"
Write-Host "  e1_5.4mini_0shot_full/$Dataset"
Write-Host "  e1_5.4mini_fewshot_full/$Dataset"
Write-Host "  e1_5.4mini_richschema_no_enfin/$Dataset"
