# Rerun qwen3.5-flash experiments for en_fin only.
#
# Fill -ApiKeys with five keys in this order:
#   1. E1 zero-shot, standard schema
#   2. E1 few-shot, standard schema
#   3. E2 schema-enhanced few-shot
#   4. E3 code4struct
#   5. E4 random few-shot
#
# Example:
#   .\scripts\run_qwen35flash_enfin_rerun.ps1 `
#     -ApiKeys @("KEY_E1_ZERO", "KEY_E1_FEW", "KEY_E2", "KEY_E3", "KEY_E4") `
#     -CleanEnFinOutputs

param(
  [string]$ProjectRoot = $env:LLM4EE_PROJECT_ROOT,
  [string]$Dataset = "en_fin",
  [string[]]$ApiKeys = @(
    "REPLACE_WITH_KEY_E1_ZERO",
    "REPLACE_WITH_KEY_E1_FEW",
    "REPLACE_WITH_KEY_E2_SCHEMA",
    "REPLACE_WITH_KEY_E3_CODE",
    "REPLACE_WITH_KEY_E4_RANDOM"
  ),
  [int]$Limit = 0,
  [int]$FewShotDemoCount = 3,
  [int]$RandomSeed = 20040504,
  [int]$MaxWorkers = 8,
  [double]$RequestInterval = 0.2,
  [int]$MaxTokens = 10000,
  [string]$Model = "qwen3.5-flash",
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

function Select-RandomDemos {
  param(
    [object[]]$Items,
    [int]$Count,
    [int]$Seed
  )

  $take = [Math]::Min([Math]::Max($Count, 0), $Items.Count)
  if ($take -eq 0) {
    return @()
  }

  $rng = [System.Random]::new($Seed)
  return @($Items | Sort-Object { $rng.Next() } | Select-Object -First $take)
}

function Write-RandomDemoFile {
  param(
    [string]$DemoPoolPath,
    [string]$TargetPath,
    [int]$Count,
    [int]$Seed
  )

  if (-not (Test-Path -LiteralPath $DemoPoolPath)) {
    throw "Demo pool not found: $DemoPoolPath"
  }

  $rawItems = Get-Content -LiteralPath $DemoPoolPath -Raw -Encoding UTF8 | ConvertFrom-Json
  $items = @($rawItems | ForEach-Object { $_ })
  if ($items.Count -eq 1 -and $items[0] -is [System.Array]) {
    $items = @($items[0] | ForEach-Object { $_ })
  }
  if ($items.Count -eq 0) {
    throw "Demo pool is empty: $DemoPoolPath"
  }

  $selected = Select-RandomDemos -Items $items -Count $Count -Seed $Seed
  $targetDir = Split-Path -Parent $TargetPath
  New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
  $json = $selected | ConvertTo-Json -Depth 100
  [System.IO.File]::WriteAllText($TargetPath, $json + [Environment]::NewLine, $utf8NoBom)

  Write-Host ("Random demos: pool={0}, selected={1}, seed={2}, path={3}" -f $items.Count, $selected.Count, $Seed, $TargetPath)
}

if (-not $ProjectRoot) {
  throw "Please pass -ProjectRoot or set LLM4EE_PROJECT_ROOT."
}

$projectRootFull = Resolve-FullPath $ProjectRoot
$runnerDir = Join-Path $projectRootFull "llm4ee"

if (-not (Test-Path -LiteralPath $runnerDir)) {
  throw "Runner directory not found: $runnerDir"
}

if ($ApiKeys.Count -ne 5) {
  throw "Expected exactly five API keys, got $($ApiKeys.Count)."
}

if (($ApiKeys | Where-Object { $_ -match "^REPLACE_WITH_KEY_" }).Count -gt 0) {
  throw "Please pass five real keys via -ApiKeys; do not leave placeholders."
}

if (-not $ApiBase) {
  throw "Please pass -ApiBase or set LLM_API_BASE."
}

$outputDirsToClean = @(
  Join-Path $projectRootFull "e1_0shot_fewshot\$Dataset",
  Join-Path $projectRootFull "e2_schema_e\$Dataset",
  Join-Path $projectRootFull "e3_code4struct\$Dataset",
  Join-Path $projectRootFull "e4_randomshot\$Dataset"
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

$randomDemoDir = Join-Path $projectRootFull "e4_randomshot\_random_demos"
$randomDemoPath = Join-Path $randomDemoDir ($Dataset + ".json")
$demoPoolPath = Join-Path $projectRootFull ("dataset_demo_examples\" + $Dataset + ".json")
Write-RandomDemoFile -DemoPoolPath $demoPoolPath -TargetPath $randomDemoPath -Count $FewShotDemoCount -Seed $RandomSeed

Push-Location $runnerDir
try {
  Invoke-Step "E1 zero-shot standard schema" {
    & ".\run_e1_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[0]) `
      -OutputRoot "..\e1_0shot_fewshot" `
      -SchemaDir "..\schemas" `
      -Model $Model `
      -ApiBase $ApiBase `
      -ReasoningEffort "" `
      -E1RunModes @("zero_shot") `
      -Throttle 1 `
      -Limit $Limit `
      -MaxWorkers $MaxWorkers `
      -RequestInterval $RequestInterval `
      -MaxTokens $MaxTokens
  }

  Invoke-Step "E1 few-shot standard schema" {
    & ".\run_e1_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[1]) `
      -OutputRoot "..\e1_0shot_fewshot" `
      -SchemaDir "..\schemas" `
      -Model $Model `
      -ApiBase $ApiBase `
      -ReasoningEffort "" `
      -E1RunModes @("few_shot") `
      -Throttle 1 `
      -Limit $Limit `
      -MaxWorkers $MaxWorkers `
      -RequestInterval $RequestInterval `
      -MaxTokens $MaxTokens
  }

  Invoke-Step "E2 schema-enhanced few-shot" {
    & ".\run_e1_rich_inference_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[2]) `
      -OutputRoot "..\e2_schema_e" `
      -SchemaDir "evaluation_system\data\schema_full" `
      -RunMode "few_shot" `
      -FewShotDemoCount $FewShotDemoCount `
      -Model $Model `
      -ApiBase $ApiBase `
      -Throttle 1 `
      -Limit $Limit `
      -MaxWorkers $MaxWorkers `
      -RequestInterval $RequestInterval `
      -MaxTokens $MaxTokens
  }

  Invoke-Step "E3 code4struct" {
    & ".\run_e3_code4struct_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[3]) `
      -OutputRoot "..\e3_code4struct" `
      -SchemaDir "..\schemas" `
      -Model $Model `
      -ApiBase $ApiBase `
      -Throttle 1 `
      -Limit $Limit `
      -MaxWorkers $MaxWorkers `
      -RequestInterval $RequestInterval `
      -MaxTokens $MaxTokens
  }

  Invoke-Step "E4 random few-shot" {
    & ".\run_e1_rich_inference_parallel.ps1" `
      -Datasets @($Dataset) `
      -ApiKeys @($ApiKeys[4]) `
      -OutputRoot "..\e4_randomshot" `
      -DemoDir $randomDemoDir `
      -SchemaDir "..\schemas" `
      -RunMode "few_shot" `
      -FewShotDemoCount $FewShotDemoCount `
      -Model $Model `
      -ApiBase $ApiBase `
      -Throttle 1 `
      -Limit $Limit `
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
Write-Host "  e1_0shot_fewshot/$Dataset"
Write-Host "  e2_schema_e/$Dataset"
Write-Host "  e3_code4struct/$Dataset"
Write-Host "  e4_randomshot/$Dataset"
