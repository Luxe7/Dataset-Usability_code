# Random few-shot runner for E1 with gpt-5.4-mini.
# It samples fixed random demos per dataset/seed, then delegates to the
# existing gpt-5.4-mini runner so API keys and request behavior stay shared.
#
# Default datasets exclude en_fin, matching run_e1_rich_inference_no_enfin_parallel.ps1.
#
# Examples:
#   .\run_e1_5.4mini_random_fewshot_parallel.ps1 -Limit 1
#   .\run_e1_5.4mini_random_fewshot_parallel.ps1 -Seed 20040504 -FewShotDemoCount 3
#   .\run_e1_5.4mini_random_fewshot_parallel.ps1 -PrepareOnly

param(
  [string]$Config = "evaluation_system\config\bench_config.json",
  [string]$DataDir = "..\dataset_inference",
  [string]$DemoPoolDir = "..\dataset_demo_examples",
  [string]$SchemaDir = "..\schemas",
  [string]$OutputRoot = "..\e4_5.4mini_randomshot_no_enfin",
  [string]$BaseRunner = ".\run_e1_rich_inference_no_enfin_parallel.ps1",
  [string]$Python = "python",
  [string]$Main = "evaluation_system\main.py",
  [string[]]$Datasets = @(
    "FinNews",
    "CASIE_p",
    "data-speed++",
    "DuEE1.0",
    "merged_genia",
    "merged_genvea",
    "merged_wiki",
    "PHEE",
    "RAMS_1.0c"
  ),
  [string[]]$ApiKeys = @(),
  [int[]]$Seeds = @(20040504),
  [int]$Seed = 0,
  [int]$FewShotDemoCount = 3,
  [int]$Throttle = 10,
  [int]$Limit = 0,
  [int]$ProgressRefreshSeconds = 30,
  [int]$MaxWorkers = 10,
  [double]$RequestInterval = 0.2,
  [int]$MaxTokens = 10000,
  [string]$Model = "gpt-5.4-mini",
  [string]$ReasoningEffort = "none",
  [string]$ApiBase = $env:LLM_API_BASE,
  [switch]$PrepareOnly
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

function Select-RandomDemos {
  param(
    [object[]]$Items,
    [int]$Count,
    [int]$RandomSeed
  )

  $take = [Math]::Min([Math]::Max($Count, 0), $Items.Count)
  if ($take -eq 0) {
    return @()
  }

  $rng = [System.Random]::new($RandomSeed)
  return @($Items | Sort-Object { $rng.Next() } | Select-Object -First $take)
}

function Write-RandomDemoSet {
  param(
    [string]$Dataset,
    [string]$SourceDir,
    [string]$TargetDir,
    [int]$Count,
    [int]$RandomSeed
  )

  $sourcePath = Join-Path $SourceDir ($Dataset + ".json")
  if (-not (Test-Path -LiteralPath $sourcePath)) {
    throw "Demo pool file not found: $sourcePath"
  }

  $rawItems = Get-Content -LiteralPath $sourcePath -Raw -Encoding UTF8 | ConvertFrom-Json
  $items = @($rawItems | ForEach-Object { $_ })
  if ($items.Count -eq 1 -and $items[0] -is [System.Array]) {
    $items = @($items[0] | ForEach-Object { $_ })
  }
  if ($items.Count -eq 0) {
    throw "Demo pool is empty: $sourcePath"
  }

  $selected = Select-RandomDemos -Items $items -Count $Count -RandomSeed $RandomSeed
  $targetPath = Join-Path $TargetDir ($Dataset + ".json")
  $json = $selected | ConvertTo-Json -Depth 100
  [System.IO.File]::WriteAllText($targetPath, $json + [Environment]::NewLine, $utf8NoBom)

  return [PSCustomObject]@{
    dataset = $Dataset
    seed = $RandomSeed
    pool_size = $items.Count
    selected_count = $selected.Count
    selected_doc_ids = @($selected | ForEach-Object { $_.doc_id })
    path = $targetPath
  }
}

if ($Seed -ne 0) {
  $Seeds = @($Seed)
}

if (-not $Seeds -or $Seeds.Count -eq 0) {
  Write-Error "Please provide -Seed or -Seeds."
  exit 1
}

$demoPoolResolved = Resolve-FullPath $DemoPoolDir
$outputRootResolved = Resolve-FullPath $OutputRoot
$baseRunnerResolved = Resolve-FullPath $BaseRunner

if (-not (Test-Path -LiteralPath $demoPoolResolved)) {
  Write-Error "DemoPoolDir not found: $demoPoolResolved"
  exit 1
}

if (-not (Test-Path -LiteralPath $baseRunnerResolved)) {
  Write-Error "BaseRunner not found: $baseRunnerResolved"
  exit 1
}

if (-not $PrepareOnly -and -not $ApiBase) {
  Write-Error "Please pass -ApiBase or set LLM_API_BASE."
  exit 1
}

foreach ($runSeed in $Seeds) {
  $seedOutputRoot = Join-Path $outputRootResolved ("seed_" + $runSeed)
  $randomDemoDir = Join-Path $seedOutputRoot "_random_demos"
  New-Item -ItemType Directory -Force -Path $randomDemoDir | Out-Null

  $manifest = @()
  for ($i = 0; $i -lt $Datasets.Count; $i++) {
    $dataset = $Datasets[$i]
    $datasetSeed = [int]($runSeed + ($i * 9973))
    $manifest += Write-RandomDemoSet `
      -Dataset $dataset `
      -SourceDir $demoPoolResolved `
      -TargetDir $randomDemoDir `
      -Count $FewShotDemoCount `
      -RandomSeed $datasetSeed
  }

  $manifestPath = Join-Path $seedOutputRoot "random_fewshot_manifest.json"
  $manifestJson = $manifest | ConvertTo-Json -Depth 100
  [System.IO.File]::WriteAllText($manifestPath, $manifestJson + [Environment]::NewLine, $utf8NoBom)

  Write-Host ("Random few-shot demos prepared: seed={0}, count={1}, dir={2}" -f $runSeed, $FewShotDemoCount, $randomDemoDir)
  Write-Host ("Manifest: {0}" -f $manifestPath)

  if ($PrepareOnly) {
    continue
  }

  $runnerArgs = @{
    Config = $Config
    DataDir = $DataDir
    DemoDir = $randomDemoDir
    SchemaDir = $SchemaDir
    OutputRoot = $seedOutputRoot
    Python = $Python
    Main = $Main
    Datasets = $Datasets
    Experiment = "E1"
    RunMode = "few_shot"
    FewShotDemoCount = $FewShotDemoCount
    Throttle = $Throttle
    Limit = $Limit
    ProgressRefreshSeconds = $ProgressRefreshSeconds
    MaxWorkers = $MaxWorkers
    RequestInterval = $RequestInterval
    MaxTokens = $MaxTokens
    Model = $Model
    ReasoningEffort = $ReasoningEffort
    ApiBase = $ApiBase
  }

  if ($PSBoundParameters.ContainsKey("ApiKeys")) {
    $runnerArgs.ApiKeys = $ApiKeys
  }

  Write-Host "Running random-shot E1 with gpt-5.4-mini."
  Write-Host ("Datasets: {0}" -f ($Datasets -join ", "))
  Write-Host ("OutputRoot: {0}" -f $seedOutputRoot)

  & $baseRunnerResolved @runnerArgs
  if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
  }
}
