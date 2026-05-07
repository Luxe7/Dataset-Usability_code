param(
  [string]$ProjectRoot = $env:LLM4EE_PROJECT_ROOT
)

$ErrorActionPreference = "Stop"

if (-not $ProjectRoot) {
  throw "Please pass -ProjectRoot or set LLM4EE_PROJECT_ROOT."
}

$TargetRoot = Join-Path $ProjectRoot "results_5.4mini_by_experiment"

$Groups = @(
  @{
    Name = "e1_zero_shot"
    SourceRoot = Join-Path $ProjectRoot "e1_5.4mini_0shot_full"
    EnFinSourceRoot = Join-Path $ProjectRoot "enfin_5.4mini_rerun\e1_zero_shot"
    SkipEnFinFromSource = $true
  },
  @{
    Name = "e1_few_shot"
    SourceRoot = Join-Path $ProjectRoot "e1_5.4mini_fewshot_full"
    EnFinSourceRoot = Join-Path $ProjectRoot "enfin_5.4mini_rerun\e1_few_shot"
    SkipEnFinFromSource = $true
  },
  @{
    Name = "e2_schema_e"
    SourceRoot = Join-Path $ProjectRoot "e1_5.4mini_richschema_no_enfin"
    EnFinSourceRoot = Join-Path $ProjectRoot "enfin_5.4mini_rerun\e2_schema_e"
    SkipEnFinFromSource = $false
  },
  @{
    Name = "e3_code4struct"
    SourceRoot = Join-Path $ProjectRoot "e3_5.4mini_code"
    EnFinSourceRoot = ""
    SkipEnFinFromSource = $false
  },
  @{
    Name = "e4_randomshot"
    SourceRoot = Join-Path $ProjectRoot "e4_5.4mini_randomshot\seed_20040504"
    EnFinSourceRoot = ""
    SkipEnFinFromSource = $false
  }
)

function Copy-PathIfExists {
  param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Destination
  )
  if (-not (Test-Path -LiteralPath $Source)) {
    return
  }
  $parent = Split-Path -Parent $Destination
  New-Item -ItemType Directory -Force -Path $parent | Out-Null
  Copy-Item -LiteralPath $Source -Destination $Destination -Recurse -Force
}

function Copy-TopLevelSupport {
  param(
    [Parameter(Mandatory=$true)][string]$SourceRoot,
    [Parameter(Mandatory=$true)][string]$TargetRoot,
    [bool]$SkipEnFin = $false
  )

  foreach ($folder in @("_configs", "_logs", "_random_demos")) {
    $srcFolder = Join-Path $SourceRoot $folder
    if (-not (Test-Path -LiteralPath $srcFolder)) {
      continue
    }
    $dstFolder = Join-Path $TargetRoot $folder
    New-Item -ItemType Directory -Force -Path $dstFolder | Out-Null
    Get-ChildItem -LiteralPath $srcFolder -File | ForEach-Object {
      if ($SkipEnFin -and $_.Name -like "*en_fin*") {
        return
      }
      Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $dstFolder $_.Name) -Force
    }
  }

  Get-ChildItem -LiteralPath $SourceRoot -File | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $TargetRoot $_.Name) -Force
  }
}

function Copy-SchemaEInputs {
  param(
    [Parameter(Mandatory=$true)][string]$SourceRoot,
    [Parameter(Mandatory=$true)][string]$TargetRoot
  )
  $inputs = Join-Path $SourceRoot "_inputs"
  if (-not (Test-Path -LiteralPath $inputs)) {
    return
  }
  $targetInputs = Join-Path $TargetRoot "_inputs"
  $schemas = Join-Path $inputs "_schemas"
  if (Test-Path -LiteralPath $schemas) {
    Copy-PathIfExists -Source $schemas -Destination (Join-Path $targetInputs "_schemas")
  }
  Get-ChildItem -LiteralPath $inputs -Directory | Where-Object { $_.Name -like "*_demos" } | ForEach-Object {
    Copy-PathIfExists -Source $_.FullName -Destination (Join-Path $targetInputs $_.Name)
  }
}

function Copy-DatasetResultDirs {
  param(
    [Parameter(Mandatory=$true)][string]$SourceRoot,
    [Parameter(Mandatory=$true)][string]$TargetRoot,
    [string[]]$SkipDatasets = @()
  )
  Get-ChildItem -LiteralPath $SourceRoot -Directory | Where-Object {
    $_.Name -notlike "_*" -and ($SkipDatasets -notcontains $_.Name)
  } | ForEach-Object {
    Copy-PathIfExists -Source $_.FullName -Destination (Join-Path $TargetRoot $_.Name)
  }
}

function Copy-EnFinOverride {
  param(
    [Parameter(Mandatory=$true)][string]$SourceRoot,
    [Parameter(Mandatory=$true)][string]$TargetRoot,
    [bool]$SchemaE = $false
  )
  if (-not $SourceRoot -or -not (Test-Path -LiteralPath $SourceRoot)) {
    return
  }

  Copy-PathIfExists -Source (Join-Path $SourceRoot "en_fin") -Destination (Join-Path $TargetRoot "en_fin")

  foreach ($folder in @("_configs", "_logs")) {
    $srcFolder = Join-Path $SourceRoot $folder
    if (-not (Test-Path -LiteralPath $srcFolder)) {
      continue
    }
    $dstFolder = Join-Path $TargetRoot $folder
    New-Item -ItemType Directory -Force -Path $dstFolder | Out-Null
    Get-ChildItem -LiteralPath $srcFolder -File | Where-Object { $_.Name -like "*en_fin*" } | ForEach-Object {
      Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $dstFolder $_.Name) -Force
    }
  }

  if ($SchemaE) {
    $schema = Join-Path $SourceRoot "_inputs\_schemas\en_fin_schema_full.json"
    if (Test-Path -LiteralPath $schema) {
      Copy-PathIfExists -Source $schema -Destination (Join-Path $TargetRoot "_inputs\_schemas\en_fin_schema_full.json")
    }
    $demos = Join-Path $SourceRoot "_inputs\en_fin_demos"
    if (Test-Path -LiteralPath $demos) {
      Copy-PathIfExists -Source $demos -Destination (Join-Path $TargetRoot "_inputs\en_fin_demos")
    }
  }
}

function Count-JsonlLines {
  param([Parameter(Mandatory=$true)][string]$Path)
  $count = 0
  $reader = [System.IO.File]::OpenText($Path)
  try {
    while ($null -ne $reader.ReadLine()) {
      $count++
    }
  } finally {
    $reader.Close()
  }
  return $count
}

New-Item -ItemType Directory -Force -Path $TargetRoot | Out-Null

foreach ($group in $Groups) {
  $groupTarget = Join-Path $TargetRoot $group.Name
  New-Item -ItemType Directory -Force -Path $groupTarget | Out-Null

  $skip = @()
  if ($group.SkipEnFinFromSource) {
    $skip = @("en_fin")
  }

  Copy-TopLevelSupport -SourceRoot $group.SourceRoot -TargetRoot $groupTarget -SkipEnFin:$group.SkipEnFinFromSource
  Copy-DatasetResultDirs -SourceRoot $group.SourceRoot -TargetRoot $groupTarget -SkipDatasets $skip

  if ($group.Name -eq "e2_schema_e") {
    Copy-SchemaEInputs -SourceRoot $group.SourceRoot -TargetRoot $groupTarget
  }

  if ($group.EnFinSourceRoot) {
    Copy-EnFinOverride -SourceRoot $group.EnFinSourceRoot -TargetRoot $groupTarget -SchemaE:($group.Name -eq "e2_schema_e")
  }
}

$manifest = [ordered]@{
  created_at = (Get-Date).ToString("s")
  target_root = $TargetRoot
  notes = @(
    "Result-only grouping for gpt-5.4-mini experiments.",
    "Large dataset input copies under _inputs/<dataset> are intentionally excluded.",
    "en_fin for e1_zero_shot, e1_few_shot, and e2_schema_e is taken from enfin_5.4mini_rerun."
  )
  groups = $Groups | ForEach-Object {
    [ordered]@{
      name = $_.Name
      source_root = $_.SourceRoot
      en_fin_source_root = $_.EnFinSourceRoot
      skip_en_fin_from_source = $_.SkipEnFinFromSource
    }
  }
  known_warnings = @(
    "e1_zero_shot/merged_genvea has 3314 JSONL rows in the source, while dataset_inference has 3315 rows.",
    "e4_randomshot/data-speed++ has 3943 JSONL rows in the source, while dataset_inference has 4596 rows."
  )
}
$manifest | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $TargetRoot "_source_manifest.json") -Encoding UTF8

$summary = @()
Get-ChildItem -LiteralPath $TargetRoot -Recurse -File -Filter "*predictions.jsonl" | Sort-Object FullName | ForEach-Object {
  $rel = $_.FullName.Substring($TargetRoot.Length + 1)
  $summary += [pscustomobject]@{
    relative_path = $rel
    lines = Count-JsonlLines -Path $_.FullName
    bytes = $_.Length
  }
}
$summary | Export-Csv -LiteralPath (Join-Path $TargetRoot "_prediction_file_summary.csv") -NoTypeInformation -Encoding UTF8
$summary | Format-Table -AutoSize

Write-Host "Grouped results written to $TargetRoot"
