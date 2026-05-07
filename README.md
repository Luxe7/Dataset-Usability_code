# Financial Event Extraction Datasets and Usability Evaluation

This artifact contains two open financial event extraction datasets and the
diagnostic evaluation code used to analyze event extraction outputs.

It is organized for NeurIPS-style artifact review: the public datasets are kept
as standalone release directories, and the evaluation pipeline is kept as a
separate Python package. The directory names are intentionally unchanged so that
existing dataset READMEs, licenses, and code configs remain stable.

## Contents

```text
FINSEC-EE/
  FINSEC-EE.json              English financial event extraction dataset
  FINSEC-EE_schema.json       FINSEC-EE event ontology
  LICENSE
  README.md

FinNews-EE/
  data/FinNews-EE.json        Chinese financial news event extraction dataset
  schemas/FinNews-EE_schema.json
  LICENSE
  README.md

usability_evaluation/
  configs/                    Dataset and experiment configuration templates
  schemas/                    Code-compatible schema templates
  scripts/                    Reusable analysis and reporting utilities
  src/l4ee/                   Evaluation pipeline implementation
  tests/                      Unit tests and toy integration test
  pyproject.toml
  README.md

MANIFEST.md                   File inventory, scope, and checksums
README.md                     This file
```

## Dataset Summary

| Dataset | Language | Documents | Event mentions | Argument mentions | Event types | Main files |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| FINSEC-EE | English | 3,077 | 5,081 | 21,609 | 10 | `FINSEC-EE/FINSEC-EE.json`, `FINSEC-EE/FINSEC-EE_schema.json` |
| FinNews-EE | Chinese | 4,492 | 7,434 | 27,583 | 32 | `FinNews-EE/data/FinNews-EE.json`, `FinNews-EE/schemas/FinNews-EE_schema.json` |

Both datasets use UTF-8 JSON files. Each document contains a `doc_id`, `text`,
and an `events` list. Event mentions contain an `event_type`, a trigger span,
and argument spans. Character offsets are zero-based and end-exclusive.

Dataset-specific details, event inventories, loading examples, limitations, and
license notes are documented in:

- `FINSEC-EE/README.md`
- `FinNews-EE/README.md`

## License Scope

Each dataset directory contains its own `LICENSE`.

The dataset annotations, schemas, curation, formatting, metadata, and packaging
are released under CC BY 4.0. The source texts included in the dataset files may
remain subject to rights, terms, or restrictions of the original publishers,
filers, or news sources. Users are responsible for checking whether their
intended use of the underlying source text is permitted.

The evaluation code is provided for research and reproducibility. It has no
runtime dependency beyond Python for the included tests and core pipeline.

## Quick Dataset Loading

```python
import json
from pathlib import Path

finsec_docs = json.loads(
    Path("FINSEC-EE/FINSEC-EE.json").read_text(encoding="utf-8")
)
finnews_docs = json.loads(
    Path("FinNews-EE/data/FinNews-EE.json").read_text(encoding="utf-8")
)

print(len(finsec_docs), len(finnews_docs))
```

## Evaluation Code

The evaluation package lives in `usability_evaluation/`. It implements a
config-driven pipeline for normalization, structural validation, repair,
deduplication, metric evaluation, error taxonomy, slice analysis, stability
analysis, and report export.

The pipeline evaluates both extraction quality and engineering usability. In
addition to event and argument metrics, it reports structural validity, repair
cost, repair gain, severe error rates, and document-level engineering usability
scores.

Install the package:

```bash
cd usability_evaluation
python -m pip install -e .
```

Run the included tests:

```bash
cd usability_evaluation
python -B -m unittest discover -s tests -p "test_*.py" -v
```

Run the full pipeline from a configured experiment:

```bash
cd usability_evaluation
python -B -m l4ee.cli run-all --config configs/experiments/default.yaml
```

For a no-install local run:

```bash
cd usability_evaluation
PYTHONPATH=src python -B -m l4ee.cli run-all --config configs/experiments/default.yaml
```

On PowerShell, use:

```powershell
cd usability_evaluation
$env:PYTHONPATH = "src"
python -B -m l4ee.cli run-all --config configs/experiments/default.yaml
```

## Mapping Released Datasets To Evaluation Configs

The public dataset names and the evaluation config names are intentionally kept
separate:

| Public release directory | Evaluation config name | Dataset config |
| --- | --- | --- |
| `FINSEC-EE/` | `en_fin` | `usability_evaluation/configs/datasets/en_fin.yaml` |
| `FinNews-EE/` | `FinNews` | `usability_evaluation/configs/datasets/FinNews.yaml` |

The evaluation configs expect local gold data under `usability_evaluation/data/`
and prediction files under `usability_evaluation/predictions/`.

To use the released gold data with the existing config names:

```powershell
cd usability_evaluation
New-Item -ItemType Directory -Force data | Out-Null
Copy-Item ..\FINSEC-EE\FINSEC-EE.json data\en_fin.json
Copy-Item ..\FinNews-EE\data\FinNews-EE.json data\FinNews.json
```

Equivalent shell commands:

```bash
cd usability_evaluation
mkdir -p data
cp ../FINSEC-EE/FINSEC-EE.json data/en_fin.json
cp ../FinNews-EE/data/FinNews-EE.json data/FinNews.json
```

Prediction files are not included in this artifact. Generate model outputs
separately, then place or configure them as described in
`usability_evaluation/README.md`.

Default expected prediction paths include:

```text
usability_evaluation/predictions/en_fin/E1_zero_shot_predictions.jsonl
usability_evaluation/predictions/FinNews/E1_zero_shot_predictions.jsonl
```

The pipeline directory also includes code-compatible schema templates under
`usability_evaluation/schemas/`. The dataset release schemas remain in the
dataset directories and should be treated as the dataset-level ontology files.

## Artifact Scope

Included:

- FINSEC-EE gold annotations and schema.
- FinNews-EE gold annotations and schema.
- Diagnostic evaluation pipeline source code.
- Dataset and experiment config templates.
- Utility scripts used for analysis and report generation.
- Unit tests and a toy end-to-end integration test.

Not included:

- Model checkpoints.
- Model prediction files.
- Generated experiment outputs.
- Local caches, virtual environments, logs, and compressed backups.

The tests do not require the full datasets or model outputs. Full experiment
reproduction requires placing prediction files at the configured paths or
editing the dataset configs to point to local prediction files.

## Citation

If you use the datasets or evaluation code, cite the accompanying paper and the
specific dataset release used. Until a permanent release URL or DOI is assigned,
report the dataset name, version or release date, and the location from which
the artifact was obtained.

