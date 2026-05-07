# L4EE Evaluation Pipeline

This directory contains the evaluation pipeline used for diagnostic analysis of LLM-based event extraction systems.
It includes evaluation code, reusable scripts, lightweight schemas, configuration templates, and toy tests.
The code package does not include model prediction files or generated experiment outputs.
When distributed as part of the top-level artifact, public datasets may be included in sibling directories.

The pipeline is designed to go beyond a single F1 score. It evaluates extraction quality, output validity, repairability, error taxonomy, and engineering usability.

## What This Repository Contains

```text
configs/
  datasets/                 Dataset configuration templates
  experiments/              Experiment configuration templates
schemas/                    Lightweight event schemas
scripts/                    Utility scripts for config generation and analysis
src/l4ee/                   Evaluation pipeline implementation
tests/                      Unit and toy integration tests
pyproject.toml              Package metadata
README.md
```

Large data and generated files are intentionally excluded through `.gitignore`, including:

- `data/`
- `predictions/`
- `dataset_inference/`
- `outputs/`
- `outputs_goldid/`
- experiment result folders such as `e1_*`, `e2_*`, `e3_*`, `e4_*`
- packed archives such as `*.zip`

## Evaluation Stages

The pipeline is organized as a sequence of reproducible stages:

1. **Normalization**
   - Reads heterogeneous gold and prediction formats.
   - Converts records into a unified event structure.
   - Preserves `doc_id`, `dataset`, `model`, `method`, and `run_id`.

2. **Structural validation**
   - Checks whether model outputs can be parsed as JSON.
   - Checks basic schema conformance.
   - Reports parse errors, schema errors, truncation signals, and related issue codes.

3. **Repair**
   - Runs repair levels `0-4`.
   - Level `0` keeps the raw output unchanged.
   - Level `1` repairs JSON wrapper issues.
   - Level `2` repairs schema-shape issues.
   - Level `3` applies lightweight enum and value normalization.
   - Level `4` removes invalid empty events, invalid arguments, and duplicate events.

4. **Deduplication**
   - Measures duplicate event and duplicate argument ratios.
   - Produces cleaned outputs for downstream scoring.

5. **Metric evaluation**
   - Computes event detection and argument extraction metrics.
   - Computes raw, repaired, and repair-gain summaries.

6. **Error taxonomy**
   - Assigns unified error codes.
   - Exports confusion matrices, role-level error breakdowns, and appendix-style cases.

7. **Slice analysis**
   - Reports performance by text length, event density, and event-type frequency buckets.

8. **Stability analysis**
   - Provides bootstrap summaries for single-run evaluation.
   - Supports run-to-run stability analysis when multiple runs are configured.

9. **Report export**
   - Writes CSV, JSONL, Markdown, and LaTeX-ready tables.

## Metrics

The implemented extraction metrics include:

- `ED_set`
- `ED_multiset`
- `EAE_triplet`
- `EAE_eventmatched`
- `FullEvent_strict`
- `FullEvent_relaxed`

The report also includes diagnostic quantities such as:

- `parse_ok_rate`
- `schema_ok_rate`
- `repair_gain`
- `fp_events_per_doc`
- `fp_args_per_doc`
- `severe_error_rate`

## Engineering Usability Metrics

The pipeline also reports engineering usability metrics. These metrics quantify whether a model output is directly usable by a downstream structured extraction system, rather than only whether it matches the gold annotation after forgiving post-processing.

Core usability outputs include:

- `engineering_usability_score`: document-level score on a 0-100 scale by default.
- `engineering_usability_score_mean`: mean usability score for a dataset / model / method group.
- `engineering_usability_penalty_mean`: mean penalty derived from issue severity and frequency.
- `engineering_unusable_rate`: fraction of documents below the unusable threshold.
- `repair_cost_avg`: average number of repair actions.
- `repair_gain_engineering_usability_score_mean`: usability improvement after repair.

The default usability configuration is in `configs/experiments/default.yaml`:

```json
"usability_score": {
  "enabled": true,
  "score_scale": 100.0,
  "unusable_threshold": 60.0,
  "interpolation_points": [[0, 0.0], [1, 0.05], [2, 0.18], [3, 0.45], [4, 0.8]]
}
```

Implementation entry points:

- `src/l4ee/usability/scoring.py`: converts issue-code counts into usability scores.
- `src/l4ee/metrics/runner.py`: aggregates document-level usability metrics.
- `src/l4ee/report/runner.py`: exports usability columns to report tables.

Main exported files:

- `outputs/<experiment_name>/reports/main_results.csv`
- `outputs/<experiment_name>/reports/structure_repair_table.csv`

## Data Layout

The repository does not ship full datasets or model predictions. To run the default templates, place data and prediction files according to the paths configured in `configs/datasets/*.yaml`.

The default dataset configs use this repository-relative layout:

```text
data/<dataset>.json
schemas/<dataset>_schema.json
predictions/<dataset>/E1_zero_shot_predictions.jsonl
```

Each dataset config can be edited to point to another local path. Relative paths are resolved from the repository root.

Supported input styles:

- Gold data as a standalone JSON file.
- Schema as a standalone JSON file.
- Predictions as JSONL files with embedded prediction strings.
- Gold references and schema prompts embedded in prediction rows, when configured.

## Installation

Python `3.11+` is recommended.

The core implementation uses the Python standard library. Optional dependencies are listed in `pyproject.toml` for extended analysis workflows.

```powershell
python -m pip install -e .
```

For a minimal local run without installation:

```powershell
$env:PYTHONPATH = "src"
```

## Running the Pipeline

Run the full pipeline:

```powershell
$env:PYTHONPATH = "src"
python -B -m l4ee.cli run-all --config configs/experiments/default.yaml
```

Run individual stages:

```powershell
$env:PYTHONPATH = "src"

python -B -m l4ee.cli normalize --config configs/experiments/default.yaml
python -B -m l4ee.cli validate --config configs/experiments/default.yaml
python -B -m l4ee.cli repair --config configs/experiments/default.yaml
python -B -m l4ee.cli dedup --config configs/experiments/default.yaml
python -B -m l4ee.cli evaluate --config configs/experiments/default.yaml
python -B -m l4ee.cli taxonomy --config configs/experiments/default.yaml
python -B -m l4ee.cli slices --config configs/experiments/default.yaml
python -B -m l4ee.cli stability --config configs/experiments/default.yaml
python -B -m l4ee.cli report --config configs/experiments/default.yaml
```

## Output Files

For the default experiment, outputs are written to:

```text
outputs/E1_diagnostic/
```

Important report files:

- `main_results.csv`: main metric table.
- `structure_repair_table.csv`: repair gains, repair cost, and usability changes.
- `taxonomy_table.csv`: error taxonomy summary.
- `slice_table.csv`: slice-level analysis.
- `stability_table.csv`: bootstrap and stability summary.
- `error_cases.jsonl`: structured error cases.
- `appendix_cases.md`: appendix-style qualitative cases.
- `main_results.tex`: LaTeX-ready main table.

## Configuration

The main experiment template is:

- `configs/experiments/default.yaml`

The files use a `.yaml` extension but are currently written in JSON syntax. This keeps them compatible with YAML 1.2 while allowing the pipeline to parse them with the Python standard library.

Common fields to edit:

- `experiment_name`
- `datasets`
- `inputs.output_dir`
- `inputs.datasets_dir`
- `repair.levels`
- `repair.dedup_similarity_threshold`
- `matching.eae_mode`
- `slices.length_buckets`
- `slices.density_buckets`
- `stability.bootstrap_samples`
- `usability_score`
- `report.error_cases_top_n`

## Adding a Dataset

Create a new dataset config:

```text
configs/datasets/new_dataset.yaml
```

Minimal example:

```json
{
  "dataset_name": "new_dataset",
  "language": "en",
  "schema": {
    "source": "file",
    "path": "schemas/new_dataset_schema.json",
    "format": "schema_json"
  },
  "gold": {
    "source": "file",
    "path": "data/new_dataset.json",
    "format": "gold_json"
  },
  "predictions": [
    {
      "path": "predictions/new_dataset/E1_zero_shot_predictions.jsonl",
      "format": "jsonl_embedded",
      "model": "model_name",
      "method": "method_name",
      "run_id": "run_1"
    }
  ]
}
```

Then add `new_dataset` to the `datasets` list in an experiment config.

## Adding an Experiment

To compare a new prompt, decoding setting, model, or method:

1. Copy an existing experiment config in `configs/experiments/`.
2. Add or modify dataset prediction sources.
3. Assign meaningful `model`, `method`, and `run_id` values.

The pipeline automatically groups results by:

```text
dataset / model / method / run_id / repair_level
```

## Tests

Run all tests:

```powershell
python -B -m unittest discover -s tests -p "test_*.py" -v
```

The included test suite uses toy fixtures and does not require the full datasets.

## Notes for Reviewers

This artifact is intended to expose the evaluation logic and reproducible workflow without bundling model outputs or generated results.
The toy integration test exercises the full pipeline end to end.
Full benchmark reproduction requires placing the corresponding gold files and prediction files in the paths described above or editing the dataset configs to local paths.
