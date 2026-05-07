# Artifact Manifest

This manifest records the intended top-level structure of the release package.
It is a human-readable inventory, not a generated lockfile.

## Top-Level Directories

| Path | Purpose |
| --- | --- |
| `FINSEC-EE/` | English financial event extraction dataset release. |
| `FinNews-EE/` | Chinese financial news event extraction dataset release. |
| `usability_evaluation/` | Python package for diagnostic event extraction evaluation. |

## Dataset Files

| Path | Size bytes | SHA256 |
| --- | ---: | --- |
| `FINSEC-EE/FINSEC-EE.json` | 23,487,326 | `5A3A27E8F6E6D8361FAADED8601D72DBFDAB7669A87EF66F1639625F16D46FE5` |
| `FINSEC-EE/FINSEC-EE_schema.json` | 2,500 | `AD35E102C1E7776F6FB5E787C24D0ECC1D31F5B2FC2DA87BFBA5C031E56871FF` |
| `FINSEC-EE/LICENSE` | 1,463 | Dataset license and third-party source-text notice. |
| `FINSEC-EE/README.md` | 5,739 | Dataset documentation. |
| `FinNews-EE/data/FinNews-EE.json` | 27,643,237 | `70A78E63B96446906199E076816D0AEDB27BA8CE352AC146BD1A5CC3E89D3A3F` |
| `FinNews-EE/schemas/FinNews-EE_schema.json` | 18,223 | `003A364461A0A5AAFA760C19B588CC98E8244394E1ED550284E4C49F933FB4E0` |
| `FinNews-EE/LICENSE` | 1,437 | Dataset license and third-party source-text notice. |
| `FinNews-EE/README.md` | 4,468 | Dataset documentation. |

## Evaluation Code

| Path | Purpose |
| --- | --- |
| `usability_evaluation/pyproject.toml` | Python package metadata for `l4ee-pipeline`. |
| `usability_evaluation/src/l4ee/` | Pipeline implementation. |
| `usability_evaluation/configs/datasets/` | Dataset adapter configs. |
| `usability_evaluation/configs/experiments/` | Experiment configs. |
| `usability_evaluation/schemas/` | Code-compatible schema templates used by pipeline configs. |
| `usability_evaluation/scripts/` | Utility scripts for config generation, summaries, and reports. |
| `usability_evaluation/tests/` | Unit tests and toy integration fixture. |
| `usability_evaluation/README.md` | Pipeline documentation and command examples. |

## Included Scope

- Public gold data and schemas for FINSEC-EE and FinNews-EE.
- Evaluation source code and reusable scripts.
- Lightweight configs and tests.
- Dataset-level licenses and usage notes.

## Excluded Scope

- Model checkpoints and API credentials.
- Generated model prediction files.
- Generated evaluation outputs.
- Virtual environments, caches, logs, and compressed backups.

The excluded files are intentionally left out because they are local,
regenerable, too large, or not part of the public artifact.

