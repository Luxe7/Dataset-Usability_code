#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python -m l4ee.cli evaluate --config configs/experiments/default.yaml
