#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python -m l4ee.cli run-all --config configs/experiments/default.yaml
