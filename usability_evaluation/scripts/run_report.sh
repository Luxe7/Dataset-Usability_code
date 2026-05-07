#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python -m l4ee.cli report --config configs/experiments/default.yaml
