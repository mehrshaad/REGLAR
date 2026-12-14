#!/usr/bin/env bash
# Full evaluation + chart pipeline. Run after adding new raw result files.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"

echo "==> 1. Evaluate every result file under Data/ and Benchmarks/"
"$PY" "${ROOT}/Evaluation/main.py" --all

echo "==> 2. Regenerate every chart"
"$PY" "${ROOT}/Charts/make_all.py"

echo "==> Done."
