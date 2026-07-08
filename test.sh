#!/usr/bin/env bash
# ITD testing/evaluation entry point.
# Usage: ./test.sh [--model-path path/to/adapter] [other runner args]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Run inference
python -m eval.infer.runner \
    --config config/infer_config.yaml \
    "$@"

# Evaluate results
RESULT_DIR="logs/eval/results"
if [ -d "${RESULT_DIR}" ] && [ "$(ls -A "${RESULT_DIR}"/*_result.json 2>/dev/null)" ]; then
    echo "[test.sh] Evaluating results in ${RESULT_DIR}"
    python -m eval.tools.evaluate_results "${RESULT_DIR}"/*_result.json --output "${RESULT_DIR}/metrics.json"
fi
