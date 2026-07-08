#!/usr/bin/env bash
# ITD training entry point.
# Usage: ./train.sh [--run-train] [other pipeline args]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

python -m train.pipeline \
    --config config/train_config.yaml \
    "$@"
