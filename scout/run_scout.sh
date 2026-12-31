#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
data_dir="${DATA_DIR:-$HOME/data/gsm8k}"

exec python3 -m scout.main_scout \
    "data.train_files=$data_dir/train.parquet" \
    "data.val_files=$data_dir/test.parquet" \
    "$@"
