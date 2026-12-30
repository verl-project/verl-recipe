#!/usr/bin/env bash
# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail

# User-adjustable settings. MODE=plan prints commands; train/all starts training.
MODE=${MODE:-plan}
PYTHON_BIN=${PYTHON_BIN:-python3}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}
NNODES=${NNODES:-1}
NGPUS=${NGPUS:-2}
TP_SIZE=${TP_SIZE:-2}
SEED=${SEED:-42}
if [[ -n "${STEPS:-}" ]]; then
    echo "STEPS is no longer supported. Pass --prompt-budget in prompts per sampler." >&2
    exit 2
fi
SAMPLERS=${SAMPLERS:-uniform ducb}
INPUT_DIR=${INPUT_DIR:-}
DATA_DIR=${DATA_DIR:-data/reasoning_seed42}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/ducb_reasoning}

# Resolve the interpreter before changing directory (relative venv paths work).
PYTHON_BIN=$(command -v -- "$PYTHON_BIN")
PYTHON_BIN=$(cd -- "$(dirname -- "$PYTHON_BIN")" && pwd)/$(basename -- "$PYTHON_BIN")
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
# Relative dataset/output paths follow the caller's working directory.
DATA_DIR=$(realpath -m -- "$DATA_DIR")
OUTPUT_DIR=$(realpath -m -- "$OUTPUT_DIR")
if [[ -n "$INPUT_DIR" ]]; then
    INPUT_DIR=$(realpath -m -- "$INPUT_DIR")
fi
read -r -a sampler_args <<< "$SAMPLERS"
args=(--mode "$MODE" --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR"
      --models "$MODEL_PATH" --nnodes "$NNODES" --ngpus "$NGPUS" --tp-size "$TP_SIZE"
      --seed "$SEED" --samplers "${sampler_args[@]}")
if [[ -n "$INPUT_DIR" ]]; then
    args+=(--input-dir "$INPUT_DIR")
fi
cd -- "$REPO_ROOT"
exec "$PYTHON_BIN" -m recipe.ducb.run_reasoning "${args[@]}" "$@"
