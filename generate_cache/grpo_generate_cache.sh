#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-8B}
DATA_DIR=${DATA_DIR:-$HOME/data/gsm8k}
CACHE_DIR=${CACHE_DIR:-$(mktemp -d "$HOME/gencache.XXXXXXXX")}

python3 -m verl.trainer.main_ppo \
    --config-path "$PWD/generate_cache/config" \
    --config-name generate_cache_trainer \
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$PWD/generate_cache/config/agent.yaml" \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    "data.train_files=$DATA_DIR/train.parquet" \
    "data.val_files=$DATA_DIR/test.parquet" \
    "trainer.gen_cache.save_path=$CACHE_DIR" \
    "trainer.gen_cache.use_gen_cache=${USE_GEN_CACHE:-true}" \
    "trainer.device=${DEVICE:-npu}" \
    "$@"
