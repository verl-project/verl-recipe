#!/usr/bin/env bash
set -euo pipefail
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES || true

# Unified 0.5B CI runner for comparing Dynamo vs Native rollout backends in verl >= 0.10.0.
#
# Required env vars:
#   ENGINE : vllm | sglang
#   STACK  : native | dynamo
#   MODE   : colocate_sync | colocate_async | fully_async
#
# Optional env vars:
#   MODEL_PATH, DATA_DIR, TRAIN_FILE, TEST_FILE, LOG_FILE
#   TOTAL_STEPS (default 6), TRAIN_BSZ (default 16), MINI_BSZ (default 8)
#   COLOCATE_GPUS (default 2), TRAINER_GPUS (default 1), ROLLOUT_GPUS (default 1)
#   PARAM_SYNC_STEP (default 2), MAX_PROMPT_LENGTH (default 256), MAX_RESPONSE_LENGTH (default 256)
#   ROLLOUT_N (default 4), GPU_MEM_UTIL (default 0.5), DYNAMO_ROUTER_MODE (default kv)

ENGINE=${ENGINE:?ENGINE must be vllm or sglang}
STACK=${STACK:?STACK must be native or dynamo}
MODE=${MODE:?MODE must be colocate_sync, colocate_async, or fully_async}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DYNAMO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
DYNAMO_CONFIG_DIR="${DYNAMO_ROOT}/config"

RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
MODEL_PATH=${MODEL_PATH:-"${RAY_DATA_HOME}/models/Qwen2.5-0.5B-Instruct"}
DATA_DIR=${DATA_DIR:-"/tmp/verl_dynamo_ci_data"}
TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/train.parquet"}
TEST_FILE=${TEST_FILE:-"${DATA_DIR}/val.parquet"}

if [[ ! -f "${TRAIN_FILE}" || ! -f "${TEST_FILE}" ]]; then
    python3 "${SCRIPT_DIR}/ci_prepare_data.py" --out-dir "${DATA_DIR}"
fi

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-256}
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
ROLLOUT_N=${ROLLOUT_N:-4}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.5}
TOTAL_STEPS=${TOTAL_STEPS:-6}
TRAIN_BSZ=${TRAIN_BSZ:-16}
MINI_BSZ=${MINI_BSZ:-8}
COLOCATE_GPUS=${COLOCATE_GPUS:-2}
TRAINER_GPUS=${TRAINER_GPUS:-1}
ROLLOUT_GPUS=${ROLLOUT_GPUS:-1}
PARAM_SYNC_STEP=${PARAM_SYNC_STEP:-2}
DYNAMO_ROUTER_MODE=${DYNAMO_ROUTER_MODE:-kv}
SEED=${SEED:-42}

if [[ "${ENGINE}" == "sglang" ]]; then
    unset PYTORCH_CUDA_ALLOC_CONF || true
fi

CONFIG_ARGS=()
BACKEND_ARGS=()
MODE_ARGS=()

if [[ "${STACK}" == "dynamo" ]]; then
    export VERL_USE_EXTERNAL_MODULES="${VERL_USE_EXTERNAL_MODULES:-recipe.dynamo.register}"
    case "${MODE}_${ENGINE}" in
        colocate_sync_vllm)      PRESET="dynamo_trainer_v1_colocate_sync" ;;
        colocate_sync_sglang)    PRESET="dynamo_trainer_v1_colocate_sync_sglang" ;;
        colocate_async_vllm)     PRESET="dynamo_trainer_v1_colocate" ;;
        colocate_async_sglang)   PRESET="dynamo_trainer_v1_colocate_sglang" ;;
        fully_async_vllm)        PRESET="dynamo_trainer_v1_separate" ;;
        fully_async_sglang)      PRESET="dynamo_trainer_v1_separate" ;;
        *) echo "Unsupported MODE_ENGINE=${MODE}_${ENGINE}" >&2; exit 2 ;;
    esac
    CONFIG_ARGS=(
        --config-path "${DYNAMO_CONFIG_DIR}"
        "--config-name=${PRESET}"
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES='${VERL_USE_EXTERNAL_MODULES}'"
    )
    BACKEND_ARGS=(
        actor_rollout_ref.rollout.name=dynamo
        "++actor_rollout_ref.rollout.engine_kwargs.dynamo.router_mode=${DYNAMO_ROUTER_MODE}"
        ++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.enabled=false
    )
    if [[ "${ENGINE}" == "sglang" ]]; then
        BACKEND_ARGS+=(
            ++actor_rollout_ref.rollout.engine_kwargs.dynamo.engine=sglang
            ++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_completion_token_ids=true
            ++actor_rollout_ref.rollout.engine_kwargs.dynamo.enable_worker_system_metrics=true
        )
    fi
elif [[ "${STACK}" == "native" ]]; then
    BACKEND_ARGS=(
        "actor_rollout_ref.rollout.name=${ENGINE}"
        trainer.use_v1=True
        transfer_queue.enable=True
        ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=null
    )
else
    echo "STACK must be native or dynamo, got ${STACK}" >&2
    exit 2
fi

case "${MODE}" in
    colocate_sync)
        CE_BACKEND=$([[ "${ENGINE}" == "vllm" ]] && echo "vllm_ipc" || echo "naive")
        MODE_ARGS=(
            trainer.v1.trainer_mode=sync
            trainer.nnodes=1
            "trainer.n_gpus_per_node=${COLOCATE_GPUS}"
            "data.train_batch_size=${TRAIN_BSZ}"
            "actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BSZ}"
            "actor_rollout_ref.rollout.checkpoint_engine.backend=${CE_BACKEND}"
            "++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_CUMEM_ENABLE='0'"
        )
        ;;
    colocate_async)
        CE_BACKEND=$([[ "${ENGINE}" == "vllm" ]] && echo "vllm_ipc" || echo "naive")
        MODE_ARGS=(
            trainer.v1.trainer_mode=colocate_async
            ++trainer.v1.colocate_async.num_warmup_batches=1
            trainer.nnodes=1
            "trainer.n_gpus_per_node=${COLOCATE_GPUS}"
            "data.train_batch_size=${TRAIN_BSZ}"
            "actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BSZ}"
            "actor_rollout_ref.rollout.checkpoint_engine.backend=${CE_BACKEND}"
        )
        ;;
    fully_async)
        export NCCL_CUMEM_ENABLE=0
        CE_BACKEND=$([[ "${ENGINE}" == "vllm" ]] && echo "vllm_nccl" || echo "nccl")
        SEP_TRAIN_BSZ=$((PARAM_SYNC_STEP * MINI_BSZ))
        MODE_ARGS=(
            trainer.v1.trainer_mode=separate_async
            ++trainer.v1.separate_async.num_warmup_batches=1
            "++trainer.v1.separate_async.parameter_sync_step=${PARAM_SYNC_STEP}"
            actor_rollout_ref.actor.strategy=fsdp2
            algorithm.rollout_correction.bypass_mode=True
            trainer.nnodes=1
            "trainer.n_gpus_per_node=${TRAINER_GPUS}"
            actor_rollout_ref.rollout.nnodes=1
            "actor_rollout_ref.rollout.n_gpus_per_node=${ROLLOUT_GPUS}"
            "data.train_batch_size=${SEP_TRAIN_BSZ}"
            "actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BSZ}"
            "actor_rollout_ref.rollout.checkpoint_engine.backend=${CE_BACKEND}"
        )
        ;;
    *)
        echo "MODE must be colocate_sync, colocate_async, or fully_async; got ${MODE}" >&2
        exit 2
        ;;
esac

EXP_NAME="ci-${ENGINE}-${STACK}-${MODE}"
CMD=(
    python3 -m verl.trainer.main_ppo
    ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"}
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
    "data.train_files=${TRAIN_FILE}"
    "data.val_files=${TEST_FILE}"
    data.val_batch_size=16
    "++data.seed=${SEED}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}"
    "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.free_cache_engine=True
    ++actor_rollout_ref.rollout.enable_sleep_mode=True
    actor_rollout_ref.rollout.multi_turn.enable=False
    actor_rollout_ref.rollout.agent.num_workers=4
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0
    actor_rollout_ref.rollout.val_kwargs.n=1
    "${BACKEND_ARGS[@]}"
    "${MODE_ARGS[@]}"
    trainer.logger='["console"]'
    trainer.project_name=verl-dynamo-ci
    "trainer.experiment_name=${EXP_NAME}"
    trainer.val_before_train=True
    trainer.test_freq=-1
    trainer.save_freq=-1
    "trainer.total_training_steps=${TOTAL_STEPS}"
    trainer.total_epochs=100
    "$@"
)

if [[ -n "${LOG_FILE:-}" ]]; then
    mkdir -p "$(dirname "${LOG_FILE}")"
    "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
else
    "${CMD[@]}"
fi
