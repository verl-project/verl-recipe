#!/usr/bin/env bash
# GRPO | Prefill/Decode Disaggregated Rollout | Dynamo (vLLM / SGLang) | FSDP / Megatron | NVIDIA GPUs
#
# Launches PD-disaggregated RL rollout shards behind Dynamo's KV-aware router over NIXL KV transfer.
# Knobs: ENGINE=vllm|sglang, PD_PREFILL_REPLICAS=1, DP_ATTN=4 (SGLang DP+EP), R3=1 (SGLang Megatron R3),
#        ENABLE_THUNDERAGENT=true.

set -euo pipefail

export PYTHONUNBUFFERED=1
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES || true

############################### configs ################################

CONFIG_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/config" && pwd)

ENGINE=${ENGINE:-vllm}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH}
TRAIN_FILE=${TRAIN_FILE:?set TRAIN_FILE (parquet)}
TEST_FILE=${TEST_FILE:-${TRAIN_FILE}}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
ROLLOUT_TP=${ROLLOUT_TP:-4}
TRAIN_BATCH=${TRAIN_BATCH:-16}
ROLLOUT_N=${ROLLOUT_N:-8}
TOTAL_STEPS=${TOTAL_STEPS:-100}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.6}

PD_PREFILL_REPLICAS=${PD_PREFILL_REPLICAS:-1}
PD_TRANSFER_BACKEND=${PD_TRANSFER_BACKEND:-nixl}
DP_ATTN=${DP_ATTN:-1}
R3=${R3:-0}
ENABLE_THUNDERAGENT=${ENABLE_THUNDERAGENT:-false}
TA_ROUTER_BLOCK_SIZE=${TA_ROUTER_BLOCK_SIZE:-16}
TA_PAUSE_THRESHOLD=${TA_PAUSE_THRESHOLD:-0.90}
TA_SESSION_RETENTION_SECS=${TA_SESSION_RETENTION_SECS:-1800}

export VERL_USE_EXTERNAL_MODULES="${VERL_USE_EXTERNAL_MODULES:-recipe.dynamo.register}"
export VERL_DYNAMO_FE_READY_TIMEOUT=${VERL_DYNAMO_FE_READY_TIMEOUT:-1800}

case "${ENGINE}" in
    vllm)
        python3 -c "import dynamo.vllm, vllm" || {
            echo "dynamo.vllm / vllm not importable" >&2
            exit 2
        }
        if [[ "${R3}" == "1" ]]; then
            echo "R3=1 preset currently targets ENGINE=sglang" >&2
            exit 2
        fi
        CONFIG_NAME=dynamo_trainer_v1_colocate
        ;;
    sglang)
        unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF || true
        python3 -c "import dynamo.sglang.sidecar, sglang" || {
            echo "dynamo.sglang.sidecar / sglang not importable" >&2
            exit 2
        }
        if [[ "${R3}" == "1" ]]; then
            CONFIG_NAME=dynamo_trainer_v1_colocate_sglang_r3
        else
            CONFIG_NAME=dynamo_trainer_v1_colocate_sglang
        fi
        ;;
    *)
        echo "Unsupported ENGINE=${ENGINE}; expected 'vllm' or 'sglang'" >&2
        exit 2
        ;;
esac

########################### parameter arrays ###########################

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

DATA=(
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size="${TRAIN_BATCH}"
    data.max_prompt_length="${MAX_PROMPT_LENGTH}"
    data.max_response_length="${MAX_RESPONSE_LENGTH}"
    data.filter_overlong_prompts=True
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
)

ACTOR=(
    actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH}"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
)
if [[ "${R3}" != "1" ]]; then
    MODEL+=(
        actor_rollout_ref.model.enable_gradient_checkpointing=True
        actor_rollout_ref.model.use_remove_padding=True
    )
    ACTOR+=(
        actor_rollout_ref.actor.fsdp_config.param_offload=True
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
        actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
        actor_rollout_ref.actor.use_dynamic_bsz=True
        actor_rollout_ref.actor.use_kl_loss=False
    )
fi

ROLLOUT=(
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}"
    actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
    actor_rollout_ref.rollout.n="${ROLLOUT_N}"
    actor_rollout_ref.rollout.multi_turn.enable=False
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.engine=${ENGINE}"
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.disaggregation.enabled=true
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.disaggregation.prefill_replicas=${PD_PREFILL_REPLICAS}"
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.disaggregation.transfer_backend=${PD_TRANSFER_BACKEND}"
)
if [[ "${ENGINE}" == "sglang" && "${PD_TRANSFER_BACKEND}" == "nixl" ]]; then
    # SGLang NIXL pins registered KV-cache RDMA descriptors across steps; update weights in-place without unmapping KV VMM.
    ROLLOUT+=(
        actor_rollout_ref.rollout.enable_sleep_mode=False
        actor_rollout_ref.rollout.free_cache_engine=False
    )
fi
if [[ "${ENGINE}" == "sglang" && "${DP_ATTN}" != "1" ]]; then
    ROLLOUT+=(
        actor_rollout_ref.rollout.data_parallel_size="${DP_ATTN}"
        actor_rollout_ref.rollout.expert_parallel_size="${DP_ATTN}"
        ++actor_rollout_ref.rollout.engine_kwargs.sglang.enable_dp_attention=true
    )
fi
case "${ENABLE_THUNDERAGENT}" in
    [Tt][Rr][Uu][Ee] | 1)
        ROLLOUT+=(
            ++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.enabled=true
            "++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.router_block_size=${TA_ROUTER_BLOCK_SIZE}"
            "++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.parameters.pause_threshold=${TA_PAUSE_THRESHOLD}"
            "++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.parameters.session_retention_seconds=${TA_SESSION_RETENTION_SECS}"
        )
        ;;
    *)
        ROLLOUT+=(++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.enabled=false)
        ;;
esac

TRAINER=(
    trainer.logger=console
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
    trainer.nnodes="${NNODES}"
    trainer.val_before_train=False
    trainer.total_training_steps="${TOTAL_STEPS}"
    trainer.test_freq=-1
    trainer.save_freq=-1
)

RAY=(
    "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES='${VERL_USE_EXTERNAL_MODULES}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DYNAMO_FE_READY_TIMEOUT='${VERL_DYNAMO_FE_READY_TIMEOUT}'"
)

########################### launch ###########################

python3 -m verl.trainer.main_ppo \
    --config-path "${CONFIG_DIR}" \
    --config-name "${CONFIG_NAME}" \
    "${RAY[@]}" \
    "${ALGORITHM[@]}" \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "$@"
