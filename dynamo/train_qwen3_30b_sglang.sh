#!/usr/bin/env bash
# GRPO | Qwen3-30B-A3B-Base | Dynamo SGLang rollout | FSDP training | NVIDIA GPUs
#
# Multi-turn ReTool GRPO through Dynamo + SGLang (SGLang counterpart to train_qwen3_30b_vllm.sh).
# Requires sglang, ai-dynamo, etcd, and nats-server on every node.

set -euo pipefail

export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES || true

############################### configs ################################

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CONFIG_DIR="${SCRIPT_DIR}/config"

PROJECT_NAME=${PROJECT_NAME:-retool-30b-dynamo}
EXP_NAME=${EXP_NAME:-qwen3-30b-dynamo-sglang}

NNODES=${NNODES:-4}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-16}
N_RESP_PER_PROMPT=${N_RESP_PER_PROMPT:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}

ACTOR_STRATEGY=${ACTOR_STRATEGY:-fsdp2}
ACTOR_LR=${ACTOR_LR:-1e-6}
ULYSSES_SP=${ULYSSES_SP:-4}
USE_FUSED_KERNELS=${USE_FUSED_KERNELS:-False}

ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.60}
ENFORCE_EAGER=${ENFORCE_EAGER:-False}
SESSION_AFFINITY_TTL_SECS=${SESSION_AFFINITY_TTL_SECS:-1800}
ENABLE_THUNDERAGENT=${ENABLE_THUNDERAGENT:-false}
TA_ROUTER_BLOCK_SIZE=${TA_ROUTER_BLOCK_SIZE:-16}
TA_PAUSE_THRESHOLD=${TA_PAUSE_THRESHOLD:-0.90}
TA_SESSION_RETENTION_SECS=${TA_SESSION_RETENTION_SECS:-1800}
DISABLE_PIECEWISE=${DISABLE_PIECEWISE:-0}
STREAM_INTERVAL=${STREAM_INTERVAL:-}

TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-100}
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:-999}
RESUME_MODE=${RESUME_MODE:-auto}

RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
MODEL_PATH=${MODEL_PATH:-"${RAY_DATA_HOME}/models/Qwen3-30B-A3B-Base"}
TRAIN_FILE=${TRAIN_FILE:-"${RAY_DATA_HOME}/data/dapo-math-17k.parquet"}
TEST_FILE=${TEST_FILE:-"${RAY_DATA_HOME}/data/aime-2025.parquet"}
TOOL_CONFIG=${TOOL_CONFIG:-recipe/retool/sandbox_fusion_tool_config.yaml}
CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${PROJECT_NAME}/${EXP_NAME}"}

export VERL_USE_EXTERNAL_MODULES="${VERL_USE_EXTERNAL_MODULES:-recipe.dynamo.register}"
export VERL_DYNAMO_FE_READY_TIMEOUT=${VERL_DYNAMO_FE_READY_TIMEOUT:-1800}

########################### parameter arrays ###########################

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
)

DATA=(
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.return_raw_chat=True
    data.train_batch_size="${TRAIN_BATCH_SIZE}"
    data.max_prompt_length="${MAX_PROMPT_LENGTH}"
    data.max_response_length="${MAX_RESPONSE_LENGTH}"
    data.filter_overlong_prompts=True
    data.truncation=error
    data.custom_cls.path=recipe/retool/retool.py
    data.custom_cls.name=CustomRLHFDataset
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.use_fused_kernels="${USE_FUSED_KERNELS}"
)

ACTOR=(
    actor_rollout_ref.actor.strategy="${ACTOR_STRATEGY}"
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=0.0
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.28
    actor_rollout_ref.actor.clip_ratio_c=10.0
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH_SIZE}"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.actor.ulysses_sequence_parallel_size="${ULYSSES_SP}"
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$((PPO_MAX_TOKEN_LEN_PER_GPU * 4))
)

SGLANG_EXTRA_ITEMS=()
[[ "${DISABLE_PIECEWISE}" == "1" ]] && SGLANG_EXTRA_ITEMS+=("\"--disable-piecewise-cuda-graph\"")
[[ -n "${STREAM_INTERVAL}" ]] && SGLANG_EXTRA_ITEMS+=("\"--stream-interval=${STREAM_INTERVAL}\"")
SGLANG_EXTRA_JSON=$(IFS=,; echo "${SGLANG_EXTRA_ITEMS[*]:-}")

ROLLOUT=(
    actor_rollout_ref.rollout.name=dynamo
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
    actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER}"
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.n="${N_RESP_PER_PROMPT}"
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.n=30
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.max_user_turns=8
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}"
    actor_rollout_ref.rollout.multi_turn.format=hermes
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.engine=sglang
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_timeout_s=1800
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.router_mode=kv
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.free_engine_on_train=true
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.router_session_affinity_ttl_secs=${SESSION_AFFINITY_TTL_SECS}"
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.extra_args=[${SGLANG_EXTRA_JSON}]"
)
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

REWARD=(
    reward.custom_reward_function.path=recipe/retool/retool.py
    reward.custom_reward_function.name=compute_score
)

TRAINER=(
    trainer.logger='["console"]'
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXP_NAME}"
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
    trainer.nnodes="${NNODES}"
    trainer.val_before_train=False
    trainer.test_freq="${TEST_FREQ}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}"
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.resume_mode="${RESUME_MODE}"
)

RAY=(
    "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES='${VERL_USE_EXTERNAL_MODULES}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DYNAMO_FE_READY_TIMEOUT='${VERL_DYNAMO_FE_READY_TIMEOUT}'"
)

########################### launch ###########################

python3 -m verl.trainer.main_ppo \
    --config-path "${CONFIG_DIR}" \
    --config-name dynamo_trainer_v1_colocate_sglang \
    "${RAY[@]}" \
    "${ALGORITHM[@]}" \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "$@"
