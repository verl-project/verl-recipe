#!/usr/bin/env bash
# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.
#
# DAPO-Math-17k | Qwen3.5-35B-A3B-Base | 8K Reasoning | TorchTitan TpuGraphTrainer + vLLM Rollout | TPU v7x
#
# Wraps upstream verl's TPU V1 separate-async launcher (examples/tpu/grpo/run_qwen3_5_torchtitan.sh)
# rather than the legacy V0 synchronous RayDAPOTrainer in recipe/dapo/main_dapo.py, while reusing the
# DAPO-Math-17k dataset, math_dapo verifier, and DAPO training hyperparameters (zero KL, token-mean
# loss, Clip-Higher 0.2/0.28 when clipping is enabled, and off-policy bypass-REINFORCE + token TIS 3.0
# for separate-async overlap).
#
# Validated 3-seed / 200-step pure-upstream TPU v7x defaults (32 chips = 64 TensorCores, 8T + 24R):
#   - Trainer:  2 hosts x 8 TensorCores (2x2x2 slice, 16-way SimpleFSDP, TP=1, CP=1, EP=1,
#               TpuGraphTrainer split=1 + Tokamax Splash + fused GDN + SparseCore offload)
#   - Rollout:  6 hosts x 8 TensorCores (6 x 2x2x1 slices, 24 x TP=2/EP=2 FP8 MoE replicas,
#               vLLM 0.34.0 async_scheduling=True, CUSTOM batched-RPA attention,
#               FUSED_MOE_DECODE_KERNEL=1 cap 256, dummy weight load + tpu-sync norm parity check)
#   - Context:  2,048 prompt + 8,192 response, 32 prompts x 16 rollouts = 512 seq/step
#   - Overlap:  watermark_batches=2, max_outstanding_batches=4, max_off_policy_threshold=6 (wait);
#               set MAX_OUTSTANDING_BATCHES=2 only if strictly targeting mean staleness < 2.0
#               (1-seed: 33.99 s/step, +41% slower, st 1.45, with no measured KL or AIME gain)
#   - Stability: FP32 lm_head (head_dtype=float32), fp32_logits=True, FP32 GDN state
#               (mamba_ssm_cache_dtype=float32), bypass-REINFORCE + token TIS 3.0
#
# Set ROLLOUT_FP8_MOE=False to run the matched BF16 rollout control arm on the same cluster.
# Set USE_GRAPH_TRAINER_OPT=False to fall back to eager-block TorchTitan training.
# On GKE clusters where the Ray head has no allocatable CPU, pass TQ_REQUIRED_NODE_RESOURCE=TPU.
#
# Data preparation (two options):
#   1. Full deduplicated 3-set benchmark (default — reproduces the published AIME24+25 / MATH-500 table):
#        python3 dapo/prepare_dapo_eval_data.py --download --out-data-dir "${RAY_DATA_HOME:-/data}/data"
#      Produces train_base.parquet (17,398 unique train prompts) + AIME25x16, AIME24x16, MATH-500.
#   2. Minimal smoke-test path (reuses existing GPU script; 1.79M duplicated train rows + AIME-2024 only):
#        VERL_HOME="${RAY_DATA_HOME:-/data}" bash dapo/prepare_dapo_data.sh
#      Then override:
#        TRAIN_FILE="${RAY_DATA_HOME}/data/dapo-math-17k.parquet" \
#        TEST_FILE="${RAY_DATA_HOME}/data/aime-2024.parquet" VAL_FILES="" \
#        bash dapo/run_dapo_qwen3_5_35b_base_tpu.sh
#
# MODEL_PATH must be a text-only Qwen3.5 checkpoint (Qwen3_5MoeForCausalLM).

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${VERL_ROOT:-}" ]]; then
    if [[ -f "${SCRIPT_DIR}/../../examples/tpu/grpo/run_qwen3_5_torchtitan.sh" ]]; then
        VERL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    elif [[ -f "/workspace/verl/examples/tpu/grpo/run_qwen3_5_torchtitan.sh" ]]; then
        VERL_ROOT="/workspace/verl"
    elif [[ -f "${HOME}/verl/examples/tpu/grpo/run_qwen3_5_torchtitan.sh" ]]; then
        VERL_ROOT="${HOME}/verl"
    else
        echo "ERROR: Set VERL_ROOT to your verl checkout containing examples/tpu/grpo/run_qwen3_5_torchtitan.sh" >&2
        exit 1
    fi
fi

# Topology: 32 physical TPU v7x chips (64 TensorCores) = 8T (2 hosts x 8 TC) + 24R (6 hosts x 8 TC).
export TPU_ACCELERATOR_TYPE="${TPU_ACCELERATOR_TYPE:-tpu7x}"
export NNODES_TRAINER="${NNODES_TRAINER:-2}"
export N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-8}"
export NNODES_ROLLOUT="${NNODES_ROLLOUT:-6}"
export N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-8}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
export CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-1}"
export CONTEXT_PARALLEL_STRATEGY="${CONTEXT_PARALLEL_STRATEGY:-all_gather}"
export EXPERT_PARALLEL_SIZE="${EXPERT_PARALLEL_SIZE:-1}"
export ROLLOUT_TENSOR_PARALLEL_SIZE="${ROLLOUT_TENSOR_PARALLEL_SIZE:-2}"
export ROLLOUT_EXPERT_PARALLEL_SIZE="${ROLLOUT_EXPERT_PARALLEL_SIZE:-2}"
export ROLLOUT_LOAD_FORMAT="${ROLLOUT_LOAD_FORMAT:-dummy}"
export FUSE_QKV="${FUSE_QKV:-True}"
export USE_KL_LOSS="${USE_KL_LOSS:-False}"
export PARAM_DTYPE="${PARAM_DTYPE:-float32}"
export FP32_MASTER="${FP32_MASTER:-False}"
export OPTIMIZER_HOST_OFFLOAD="${OPTIMIZER_HOST_OFFLOAD:-False}"

# Trainer execution mode: TpuGraphTrainer (split=1) + typed Splash/MoE/LCE/GDN config by default.
USE_GRAPH_TRAINER_OPT="${USE_GRAPH_TRAINER_OPT:-True}"
if [[ "${USE_GRAPH_TRAINER_OPT,,}" == "true" ]]; then
    export TRAINER_MODE="${TRAINER_MODE:-graph_trainer}"
    export GRAPH_TRAINER_SPLIT_LAYERS="${GRAPH_TRAINER_SPLIT_LAYERS:-1}"
    export MODEL_KERNELS="${MODEL_KERNELS:-all}"
    export OPTIM_IMPL="${OPTIM_IMPL:-fused}"
    export SPARSECORE_OFFLOAD="${SPARSECORE_OFFLOAD:-True}"
else
    export MODEL_KERNELS="${MODEL_KERNELS:-auto}"
    export OPTIM_IMPL="${OPTIM_IMPL:-foreach}"
    export ACTIVATION_CHECKPOINT="${ACTIVATION_CHECKPOINT:-selective}"
fi

# Paths and run metadata (default matches dapo/prepare_dapo_eval_data.py to reproduce the published table;
# for a minimal smoke test with dapo/prepare_dapo_data.sh, override TRAIN_FILE, TEST_FILE, and VAL_FILES="").
export RAY_DATA_HOME="${RAY_DATA_HOME:-/data}"
export MODEL_NAME="${MODEL_NAME:-Qwen3.5-35B-A3B-Base}"
export MODEL_PATH="${MODEL_PATH:-${RAY_DATA_HOME}/assets/hf/${MODEL_NAME}-text}"
export TRAIN_FILE="${TRAIN_FILE:-${RAY_DATA_HOME}/data/dapo_math_17k/train_base.parquet}"
export TEST_FILE="${TEST_FILE:-${RAY_DATA_HOME}/data/dapo_eval/aime2025_x16_base.parquet}"
# Hydra list for multi-dataset validation (set VAL_FILES="" to fall back to single TEST_FILE).
VAL_FILES="${VAL_FILES-[${RAY_DATA_HOME}/data/dapo_eval/aime2025_x16_base.parquet,${RAY_DATA_HOME}/data/dapo_eval/aime2024_x16_base.parquet,${RAY_DATA_HOME}/data/dapo_eval/math500_base.parquet]}"
export PROJECT_NAME="${PROJECT_NAME:-verl_tpu_dapo}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_5_35b_base_dapo_math_8k}"
export SEED="${SEED:-1}"

# Batch, context, and async overlap (512 seq/step = 32 prompts x 16 rollouts, 8K response horizon).
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-32}"
export ROLLOUT_N="${ROLLOUT_N:-16}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
export LEARNING_RATE="${LEARNING_RATE:-1e-6}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-10}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-200}"
export MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-8192}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.70}"
export WATERMARK_BATCHES="${WATERMARK_BATCHES:-${NUM_WARMUP_BATCHES:-2}}"
MAX_OUTSTANDING_BATCHES="${MAX_OUTSTANDING_BATCHES:-4}"
export PAD_TO_LENGTH_BUCKET="${PAD_TO_LENGTH_BUCKET:-512}"
export USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"
export MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-32768}"
export TRAINER_SCOPED_VMEM_LIMIT_KIB="${TRAINER_SCOPED_VMEM_LIMIT_KIB-65472}"
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="${TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL:-1}"
export VERL_TPU_TIMELINE="${VERL_TPU_TIMELINE:-1}"

if [[ "${USE_GRAPH_TRAINER_OPT,,}" == "true" ]]; then
    export STATIC_MICRO_BATCH_LEN="${STATIC_MICRO_BATCH_LEN:-32768}"
    export STATIC_MAX_RESPONSE_LEN="${STATIC_MAX_RESPONSE_LEN:-${MAX_RESPONSE_LEN}}"
fi

# Validation and checkpointing.
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1460}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
export TEST_FREQ="${TEST_FREQ:-20}"
VAL_DO_SAMPLE="${VAL_DO_SAMPLE:-True}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-0.6}"
VAL_TOP_P="${VAL_TOP_P:-0.95}"
VAL_N="${VAL_N:-1}"
SAVE_FREQ="${SAVE_FREQ:-50}"
RESUME_MODE="${RESUME_MODE:-auto}"
CKPTS_DIR="${CKPTS_DIR:-/tmp/verl_checkpoints/${EXPERIMENT_NAME}}"
VAL_DATA_DIR="${VAL_DATA_DIR:-/tmp/verl_dump/${EXPERIMENT_NAME}/validation}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-/tmp/verl_dump/${EXPERIMENT_NAME}/rollout}"
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-0}"

# Rollout precision, attention backend, async scheduling, and tpu-sync options.
# Set ROLLOUT_FP8_MOE=False for the matched BF16 control arm.
ROLLOUT_FP8_MOE="${ROLLOUT_FP8_MOE:-True}"
ROLLOUT_ATTENTION_BACKEND="${ROLLOUT_ATTENTION_BACKEND-CUSTOM}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-True}"
TPU_MOE_SKIP_PADDED_TOKENS="${TPU_MOE_SKIP_PADDED_TOKENS:-1}"
TPU_ENABLE_GDN_DYNAMIC_TILING="${TPU_ENABLE_GDN_DYNAMIC_TILING:-1}"
USE_MOE_FUSED_EP_KERNEL="${USE_MOE_FUSED_EP_KERNEL:-0}"
TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL="${TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL:-30m}"
TPU_SYNC_VERIFY_PARITY="${TPU_SYNC_VERIFY_PARITY:-norm}"
TPU_SYNC_RELEASE_BUFFERS="${TPU_SYNC_RELEASE_BUFFERS:-True}"
SEQ_BUCKET_SIZE="${SEQ_BUCKET_SIZE:-2048}"
FP32_LOGITS="${FP32_LOGITS:-True}"
# Optional TransferQueue storage placement tag (e.g. "TPU" on GKE clusters with separate CPU head nodes).
TQ_REQUIRED_NODE_RESOURCE="${TQ_REQUIRED_NODE_RESOURCE:-}"

# Stability & algorithm settings (bypass-REINFORCE + token TIS 3.0 for async overlap; DAPO Clip-Higher
# 0.2/0.28 and token-mean loss aggregation when PPO clipping is enabled).
BASE_PASSTHROUGH_TEMPLATE="${BASE_PASSTHROUGH_TEMPLATE:-True}"
BYPASS_MODE="${BYPASS_MODE:-True}"
BYPASS_LOSS_TYPE="${BYPASS_LOSS_TYPE:-reinforce}"
ROLLOUT_IS="${ROLLOUT_IS:-token}"
ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-3.0}"
ROLLOUT_IS_BATCH_NORMALIZE="${ROLLOUT_IS_BATCH_NORMALIZE:-False}"
ROLLOUT_RS="${ROLLOUT_RS:-null}"
CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.28}"
CLIP_RATIO_C="${CLIP_RATIO_C:-1.0e9}"
LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"
MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-6}"
MAX_OFF_POLICY_STRATEGY="${MAX_OFF_POLICY_STRATEGY:-wait}"
SAMPLER_POLL_INTERVAL="${SAMPLER_POLL_INTERVAL:-0.1}"
# Experimental / unverified under separate_async (all reported 3-seed runs keep ENABLE_FILTER_GROUPS=False).
# V1 StreamingDataloader reads max_inflight_gen_batches (max_num_gen_batches is ignored with a warning in V1).
ENABLE_FILTER_GROUPS="${ENABLE_FILTER_GROUPS:-False}"
FILTER_GROUPS_METRIC="${FILTER_GROUPS_METRIC:-acc}"
MAX_INFLIGHT_GEN_BATCHES="${MAX_INFLIGHT_GEN_BATCHES:-3}"

EXTRA_OVERRIDES=()

if [[ -n "${VAL_FILES}" ]]; then
    EXTRA_OVERRIDES+=("data.val_files=${VAL_FILES}")
fi

if [[ "${BASE_PASSTHROUGH_TEMPLATE,,}" == "true" ]]; then
    EXTRA_OVERRIDES+=(
        "++data.apply_chat_template_kwargs.enable_thinking=False"
        "actor_rollout_ref.model.custom_chat_template='{% for message in messages %}{{ message.content }}{% endfor %}'"
    )
fi

if [[ -n "${ROLLOUT_ATTENTION_BACKEND}" ]]; then
    EXTRA_OVERRIDES+=(
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=${ROLLOUT_ATTENTION_BACKEND}"
    )
fi

_VLLM_COPY_LIST=(
    LIBTPU_INIT_ARGS TPU_ACCELERATOR_TYPE TPU_MOE_SKIP_PADDED_TOKENS
    TPU_ENABLE_GDN_DYNAMIC_TILING TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL
    FUSED_MOE_DECODE_KERNEL USE_MOE_FUSED_EP_KERNEL VLLM_ASYNC_SCHEDULING
)
if [[ "${ROLLOUT_FP8_MOE,,}" == "true" ]]; then
    export QUANTIZE_ON_LOAD_PREFIXES="${QUANTIZE_ON_LOAD_PREFIXES:-experts,shared_expert}"
    export FUSED_MOE_DECODE_KERNEL="${FUSED_MOE_DECODE_KERNEL:-1}"
    export FUSED_MOE_DECODE_KERNEL_MAX_TOKENS="${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS:-256}"
    _VLLM_COPY_LIST+=(QUANTIZE_ON_LOAD_PREFIXES FUSED_MOE_DECODE_KERNEL_MAX_TOKENS)
    EXTRA_OVERRIDES+=(
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_fp8_moe=True"
        "++ray_kwargs.ray_init.runtime_env.env_vars.QUANTIZE_ON_LOAD_PREFIXES='${QUANTIZE_ON_LOAD_PREFIXES}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL='${FUSED_MOE_DECODE_KERNEL}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS='${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS}'"
    )
else
    export FUSED_MOE_DECODE_KERNEL="${FUSED_MOE_DECODE_KERNEL:-0}"
    EXTRA_OVERRIDES+=(
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_fp8_moe=False"
        "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL='${FUSED_MOE_DECODE_KERNEL}'"
    )
fi

_copy_vars="${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY:-}"
for _v in "${_VLLM_COPY_LIST[@]}"; do
    if [[ ",${_copy_vars}," != *",${_v},"* ]]; then
        _copy_vars="${_copy_vars:+${_copy_vars},}${_v}"
    fi
done
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="${_copy_vars}"

if [[ "${USE_GRAPH_TRAINER_OPT,,}" == "true" ]]; then
    # Typed TorchTitan kernel & TpuGraphTrainer tuning (verl-hardware-plugin#222 + torchtitan#272/#273/#281/#282/#283/#289/#308).
    MIXED_PRECISION_REDUCE="${MIXED_PRECISION_REDUCE:-bfloat16}"
    GDN_FUSED_CHUNK_SIZE="${GDN_FUSED_CHUNK_SIZE-128}"
    KDA_DOCUMENT_BUDGET="${KDA_DOCUMENT_BUDGET:-160}"
    PRECOMPILE_TRAIN_STEP="${PRECOMPILE_TRAIN_STEP:-True}"
    SAVE_LAST_N_GDN="${SAVE_LAST_N_GDN:-1}"
    OPTIMIZER_COMPILE="${OPTIMIZER_COMPILE:-separate_graph}"
    SPLASH_USE_TOKAMAX="${SPLASH_USE_TOKAMAX:-True}"
    SPLASH_TOKAMAX_STACKED_Q="${SPLASH_TOKAMAX_STACKED_Q:-4}"
    SPLASH_TOKAMAX_FWD_EXP_SCHED="${SPLASH_TOKAMAX_FWD_EXP_SCHED:-True}"
    SPLASH_TOKAMAX_TBWD="${SPLASH_TOKAMAX_TBWD:-False}"
    SPLASH_BLOCK_Q="${SPLASH_BLOCK_Q:-1024}"
    SPLASH_BLOCK_KV="${SPLASH_BLOCK_KV:-2048}"
    SPLASH_MAX_COMPUTE_BLOCK="${SPLASH_MAX_COMPUTE_BLOCK:-512}"
    SPLASH_BLOCK_Q_DKV="${SPLASH_BLOCK_Q_DKV:-2048}"
    SPLASH_BLOCK_KV_DKV="${SPLASH_BLOCK_KV_DKV:-2048}"
    SPLASH_MAX_BLOCK="${SPLASH_MAX_BLOCK:-2048}"
    FOREACH_GRAD_ACCUM="${FOREACH_GRAD_ACCUM:-True}"
    EXPERT_AG_UNDER_GDN="${EXPERT_AG_UNDER_GDN:-True}"
    MOE_ROUTER_VPU_GATHER_BWD="${MOE_ROUTER_VPU_GATHER_BWD:-True}"
    MOE_PAIRED_FUSED_DINPUT="${MOE_PAIRED_FUSED_DINPUT:-True}"
    MOE_BF16_COMBINE="${MOE_BF16_COMBINE:-True}"
    MOE_REUSE_INVERSE_PERM="${MOE_REUSE_INVERSE_PERM:-True}"
    LCE_FWD_BLOCK_SIZES="${LCE_FWD_BLOCK_SIZES:-[1024,2048,2560]}"
    # Plugin (VERL_TPU_*) environment knobs.
    export VERL_TPU_MOE_TILE_M="${VERL_TPU_MOE_TILE_M:-512}"
    export VERL_TPU_SCALE_BEFORE_W2="${VERL_TPU_SCALE_BEFORE_W2:-1}"
    export VERL_TPU_LCE_BLOCKS="${VERL_TPU_LCE_BLOCKS:-1024,256,2560}"
    export VERL_TPU_BIN_SLOT_LEN="${VERL_TPU_BIN_SLOT_LEN:-32768}"
    export VERL_TPU_ASYNC_MB_ENQUEUE="${VERL_TPU_ASYNC_MB_ENQUEUE:-1}"
    export VERL_TPU_COMPILED_OPT_STEP="${VERL_TPU_COMPILED_OPT_STEP:-1}"
    export VERL_TPU_CPU_OPT_THREADS="${VERL_TPU_CPU_OPT_THREADS:-24}"
    EXTRA_OVERRIDES+=(
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.mixed_precision_reduce=${MIXED_PRECISION_REDUCE}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.kda_document_budget=${KDA_DOCUMENT_BUDGET}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.precompile_train_step=${PRECOMPILE_TRAIN_STEP}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_router_vpu_gather_bwd=${MOE_ROUTER_VPU_GATHER_BWD}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_paired_fused_dinput=${MOE_PAIRED_FUSED_DINPUT}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_bf16_combine=${MOE_BF16_COMBINE}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_reuse_inverse_perm=${MOE_REUSE_INVERSE_PERM}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.lce_fwd_block_sizes=${LCE_FWD_BLOCK_SIZES}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.save_last_n_layers.gated_delta=${SAVE_LAST_N_GDN}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.optimizer_compile=${OPTIMIZER_COMPILE}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.compile_grad_norm=True"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.foreach_grad_accum=${FOREACH_GRAD_ACCUM}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_splash=True"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_gdn=${EXPERT_AG_UNDER_GDN}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_use_tokamax=${SPLASH_USE_TOKAMAX}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_num_stacked_q_heads=${SPLASH_TOKAMAX_STACKED_Q}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_fwd_use_experimental_scheduler=${SPLASH_TOKAMAX_FWD_EXP_SCHED}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.use_transposed_bwd=${SPLASH_TOKAMAX_TBWD}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_override=${SPLASH_BLOCK_Q}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_override=${SPLASH_BLOCK_KV}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_compute_block=${SPLASH_MAX_COMPUTE_BLOCK}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_dkv_override=${SPLASH_BLOCK_Q_DKV}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_dkv_override=${SPLASH_BLOCK_KV_DKV}"
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_block=${SPLASH_MAX_BLOCK}"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_MOE_TILE_M='${VERL_TPU_MOE_TILE_M}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_SCALE_BEFORE_W2='${VERL_TPU_SCALE_BEFORE_W2}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_LCE_BLOCKS='${VERL_TPU_LCE_BLOCKS}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_BIN_SLOT_LEN='${VERL_TPU_BIN_SLOT_LEN}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_ASYNC_MB_ENQUEUE='${VERL_TPU_ASYNC_MB_ENQUEUE}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_COMPILED_OPT_STEP='${VERL_TPU_COMPILED_OPT_STEP}'"
        "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_CPU_OPT_THREADS='${VERL_TPU_CPU_OPT_THREADS}'"
    )
    if [[ -n "${GDN_FUSED_CHUNK_SIZE}" ]]; then
        EXTRA_OVERRIDES+=(
            "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.gdn_fused_chunk_size=${GDN_FUSED_CHUNK_SIZE}"
        )
    fi
else
    EXTRA_OVERRIDES+=(
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.model_kernels=${MODEL_KERNELS}"
    )
fi

if [[ -n "${TQ_REQUIRED_NODE_RESOURCE}" ]]; then
    EXTRA_OVERRIDES+=(
        "++transfer_queue.backend.SimpleStorage.required_node_resource=${TQ_REQUIRED_NODE_RESOURCE}"
    )
fi

if [[ "${BYPASS_MODE,,}" == "true" ]]; then
    EXTRA_OVERRIDES+=(
        "algorithm.rollout_correction.bypass_mode=True"
        "algorithm.rollout_correction.loss_type=${BYPASS_LOSS_TYPE}"
        "actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode"
    )
else
    EXTRA_OVERRIDES+=(
        "algorithm.rollout_correction.bypass_mode=False"
        "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla"
    )
fi

if [[ "${ROLLOUT_RS}" == "null" ]]; then
    EXTRA_OVERRIDES+=("algorithm.rollout_correction.rollout_rs=null")
else
    EXTRA_OVERRIDES+=("algorithm.rollout_correction.rollout_rs='${ROLLOUT_RS}'")
fi

if [[ "${ENABLE_FILTER_GROUPS,,}" == "true" ]]; then
    EXTRA_OVERRIDES+=(
        "algorithm.filter_groups.enable=True"
        "algorithm.filter_groups.metric=${FILTER_GROUPS_METRIC}"
        "algorithm.filter_groups.max_inflight_gen_batches=${MAX_INFLIGHT_GEN_BATCHES}"
    )
fi

exec bash "${VERL_ROOT}/examples/tpu/grpo/run_qwen3_5_torchtitan.sh" \
    actor_rollout_ref.rollout.val_kwargs.do_sample="${VAL_DO_SAMPLE}" \
    actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE}" \
    actor_rollout_ref.rollout.val_kwargs.top_p="${VAL_TOP_P}" \
    actor_rollout_ref.rollout.val_kwargs.n="${VAL_N}" \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.seq_bucket_size="${SEQ_BUCKET_SIZE}" \
    ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.fp32_logits="${FP32_LOGITS}" \
    actor_rollout_ref.actor.optim.weight_decay=0.0 \
    actor_rollout_ref.actor.optim.min_lr_factor=1.0 \
    actor_rollout_ref.actor.clip_ratio_low="${CLIP_RATIO_LOW}" \
    actor_rollout_ref.actor.clip_ratio_high="${CLIP_RATIO_HIGH}" \
    actor_rollout_ref.actor.clip_ratio_c="${CLIP_RATIO_C}" \
    actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE}" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${VLLM_ASYNC_SCHEDULING}" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.seed=null \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=0 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_ssm_cache_dtype=float32 \
    ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.verify_parity="${TPU_SYNC_VERIFY_PARITY}" \
    ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.release_buffers_after_sync="${TPU_SYNC_RELEASE_BUFFERS}" \
    algorithm.rollout_correction.rollout_is="${ROLLOUT_IS}" \
    algorithm.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD}" \
    algorithm.rollout_correction.rollout_is_batch_normalize="${ROLLOUT_IS_BATCH_NORMALIZE}" \
    trainer.v1.separate_async.max_outstanding_batches="${MAX_OUTSTANDING_BATCHES}" \
    trainer.v1.sampler.poll_interval="${SAMPLER_POLL_INTERVAL}" \
    trainer.v1.sampler.max_off_policy_threshold="${MAX_OFF_POLICY_THRESHOLD}" \
    trainer.v1.sampler.max_off_policy_strategy="${MAX_OFF_POLICY_STRATEGY}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.resume_mode="${RESUME_MODE}" \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.validation_data_dir="${VAL_DATA_DIR}" \
    trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}" \
    trainer.log_val_generations="${LOG_VAL_GENERATIONS}" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.TPU_MOE_SKIP_PADDED_TOKENS="'${TPU_MOE_SKIP_PADDED_TOKENS}'" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.TPU_ENABLE_GDN_DYNAMIC_TILING="'${TPU_ENABLE_GDN_DYNAMIC_TILING}'" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.USE_MOE_FUSED_EP_KERNEL="'${USE_MOE_FUSED_EP_KERNEL}'" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL="'${TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL}'" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASYNC_SCHEDULING="'${VLLM_ASYNC_SCHEDULING}'" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="'${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY}'" \
    "${EXTRA_OVERRIDES[@]}" \
    "$@"
