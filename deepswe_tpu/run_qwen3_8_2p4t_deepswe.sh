#!/usr/bin/env bash
# DeepSWE | Qwen3.8-2.4T-A95B | R2E-Gym + ReAct (uni-agent) | TorchTitan trainer + FP8 vLLM rollout | TPU v7x
#
# Targets 1,024 compute chips (512c 8x8x8 trainer + 16 x 32c 2x4x4 rollout replicas), or 1,280c with 24 replicas.
# Trainer: 128 hosts x 8 TensorCores = 1024 ranks (512 chips), EP=16, CP=8 (or CP=16 for 64K / CP=1 w/ scan for 8K-16K).
# Rollout: 16 x 8 hosts = 128 hosts (512 chips), DP=8 x TP=8 = EP=64 per 32c replica, FP8 experts, dummy load + tpu-sync.

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Model & experiment
export MODEL_NAME="${MODEL_NAME:-Qwen3.8-2.4T-A95B}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_8_2p4t_deepswe_r2e_gym}"

# Trainer topology: 128 hosts x 8 TensorCores = 1024 TensorCores (512 TPU v7x chips), 8x8x8 slice.
export TPU_ACCELERATOR_TYPE="${TPU_ACCELERATOR_TYPE:-tpu7x}"
export NNODES_TRAINER="${NNODES_TRAINER:-128}"
export N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-8}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
# Default to CP=8 (8K tokens/rank at 64K, or 4K/rank at 32K) with graph_split; set CP=1 + USE_SCAN_LAYERS=True for 8K-16K scan mode.
export CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-8}"
export CONTEXT_PARALLEL_STRATEGY="${CONTEXT_PARALLEL_STRATEGY:-ulysses}"
export DATA_PARALLEL_SHARD_SIZE="${DATA_PARALLEL_SHARD_SIZE:-$((NNODES_TRAINER * N_CHIPS_TRAINER / TENSOR_PARALLEL_SIZE / CONTEXT_PARALLEL_SIZE))}"
export EXPERT_PARALLEL_SIZE="${EXPERT_PARALLEL_SIZE:-16}"
export FUSE_QKV="${FUSE_QKV:-True}"
export USE_KL_LOSS="${USE_KL_LOSS:-False}"

# Trainer memory & EP compute
export USE_GRAPH_TRAINER_OPT="${USE_GRAPH_TRAINER_OPT:-True}"
export USE_SCAN_LAYERS="${USE_SCAN_LAYERS:-False}"
export PARAM_DTYPE="${PARAM_DTYPE:-bfloat16}"
export FP32_MASTER="${FP32_MASTER:-True}"
export MIXED_PRECISION_REDUCE="${MIXED_PRECISION_REDUCE:-bfloat16}"
export OPTIMIZER_HOST_OFFLOAD="${OPTIMIZER_HOST_OFFLOAD:-True}"
export OPTIM_IMPL="${OPTIM_IMPL:-fused}"
export VERL_TPU_COMPILED_OPT_STEP="${VERL_TPU_COMPILED_OPT_STEP:-0}"
export EP_DISPATCHER="${EP_DISPATCHER:-}"
export EP_TRANSPORT="${EP_TRANSPORT:-ring_of_experts}"
export VERL_TPU_EP_OVERFLOW_MODE="${VERL_TPU_EP_OVERFLOW_MODE:-chunked}"
export EP_CAPACITY_FACTOR="${EP_CAPACITY_FACTOR:-3.0}"
export EP_TOKEN_CHUNKS="${EP_TOKEN_CHUNKS:-2}"
export VERL_TPU_EP_CHUNK_DW_FP32="${VERL_TPU_EP_CHUNK_DW_FP32:-0}"
export EP_PAIRED_GROUPED_MM="${EP_PAIRED_GROUPED_MM:-False}"
export VERL_TPU_USE_GMM_V2="${VERL_TPU_USE_GMM_V2:-0}"
export AC_SAVE_SPLASH_AND_ROUTING="${AC_SAVE_SPLASH_AND_ROUTING:-True}"
export SPARSECORE_OFFLOAD="${SPARSECORE_OFFLOAD:-True}"
export TRAINER_SCOPED_VMEM_LIMIT_KIB="${TRAINER_SCOPED_VMEM_LIMIT_KIB-65472}"
export TRAINER_EXTRA_LIBTPU_INIT_ARGS="${TRAINER_EXTRA_LIBTPU_INIT_ARGS---xla_tpu_dvfs_p_state=7 --xla_latency_hiding_scheduler_rerun=2}"
export VERL_TPU_ASYNC_MB_ENQUEUE="${VERL_TPU_ASYNC_MB_ENQUEUE:-1}"
export CP_GDN_STRATEGY="${CP_GDN_STRATEGY:-all_to_all}"
export GDN_FUSED_CHUNK_SIZE="${GDN_FUSED_CHUNK_SIZE-64}"
export SAVE_LAST_N_GDN="${SAVE_LAST_N_GDN:-0}"
export MOE_BF16_COMBINE="${MOE_BF16_COMBINE:-False}"
# Qwen3.8 has 64 Q heads: at CP=8 -> 8 Q heads/rank -> stacked_q=8; at CP=16 -> 4; at CP=1 -> 16.
if [[ "${CONTEXT_PARALLEL_SIZE}" -ge 16 ]]; then
  _DEFAULT_STACKED_Q=4
elif [[ "${CONTEXT_PARALLEL_SIZE}" -ge 8 ]]; then
  _DEFAULT_STACKED_Q=8
else
  _DEFAULT_STACKED_Q=16
fi
export SPLASH_TOKAMAX_STACKED_Q="${SPLASH_TOKAMAX_STACKED_Q:-${_DEFAULT_STACKED_Q}}"
export SPLASH_BLOCK_Q="${SPLASH_BLOCK_Q:-128}"
export SPLASH_BLOCK_KV="${SPLASH_BLOCK_KV:-1024}"
export SPLASH_BLOCK_KV_DKV="${SPLASH_BLOCK_KV_DKV:-1024}"
export SPLASH_BLOCK_Q_DKV="${SPLASH_BLOCK_Q_DKV:-1024}"
export SPLASH_MAX_COMPUTE_BLOCK="${SPLASH_MAX_COMPUTE_BLOCK:-1024}"
export SPLASH_MAX_BLOCK_SIZE="${SPLASH_MAX_BLOCK_SIZE-1024}"
export FROZEN_PARAM_REGEX="${FROZEN_PARAM_REGEX-moe.router.gate}"
export GDN_ROW_SLOT_LEN="${GDN_ROW_SLOT_LEN:-}"
export USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"
export USE_ROE_GRAPH_OPTS="${USE_ROE_GRAPH_OPTS:-True}"
export VERL_TPU_EP_ROE_WINDOW_ROUTING="${VERL_TPU_EP_ROE_WINDOW_ROUTING:-1}"
export VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA="${VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA:-1}"
export VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE="${VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE:-1792}"
export VERL_TPU_EP_ROE_FUSED_W13_GATHER="${VERL_TPU_EP_ROE_FUSED_W13_GATHER:-1}"
if [[ "${USE_ROE_GRAPH_OPTS,,}" == "true" ]]; then
  export GRAPH_TRAINER_SAVE_REGIONS="${GRAPH_TRAINER_SAVE_REGIONS:-['moe.routing','attention.inner_attention','moe.roe_routing']}"
fi

# Sampler topology: 16 x 32c (2x4x4) = 128 hosts = 1024 TensorCores (512 TPU v7x chips).
# Each 32c replica runs DP=8 x TP=8 = EP=64 (1 DP rank per 8-TC host).
export NNODES_ROLLOUT="${NNODES_ROLLOUT:-128}"
export N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-8}"
export ROLLOUT_TENSOR_PARALLEL_SIZE="${ROLLOUT_TENSOR_PARALLEL_SIZE:-8}"
export ROLLOUT_DATA_PARALLEL_SIZE="${ROLLOUT_DATA_PARALLEL_SIZE:-8}"
export ROLLOUT_EXPERT_PARALLEL_SIZE="${ROLLOUT_EXPERT_PARALLEL_SIZE:-64}"
export ROLLOUT_LOAD_FORMAT="${ROLLOUT_LOAD_FORMAT:-dummy}"
export QUANTIZE_ON_LOAD_PREFIXES="${QUANTIZE_ON_LOAD_PREFIXES:-experts}"
export TPU_MOE_REQUANT_CHUNK_BYTES="${TPU_MOE_REQUANT_CHUNK_BYTES:-134217728}"
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="${TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL:-1}"
export TPU_SKIP_MAMBA_SCHEDULER_BLOCKS="${TPU_SKIP_MAMBA_SCHEDULER_BLOCKS:-1}"
export USE_MOE_SPARSE_CORE="${USE_MOE_SPARSE_CORE:-1}"
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY:-QUANTIZE_ON_LOAD_PREFIXES,TPU_MOE_REQUANT_CHUNK_BYTES,LIBTPU_INIT_ARGS,TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL,TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL,TPU_SKIP_MAMBA_SCHEDULER_BLOCKS,USE_MOE_SPARSE_CORE,TPU_MULTIHOST_BACKEND}"
export TPU_DVFS_P_STATE="${TPU_DVFS_P_STATE:-7}"
export TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL="${TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL:-30m}"
export ROLLOUT_FP8_MOE="${ROLLOUT_FP8_MOE:-True}"

# Context window (default 64K; override MAX_MODEL_LEN=16384 MAX_RESPONSE_LEN=12288 MAX_PROMPT_LEN=4096 for fast bring-up)
export MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-8192}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-57344}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
export VERL_TPU_BIN_SLOT_LEN="${VERL_TPU_BIN_SLOT_LEN:-${MAX_MODEL_LEN}}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
if [[ "${USE_DYNAMIC_BSZ,,}" == "true" ]]; then
  export MAX_TOKEN_LEN_PER_DEVICE="${MAX_TOKEN_LEN_PER_DEVICE:-$((MICRO_BATCH_SIZE * MAX_MODEL_LEN / (TENSOR_PARALLEL_SIZE * CONTEXT_PARALLEL_SIZE)))}"
else
  export MAX_TOKEN_LEN_PER_DEVICE="${MAX_TOKEN_LEN_PER_DEVICE:-$((MICRO_BATCH_SIZE * MAX_MODEL_LEN))}"
fi
export MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-${VERL_TPU_BIN_SLOT_LEN}}"
export STATIC_MICRO_BATCH_LEN="${STATIC_MICRO_BATCH_LEN-$((MICRO_BATCH_SIZE * MAX_MODEL_LEN))}"
export STATIC_MAX_RESPONSE_LEN="${STATIC_MAX_RESPONSE_LEN-${MAX_RESPONSE_LEN}}"
export PAD_TO_LENGTH_BUCKET="${PAD_TO_LENGTH_BUCKET:-4096}"

# Batch size, optimization & schedule
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export LEARNING_RATE="${LEARNING_RATE:-1e-6}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-0}"
export CLIP_GRAD="${CLIP_GRAD:-0.125}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-10}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-70}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-70}"
export TEST_FREQ="${TEST_FREQ:-10}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"

# Sampler decoding, overlap & sync
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
# tpu-sync with receive_into_vllm=off keeps ~12.2 GiB/TensorCore of HBM staging for the dense TP slices on top of
# vLLM's ~46.7 GiB of weights: 0.85 leaves only ~5.3 GiB free after vLLM init, 0.72 leaves ~17.6 GiB.
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.72}"
export ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-True}"
export VLLM_BLOCK_SIZE="${VLLM_BLOCK_SIZE-256}"
export VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-True}"
export VLLM_MAMBA_CACHE_MODE="${VLLM_MAMBA_CACHE_MODE:-align}"
export VLLM_DISABLE_LOG_STATS="${VLLM_DISABLE_LOG_STATS:-False}"
export WATERMARK_BATCHES="${WATERMARK_BATCHES:-${NUM_WARMUP_BATCHES:-2}}"
export MAX_OUTSTANDING_BATCHES="${MAX_OUTSTANDING_BATCHES:-3}"
export NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES:-${WATERMARK_BATCHES}}"
export MAX_OFF_POLICY_STRATEGY="${MAX_OFF_POLICY_STRATEGY:-wait}"
export MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-3}"
export VERL_INITIAL_DISPATCH_FIRST_STAGGER_S="${VERL_INITIAL_DISPATCH_FIRST_STAGGER_S:-0}"
export VERL_INITIAL_DISPATCH_STAGGER_S="${VERL_INITIAL_DISPATCH_STAGGER_S:-0}"
export VERL_REFILL_AFTER_SAMPLE="${VERL_REFILL_AFTER_SAMPLE:-1}"
export VERL_SANDBOX_LOOKAHEAD="${VERL_SANDBOX_LOOKAHEAD:-1}"
export TPU_MOE_SKIP_PADDED_TOKENS="${TPU_MOE_SKIP_PADDED_TOKENS:-1}"
export TPU_ENABLE_GDN_DYNAMIC_TILING="${TPU_ENABLE_GDN_DYNAMIC_TILING:-1}"
export USE_MOE_FUSED_EP_KERNEL="${USE_MOE_FUSED_EP_KERNEL:-0}"
export TPU_SYNC_VERIFY_PARITY="${TPU_SYNC_VERIFY_PARITY:-off}"
export TPU_SYNC_RELEASE_BUFFERS="${TPU_SYNC_RELEASE_BUFFERS:-True}"

# RL algorithm & rollout correction
export ADV_ESTIMATOR="${ADV_ESTIMATOR:-grpo_loo}"
export ROLLOUT_IS="${ROLLOUT_IS:-token}"
export ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-5.0}"
export ROLLOUT_RS="${ROLLOUT_RS:-seq_mean_k1,seq_mean_k2}"
export ROLLOUT_RS_THRESHOLD="${ROLLOUT_RS_THRESHOLD:-0.98_1.02,0.80}"
export BYPASS_MODE="${BYPASS_MODE:-True}"
export BYPASS_LOSS_TYPE="${BYPASS_LOSS_TYPE:-reinforce}"

# Agent & sandbox concurrency
export TASK_CONFIG="${TASK_CONFIG:-${SCRIPT_DIR}/task_config.yaml}"
export GATEWAY_COUNT="${GATEWAY_COUNT:-32}"
export CONCURRENCY="${CONCURRENCY:-1024}"
export DISPATCH_MODE="${DISPATCH_MODE:-ray_task}"
export AGENT_SESSION_TIMEOUT_SECONDS="${AGENT_SESSION_TIMEOUT_SECONDS:-1800}"
export MASK_UNFINISHED_EPISODE="${MASK_UNFINISHED_EPISODE:-False}"

if [[ -z "${TRAINER_LOGGER:-}" ]]; then
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER="['console','wandb','file']"
  else
    TRAINER_LOGGER="['console','tensorboard','file']"
  fi
fi
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-null}"

EXTRA_24T_OVERRIDES=(
  "trainer.logger=${TRAINER_LOGGER}"
  "trainer.rollout_data_dir=${ROLLOUT_DATA_DIR}"
  "trainer.balance_batch=True"
  "actor_rollout_ref.rollout.data_parallel_size=${ROLLOUT_DATA_PARALLEL_SIZE}"
  "actor_rollout_ref.rollout.disable_log_stats=${VLLM_DISABLE_LOG_STATS}"
  "++actor_rollout_ref.rollout.engine_kwargs.vllm.data_parallel_backend=mp"
  "++actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=CUSTOM"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=${AGENT_SESSION_TIMEOUT_SECONDS}"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_USE_GMM_V2='${VERL_TPU_USE_GMM_V2}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL='${TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_SKIP_MAMBA_SCHEDULER_BLOCKS='${TPU_SKIP_MAMBA_SCHEDULER_BLOCKS}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.USE_MOE_SPARSE_CORE='${USE_MOE_SPARSE_CORE}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_EXPORT_LOCAL_SHARDS='${VERL_TPU_EP_EXPORT_LOCAL_SHARDS:-1}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EXPORT_DENSE_LOCAL_BLOCKS='${VERL_TPU_EXPORT_DENSE_LOCAL_BLOCKS:-1}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_HF_SPLIT_REQUIRED='${VERL_TPU_HF_SPLIT_REQUIRED:-1}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_HF_HEADER_THREADS='${VERL_TPU_HF_HEADER_THREADS:-8}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_HF_LOAD_THREADS='${VERL_TPU_HF_LOAD_THREADS:-16}'"
  "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE:-1.0}"
  "actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P:-1.0}"
  "++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys=[]"
  "~actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_fused_bwd_max_gib"
  "~actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.save_last_n_layers.gated_delta"
)
if [[ -n "${VLLM_MAMBA_CACHE_MODE}" ]]; then
  EXTRA_24T_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=${VLLM_MAMBA_CACHE_MODE}")
fi
if [[ "${USE_SCAN_LAYERS,,}" == "true" ]]; then
  EXTRA_24T_OVERRIDES+=(
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.use_scan_layers=True"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.enabled=False"
  )
elif [[ "${USE_ROE_GRAPH_OPTS,,}" == "true" ]]; then
  _GS="actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split"
  EXTRA_24T_OVERRIDES+=(
    "++${_GS}.pipeline_kinds=[rs]"
    "++${_GS}.forward_prefetch_parameter_gathers=True"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_WINDOW_ROUTING='${VERL_TPU_EP_ROE_WINDOW_ROUTING}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA='${VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE='${VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_FUSED_W13_GATHER='${VERL_TPU_EP_ROE_FUSED_W13_GATHER}'"
  )
fi

exec bash "${SCRIPT_DIR}/run_qwen3_5_35b_deepswe.sh" \
  "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.ep_transport=${EP_TRANSPORT}" \
  "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_fp8_moe=${ROLLOUT_FP8_MOE}" \
  "actor_rollout_ref.rollout.top_k=-1" \
  "actor_rollout_ref.rollout.val_kwargs.top_k=-1" \
  "++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=0" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_MOE_REQUANT_CHUNK_BYTES='${TPU_MOE_REQUANT_CHUNK_BYTES}'" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_OVERFLOW_MODE='${VERL_TPU_EP_OVERFLOW_MODE}'" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_CHUNK_DW_FP32='${VERL_TPU_EP_CHUNK_DW_FP32}'" \
  "${EXTRA_24T_OVERRIDES[@]}" \
  "$@"
