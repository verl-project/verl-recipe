#!/usr/bin/env bash
# DeepSWE | Qwen3.5-35B-A3B | R2E-Gym + ReAct (uni-agent) | TorchTitan trainer + vLLM rollout | TPU v7x
#
# Defaults are tuned for TPU v7x (2x2x2 FSDP8 x CP2 Ulysses trainer + 6 x 2x2x1 4xTP2/EP2 FP8 rollout hosts,
# 64k context, 16 issues x 16 attempts = 256 trajectories/step, prefix caching + 512-token KV blocks + 128-token
# prefix match unit + 16k batched-token prefill budget, fused MoE decode kernel, CUSTOM batched-RPA attention,
# on-device fp32 AdamW, Splash block size 1024, frozen MoE router gate, 0.998_1.002 rollout correction band, vLLM
# async scheduling + trainer step precompile).
#
# Preprocess R2E-Gym into non-overlapping train/eval Parquet splits beforehand:
#   PYTHONPATH=uni-agent python3 deepswe_tpu/prepare_data.py --local-save-dir "${RAY_DATA_HOME}/data/r2e_gym"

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

if [[ -f "${VERL_ROOT}/recipe/deepswe_tpu/deepswe.py" ]]; then
  DEEPSWE_MODULE="${DEEPSWE_MODULE:-recipe.deepswe_tpu.deepswe}"
else
  DEEPSWE_MODULE="${DEEPSWE_MODULE:-deepswe_tpu.deepswe}"
fi

# Topology: trainer 2 hosts x 8 TensorCores (2x2x2), FSDP8 x CP2 Ulysses; 6 rollout slices of 8 TensorCores (2x2x1)
# running 4 x TP=2/EP=2 engines per host (GPU_MEMORY_UTILIZATION=0.70, USE_MOE_FUSED_EP_KERNEL=0 so
# fused_moe_decode arms on all 40 MoE layers).
export TPU_ACCELERATOR_TYPE="${TPU_ACCELERATOR_TYPE:-tpu7x}"
export NNODES_TRAINER="${NNODES_TRAINER:-2}"
export N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-8}"
export NNODES_ROLLOUT="${NNODES_ROLLOUT:-6}"
export N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-8}"
export ROLLOUT_TENSOR_PARALLEL_SIZE="${ROLLOUT_TENSOR_PARALLEL_SIZE:-2}"
export ROLLOUT_EXPERT_PARALLEL_SIZE="${ROLLOUT_EXPERT_PARALLEL_SIZE:-${ROLLOUT_TENSOR_PARALLEL_SIZE}}"
export ROLLOUT_LOAD_FORMAT="${ROLLOUT_LOAD_FORMAT:-dummy}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
export CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-2}"
export CONTEXT_PARALLEL_STRATEGY="${CONTEXT_PARALLEL_STRATEGY:-ulysses}"
export DATA_PARALLEL_SHARD_SIZE="${DATA_PARALLEL_SHARD_SIZE:-$((NNODES_TRAINER * N_CHIPS_TRAINER / TENSOR_PARALLEL_SIZE / CONTEXT_PARALLEL_SIZE))}"
export EXPERT_PARALLEL_SIZE="${EXPERT_PARALLEL_SIZE:-1}"
export FUSE_QKV="${FUSE_QKV:-True}"
export USE_KL_LOSS="${USE_KL_LOSS:-False}"

# Trainer memory/compute: on-device fp32 parameters + fused AdamW, no host offload, SparseCore FSDP collectives.
export USE_GRAPH_TRAINER_OPT="${USE_GRAPH_TRAINER_OPT:-True}"
export PARAM_DTYPE="${PARAM_DTYPE:-float32}"
export OPTIMIZER_HOST_OFFLOAD="${OPTIMIZER_HOST_OFFLOAD:-False}"
export OPTIM_IMPL="${OPTIM_IMPL:-fused}"
export SPARSECORE_OFFLOAD="${SPARSECORE_OFFLOAD:-False}"
export TRAINER_SCOPED_VMEM_LIMIT_KIB="${TRAINER_SCOPED_VMEM_LIMIT_KIB-65472}"
_DEFAULT_TRAINER_EXTRA_LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_latency_hiding_layer_scheduler=true --xla_enable_async_all_gather=true --xla_tpu_prefer_async_allgather_to_allreduce=true --xla_tpu_enable_sparse_core_collective_aggregator=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_3d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true --xla_tpu_enable_sparse_core_reduce_scatter_v2=true --xla_tpu_use_single_sparse_core_for_reduce_scatter_offload=false --xla_tpu_enable_layer_scheduler_for_dependent_collectives=true"
export TRAINER_EXTRA_LIBTPU_INIT_ARGS="${TRAINER_EXTRA_LIBTPU_INIT_ARGS-${_DEFAULT_TRAINER_EXTRA_LIBTPU_INIT_ARGS}}"
export AC_SAVE_SPLASH_AND_ROUTING="${AC_SAVE_SPLASH_AND_ROUTING:-True}"
export USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"

RAY_DATA_HOME="${RAY_DATA_HOME:-/data}"
export MODEL_NAME="${MODEL_NAME:-Qwen3.5-35B-A3B}"
export MODEL_PATH="${MODEL_PATH:-${RAY_DATA_HOME}/assets/hf/${MODEL_NAME}}"
export TRAIN_FILE="${TRAIN_FILE:-${RAY_DATA_HOME}/data/r2e_gym/train.parquet}"
export TEST_FILE="${TEST_FILE:-${RAY_DATA_HOME}/data/r2e_gym/test.parquet}"
export PROJECT_NAME="${PROJECT_NAME:-verl-tpu-deepswe}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_5_35b_64k_deepswe_r2e_gym}"

export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
export ROLLOUT_N="${ROLLOUT_N:-16}"
export LEARNING_RATE="${LEARNING_RATE:-1e-6}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-0}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-100}"
export TEST_FREQ="${TEST_FREQ:-10}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"

# 64k context (8k prompt + 56k response); with USE_DYNAMIC_BSZ=True and CP=2, per-device budget is 32768
# so each CP=2 pair packs up to one static 65536-token compiled shape.
export MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-8192}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-57344}"
export STATIC_MAX_RESPONSE_LEN="${STATIC_MAX_RESPONSE_LEN-${MAX_RESPONSE_LEN}}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
if [[ "${USE_GRAPH_TRAINER_OPT,,}" == "true" ]]; then
  export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
else
  export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
fi
if [[ "${USE_DYNAMIC_BSZ,,}" == "true" ]]; then
  MAX_TOKEN_LEN_PER_DEVICE="${MAX_TOKEN_LEN_PER_DEVICE:-$((MICRO_BATCH_SIZE * MAX_MODEL_LEN / (TENSOR_PARALLEL_SIZE * CONTEXT_PARALLEL_SIZE)))}"
else
  MAX_TOKEN_LEN_PER_DEVICE="${MAX_TOKEN_LEN_PER_DEVICE:-$((MICRO_BATCH_SIZE * MAX_MODEL_LEN))}"
fi
export MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-${MAX_TOKEN_LEN_PER_DEVICE}}"
export STATIC_MICRO_BATCH_LEN="${STATIC_MICRO_BATCH_LEN-$((MICRO_BATCH_SIZE * MAX_MODEL_LEN))}"
export PAD_TO_LENGTH_BUCKET="${PAD_TO_LENGTH_BUCKET:-2048}"

# Sampler, prefix caching, and overlap.
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.70}"
export ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-True}"
VLLM_BLOCK_SIZE="${VLLM_BLOCK_SIZE-512}"
VLLM_PREFIX_MATCH_UNIT="${VLLM_PREFIX_MATCH_UNIT-128}"
# Optional vLLM engine kwargs (set empty to omit the override):
# ROLLOUT_ATTENTION_BACKEND=CUSTOM selects PallasBatchedRPAAttentionBackend; ROLLOUT_KV_CACHE_DTYPE=fp8 selects FP8 KV.
ROLLOUT_ATTENTION_BACKEND="${ROLLOUT_ATTENTION_BACKEND-CUSTOM}"
ROLLOUT_KV_CACHE_DTYPE="${ROLLOUT_KV_CACHE_DTYPE:-}"
VLLM_SEED="${VLLM_SEED-null}"
VLLM_MAX_LOGPROBS="${VLLM_MAX_LOGPROBS-0}"
VLLM_HEAD_DTYPE="${VLLM_HEAD_DTYPE-float32}"
SAMPLER_POLL_INTERVAL="${SAMPLER_POLL_INTERVAL-0.1}"
# Async scheduling is natively safe on vLLM 0.34.0 + vllm-torchtpu >= #3735 (90fbb22b); on vLLM 0.33.0 +
# vllm-torchtpu >= #3631 (db02dc7a), use verl-hardware-plugin#223. Precompile hides step-1 compile behind warmup.
export VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-True}"
PRECOMPILE_TRAIN_STEP="${PRECOMPILE_TRAIN_STEP:-True}"
export NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES:-4}"
# verl#8978+ renamed NUM_WARMUP_BATCHES -> WATERMARK_BATCHES; export both for pre-/post-#8978 compatibility.
export WATERMARK_BATCHES="${WATERMARK_BATCHES:-${NUM_WARMUP_BATCHES}}"
# A prompt group sampled at step s that was dispatched at step d has span s - d + 1. With
# max_off_policy_strategy=drop, groups whose span exceeds MAX_OFF_POLICY_THRESHOLD are dropped instead of trained
# on ("wait" blocks sampling for them instead). NUM_WARMUP_BATCHES prefetched batches give spans up to
# NUM_WARMUP_BATCHES + 1, so that is the default threshold: nothing is dropped unless rollouts fall further behind.
MAX_OFF_POLICY_STRATEGY="${MAX_OFF_POLICY_STRATEGY:-drop}"
MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-$((NUM_WARMUP_BATCHES + 1))}"
if (( NUM_WARMUP_BATCHES > 0 )); then
  export VERL_REFILL_AFTER_SAMPLE="${VERL_REFILL_AFTER_SAMPLE:-1}"
else
  export VERL_REFILL_AFTER_SAMPLE="${VERL_REFILL_AFTER_SAMPLE:-0}"
fi
export VERL_SANDBOX_LOOKAHEAD="${VERL_SANDBOX_LOOKAHEAD:-1}"
export SANDBOX_EVAL_REPLICAS="${SANDBOX_EVAL_REPLICAS:-1}"
# A per-run id lets the trainer's warm pools serve the rollout workers' sandboxes, keeps them separate from other jobs
# in the namespace, and is what the reaper selects on after a crash (see README).
# Lowercase letters, digits and "-" only: it becomes part of Kubernetes resource names.
export SANDBOX_RUN_ID="${SANDBOX_RUN_ID:-deepswe-$(date +%m%d-%H%M%S)}"
# When training ends, however it ends, delete everything this run created in the sandbox namespace (see the
# cleanup trap at the end of this script). 0 keeps the sandboxes; the timeout bounds the cleanup in seconds.
export SANDBOX_RUN_CLEANUP="${SANDBOX_RUN_CLEANUP:-1}"
export SANDBOX_CLEANUP_TIMEOUT="${SANDBOX_CLEANUP_TIMEOUT:-600}"
# The pod this launcher runs in, normally the Ray head pod, becomes the Kubernetes owner of the run's warm pools,
# templates and claims: when it is gone (evicted when a reservation ends, preempted, deleted), the cluster deletes
# them and their sandbox pods even though no process of the run is left to clean up. It must be in SANDBOX_NAMESPACE;
# uni-agent checks that and sets no owner otherwise. Set it to another pod name, or to "" to turn ownership off.
if [[ -n "${KUBERNETES_SERVICE_HOST:-}" ]]; then
  export SANDBOX_OWNER_POD="${SANDBOX_OWNER_POD-${HOSTNAME:-}}"
fi

# vLLM-TorchTPU kernel flags, TorchTitan TPU options, tpu-sync options, and rollout correction band.
TPU_MOE_SKIP_PADDED_TOKENS="${TPU_MOE_SKIP_PADDED_TOKENS:-1}"
TPU_ENABLE_GDN_DYNAMIC_TILING="${TPU_ENABLE_GDN_DYNAMIC_TILING:-1}"
# At EP > 1, USE_MOE_FUSED_EP_KERNEL=1 arms Fused EP MoE first and blocks FUSED_MOE_DECODE_KERNEL (0/40 layers).
export USE_MOE_FUSED_EP_KERNEL="${USE_MOE_FUSED_EP_KERNEL:-0}"
SPLASH_MAX_BLOCK_SIZE="${SPLASH_MAX_BLOCK_SIZE-1024}"
FROZEN_PARAM_REGEX="${FROZEN_PARAM_REGEX-moe.router.gate}"
# Opt-in: set GDN_ROW_SLOT_LEN=32768 when using an image built with google-pytorch/torchtitan#142.
GDN_ROW_SLOT_LEN="${GDN_ROW_SLOT_LEN:-}"
TPU_SYNC_VERIFY_PARITY="${TPU_SYNC_VERIFY_PARITY:-norm}"
TPU_SYNC_RELEASE_BUFFERS="${TPU_SYNC_RELEASE_BUFFERS:-True}"
TPU_SYNC_RECEIVE_INTO_VLLM="${TPU_SYNC_RECEIVE_INTO_VLLM:-off}"
ROLLOUT_EXPERT_PARALLEL="${ROLLOUT_EXPERT_PARALLEL:-True}"
export ROLLOUT_FP8_MOE="${ROLLOUT_FP8_MOE:-True}"
export QUANTIZE_ON_LOAD_PREFIXES="${QUANTIZE_ON_LOAD_PREFIXES:-experts,shared_expert}"
export FUSED_MOE_DECODE_KERNEL="${FUSED_MOE_DECODE_KERNEL:-1}"
if [[ "${FUSED_MOE_DECODE_KERNEL}" != "0" ]]; then
  export FUSED_MOE_DECODE_KERNEL_MAX_TOKENS="${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS-256}"
else
  FUSED_MOE_DECODE_KERNEL_MAX_TOKENS="${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS-}"
fi
export TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL="${TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL:-30m}"
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY:-LIBTPU_INIT_ARGS,TPU_ACCELERATOR_TYPE,TPU_MOE_SKIP_PADDED_TOKENS,TPU_ENABLE_GDN_DYNAMIC_TILING,QUANTIZE_ON_LOAD_PREFIXES,TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL,FUSED_MOE_DECODE_KERNEL,FUSED_MOE_DECODE_KERNEL_MAX_TOKENS,USE_MOE_FUSED_EP_KERNEL,VLLM_ASYNC_SCHEDULING}"
# Advantage estimator: rloo (LOO mean, unscaled) or grpo_loo (LOO mean + LOO std scale, registered in deepswe.py).
export ADV_ESTIMATOR="${ADV_ESTIMATOR:-grpo_loo}"
# Rollout correction: token-level TIS paired with geometric-mean (seq_mean_k1) and symmetric K2 (seq_mean_k2)
# sequence rejection. Quote ROLLOUT_RS when non-null so comma-separated filters do not trigger Hydra multirun sweeps.
ROLLOUT_IS="${ROLLOUT_IS:-token}"
ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-5.0}"
ROLLOUT_RS="${ROLLOUT_RS:-seq_mean_k1,seq_mean_k2}"
ROLLOUT_RS_THRESHOLD="${ROLLOUT_RS_THRESHOLD:-0.998_1.002,0.25}"
if [[ "${USE_GRAPH_TRAINER_OPT,,}" == "true" ]]; then
  BYPASS_MODE="${BYPASS_MODE:-True}"
  BYPASS_LOSS_TYPE="${BYPASS_LOSS_TYPE:-reinforce}"
else
  BYPASS_MODE="${BYPASS_MODE:-False}"
  BYPASS_LOSS_TYPE="${BYPASS_LOSS_TYPE:-reinforce}"
fi
STATIC_LOG_PROB_MICRO_BATCH_LEN="${STATIC_LOG_PROB_MICRO_BATCH_LEN:-}"
ROLLOUT_CORRECTION_OVERRIDES=(
  "algorithm.rollout_correction.rollout_is=${ROLLOUT_IS}"
)
if [[ "${ROLLOUT_RS}" == "null" ]]; then
  ROLLOUT_CORRECTION_OVERRIDES+=("algorithm.rollout_correction.rollout_rs=null")
else
  ROLLOUT_CORRECTION_OVERRIDES+=(
    "algorithm.rollout_correction.rollout_rs='${ROLLOUT_RS}'"
    "algorithm.rollout_correction.rollout_rs_threshold='${ROLLOUT_RS_THRESHOLD}'"
  )
fi
if [[ "${ROLLOUT_IS}" != "null" ]]; then
  ROLLOUT_CORRECTION_OVERRIDES+=("algorithm.rollout_correction.rollout_is_threshold='${ROLLOUT_IS_THRESHOLD}'")
fi

# Agent, tools, prompt and sandbox options (image mirror, network policy mode): see the file. Every Ray node reads it.
TASK_CONFIG="${TASK_CONFIG:-${SCRIPT_DIR}/task_config.yaml}"
GATEWAY_COUNT="${GATEWAY_COUNT:-8}"
# One agent session per decode slot + lookahead; ray_task distributes sessions across cluster CPUs.
CONCURRENCY="${CONCURRENCY:-1024}"
DISPATCH_MODE="${DISPATCH_MODE:-ray_task}"
TRAJECTORY_SELECTION="${TRAJECTORY_SELECTION:-all}"
AGENT_LOG_DIR="${AGENT_LOG_DIR:-/tmp/uni_agent_logs/${EXPERIMENT_NAME}}"
MASK_UNFINISHED_EPISODE="${MASK_UNFINISHED_EPISODE:-False}"

VERL_EXT_MODULES="${VERL_EXT_MODULES:-verl_hardware_plugin,${DEEPSWE_MODULE}}"
# With lookahead on, the trainers registered by ${DEEPSWE_MODULE} warm the sandboxes of each batch one step ahead.
# Without that module nothing is warmed and every sandbox cold-starts, so treat it as a configuration error.
if [[ ! "${VERL_SANDBOX_LOOKAHEAD,,}" =~ ^(0|false|no)$ && ",${VERL_EXT_MODULES}," != *",${DEEPSWE_MODULE},"* ]]; then
  echo "ERROR: VERL_SANDBOX_LOOKAHEAD=${VERL_SANDBOX_LOOKAHEAD} needs ${DEEPSWE_MODULE} in VERL_EXT_MODULES" \
    "(got '${VERL_EXT_MODULES}'); add it or set VERL_SANDBOX_LOOKAHEAD=0." >&2
  exit 1
fi
AGENT_OVERRIDES=(
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES='${VERL_EXT_MODULES}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_REFILL_AFTER_SAMPLE='${VERL_REFILL_AFTER_SAMPLE}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_SANDBOX_LOOKAHEAD='${VERL_SANDBOX_LOOKAHEAD}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.SANDBOX_EVAL_REPLICAS='${SANDBOX_EVAL_REPLICAS}'"
  "++actor_rollout_ref.rollout.multi_turn.format=qwen3_coder"
  "++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter"
  "++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=${GATEWAY_COUNT}"
  "++actor_rollout_ref.rollout.custom.agent_framework.log_dir=${AGENT_LOG_DIR}"
  "++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys=[temperature,top_p,top_k]"
  "++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=${MASK_UNFINISHED_EPISODE}"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=${DISPATCH_MODE}"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions=${CONCURRENCY}"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=${TRAJECTORY_SELECTION}"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=${TASK_CONFIG}"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name=${MODEL_NAME}"
  "reward.reward_manager.name=dapo"
  "reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner"
  "reward.custom_reward_function.name=score_from_runner_result"
)
# Only forward optional sandbox/lookahead/node-selector env vars when set, so unset vars do not arrive as "".
for _opt_var in \
  VERL_SANDBOX_LOOKAHEAD_NONBLOCK VERL_SANDBOX_LOOKAHEAD_DEPTH VERL_SANDBOX_MAX_HANDED_OUT \
  SANDBOX_NAMESPACE SANDBOX_RUN_ID SANDBOX_RUN_CLEANUP SANDBOX_OWNER_POD NODE_SELECTOR_KEY \
  NODE_SELECTOR_VAL; do
  if [[ "${!_opt_var:-}" == *"'"* ]]; then
    echo "ERROR: ${_opt_var} must not contain a single quote (it is passed as a quoted Hydra override)." >&2
    exit 1
  fi
  if [[ -n "${!_opt_var:-}" ]]; then
    AGENT_OVERRIDES+=("++ray_kwargs.ray_init.runtime_env.env_vars.${_opt_var}='${!_opt_var}'")
  fi
done
# Dataloader-side sandbox lookahead for verl#8978+ StreamingDataloader.
# deepswe.py targets verl#8978+, where trainer-side lookahead is inactive; default on when lookahead is enabled
# (set VERL_SANDBOX_LOOKAHEAD_CUSTOM_SAMPLER=0 to disable).
if [[ ! "${VERL_SANDBOX_LOOKAHEAD,,}" =~ ^(0|false|no)$ ]]; then
  _custom_sampler="${VERL_SANDBOX_LOOKAHEAD_CUSTOM_SAMPLER:-1}"
else
  _custom_sampler="${VERL_SANDBOX_LOOKAHEAD_CUSTOM_SAMPLER:-0}"
fi
if [[ "${_custom_sampler,,}" =~ ^(1|true|yes)$ ]]; then
  AGENT_OVERRIDES+=(
    "++trainer.v1.sampler.custom_sampler.path=pkg://${DEEPSWE_MODULE}"
    "++trainer.v1.sampler.custom_sampler.name=DeepSWEStreamingDataloaderAsync"
  )
fi

OPTIMIZATION_OVERRIDES=(
  "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_MOE_SKIP_PADDED_TOKENS='${TPU_MOE_SKIP_PADDED_TOKENS}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_ENABLE_GDN_DYNAMIC_TILING='${TPU_ENABLE_GDN_DYNAMIC_TILING}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.USE_MOE_FUSED_EP_KERNEL='${USE_MOE_FUSED_EP_KERNEL}'"
  "++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=${VLLM_ASYNC_SCHEDULING}"
  "++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.verify_parity=${TPU_SYNC_VERIFY_PARITY}"
  "++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.release_buffers_after_sync=${TPU_SYNC_RELEASE_BUFFERS}"
  "++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.receive_into_vllm=${TPU_SYNC_RECEIVE_INTO_VLLM}"
  "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.precompile_train_step=${PRECOMPILE_TRAIN_STEP}"
  "++ray_kwargs.ray_init.runtime_env.env_vars.QUANTIZE_ON_LOAD_PREFIXES='${QUANTIZE_ON_LOAD_PREFIXES}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL='${TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RAY_EXTRA_ENV_VARS_TO_COPY='${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY}'"
  "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL='${FUSED_MOE_DECODE_KERNEL}'"
  # Trainer sends FP8 experts in the zero-copy layout, so tpu-sync only stages the non-expert weights.
  "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_expert_parallel=${ROLLOUT_EXPERT_PARALLEL}"
  "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.rollout_fp8_moe=${ROLLOUT_FP8_MOE}"
)
if [[ -n "${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS}" ]]; then
  OPTIMIZATION_OVERRIDES+=(
    "++ray_kwargs.ray_init.runtime_env.env_vars.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS='${FUSED_MOE_DECODE_KERNEL_MAX_TOKENS}'"
  )
fi
if [[ "${VLLM_ASYNC_SCHEDULING,,}" == "true" ]]; then
  OPTIMIZATION_OVERRIDES+=(
    "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASYNC_SCHEDULING='${VLLM_ASYNC_SCHEDULING}'"
  )
fi
if [[ -n "${PYTHONPATH:-}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='${PYTHONPATH}'")
fi
if [[ -n "${ROLLOUT_ATTENTION_BACKEND}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=${ROLLOUT_ATTENTION_BACKEND}")
fi
if [[ -n "${ROLLOUT_KV_CACHE_DTYPE}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=${ROLLOUT_KV_CACHE_DTYPE}")
fi
if [[ -n "${VLLM_SEED}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.seed=${VLLM_SEED}")
fi
if [[ -n "${VLLM_MAX_LOGPROBS}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=${VLLM_MAX_LOGPROBS}")
fi
if [[ -n "${VLLM_HEAD_DTYPE}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=${VLLM_HEAD_DTYPE}")
fi
if [[ -n "${SAMPLER_POLL_INTERVAL}" ]]; then
  OPTIMIZATION_OVERRIDES+=("trainer.v1.sampler.poll_interval=${SAMPLER_POLL_INTERVAL}")
fi
# Clear verl main's hard-coded no_enable_prefix_caching=True via null (dropped by vllm_async_server.py),
# which works both before and after verl#8614 lands.
if [[ "${ENABLE_PREFIX_CACHING}" == "True" ]]; then
  OPTIMIZATION_OVERRIDES+=(
    "actor_rollout_ref.rollout.enable_prefix_caching=True"
    "++actor_rollout_ref.rollout.engine_kwargs.vllm.no_enable_prefix_caching=null"
  )
else
  OPTIMIZATION_OVERRIDES+=(
    "actor_rollout_ref.rollout.enable_prefix_caching=False"
    "++actor_rollout_ref.rollout.engine_kwargs.vllm.no_enable_prefix_caching=True"
  )
fi
if [[ -n "${VLLM_BLOCK_SIZE}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=${VLLM_BLOCK_SIZE}")
fi
if [[ -n "${VLLM_PREFIX_MATCH_UNIT}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.prefix_match_unit=${VLLM_PREFIX_MATCH_UNIT}")
fi
if [[ -n "${SPLASH_MAX_BLOCK_SIZE}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_max_block_size=${SPLASH_MAX_BLOCK_SIZE}")
fi
if [[ -n "${FROZEN_PARAM_REGEX}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.frozen_param_regex=${FROZEN_PARAM_REGEX}")
fi
if [[ -n "${GDN_ROW_SLOT_LEN}" ]]; then
  OPTIMIZATION_OVERRIDES+=("++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.gdn_row_slot_len=${GDN_ROW_SLOT_LEN}")
fi
_to_hydra_bool() {
  case "${1,,}" in
    0|false|no|"") echo "False" ;;
    *) echo "True" ;;
  esac
}

if [[ "${USE_GRAPH_TRAINER_OPT,,}" == "true" ]]; then
  export MIXED_PRECISION_REDUCE="${MIXED_PRECISION_REDUCE:-bfloat16}"
  export CP_GDN_REDUCE_DTYPE="${CP_GDN_REDUCE_DTYPE:-bfloat16}"
  export OPTIMIZER_COMPILE="${OPTIMIZER_COMPILE:-separate_graph}"
  # Post-torchtitan#273/#283 OOMs on Step 1 at SAVE_LAST_N_GDN=3; 1 keeps GDN remat within HBM budget.
  export SAVE_LAST_N_GDN="${SAVE_LAST_N_GDN:-1}"
  # Structured engine_kwargs.tpu.* overrides for post-torchtitan#273/#283 + verl-hardware-plugin@main.
  # Legacy TT_* env vars remain exported below for pre-#273 TorchTitan images; set USE_STRUCTURED_TPU_KWARGS=False
  # if running against an older verl-hardware-plugin that does not recognize these structured keys.
  USE_STRUCTURED_TPU_KWARGS="${USE_STRUCTURED_TPU_KWARGS:-True}"
  GDN_FUSED_CHUNK_SIZE="${GDN_FUSED_CHUNK_SIZE-128}"
  export TT_SPLASH_USE_TOKAMAX="${TT_SPLASH_USE_TOKAMAX:-1}"
  export TT_TOKAMAX_STACKED_Q="${TT_TOKAMAX_STACKED_Q:-4}"
  export TT_TOKAMAX_FWD_EXP_SCHED="${TT_TOKAMAX_FWD_EXP_SCHED:-1}"
  export TT_TOKAMAX_TBWD="${TT_TOKAMAX_TBWD:-0}"
  export TT_SPLASH_BLOCK_Q="${TT_SPLASH_BLOCK_Q:-1024}"
  export TT_SPLASH_BLOCK_KV="${TT_SPLASH_BLOCK_KV:-2048}"
  export TT_SPLASH_MAX_COMPUTE_BLOCK="${TT_SPLASH_MAX_COMPUTE_BLOCK:-512}"
  export TT_SPLASH_BLOCK_Q_DKV="${TT_SPLASH_BLOCK_Q_DKV:-2048}"
  export TT_SPLASH_BLOCK_KV_DKV="${TT_SPLASH_BLOCK_KV_DKV:-2048}"
  export TT_SPLASH_MAX_BLOCK="${TT_SPLASH_MAX_BLOCK:-2048}"
  export TT_SPLASH_MAX_DOC_LEN="${TT_SPLASH_MAX_DOC_LEN:-0}"
  export TT_SPLASH_FUSED_BWD_MAX_GIB="${TT_SPLASH_FUSED_BWD_MAX_GIB:-18.0}"
  export TT_USE_MAXTEXT_GDN="${TT_USE_MAXTEXT_GDN:-1}"
  export TT_MAXTEXT_GDN_BWD_LAYOUT="${TT_MAXTEXT_GDN_BWD_LAYOUT:-all}"
  export TT_MAXTEXT_GDN_BF16_STATES="${TT_MAXTEXT_GDN_BF16_STATES:-1}"
  export TT_GDN_SKIP_FINAL_CONV_STATE="${TT_GDN_SKIP_FINAL_CONV_STATE:-1}"
  export TT_GDN_PALLAS_CONV_64K="${TT_GDN_PALLAS_CONV_64K:-1}"
  export TT_GDN_PALLAS_CONV_FWD_64K="${TT_GDN_PALLAS_CONV_FWD_64K:-0}"
  export TT_FOREACH_GRAD_ACCUM="${TT_FOREACH_GRAD_ACCUM:-1}"
  export TT_MOE_VPU_GATHER_BWD="${TT_MOE_VPU_GATHER_BWD:-1}"
  export TT_EXPERT_AG_UNDER_GDN="${TT_EXPERT_AG_UNDER_GDN:-1}"
  export TT_PAIRED_DINPUT="${TT_PAIRED_DINPUT:-1}"
  export TT_MOE_BF16_COMBINE="${TT_MOE_BF16_COMBINE:-1}"
  export TT_MOE_REUSE_INVERSE_PERM="${TT_MOE_REUSE_INVERSE_PERM:-1}"
  export VERL_TPU_MOE_TILE_M="${VERL_TPU_MOE_TILE_M:-512}"
  export VERL_TPU_SCALE_BEFORE_W2="${VERL_TPU_SCALE_BEFORE_W2:-1}"
  export VERL_TPU_LCE_BLOCKS="${VERL_TPU_LCE_BLOCKS:-1024,256,2560}"
  export TT_LCE_FWD_BLOCKS="${TT_LCE_FWD_BLOCKS:-1024,2048,2560}"
  export VERL_TPU_BIN_SLOT_LEN="${VERL_TPU_BIN_SLOT_LEN:-65536}"
  export VERL_TPU_ASYNC_MB_ENQUEUE="${VERL_TPU_ASYNC_MB_ENQUEUE:-1}"
  export VERL_TPU_COMPILED_OPT_STEP="${VERL_TPU_COMPILED_OPT_STEP:-1}"
  export VERL_TPU_CPU_OPT_THREADS="${VERL_TPU_CPU_OPT_THREADS:-24}"
  OPTIMIZATION_OVERRIDES+=(
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.model_kernels=all"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.trainer_mode=graph_trainer"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.mixed_precision_reduce=${MIXED_PRECISION_REDUCE}"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.context_parallel_gdn_strategy=allgather_reducescatter"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.context_parallel_gdn_reduce_dtype=${CP_GDN_REDUCE_DTYPE}"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.kda_document_budget=32"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.memory_policy=tpu_selective"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.save_regions=['moe.routing','attention.inner_attention']"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.save_last_n_layers.gated_delta=${SAVE_LAST_N_GDN}"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.optimizer_compile=${OPTIMIZER_COMPILE}"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.compile_grad_norm=True"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.enabled=True"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.forward_layers_per_executable=1"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.backward_layers_per_executable=1"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.backward_partition_mode=fsdp_pipeline"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_splash=True"
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.forward_isolate_prefix=True"
  )
  if [[ "${USE_STRUCTURED_TPU_KWARGS,,}" == "true" ]]; then
    if [[ -n "${GDN_FUSED_CHUNK_SIZE}" ]]; then
      OPTIMIZATION_OVERRIDES+=(
        "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.gdn_fused_chunk_size=${GDN_FUSED_CHUNK_SIZE}"
      )
    fi
    OPTIMIZATION_OVERRIDES+=(
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_use_tokamax=$(_to_hydra_bool "${TT_SPLASH_USE_TOKAMAX}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_num_stacked_q_heads=${TT_TOKAMAX_STACKED_Q}"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_fwd_use_experimental_scheduler=$(_to_hydra_bool "${TT_TOKAMAX_FWD_EXP_SCHED}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.use_transposed_bwd=$(_to_hydra_bool "${TT_TOKAMAX_TBWD}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_override=${TT_SPLASH_BLOCK_Q}"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_override=${TT_SPLASH_BLOCK_KV}"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_compute_block=${TT_SPLASH_MAX_COMPUTE_BLOCK}"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_dkv_override=${TT_SPLASH_BLOCK_Q_DKV}"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_dkv_override=${TT_SPLASH_BLOCK_KV_DKV}"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_block=${TT_SPLASH_MAX_BLOCK}"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.foreach_grad_accum=$(_to_hydra_bool "${TT_FOREACH_GRAD_ACCUM}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_gdn=$(_to_hydra_bool "${TT_EXPERT_AG_UNDER_GDN}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_router_vpu_gather_bwd=$(_to_hydra_bool "${TT_MOE_VPU_GATHER_BWD}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_paired_fused_dinput=$(_to_hydra_bool "${TT_PAIRED_DINPUT}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_bf16_combine=$(_to_hydra_bool "${TT_MOE_BF16_COMBINE}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_reuse_inverse_perm=$(_to_hydra_bool "${TT_MOE_REUSE_INVERSE_PERM}")"
      "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.lce_fwd_block_sizes=[${TT_LCE_FWD_BLOCKS}]"
    )
  fi
  OPTIMIZATION_OVERRIDES+=(
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_USE_TOKAMAX='${TT_SPLASH_USE_TOKAMAX}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_TOKAMAX_STACKED_Q='${TT_TOKAMAX_STACKED_Q}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_TOKAMAX_FWD_EXP_SCHED='${TT_TOKAMAX_FWD_EXP_SCHED}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_TOKAMAX_TBWD='${TT_TOKAMAX_TBWD}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_BLOCK_Q='${TT_SPLASH_BLOCK_Q}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_BLOCK_KV='${TT_SPLASH_BLOCK_KV}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_MAX_COMPUTE_BLOCK='${TT_SPLASH_MAX_COMPUTE_BLOCK}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_BLOCK_Q_DKV='${TT_SPLASH_BLOCK_Q_DKV}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_BLOCK_KV_DKV='${TT_SPLASH_BLOCK_KV_DKV}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_MAX_BLOCK='${TT_SPLASH_MAX_BLOCK}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_MAX_DOC_LEN='${TT_SPLASH_MAX_DOC_LEN}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_SPLASH_FUSED_BWD_MAX_GIB='${TT_SPLASH_FUSED_BWD_MAX_GIB}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_USE_MAXTEXT_GDN='${TT_USE_MAXTEXT_GDN}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_MAXTEXT_GDN_BWD_LAYOUT='${TT_MAXTEXT_GDN_BWD_LAYOUT}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_MAXTEXT_GDN_BF16_STATES='${TT_MAXTEXT_GDN_BF16_STATES}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_GDN_SKIP_FINAL_CONV_STATE='${TT_GDN_SKIP_FINAL_CONV_STATE}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_GDN_PALLAS_CONV_64K='${TT_GDN_PALLAS_CONV_64K}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_GDN_PALLAS_CONV_FWD_64K='${TT_GDN_PALLAS_CONV_FWD_64K}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_FOREACH_GRAD_ACCUM='${TT_FOREACH_GRAD_ACCUM}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_MOE_VPU_GATHER_BWD='${TT_MOE_VPU_GATHER_BWD}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_EXPERT_AG_UNDER_GDN='${TT_EXPERT_AG_UNDER_GDN}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_PAIRED_DINPUT='${TT_PAIRED_DINPUT}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_MOE_BF16_COMBINE='${TT_MOE_BF16_COMBINE}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_MOE_REUSE_INVERSE_PERM='${TT_MOE_REUSE_INVERSE_PERM}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_MOE_TILE_M='${VERL_TPU_MOE_TILE_M}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_SCALE_BEFORE_W2='${VERL_TPU_SCALE_BEFORE_W2}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_LCE_BLOCKS='${VERL_TPU_LCE_BLOCKS}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TT_LCE_FWD_BLOCKS='${TT_LCE_FWD_BLOCKS}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_BIN_SLOT_LEN='${VERL_TPU_BIN_SLOT_LEN}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_ASYNC_MB_ENQUEUE='${VERL_TPU_ASYNC_MB_ENQUEUE}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_COMPILED_OPT_STEP='${VERL_TPU_COMPILED_OPT_STEP}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_CPU_OPT_THREADS='${VERL_TPU_CPU_OPT_THREADS}'"
  )
fi

MODE_OVERRIDES=(
  "algorithm.rollout_correction.bypass_mode=False"
  "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla"
)
if [[ "${BYPASS_MODE,,}" == "true" ]]; then
  MODE_OVERRIDES=(
    "algorithm.rollout_correction.bypass_mode=True"
    "algorithm.rollout_correction.loss_type=${BYPASS_LOSS_TYPE}"
    "actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode"
  )
elif [[ -n "${STATIC_LOG_PROB_MICRO_BATCH_LEN}" ]]; then
  MODE_OVERRIDES+=(
    "++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.static_log_prob_micro_batch_len=${STATIC_LOG_PROB_MICRO_BATCH_LEN}"
  )
fi

# Delete everything this run (SANDBOX_RUN_ID) created in the sandbox namespace when the trainer exits, however it
# exits: finished, failed, or stopped with SIGTERM/SIGINT (for example `ray job stop`). The trainer does the same at
# the end of fit(); this also covers exits where Python never gets there. The cleanup runs in its own session because
# `ray job stop` SIGKILLs the job's process group a few seconds (RAY_JOB_STOP_WAIT_TIME_S, default 3) after SIGTERM.
cleanup_run_sandboxes() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ ! "${SANDBOX_RUN_CLEANUP,,}" =~ ^(0|false|no)$ ]]; then
    setsid --wait timeout "${SANDBOX_CLEANUP_TIMEOUT}" python3 -c \
      'from uni_agent.sandbox.gke import GKEAgentSandbox; print(GKEAgentSandbox.cleanup_run())' ||
      echo "WARNING: sandbox cleanup for run ${SANDBOX_RUN_ID} failed; remove what is left with" \
        "python -m agent_sandbox_rl.reaper --in-cluster --namespace <namespace> --run-id ${SANDBOX_RUN_ID}" >&2
  fi
  exit "${rc}"
}
trap cleanup_run_sandboxes EXIT

bash "${VERL_ROOT}/examples/tpu/grpo/run_qwen3_5_torchtitan.sh" \
    algorithm.adv_estimator="${ADV_ESTIMATOR}" \
    algorithm.use_kl_in_reward=False \
    "${MODE_OVERRIDES[@]}" \
    "${ROLLOUT_CORRECTION_OVERRIDES[@]}" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.optim.weight_decay=0.0 \
    actor_rollout_ref.actor.optim.clip_grad=0.125 \
    "actor_rollout_ref.actor.optim.betas=[0.9,0.999]" \
    actor_rollout_ref.actor.optim.min_lr_factor=1.0 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_DEVICE}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_DEVICE}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_DEVICE}" \
    ++data.max_length="${MAX_MODEL_LEN}" \
    ++data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_DEVICE}" \
    data.return_raw_chat=True \
    data.truncation=error \
    actor_rollout_ref.rollout.mode=async \
    "${AGENT_OVERRIDES[@]}" \
    "${OPTIMIZATION_OVERRIDES[@]}" \
    trainer.v1.sampler.max_off_policy_threshold="${MAX_OFF_POLICY_THRESHOLD}" \
    trainer.v1.sampler.max_off_policy_strategy="${MAX_OFF_POLICY_STRATEGY}" \
    "$@" &
trainer_pid=$!
# A background job of a non-interactive shell ignores SIGINT, so both signals are passed on as SIGTERM.
trap 'kill -TERM "${trainer_pid}" 2>/dev/null || true; exit 130' INT
trap 'kill -TERM "${trainer_pid}" 2>/dev/null || true; exit 143' TERM
wait "${trainer_pid}"
