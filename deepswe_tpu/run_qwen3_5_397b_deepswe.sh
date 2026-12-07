#!/usr/bin/env bash
# DeepSWE | Qwen3.5-397B-A17B | R2E-Gym + ReAct (uni-agent) | TorchTitan trainer + FP8 vLLM rollout | TPU v7x
#
# Defaults are the best configuration validated end to end on TPU v7x (640 chips: a 128-chip trainer + 128 x 2x2x1
# rollout replicas). The Dec 4 60-step run (mean step time 200.4 s, 80.0% peak val70 pass@1) plus two quality-neutral
# rollout-side changes: stateful_shell command_timeout 60 s (reference agent value) and the weight-sync parity check
# off. FP8 on load covers the routed experts only; see QUANTIZE_ON_LOAD_PREFIXES below for why not the shared expert.
#   - Trainer: graph_trainer, TP=1, CP=2 Ulysses, DP_shard=128, EP=8 Ring-of-Experts with chunked no-drop overflow
#     (capacity factor 3.0, 2 token chunks) plus window routing / fused W13 gather, per-rank FFD packing into
#     65536-token rows balanced across ranks by verl's trainer.balance_batch, Gated DeltaNet CP all_to_all, bf16 params
#     + fp32 masters + host AdamW, bf16 gradient reduce-scatter, forward parameter-gather prefetch and deferred-RS pins,
#     train step precompiled during warmup.
#   - Rollout: 128 x 2x2x1 replicas (TP8/EP8) with on-load FP8 quantization of the routed experts and dummy
#     weight load, async scheduling, 32768 batched tokens per vLLM step, mamba_cache_mode=align, DVFS p-state 7.
#   - 64k context (8k prompt + 56k response), GRPO-LOO, bypass mode, constant LR 2e-6, wait off-policy with 4 batches
#     in flight (num_warmup_batches=4 on the validated pre-#8203 verl; watermark_batches=4 + max_outstanding_batches=5
#     on verl with #8203), max_off_policy_threshold=5, staggered initial dispatch (175/75 s; a no-op on a verl
#     without the patch), lookahead sandbox warming, agent sessions dispatched as Ray tasks (CONCURRENCY=4096, GATEWAY_COUNT=64), 30 agent turns with a 60 s
#     shell command timeout (task_config.yaml).
# A run only needs the data, sandbox and logging variables (see README.md, "Qwen3.5-397B").
#
# Required companion changes (see README.md for the exact versions):
#   - verl at b0f92240 (validated). uni-agent, including #375, still imports verl modules that verl#8978 moved, so a
#     verl with #8978 fails at import. The staggered initial dispatch (VERL_INITIAL_DISPATCH_*) only shortens step 1
#     and is a no-op on a verl without it; verl#9039 (draft) adds it on top of #8203.
#   - uni-agent with verl-project/uni-agent#375 (Ray SPREAD scheduling for ray_task runners at 4096 concurrency).
#   - verl-hardware-plugin main >= 1a6b047 (precompile_train_step #193, vLLM async scheduling fix #197, FP8
#     shared_expert direct install #201) plus #200 (forwards the VERL_TPU_EP_* knobs below).
#   - torchtitan: the validated tree is branch google-pytorch/torchtitan jialeic/q397-repro-20261202 @ 394910b48.
#     main has #232, #250, #251 and #243 merged, but the merged #243 dropped the graph_split pin options
#     (USE_GRAPH_SPLIT_PIN_OPTS=False on main), #253 (no-drop chunked EP overflow) is still open, and the TT_SPLASH_* /
#     TT_TOKAMAX_STACKED_Q / TT_EXPERT_AG_UNDER_GDN kernel knobs come from #244 (open; being split into #281-#283).
#     On a torchtitan without #243 set USE_ROE_GRAPH_OPTS=False; on one without #253 set EP_CAPACITY_FACTOR=8.0
#     EP_TOKEN_CHUNKS=8 (tokens above capacity are dropped otherwise).
#
# Delegates launcher wiring and Hydra overrides to run_qwen3_5_35b_deepswe.sh.

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Model & experiment
export MODEL_NAME="${MODEL_NAME:-Qwen3.5-397B-A17B}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_5_397b_deepswe_r2e_gym}"

# Trainer topology: 32 hosts x 8 TensorCores = 256 TensorCores (128 TPU v7x chips), 4x4x8 slice.
export TPU_ACCELERATOR_TYPE="${TPU_ACCELERATOR_TYPE:-tpu7x}"
export NNODES_TRAINER="${NNODES_TRAINER:-32}"
export N_CHIPS_TRAINER="${N_CHIPS_TRAINER:-8}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
# CP=2 halves the per-rank micro-batch count of CP=4 at 64K and keeps attention/GDN CP traffic inside one chip pair.
# With CP>=4 set TT_TOKAMAX_STACKED_Q=8 (CP=4) or 4 (CP=8) below: the stacked-Q splash heads must divide the
# per-rank head count.
export CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-2}"
export CONTEXT_PARALLEL_STRATEGY="${CONTEXT_PARALLEL_STRATEGY:-ulysses}"
export DATA_PARALLEL_SHARD_SIZE="${DATA_PARALLEL_SHARD_SIZE:-$((NNODES_TRAINER * N_CHIPS_TRAINER / TENSOR_PARALLEL_SIZE / CONTEXT_PARALLEL_SIZE))}"
export EXPERT_PARALLEL_SIZE="${EXPERT_PARALLEL_SIZE:-8}"
export FUSE_QKV="${FUSE_QKV:-True}"
export USE_KL_LOSS="${USE_KL_LOSS:-False}"

# Trainer memory & EP compute
# graph_trainer: every result above was measured with it, and the TT_*/VERL_TPU_* trainer knobs below are only
# forwarded to the workers on this path (run_qwen3_5_35b_deepswe.sh).
export USE_GRAPH_TRAINER_OPT="${USE_GRAPH_TRAINER_OPT:-True}"
export PARAM_DTYPE="${PARAM_DTYPE:-bfloat16}"
export FP32_MASTER="${FP32_MASTER:-True}"
# dtype of the FSDP gradient reduce-scatter. The parameters are bf16 already (the fp32 masters stay on the host), so
# bf16 halves the reduce-scatter traffic across the DP shards; set float32 for torchtitan's default.
export MIXED_PRECISION_REDUCE="${MIXED_PRECISION_REDUCE:-bfloat16}"
export OPTIMIZER_HOST_OFFLOAD="${OPTIMIZER_HOST_OFFLOAD:-True}"
export OPTIM_IMPL="${OPTIM_IMPL:-fused}"
# 0 keeps the FP32_MASTER + OPTIMIZER_HOST_OFFLOAD step above (fp32 masters, host AdamW). 1 (the 35B graph_trainer
# default) takes the compiled on-device step, which returns before the fp32-master path: it runs AdamW on the bf16
# params with bf16 moments and ignores FP32_MASTER / OPTIMIZER_HOST_OFFLOAD, so ~1e-6 updates can round to zero.
export VERL_TPU_COMPILED_OPT_STEP="${VERL_TPU_COMPILED_OPT_STEP:-0}"
# verl-hardware-plugin#187 replaced ep_dispatcher with ep_transport (default "auto" -> Ring-of-Experts when EP <= top_k).
export EP_DISPATCHER="${EP_DISPATCHER:-}"
export EP_TRANSPORT="${EP_TRANSPORT:-auto}"
# No-drop chunked overflow: chunk-0 buffers hold EP_CAPACITY_FACTOR x the balanced rows and a while-loop tail runs the
# overflow, so no token is dropped. Needs the torchtitan RoE overflow-chunks change; an image without it ignores
# VERL_TPU_EP_OVERFLOW_MODE and DROPS the tokens above capacity, so there set EP_CAPACITY_FACTOR=8.0 EP_TOKEN_CHUNKS=8
# (the previous worst-case-buffer defaults) instead.
export VERL_TPU_EP_OVERFLOW_MODE="${VERL_TPU_EP_OVERFLOW_MODE:-chunked}"
export EP_CAPACITY_FACTOR="${EP_CAPACITY_FACTOR:-3.0}"
export EP_TOKEN_CHUNKS="${EP_TOKEN_CHUNKS:-2}"
# Keep the chunked expert weight-gradient accumulation in bf16.
export VERL_TPU_EP_CHUNK_DW_FP32="${VERL_TPU_EP_CHUNK_DW_FP32:-0}"
export EP_PAIRED_GROUPED_MM="${EP_PAIRED_GROUPED_MM:-True}"
export AC_SAVE_SPLASH_AND_ROUTING="${AC_SAVE_SPLASH_AND_ROUTING:-True}"
export SPARSECORE_OFFLOAD="${SPARSECORE_OFFLOAD:-True}"
export TRAINER_SCOPED_VMEM_LIMIT_KIB="${TRAINER_SCOPED_VMEM_LIMIT_KIB-65472}"
# SPARSECORE_OFFLOAD=True appends the SparseCore + HLO sharding v3=false flags in run_qwen3_5_torchtitan.sh, so only
# the extra DVFS and latency-hiding-scheduler flags go here.
export TRAINER_EXTRA_LIBTPU_INIT_ARGS="${TRAINER_EXTRA_LIBTPU_INIT_ARGS---xla_tpu_dvfs_p_state=7 --xla_latency_hiding_scheduler_rerun=2}"
# Enqueue the next micro-batch while the current one runs.
export VERL_TPU_ASYNC_MB_ENQUEUE="${VERL_TPU_ASYNC_MB_ENQUEUE:-1}"
# Gated DeltaNet CP: all_to_all (head relayout) instead of allgather+reducescatter; all_to_all takes no reduce dtype.
export CP_GDN_STRATEGY="${CP_GDN_STRATEGY:-all_to_all}"
# Chunk size of the Tokamax fused Gated DeltaNet kernel on the config-based TorchTitan stack without #244, where
# run_qwen3_5_35b_deepswe.sh passes it as engine_kwargs.tpu.gdn_fused_chunk_size (verl-hardware-plugin#222; the 35B
# default is 128). 64 is about 3 s per step faster than 128 on the 128-chip 397B trainer at the same peak HBM. The
# MaxText-GDN path of the #244 tree (TT_USE_MAXTEXT_GDN) does not read it.
export GDN_FUSED_CHUNK_SIZE="${GDN_FUSED_CHUNK_SIZE-64}"
# Tokamax splash tiles for CP=2 (google-pytorch/torchtitan#232). TT_TOKAMAX_STACKED_Q must be 8 at CP=4, 4 at CP=8.
export TT_TOKAMAX_STACKED_Q="${TT_TOKAMAX_STACKED_Q:-16}"
export TT_SPLASH_BLOCK_Q="${TT_SPLASH_BLOCK_Q:-128}"
export TT_SPLASH_BLOCK_KV="${TT_SPLASH_BLOCK_KV:-1024}"
export TT_SPLASH_BLOCK_KV_DKV="${TT_SPLASH_BLOCK_KV_DKV:-1024}"
export TT_SPLASH_BLOCK_Q_DKV="${TT_SPLASH_BLOCK_Q_DKV:-1024}"
export TT_SPLASH_MAX_COMPUTE_BLOCK="${TT_SPLASH_MAX_COMPUTE_BLOCK:-1024}"
export SPLASH_MAX_BLOCK_SIZE="${SPLASH_MAX_BLOCK_SIZE-1024}"
export FROZEN_PARAM_REGEX="${FROZEN_PARAM_REGEX-moe.router.gate}"
export GDN_ROW_SLOT_LEN="${GDN_ROW_SLOT_LEN:-}"
# Static-bin packing: each DP rank packs its trajectories first-fit-decreasing into VERL_TPU_BIN_SLOT_LEN-token rows
# (verl-hardware-plugin per-rank packing). Cross-rank balancing comes from verl's trainer.balance_batch=True (the
# default; Karmarkar-Karp get_seqlen_balanced_partitions in the trainer's _balance_batch), which gives every rank a
# similar workload before the engine packs it. The [tpu_pack] log line shows micro-batches per rank and the row fill.
export USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"
export VERL_TPU_BIN_SLOT_LEN="${VERL_TPU_BIN_SLOT_LEN:-65536}"
# Ring-of-Experts window routing + graph_trainer forward-prefetch options (google-pytorch/torchtitan#243; the
# VERL_TPU_EP_ROE_* env vars are forwarded by verl-hardware-plugin#200). Set USE_ROE_GRAPH_OPTS=False on a torchtitan
# without #243: the graph_split / moe.roe_routing overrides below would otherwise fail option validation.
export USE_ROE_GRAPH_OPTS="${USE_ROE_GRAPH_OPTS:-True}"
# graph_split SparseCore pin options (forward_prefetch_pin_fraction, backward_pin_deferred_rs_*). These exist on the
# validated torchtitan branch (pre-merge #243) but were dropped from #243 before it merged, so set
# USE_GRAPH_SPLIT_PIN_OPTS=False on torchtitan main (the options would fail validation there). Forward-prefetch pin
# fraction 0.5: on the stack without #244 it is about 4.3 s per step faster than 0.4 on the same 128-chip trainer
# (0.3 is about 8.6 s slower); the deferred-RS pins keep fraction 0.75 (0.5 and 0.9 are slower) and 150 MB.
export USE_GRAPH_SPLIT_PIN_OPTS="${USE_GRAPH_SPLIT_PIN_OPTS:-True}"
export VERL_TPU_EP_ROE_WINDOW_ROUTING="${VERL_TPU_EP_ROE_WINDOW_ROUTING:-1}"
export VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA="${VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA:-1}"
export VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE="${VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE:-1792}"
export VERL_TPU_EP_ROE_FUSED_W13_GATHER="${VERL_TPU_EP_ROE_FUSED_W13_GATHER:-1}"
if [[ "${USE_ROE_GRAPH_OPTS,,}" == "true" ]]; then
  export GRAPH_TRAINER_SAVE_REGIONS="${GRAPH_TRAINER_SAVE_REGIONS:-['moe.routing','attention.inner_attention','moe.roe_routing']}"
fi

# Sampler topology & online FP8 MoE quantization: 128 x 2x2x1 replicas (1024 TensorCores = 512 TPU v7x chips).
export NNODES_ROLLOUT="${NNODES_ROLLOUT:-128}"
export N_CHIPS_ROLLOUT="${N_CHIPS_ROLLOUT:-8}"
export ROLLOUT_TENSOR_PARALLEL_SIZE="${ROLLOUT_TENSOR_PARALLEL_SIZE:-8}"
export ROLLOUT_EXPERT_PARALLEL_SIZE="${ROLLOUT_EXPERT_PARALLEL_SIZE:-8}"
export ROLLOUT_LOAD_FORMAT="${ROLLOUT_LOAD_FORMAT:-dummy}"
# FP8 on load for the routed experts only (vllm-torchtpu c241a7d3 or later). Adding `shared_expert` (needs
# verl-hardware-plugin#201) is faster (rollout-bound step time about -25% in a 10-step A/B on 640 chips) but raises the
# rollout-vs-trainer mismatch: actor/rollout_corr/kl 0.0022 -> 0.0030 at the start, and it keeps growing over training
# (0.0084 by steps 71-78 of a 78-step run, while the experts-only run stays flat at ~0.0022 through 60 steps), so it is
# not the default. Keep FUSED_MOE_DECODE_KERNEL off and the default (flash) attention backend: with the EP8 direct
# install the fused shared+routed decode kernel produced one-turn zero-reward episodes (it co-arms with the fused EP
# kernel and drops the shared expert), and attention_backend=CUSTOM stalled rollouts for minutes.
export QUANTIZE_ON_LOAD_PREFIXES="${QUANTIZE_ON_LOAD_PREFIXES:-experts}"
# vllm-torchtpu quantizes the experts to FP8 at load time in fp32 chunks of this many bytes (its default is 1 GiB).
# On a one-host 2x2x1 replica that default leaves almost no HBM headroom at startup, so use 256 MiB chunks.
export TPU_MOE_REQUANT_CHUNK_BYTES="${TPU_MOE_REQUANT_CHUNK_BYTES:-268435456}"
# Env vars vLLM copies to its Ray workers. LIBTPU_INIT_ARGS carries TPU_DVFS_P_STATE to the rollout workers.
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY:-QUANTIZE_ON_LOAD_PREFIXES,TPU_MOE_REQUANT_CHUNK_BYTES,LIBTPU_INIT_ARGS,TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL}"
# Appended to LIBTPU_INIT_ARGS (rollout and trainer) by verl's run_qwen3_5_torchtitan.sh.
export TPU_DVFS_P_STATE="${TPU_DVFS_P_STATE:-7}"
export TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL="${TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL:-30m}"
export ROLLOUT_FP8_MOE="${ROLLOUT_FP8_MOE:-True}"

# 64k context window (8k prompt + 56k response) & static compiled micro-batch shape
export MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-8192}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-57344}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
# With USE_DYNAMIC_BSZ=True a micro-batch is packed up to MAX_TOKEN_LEN_PER_DEVICE x TP x CP tokens, so the per-device
# budget is divided by TP x CP to keep a micro-batch at MICRO_BATCH_SIZE full-length sequences (the compiled shape).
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
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
export ROLLOUT_N="${ROLLOUT_N:-16}"
export LEARNING_RATE="${LEARNING_RATE:-2e-6}"
# Constant LR from step 1 (cosine decay with min_lr_factor=1.0 in run_qwen3_5_35b_deepswe.sh is flat).
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-0}"
export CLIP_GRAD="${CLIP_GRAD:-0.0625}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-40}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-70}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-70}"
export TEST_FREQ="${TEST_FREQ:-10}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"

# Sampler decoding, overlap & sync
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
# 32768 batched tokens per vLLM step: ~15% faster rollout per replica than 4096 (long agent prefills).
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
export ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-True}"
export VLLM_BLOCK_SIZE="${VLLM_BLOCK_SIZE-512}"
# Needs verl-hardware-plugin#197 (on main); set False on older plugin builds.
export VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-True}"
# Mamba (Gated DeltaNet) state cache aligned to the KV block size: ~5% faster rollout with prefix caching.
export VLLM_MAMBA_CACHE_MODE="${VLLM_MAMBA_CACHE_MODE:-align}"
export VLLM_DISABLE_LOG_STATS="${VLLM_DISABLE_LOG_STATS:-False}"
# V1 separate_async in-flight session target and outstanding-group cap (verl#8203 StreamingDataloaderAsync).
# 4 batches in flight. Pre-#8203 verl (the validated b0f92240) reads NUM_WARMUP_BATCHES; verl with #8203
# (StreamingDataloaderAsync) reads WATERMARK_BATCHES plus the MAX_OUTSTANDING_BATCHES cap passed below.
export WATERMARK_BATCHES="${WATERMARK_BATCHES:-${NUM_WARMUP_BATCHES:-4}}"
export MAX_OUTSTANDING_BATCHES="${MAX_OUTSTANDING_BATCHES:-5}"
export NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES:-${WATERMARK_BATCHES}}"
export MAX_OFF_POLICY_STRATEGY="${MAX_OFF_POLICY_STRATEGY:-wait}"
export MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-5}"
# Optional staggered initial dispatch (verl#9039, draft; cuts step-1 latency only, harmless no-op on stock verl main).
export VERL_INITIAL_DISPATCH_FIRST_STAGGER_S="${VERL_INITIAL_DISPATCH_FIRST_STAGGER_S:-175}"
export VERL_INITIAL_DISPATCH_STAGGER_S="${VERL_INITIAL_DISPATCH_STAGGER_S:-75}"
export VERL_REFILL_AFTER_SAMPLE="${VERL_REFILL_AFTER_SAMPLE:-1}"
export VERL_SANDBOX_LOOKAHEAD="${VERL_SANDBOX_LOOKAHEAD:-1}"
export TPU_MOE_SKIP_PADDED_TOKENS="${TPU_MOE_SKIP_PADDED_TOKENS:-1}"
export TPU_ENABLE_GDN_DYNAMIC_TILING="${TPU_ENABLE_GDN_DYNAMIC_TILING:-1}"
export USE_MOE_FUSED_EP_KERNEL="${USE_MOE_FUSED_EP_KERNEL:-1}"
# Weight-sync parity check: off, like the 35B default. "norm" is a debugging aid; on 397B it costs about 8 s of trainer
# time plus 3 s of paused rollout per sync (get_model_weights_stats on 128 replicas).
export TPU_SYNC_VERIFY_PARITY="${TPU_SYNC_VERIFY_PARITY:-off}"
export TPU_SYNC_RELEASE_BUFFERS="${TPU_SYNC_RELEASE_BUFFERS:-True}"

# RL algorithm & rollout correction
export ADV_ESTIMATOR="${ADV_ESTIMATOR:-grpo_loo}"
export ROLLOUT_IS="${ROLLOUT_IS:-token}"
export ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-5.0}"
export ROLLOUT_RS="${ROLLOUT_RS:-seq_mean_k1,seq_mean_k2}"
export ROLLOUT_RS_THRESHOLD="${ROLLOUT_RS_THRESHOLD:-0.98_1.02,0.80}"
# BYPASS_MODE=True (default): 2-policy bypass using rollout log-probs directly (with BYPASS_LOSS_TYPE=reinforce or
# ppo_clip). BYPASS_MODE=False: decoupled PPO, the trainer recomputes old_log_prob with a forward-only pass.
export BYPASS_MODE="${BYPASS_MODE:-True}"
export BYPASS_LOSS_TYPE="${BYPASS_LOSS_TYPE:-reinforce}"
# Optional, BYPASS_MODE=False only: static micro-batch length in tokens for the forward-only old_log_prob pass
# (for example 131072, twice the training micro-batch). Empty uses STATIC_MICRO_BATCH_LEN.
export STATIC_LOG_PROB_MICRO_BATCH_LEN="${STATIC_LOG_PROB_MICRO_BATCH_LEN:-}"

# Agent & sandbox concurrency (4096 concurrent R2E-Gym trajectories = 4 x 64 x 16 across warmup batches)
export TASK_CONFIG="${TASK_CONFIG:-${SCRIPT_DIR}/task_config.yaml}"
export GATEWAY_COUNT="${GATEWAY_COUNT:-64}"
export CONCURRENCY="${CONCURRENCY:-4096}"
# ray_task runs every agent session as a Ray task spread over the cluster's CPUs (see README for host memory notes).
export DISPATCH_MODE="${DISPATCH_MODE:-ray_task}"
export AGENT_SESSION_TIMEOUT_SECONDS="${AGENT_SESSION_TIMEOUT_SECONDS:-3600}"
export MASK_UNFINISHED_EPISODE="${MASK_UNFINISHED_EPISODE:-False}"

# Logging: W&B when WANDB_API_KEY is set, TensorBoard otherwise. Per-trajectory rollout dumps are off by default
# (1024 x 64k-token trajectories per step); set ROLLOUT_DATA_DIR to a directory to keep them.
if [[ -z "${TRAINER_LOGGER:-}" ]]; then
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER="['console','wandb','file']"
  else
    TRAINER_LOGGER="['console','tensorboard','file']"
  fi
fi
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-null}"

EXTRA_397B_OVERRIDES=(
  "trainer.logger=${TRAINER_LOGGER}"
  "trainer.rollout_data_dir=${ROLLOUT_DATA_DIR}"
  "trainer.balance_batch=True"
  "actor_rollout_ref.rollout.disable_log_stats=${VLLM_DISABLE_LOG_STATS}"
  "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=${AGENT_SESSION_TIMEOUT_SECONDS}"
)
# max_outstanding_batches exists only in verl with #8203; pass it only when the verl tree defines watermark_batches.
_VERL_TREE="${VERL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
if grep -qs "watermark_batches" "${_VERL_TREE}/verl/trainer/config/ppo_trainer.yaml"; then
  EXTRA_397B_OVERRIDES+=("++trainer.v1.separate_async.max_outstanding_batches=${MAX_OUTSTANDING_BATCHES}")
fi
if [[ -n "${VLLM_MAMBA_CACHE_MODE}" ]]; then
  EXTRA_397B_OVERRIDES+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=${VLLM_MAMBA_CACHE_MODE}")
fi
# run_qwen3_5_35b_deepswe.sh already passes mixed_precision_reduce on the graph_trainer path.
if [[ "${USE_GRAPH_TRAINER_OPT,,}" != "true" ]]; then
  EXTRA_397B_OVERRIDES+=("++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.mixed_precision_reduce=${MIXED_PRECISION_REDUCE}")
fi
if [[ "${USE_ROE_GRAPH_OPTS,,}" == "true" ]]; then
  _GS="actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split"
  EXTRA_397B_OVERRIDES+=(
    "++${_GS}.pipeline_kinds=[rs]"
    "++${_GS}.forward_prefetch_parameter_gathers=True"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_WINDOW_ROUTING='${VERL_TPU_EP_ROE_WINDOW_ROUTING}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA='${VERL_TPU_EP_ROE_SAVE_ROUTING_METADATA}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE='${VERL_TPU_EP_ROE_REDUCE_BLOCK_SIZE}'"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_EP_ROE_FUSED_W13_GATHER='${VERL_TPU_EP_ROE_FUSED_W13_GATHER}'"
  )
  if [[ "${USE_GRAPH_SPLIT_PIN_OPTS,,}" == "true" ]]; then
    EXTRA_397B_OVERRIDES+=(
      "++${_GS}.forward_prefetch_pin_fraction=0.5"
      "++${_GS}.backward_pin_deferred_rs_fraction=0.75"
      "++${_GS}.backward_pin_deferred_rs_max_bytes=150000000"
    )
  fi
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
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_INITIAL_DISPATCH_FIRST_STAGGER_S='${VERL_INITIAL_DISPATCH_FIRST_STAGGER_S}'" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_INITIAL_DISPATCH_STAGGER_S='${VERL_INITIAL_DISPATCH_STAGGER_S}'" \
  "${EXTRA_397B_OVERRIDES[@]}" \
  "$@"
