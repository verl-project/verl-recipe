#!/usr/bin/env bash
set -euo pipefail
umask 0022

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
RECIPE_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd -P)
MODEL_PATH=${MODEL_PATH:-/models/Qwen3-VL-4B-Instruct}
TRAIN_DATA=${TRAIN_DATA:-/data/geo3k/train.parquet}
VAL_DATA=${VAL_DATA:-/data/geo3k/test.parquet}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/bidirl/scaling}
TOPOLOGY=${TOPOLOGY:-single_node}
ARMS=${ARMS:-fully_async_default,bidirl_full}
REPETITIONS=${REPETITIONS:-1}
PROFILE=${PROFILE:-current}
DRY_RUN=${DRY_RUN:-0}
PPO_EPOCHS=${PPO_EPOCHS:-1}
BIDIRL_DEVICE=${BIDIRL_DEVICE:-npu}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
requested_samples=${REQUIRED_SAMPLES:-}
BIDIRL_CLI_OVERRIDES=("$@")

case "${PROFILE}" in
  current)
    WARMUP_STEPS=${WARMUP_STEPS:-2}
    MEASURED_STEPS=${MEASURED_STEPS:-12}
    REQUIRED_SAMPLES=${REQUIRED_SAMPLES:-16}
    RESPONSES_PER_PROMPT=${RESPONSES_PER_PROMPT:-2}
    MICRO_BATCH=${MICRO_BATCH:-2}
    GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}
    HYBRID_GPU_MEMORY_UTILIZATION=${HYBRID_GPU_MEMORY_UTILIZATION:-0.70}
    ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-8192}
    RESPONSE_LENGTH=${RESPONSE_LENGTH:-2048}
    STALENESS=${STALENESS:-2}
    SYNC_INTERVAL=${SYNC_INTERVAL:-1}
    REQUIRE_BATCHES=${REQUIRE_BATCHES:-1}
    FSDP_FORWARD_PREFETCH=${FSDP_FORWARD_PREFETCH:-false}
    ;;
  omni_short)
    WARMUP_STEPS=${WARMUP_STEPS:-1}
    MEASURED_STEPS=${MEASURED_STEPS:-3}
    REQUIRED_SAMPLES=${REQUIRED_SAMPLES:-30}
    RESPONSES_PER_PROMPT=${RESPONSES_PER_PROMPT:-8}
    MICRO_BATCH=${MICRO_BATCH:-5}
    GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}
    HYBRID_GPU_MEMORY_UTILIZATION=${HYBRID_GPU_MEMORY_UTILIZATION:-0.70}
    ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-8192}
    RESPONSE_LENGTH=${RESPONSE_LENGTH:-1024}
    STALENESS=${STALENESS:-2}
    SYNC_INTERVAL=${SYNC_INTERVAL:-1}
    REQUIRE_BATCHES=${REQUIRE_BATCHES:-2}
    ENFORCE_EAGER=${ENFORCE_EAGER:-false}
    FSDP_FORWARD_PREFETCH=${FSDP_FORWARD_PREFETCH:-true}
    ;;
  *)
    echo "unsupported experiment profile: ${PROFILE}" >&2
    exit 2
    ;;
esac

WEIGHT_TRANSFER_BUCKET_MB=${WEIGHT_TRANSFER_BUCKET_MB:-1024}
GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-}
BIDIRL_PRIMARY_SAMPLES_PER_SECOND=${BIDIRL_PRIMARY_SAMPLES_PER_SECOND:-1.0}
BIDIRL_AUXILIARY_SAMPLES_PER_SECOND=${BIDIRL_AUXILIARY_SAMPLES_PER_SECOND:-null}
BIDIRL_ROLLOUT_PRIMARY_SAMPLES_PER_SECOND=${BIDIRL_ROLLOUT_PRIMARY_SAMPLES_PER_SECOND:-1.0}
BIDIRL_ROLLOUT_AUXILIARY_SAMPLES_PER_SECOND=${BIDIRL_ROLLOUT_AUXILIARY_SAMPLES_PER_SECOND:-1.0}
BIDIRL_SWITCH_IN_SECONDS=${BIDIRL_SWITCH_IN_SECONDS:-2.0}
BIDIRL_SYNCHRONIZE_SECONDS=${BIDIRL_SYNCHRONIZE_SECONDS:-3.0}
BIDIRL_SWITCH_OUT_SECONDS=${BIDIRL_SWITCH_OUT_SECONDS:-2.0}
FILTER_OVERLONG_PROMPTS=${FILTER_OVERLONG_PROMPTS:-false}
PROMPT_TRUNCATION=${PROMPT_TRUNCATION:-right}
ENFORCE_EAGER=${ENFORCE_EAGER:-true}
FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-true}
TOTAL_STEPS=$((WARMUP_STEPS + MEASURED_STEPS + 1))

case "${TOPOLOGY}" in
  single_node) NNODES=1 ;;
  two_node) NNODES=2 ;;
  *)
    echo "unsupported topology: ${TOPOLOGY}" >&2
    exit 2
    ;;
esac

gcd() {
  local a=$1 b=$2 remainder
  while ((b)); do
    remainder=$((a % b))
    a=$b
    b=$remainder
  done
  printf '%s\n' "${a}"
}

pool_shape() {
  local total=$1 group=$1
  # The native trainer worker group assumes uniform placement group sizes.
  # Ray can place multiple strict-packed groups on the same physical host.
  if (( total > GPUS_PER_NODE )); then
    group=$(gcd "${total}" "${GPUS_PER_NODE}")
  fi
  printf '%s %s\n' "$((total / group))" "${group}"
}

positive_integer() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

if ! positive_integer "${GPUS_PER_NODE}"; then
  echo "GPUS_PER_NODE must be a positive integer" >&2
  exit 2
fi
cluster_gpus=$((NNODES * GPUS_PER_NODE))
if [[ -n "${TRAINER_GPUS:-}" || -n "${ROLLOUT_GPUS:-}" ]]; then
  if [[ -n "${TRAINER_NNODES:-}${TRAINER_GPUS_PER_NODE:-}${ROLLOUT_NNODES:-}${ROLLOUT_GPUS_PER_NODE:-}" ]]; then
    echo "Specify pool totals or explicit placement group shapes" >&2
    exit 2
  fi
  if ! positive_integer "${TRAINER_GPUS:-1}" || ! positive_integer "${ROLLOUT_GPUS:-1}"; then
    echo "TRAINER_GPUS and ROLLOUT_GPUS must be positive integers" >&2
    exit 2
  fi
  TRAINER_GPUS=${TRAINER_GPUS:-$((cluster_gpus - ROLLOUT_GPUS))}
  ROLLOUT_GPUS=${ROLLOUT_GPUS:-$((cluster_gpus - TRAINER_GPUS))}
  if ((TRAINER_GPUS <= 0 || ROLLOUT_GPUS <= 0 || TRAINER_GPUS + ROLLOUT_GPUS > cluster_gpus)); then
    echo "Trainer and rollout totals must fit in the ${cluster_gpus}-device cluster" >&2
    exit 2
  fi
  read -r TRAINER_NNODES TRAINER_GPUS_PER_NODE <<< "$(pool_shape "${TRAINER_GPUS}")"
  read -r ROLLOUT_NNODES ROLLOUT_GPUS_PER_NODE <<< "$(pool_shape "${ROLLOUT_GPUS}")"
elif [[ -z "${TRAINER_NNODES:-}${TRAINER_GPUS_PER_NODE:-}${ROLLOUT_NNODES:-}${ROLLOUT_GPUS_PER_NODE:-}" ]]; then
  default_pool=$((cluster_gpus / 2))
  if ((default_pool == 0)); then
    echo "At least two devices are required for the two pools" >&2
    exit 2
  fi
  read -r TRAINER_NNODES TRAINER_GPUS_PER_NODE <<< "$(pool_shape "${default_pool}")"
  read -r ROLLOUT_NNODES ROLLOUT_GPUS_PER_NODE <<< "$(pool_shape "${default_pool}")"
else
  TRAINER_NNODES=${TRAINER_NNODES:-${NNODES}}
  ROLLOUT_NNODES=${ROLLOUT_NNODES:-${NNODES}}
  TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-4}
  ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-4}
fi

for value in "${TRAINER_NNODES}" "${ROLLOUT_NNODES}" "${TRAINER_GPUS_PER_NODE}" "${ROLLOUT_GPUS_PER_NODE}"; do
  if ! positive_integer "${value}"; then
    echo "Pool placement group counts and sizes must be positive integers" >&2
    exit 2
  fi
done
trainer_world_size=$((TRAINER_NNODES * TRAINER_GPUS_PER_NODE))
rollout_world_size=$((ROLLOUT_NNODES * ROLLOUT_GPUS_PER_NODE))
if (( TRAINER_GPUS_PER_NODE > GPUS_PER_NODE ||
      TRAINER_NNODES > NNODES * (GPUS_PER_NODE / TRAINER_GPUS_PER_NODE) ||
      trainer_world_size + rollout_world_size > cluster_gpus )); then
  echo "Pool shapes do not fit the cluster. Use TRAINER_GPUS and ROLLOUT_GPUS for automatic packing." >&2
  exit 2
fi
pool_gcd=$(gcd "${trainer_world_size}" "${rollout_world_size}")
if ((trainer_world_size == rollout_world_size)); then
  FSDP_SIZE=${FSDP_SIZE:--1}
else
  FSDP_SIZE=${FSDP_SIZE:-${pool_gcd}}
fi
if ! positive_integer "${PPO_EPOCHS}" || ! positive_integer "${RESPONSES_PER_PROMPT}" ||
    ! positive_integer "${REQUIRED_SAMPLES}" || { [[ "${FSDP_SIZE}" != "-1" ]] && ! positive_integer "${FSDP_SIZE}"; }; then
  echo "PPO_EPOCHS, RESPONSES_PER_PROMPT and REQUIRED_SAMPLES must be positive. FSDP_SIZE must be positive or -1." >&2
  exit 2
fi
if [[ -z "${requested_samples}" && "${trainer_world_size}" != "${rollout_world_size}" ]]; then
  sample_quantum=$((trainer_world_size / $(gcd "${trainer_world_size}" "${RESPONSES_PER_PROMPT}")))
  # Native fallback needs a trainer-divisible mini-batch. An auxiliary
  # partition of such a batch must be a multiple of both pool sizes.
  min_trajectories=$((trainer_world_size + trainer_world_size / pool_gcd * rollout_world_size))
  min_samples=$(((min_trajectories + RESPONSES_PER_PROMPT - 1) / RESPONSES_PER_PROMPT))
  if (( REQUIRED_SAMPLES < min_samples )); then
    REQUIRED_SAMPLES=${min_samples}
  fi
  REQUIRED_SAMPLES=$(((REQUIRED_SAMPLES + sample_quantum - 1) / sample_quantum * sample_quantum))
fi
TOTAL_ROLLOUT_STEPS=$((REQUIRED_SAMPLES * REQUIRE_BATCHES * TOTAL_STEPS))

TOPOLOGY_DIR="${OUTPUT_DIR}/${TOPOLOGY}"
CONTROLLER_EXIT="${TOPOLOGY_DIR}/controller.exit"
MANIFEST_PATH="${TOPOLOGY_DIR}/manifest.json"
mkdir -p "${TOPOLOGY_DIR}"

write_manifest() {
  local source_commit
  source_commit=${BIDIRL_SOURCE_COMMIT:-$(git -C "${RECIPE_ROOT}" rev-parse HEAD 2>/dev/null || printf 'unknown')}
  {
    printf '{\n'
    printf '  "profile": "%s",\n' "${PROFILE}"
    printf '  "selected_arms": "%s",\n' "${ARMS}"
    printf '  "topology": "%s",\n' "${TOPOLOGY}"
    printf '  "source_commit": "%s",\n' "${source_commit}"
    printf '  "trainer_world_size": %s,\n' "${trainer_world_size}"
    printf '  "rollout_world_size": %s,\n' "${rollout_world_size}"
    printf '  "fsdp_size": %s,\n' "${FSDP_SIZE}"
    printf '  "ppo_epochs": %s,\n' "${PPO_EPOCHS}"
    printf '  "prompt_groups_per_step": %s,\n' "${REQUIRED_SAMPLES}"
    printf '  "responses_per_prompt": %s,\n' "${RESPONSES_PER_PROMPT}"
    printf '  "response_length": %s,\n' "${RESPONSE_LENGTH}"
    printf '  "micro_batch_per_npu": %s,\n' "${MICRO_BATCH}"
    printf '  "require_batches": %s,\n' "${REQUIRE_BATCHES}"
    printf '  "warmup_steps": %s,\n' "${WARMUP_STEPS}"
    printf '  "measured_steps": %s,\n' "${MEASURED_STEPS}"
    printf '  "staleness": %s,\n' "${STALENESS}"
    printf '  "sync_interval": %s,\n' "${SYNC_INTERVAL}"
    printf '  "enforce_eager": %s,\n' "${ENFORCE_EAGER}"
    printf '  "forward_prefetch": %s,\n' "${FSDP_FORWARD_PREFETCH}"
    printf '  "free_cache_engine": %s\n' "${FREE_CACHE_ENGINE}"
    printf '}\n'
  } >"${MANIFEST_PATH}"
}

write_manifest

record_exit() {
  local rc=$?
  printf '%s\n' "${rc}" >"${CONTROLLER_EXIT}"
}
trap record_exit EXIT

export VLLM_USE_V1=1
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export HYDRA_FULL_ERROR=1

COMMON_OVERRIDES=(
  "algorithm.adv_estimator=grpo"
  "algorithm.use_kl_in_reward=false"
  "data.train_files=${TRAIN_DATA}"
  "data.val_files=${VAL_DATA}"
  "data.train_batch_size=0"
  "data.gen_batch_size=1"
  "data.max_prompt_length=1024"
  "data.max_response_length=${RESPONSE_LENGTH}"
  "data.filter_overlong_prompts=${FILTER_OVERLONG_PROMPTS}"
  "data.truncation=${PROMPT_TRUNCATION}"
  "data.return_raw_chat=true"
  "actor_rollout_ref.model.path=${MODEL_PATH}"
  "actor_rollout_ref.model.use_remove_padding=true"
  "actor_rollout_ref.model.enable_gradient_checkpointing=true"
  "actor_rollout_ref.hybrid_engine=false"
  "actor_rollout_ref.actor.strategy=fsdp2"
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=${FSDP_SIZE}"
  "actor_rollout_ref.actor.fsdp_config.forward_prefetch=${FSDP_FORWARD_PREFETCH}"
  "actor_rollout_ref.actor.optim.lr=1e-6"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${REQUIRED_SAMPLES}"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH}"
  "actor_rollout_ref.actor.ppo_epochs=${PPO_EPOCHS}"
  "actor_rollout_ref.actor.use_dynamic_bsz=true"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192"
  "actor_rollout_ref.actor.use_kl_loss=false"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.n=${RESPONSES_PER_PROMPT}"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}"
  "+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0"
  "actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}"
  "actor_rollout_ref.rollout.calculate_log_probs=true"
  "actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE}"
  "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl"
  "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${WEIGHT_TRANSFER_BUCKET_MB}"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH}"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH}"
  "actor_rollout_ref.ref.fsdp_config.forward_prefetch=${FSDP_FORWARD_PREFETCH}"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true"
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192"
  "trainer.critic_warmup=0"
  "trainer.logger=[console]"
  "trainer.project_name=bidirl_scaling"
  "trainer.nnodes=${TRAINER_NNODES}"
  "trainer.n_gpus_per_node=${TRAINER_GPUS_PER_NODE}"
  "trainer.device=${BIDIRL_DEVICE}"
  "trainer.total_epochs=200"
  "trainer.val_before_train=false"
  "trainer.save_freq=-1"
  "trainer.test_freq=-1"
  "trainer.resume_mode=disable"
  "rollout.nnodes=${ROLLOUT_NNODES}"
  "rollout.n_gpus_per_node=${ROLLOUT_GPUS_PER_NODE}"
  "rollout.total_rollout_steps=${TOTAL_ROLLOUT_STEPS}"
  "async_training.staleness_threshold=${STALENESS}"
  "async_training.trigger_parameter_sync_step=${SYNC_INTERVAL}"
  "async_training.require_batches=${REQUIRE_BATCHES}"
  "async_training.partial_rollout=true"
)

if [[ -n "${GLOO_SOCKET_IFNAME}" ]]; then
  COMMON_OVERRIDES+=("+ray_kwargs.ray_init.runtime_env.env_vars.GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME}")
fi

BIDIRL_SCHEDULER_OVERRIDES=(
  "bidirl.scheduler.primary_samples_per_second=${BIDIRL_PRIMARY_SAMPLES_PER_SECOND}"
  "bidirl.scheduler.auxiliary_samples_per_second=${BIDIRL_AUXILIARY_SAMPLES_PER_SECOND}"
  "bidirl.scheduler.rollout_primary_samples_per_second=${BIDIRL_ROLLOUT_PRIMARY_SAMPLES_PER_SECOND}"
  "bidirl.scheduler.rollout_auxiliary_samples_per_second=${BIDIRL_ROLLOUT_AUXILIARY_SAMPLES_PER_SECOND}"
  "bidirl.scheduler.switch_cost.switch_in=${BIDIRL_SWITCH_IN_SECONDS}"
  "bidirl.scheduler.switch_cost.synchronize=${BIDIRL_SYNCHRONIZE_SECONDS}"
  "bidirl.scheduler.switch_cost.switch_out=${BIDIRL_SWITCH_OUT_SECONDS}"
)

run_arm() {
  local arm=$1
  local module=$2
  local repetition=$3
  shift 3
  if [[ "${module}" == "bidirl.main" ]]; then
    set -- "$@" "${BIDIRL_CLI_OVERRIDES[@]}"
  fi
  local log_path="${TOPOLOGY_DIR}/${arm}_rep${repetition}.log"
  local exit_path="${TOPOLOGY_DIR}/${arm}_rep${repetition}.exit"
  local rc

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY-RUN %s: ' "${arm}"
    printf '%q ' python3 -m "${module}" "${COMMON_OVERRIDES[@]}" \
      "trainer.experiment_name=${TOPOLOGY}_${arm}_rep${repetition}" "$@"
    printf '\n'
    return 0
  fi

  if python3 -m "${module}" \
      "${COMMON_OVERRIDES[@]}" \
      "trainer.experiment_name=${TOPOLOGY}_${arm}_rep${repetition}" \
      "$@" 2>&1 | tee "${log_path}"; then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "${rc}" >"${exit_path}"
  return "${rc}"
}

run_selected_arm() {
  local arm=$1
  local repetition=$2

  case "${arm}" in
    native_reference_cache_resident)
      run_arm native_reference_cache_resident verl.experimental.fully_async_policy.fully_async_main "${repetition}" \
        async_training.use_trainer_do_validate=false \
        actor_rollout_ref.rollout.free_cache_engine=false
      ;;
    native_v080_cache_reclaim)
      run_arm native_v080_cache_reclaim verl.experimental.fully_async_policy.fully_async_main "${repetition}" \
        async_training.use_trainer_do_validate=false
      ;;
    bidirl_wrapper_off)
      run_arm bidirl_wrapper_off bidirl.main "${repetition}" \
        bidirl.directions.rollout_on_trainer=false \
        bidirl.directions.trainer_on_rollout=false \
        async_training.use_trainer_do_validate=false
      ;;
    fully_async_default)
      run_arm fully_async_default verl.experimental.fully_async_policy.fully_async_main "${repetition}" \
        async_training.use_trainer_do_validate=false
      ;;
    bidirl_full)
      run_arm bidirl_full bidirl.main "${repetition}" \
        "${BIDIRL_SCHEDULER_OVERRIDES[@]}" \
        bidirl.rollout.hybrid_gpu_memory_utilization=${HYBRID_GPU_MEMORY_UTILIZATION} \
        bidirl.directions.rollout_on_trainer=true \
        bidirl.directions.trainer_on_rollout=true \
        async_training.use_trainer_do_validate=true
      ;;
    rollout_on_trainer)
      run_arm rollout_on_trainer bidirl.main "${repetition}" \
        "${BIDIRL_SCHEDULER_OVERRIDES[@]}" \
        bidirl.rollout.hybrid_gpu_memory_utilization=${HYBRID_GPU_MEMORY_UTILIZATION} \
        bidirl.directions.rollout_on_trainer=true \
        bidirl.directions.trainer_on_rollout=false \
        async_training.use_trainer_do_validate=true
      ;;
    trainer_on_rollout)
      run_arm trainer_on_rollout bidirl.main "${repetition}" \
        "${BIDIRL_SCHEDULER_OVERRIDES[@]}" \
        bidirl.rollout.hybrid_gpu_memory_utilization=${HYBRID_GPU_MEMORY_UTILIZATION} \
        bidirl.directions.rollout_on_trainer=false \
        bidirl.directions.trainer_on_rollout=true \
        async_training.use_trainer_do_validate=false
      ;;
    *)
      echo "unknown scaling arm: ${arm}" >&2
      return 2
      ;;
  esac
}

IFS="," read -r -a selected_arms <<<"${ARMS}"
skip_full=0
arm_failure=0
for repetition in $(seq 1 "${REPETITIONS}"); do
  for arm in "${selected_arms[@]}"; do
    if [[ "${arm}" == "bidirl_full" && "${skip_full}" == "1" ]]; then
      printf '%s\n' "reverse-only arm failed; full arm skipped" >"${TOPOLOGY_DIR}/bidirl_full.skip"
      continue
    fi
    if run_selected_arm "${arm}" "${repetition}"; then
      continue
    else
      rc=$?
      if [[ "${arm_failure}" == "0" ]]; then
        arm_failure=${rc}
      fi
      if [[ "${arm}" == "native_reference_cache_resident" ]]; then
        exit "${rc}"
      fi
      if [[ "${arm}" == "trainer_on_rollout" ]]; then
        skip_full=1
      fi
    fi
  done
done

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

summary_baseline=""
if [[ ",${ARMS}," == *",native_v080_cache_reclaim,"* ]]; then
  summary_baseline="native_v080_cache_reclaim"
elif [[ ",${ARMS}," == *",fully_async_default,"* ]]; then
  summary_baseline="fully_async_default"
fi

if [[ -n "${summary_baseline}" ]]; then
  python3 -m bidirl.experiments.scaling "${TOPOLOGY_DIR}" \
    --topology "${TOPOLOGY}" \
    --repetitions "${REPETITIONS}" \
    --required-samples "${REQUIRED_SAMPLES}" \
    --responses-per-prompt "${RESPONSES_PER_PROMPT}" \
    --warmup-steps "${WARMUP_STEPS}" \
    --measured-steps "${MEASURED_STEPS}" \
    --arms "${ARMS}" \
    --baseline "${summary_baseline}" \
    --output "${TOPOLOGY_DIR}/summary.json" || {
      rc=$?
      if [[ "${arm_failure}" == "0" ]]; then
        exit "${rc}"
      fi
    }
fi
exit "${arm_failure}"
