#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-/models/Qwen3-VL-4B-Instruct}
TRAIN_DATA=${TRAIN_DATA:-/data/geo3k/train.parquet}
VAL_DATA=${VAL_DATA:-/data/geo3k/test.parquet}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/bidirl/ablation}
DRY_RUN=${DRY_RUN:-0}
REPETITIONS=${REPETITIONS:-3}
WARMUP_STEPS=${WARMUP_STEPS:-2}
MEASURED_STEPS=${MEASURED_STEPS:-10}
REQUIRED_SAMPLES=${REQUIRED_SAMPLES:-64}
RESPONSES_PER_PROMPT=${RESPONSES_PER_PROMPT:-8}
STALENESS=${STALENESS:-1.0}
ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-32768}
FILTER_OVERLONG_PROMPTS=${FILTER_OVERLONG_PROMPTS:-false}
PROMPT_TRUNCATION=${PROMPT_TRUNCATION:-right}
ENFORCE_EAGER=${ENFORCE_EAGER:-true}
ARMS=${ARMS:-fully_async_default,rollout_on_trainer,trainer_on_rollout,bidirl_full}
BIDIRL_CLI_OVERRIDES=()
for override in "$@"; do
  case "${override}" in
    async_training.staleness_threshold=*) STALENESS=${override#*=} ;;
    *) BIDIRL_CLI_OVERRIDES+=("${override}") ;;
  esac
done
# v0.8.0 flushes the previous step's aggregated metrics at the next parameter sync.
TOTAL_STEPS=$((WARMUP_STEPS + MEASURED_STEPS + 1))
TOTAL_ROLLOUT_STEPS=$((REQUIRED_SAMPLES * TOTAL_STEPS))

mkdir -p "${OUTPUT_DIR}"
record_exit() {
  local rc=$?
  printf '%s\n' "${rc}" >"${OUTPUT_DIR}/controller.exit"
}
trap record_exit EXIT

export VLLM_USE_V1=1

COMMON_OVERRIDES=(
  "algorithm.adv_estimator=grpo"
  "algorithm.use_kl_in_reward=false"
  "data.train_files=${TRAIN_DATA}"
  "data.val_files=${VAL_DATA}"
  "data.train_batch_size=0"
  "data.gen_batch_size=1"
  "data.max_prompt_length=1024"
  "data.max_response_length=2048"
  "data.filter_overlong_prompts=${FILTER_OVERLONG_PROMPTS}"
  "data.truncation=${PROMPT_TRUNCATION}"
  "data.return_raw_chat=true"
  "actor_rollout_ref.model.path=${MODEL_PATH}"
  "actor_rollout_ref.model.use_remove_padding=true"
  "actor_rollout_ref.model.enable_gradient_checkpointing=true"
  "actor_rollout_ref.hybrid_engine=false"
  "actor_rollout_ref.actor.strategy=fsdp2"
  "actor_rollout_ref.actor.optim.lr=1e-6"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${REQUIRED_SAMPLES}"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.actor.ppo_epochs=1"
  "actor_rollout_ref.actor.use_dynamic_bsz=true"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192"
  "actor_rollout_ref.actor.use_kl_loss=false"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.n=${RESPONSES_PER_PROMPT}"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
  "actor_rollout_ref.rollout.gpu_memory_utilization=0.70"
  "actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}"
  "actor_rollout_ref.rollout.calculate_log_probs=true"
  "actor_rollout_ref.rollout.free_cache_engine=true"
  "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true"
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192"
  "trainer.critic_warmup=0"
  "trainer.logger=[console]"
  "trainer.project_name=bidirl_ablation"
  "trainer.nnodes=1"
  "trainer.n_gpus_per_node=4"
  "trainer.device=npu"
  "trainer.total_epochs=200"
  "trainer.val_before_train=false"
  "trainer.save_freq=-1"
  "trainer.test_freq=-1"
  "trainer.resume_mode=disable"
  "rollout.nnodes=1"
  "rollout.n_gpus_per_node=4"
  "rollout.total_rollout_steps=${TOTAL_ROLLOUT_STEPS}"
  "async_training.staleness_threshold=${STALENESS}"
  "async_training.trigger_parameter_sync_step=1"
  "async_training.require_batches=1"
  "async_training.partial_rollout=true"
)

run_arm() {
  local arm=$1
  local module=$2
  local repetition=$3
  shift 3
  if [[ "${module}" == "bidirl.main" ]]; then
    set -- "$@" "${BIDIRL_CLI_OVERRIDES[@]}"
  fi
  local log_path="${OUTPUT_DIR}/${arm}_rep${repetition}.log"
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY-RUN %s: ' "${arm}"
    printf '%q ' python3 -m "${module}" "${COMMON_OVERRIDES[@]}" \
      "trainer.experiment_name=${arm}_rep${repetition}" "$@"
    printf '\n'
    return 0
  fi
  python3 -m "${module}" \
    "${COMMON_OVERRIDES[@]}" \
    "trainer.experiment_name=${arm}_rep${repetition}" \
    "$@" 2>&1 | tee "${log_path}"
}

IFS="," read -r -a selected_arms <<< "${ARMS}"
for repetition in $(seq 1 "${REPETITIONS}"); do
  for arm in "${selected_arms[@]}"; do
    case "${arm}" in
      fully_async_default)
        run_arm fully_async_default verl.experimental.fully_async_policy.fully_async_main "${repetition}" \
          async_training.use_trainer_do_validate=false
        ;;
      rollout_on_trainer)
        run_arm rollout_on_trainer bidirl.main "${repetition}" \
          bidirl.directions.rollout_on_trainer=true \
          bidirl.directions.trainer_on_rollout=false \
          async_training.use_trainer_do_validate=true
        ;;
      trainer_on_rollout)
        run_arm trainer_on_rollout bidirl.main "${repetition}" \
          bidirl.directions.rollout_on_trainer=false \
          bidirl.directions.trainer_on_rollout=true \
          async_training.use_trainer_do_validate=false
        ;;
      bidirl_full)
        run_arm bidirl_full bidirl.main "${repetition}" \
          bidirl.directions.rollout_on_trainer=true \
          bidirl.directions.trainer_on_rollout=true \
          async_training.use_trainer_do_validate=true
        ;;
      *)
        echo "Unknown ablation arm: ${arm}" >&2
        exit 2
        ;;
    esac
  done
done

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

if [[ "${ARMS}" == "fully_async_default,rollout_on_trainer,trainer_on_rollout,bidirl_full" ]]; then
  python3 -m bidirl.experiments.ablation "${OUTPUT_DIR}" \
    --repetitions "${REPETITIONS}" \
    --required-samples "${REQUIRED_SAMPLES}" \
    --responses-per-prompt "${RESPONSES_PER_PROMPT}" \
    --warmup-steps "${WARMUP_STEPS}" \
    --measured-steps "${MEASURED_STEPS}" \
    --output "${OUTPUT_DIR}/summary.json"
fi
