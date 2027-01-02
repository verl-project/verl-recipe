#!/usr/bin/env bash
# One GRPO run on GSM8K with AdamW or Muon, one GPU, VeOmni backend. Run from the root of a verl checkout.
#
#   OPTIMIZER=muon LR=1e-6 SEED=1 bash recipe/muon_grpo/run_muon_grpo.sh
#
# DRY_RUN=1 prints the Hydra overrides, one per line, and exits. STEPS and BATCH (prompts per step) size the run.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPTIMIZER=${OPTIMIZER:?set OPTIMIZER=adamw or OPTIMIZER=muon}
LR=${LR:-1e-6}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
SEED=${SEED:-1}
STEPS=${STEPS:-40}
BATCH=${BATCH:-128}
MODEL_PATH=${MODEL_PATH:-${HOME}/models/Qwen2.5-0.5B-Instruct}
DATA_DIR=${DATA_DIR:-${HOME}/data/gsm8k}
NAME=${OPTIMIZER}_lr${LR}_seed${SEED}
OUT_DIR=${OUT_DIR:-${PWD}/runs/muon_grpo/${NAME}}

OPTIM=(
    actor_rollout_ref.actor.optim.optimizer="${OPTIMIZER}"
    actor_rollout_ref.actor.optim.lr="${LR}"
    actor_rollout_ref.actor.optim.weight_decay="${WEIGHT_DECAY}"
)
case "${OPTIMIZER}" in
adamw) ;;
muon)
    # VeOmni gives Muon-routed weights weight decay 0.0 unless it is passed here, while the AdamW side
    # gets optim.weight_decay. Set it so both arms decay the same.
    OPTIM+=("+actor_rollout_ref.actor.optim.override_optimizer_config.muon_kwargs.weight_decay=${WEIGHT_DECAY}")
    ;;
*)
    echo "OPTIMIZER must be adamw or muon, got: ${OPTIMIZER}" >&2
    exit 2
    ;;
esac

EXTRAS="--extra vllm --extra veomni --extra math"

ARGS=(
    "ray_kwargs.ray_init.runtime_env.py_executable=\"uv run --frozen --all-packages ${EXTRAS}\""
    model_engine=veomni
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
    data.train_files="${DATA_DIR}/train.parquet"
    data.val_files="${DATA_DIR}/test.parquet"
    data.train_batch_size="${BATCH}"
    data.max_prompt_length=512
    data.max_response_length=512
    data.filter_overlong_prompts=True
    data.truncation=error
    data.seed="${SEED}"
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    "${OPTIM[@]}"
    # Both engines default differently; a constant rate keeps short runs about the rate, not the schedule.
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.ppo_mini_batch_size=64
    # One 24 GB GPU: each micro-batch holds several full-vocabulary tensors, and at 16384 or 4096 tokens the run
    # filled the card. The rollout log-prob pass takes the same limit, and it also computes entropy over the
    # whole vocabulary, so do that in chunks.
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048
    actor_rollout_ref.actor.veomni.entropy_from_logits_with_chunking=True
    +actor_rollout_ref.actor.veomni.entropy_from_logits_chunk_size=256
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.data_loader_seed="${SEED}"
    actor_rollout_ref.actor.veomni.seed="${SEED}"
    actor_rollout_ref.actor.veomni.fsdp_size=1
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=1
    actor_rollout_ref.actor.veomni.expert_parallel_size=1
    # One GPU: needs veomni_single_gpu.patch. Weights stay float32 and the forward pass runs under bfloat16
    # autocast; mixed_precision=False would give bfloat16 weights, where 1e-6 steps round away.
    # flash_attention_2 and the fused kernels were not tried in this mode.
    actor_rollout_ref.actor.veomni.init_device=cuda
    actor_rollout_ref.actor.veomni.attn_implementation=sdpa
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=4
    actor_rollout_ref.rollout.seed="${SEED}"
    # vLLM stays on the GPU between phases: its sleep mode fails under WSL2 (CUDA error in the cuMem allocator).
    actor_rollout_ref.rollout.gpu_memory_utilization=0.2
    +actor_rollout_ref.rollout.enable_sleep_mode=False
    actor_rollout_ref.rollout.free_cache_engine=False
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    reward.custom_reward_function.path="${HERE}/reward.py"
    # scoring is one regular expression; fewer reward workers leave more host memory
    reward.num_workers=2
    trainer.critic_warmup=0
    trainer.logger='["console","file"]'
    trainer.project_name=muon_grpo
    trainer.experiment_name="${NAME}"
    trainer.n_gpus_per_node=1
    trainer.nnodes=1
    trainer.total_epochs=100
    trainer.total_training_steps="${STEPS}"
    trainer.val_before_train=True
    trainer.validation_data_dir="${OUT_DIR}/val"
    trainer.test_freq=20
    trainer.save_freq=-1
    trainer.default_local_dir="${OUT_DIR}/ckpt"
)

if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%s\n' "${ARGS[@]}"
    exit 0
fi

if [ ! -d "${MODEL_PATH}" ]; then
    echo "MODEL_PATH must be a downloaded model folder (VeOmni loads weights from it): ${MODEL_PATH}" >&2
    exit 1
fi
if ! grep -q 'one_device = ' verl/workers/engine/veomni/transformer_impl.py; then
    echo "this verl cannot start VeOmni on one GPU; from the verl root:" >&2
    echo "  git apply recipe/muon_grpo/veomni_single_gpu.patch" >&2
    exit 1
fi
if grep -qi microsoft /proc/sys/kernel/osrelease && ! grep -q 'WSL2' verl/utils/distributed/device.py; then
    echo "on WSL2 this verl crashes after its first weight sync; from the verl root:" >&2
    echo "  git apply recipe/muon_grpo/wsl2_expandable_segments.patch" >&2
    exit 1
fi
if [ -e "${OUT_DIR}/metrics.jsonl" ]; then
    echo "${OUT_DIR} already has metrics; remove it or set OUT_DIR" >&2
    exit 1
fi
mkdir -p "${OUT_DIR}"
export VERL_FILE_LOGGER_PATH="${OUT_DIR}/metrics.jsonl"
# NCCL's cuMem use fails under WSL2 (CUDA error 999 in ncclCuMemMapAndSetAccess), even with one GPU.
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
printf '{"optimizer": "%s", "lr": %s, "weight_decay": %s, "seed": %s, "steps": %s, "batch": %s, "model": "%s", "verl": "%s"}\n' \
    "${OPTIMIZER}" "${LR}" "${WEIGHT_DECAY}" "${SEED}" "${STEPS}" "${BATCH}" "${MODEL_PATH}" "$(git rev-parse HEAD)" \
    >"${OUT_DIR}/meta.json"

# GPU memory over time, so both arms' peaks can be compared.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 >"${OUT_DIR}/gpu.csv" &
SMI_PID=$!
trap 'kill "${SMI_PID}" 2>/dev/null || true' EXIT

# shellcheck disable=SC2086
uv run --frozen --all-packages ${EXTRAS} python3 -m verl.trainer.main_ppo \
    "${ARGS[@]}" \
    "$@" 2>&1 | tee "${OUT_DIR}/train.log"
