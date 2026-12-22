#!/usr/bin/env bash
set -euo pipefail

optimizer=${1:?Usage: bash logra/run_qwen35_grpo.sh logra|adamw [Hydra overrides]}
shift
case "$optimizer" in
    logra|adamw) ;;
    *) echo "Expected logra or adamw" >&2; exit 2 ;;
esac

size=${MODEL_SIZE:-2B}
case "$size" in
    2B) gpu_memory=0.25; bucket_mb=2048 ;;
    4B) gpu_memory=0.35; bucket_mb=128 ;;
    *) echo "Expected MODEL_SIZE=2B or 4B" >&2; exit 2 ;;
esac

recipe_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$(dirname "$recipe_dir")${PYTHONPATH:+:$PYTHONPATH}"
model_path=${MODEL_PATH:-Qwen/Qwen3.5-$size}
data_dir=${DATA_DIR:-$HOME/data/gsm8k}
run_root=${RUN_ROOT:-$PWD/outputs/logra}
mkdir -p "$run_root"
out=$(mktemp -d "$run_root/$size-$optimizer-XXXXXX")
export TENSORBOARD_DIR="$out/tensorboard"
export VERL_FILE_LOGGER_PATH="$out/metrics.jsonl"

python -u -m verl.trainer.main_ppo \
    --config-path "$recipe_dir/config" --config-name logra_trainer \
    ++ray_kwargs.ray_init.address=local \
    algorithm.use_kl_in_reward=false \
    data.train_files="$data_dir/train.parquet" data.val_files="$data_dir/test.parquet" \
    data.train_max_samples=96 data.val_max_samples=128 \
    data.train_batch_size=4 data.shuffle=false data.seed=42 \
    data.max_prompt_length=768 data.max_response_length=512 data.truncation=error \
    data.dataloader_num_workers=0 ++data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.model.path="$model_path" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_fused_kernels=true \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=triton \
    actor_rollout_ref.actor.veomni.attn_implementation=veomni_flash_attention_2 \
    actor_rollout_ref.actor.veomni.causal_conv1d_implementation=fla \
    actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=fla \
    actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=fla \
    actor_rollout_ref.actor.veomni.gated_mlp_implementation=eager \
    actor_rollout_ref.actor.veomni.mixed_precision=true actor_rollout_ref.actor.veomni.fsdp_size=-1 \
    actor_rollout_ref.actor.veomni.param_offload=false actor_rollout_ref.actor.veomni.optimizer_offload=false \
    actor_rollout_ref.actor.optim.optimizer="$optimizer" \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.betas='[0.9,0.95]' \
    actor_rollout_ref.actor.optim.weight_decay=0 actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
    actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.use_torch_compile=false \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=false \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization="$gpu_memory" \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="$bucket_mb" \
    actor_rollout_ref.rollout.enforce_eager=true actor_rollout_ref.rollout.enable_prefix_caching=false \
    actor_rollout_ref.rollout.enable_chunked_prefill=false actor_rollout_ref.rollout.max_model_len=1280 \
    actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
    actor_rollout_ref.rollout.max_num_seqs=8 actor_rollout_ref.rollout.agent.num_workers=1 reward.num_workers=1 \
    trainer.nnodes=1 trainer.n_gpus_per_node=2 trainer.total_training_steps=24 trainer.total_epochs=1 \
    trainer.resume_mode=disable trainer.save_freq=-1 trainer.val_before_train=true trainer.test_freq=24 \
    trainer.logger='[console,file,tensorboard]' trainer.project_name=logra_gsm8k \
    trainer.experiment_name="$size-$optimizer" trainer.default_local_dir="$out/checkpoints" \
    "$@" 2>&1 | tee "$out/console.log"
