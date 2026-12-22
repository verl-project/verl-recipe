# LoGRA with RowAdam for VeOmni GRPO

[LoGRA](https://arxiv.org/abs/2610.06647) reduces gradient and optimizer memory
while updating the original weights. This recipe runs Qwen3.5 on GSM8K with
the standard verl GRPO trainer and vLLM rollout.

## Required `verl` version

See [REQUIRED_VERL.txt](REQUIRED_VERL.txt). Use the pinned checkout because the
recipe installs its linear layers between model construction and FSDP2 sharding
in the VeOmni engine. No changes to the verl checkout are required.

From the root of `verl-recipe`, use a Linux environment with two BF16-capable
CUDA GPUs. The setup below uses uv and the dependency lockfile from verl.

```bash
git clone https://github.com/verl-project/verl.git ./verl-core
git -C verl-core checkout "$(sed -n 's/^COMMIT=//p' logra/REQUIRED_VERL.txt)"
(cd verl-core && uv sync --frozen --extra vllm --extra veomni --extra math --extra test)
source verl-core/.venv/bin/activate
python verl-core/examples/data_preprocess/gsm8k.py --local_save_dir "$HOME/data/gsm8k"
```

## Run

```bash
bash logra/run_qwen35_grpo.sh logra
bash logra/run_qwen35_grpo.sh adamw

MODEL_SIZE=4B bash logra/run_qwen35_grpo.sh logra
MODEL_SIZE=4B bash logra/run_qwen35_grpo.sh adamw
```

The default model is `Qwen/Qwen3.5-2B`. Set `MODEL_PATH` for local weights and
`DATA_DIR` for a directory containing `train.parquet` and `test.parquet`.
Keep `MODEL_SIZE` consistent with the weights. It also selects the vLLM memory
fraction and the weight synchronization buffer size.

Each run uses 96 training prompts, four samples per prompt, 24 updates and a
constant learning rate of `1e-6`. The launcher creates a separate directory under
`RUN_ROOT` (default `outputs/logra`) for console logs, JSONL and TensorBoard events.
Append `--cfg job --resolve` to inspect the configuration without starting Ray.

This example uses rank 64 on the attention projections only.

```bash
bash logra/run_qwen35_grpo.sh logra \
    actor_rollout_ref.actor.optim.logra.rank=64 \
    'actor_rollout_ref.actor.optim.logra.target_modules=[q_proj,k_proj,v_proj,o_proj]'
```

## How the update works

The recipe selects trainable, unshared `nn.Linear` weights whose two dimensions
exceed the sketch rank (128 by default). It skips `lm_head` and modules under
`visual`. Each requested name must match a full module name or a dotted suffix.
Other trainable parameters, including biases, embeddings and norms, use AdamW.
Selecting `adamw` runs the standard VeOmni engine for the entire actor.

For input `X`, output gradient `D` and random projection `A`, backward accumulates
`D.T @ (X @ A.T)` without materializing the full weight gradient. Each layer
shares its projection across ranks and microbatches for one update. After
averaging the sketches, the optimizer clips them jointly with dense gradients.
[RowAdam](https://arxiv.org/html/2610.06647v3#A2) keeps one second moment per
output row, rescales the update to preserve the sketch norm, and applies it to
the local weight shard. It then refreshes the projection.

Use a single FSDP2 sharding group, FP32 parameter storage and reductions, BF16
compute and eager gated MLPs. The recipe supports dense actors without adapters,
offloading or sequence parallelism. To disable fused AdamW, append
`+actor_rollout_ref.actor.optim.override_optimizer_config.fused=false`.

## Tests

```bash
python -m pytest -q logra/tests
LOGRA_TEST_DEVICE=cuda python -m pytest -q logra/tests/test_logra.py -k two_rank
```
