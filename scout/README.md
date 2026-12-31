# SCOUT on the verl V1 Trainer

[Huang et al., *On the Off-Policy Teacher in On-Policy Distillation* (arXiv:2609.38360)](https://arxiv.org/abs/2609.38360)
introduce Student-COnditioned Updates of the Teacher (SCOUT). A teacher that normally
sees its own text can struggle to continue a student's reasoning. SCOUT periodically
trains it to complete student prefixes, then uses the updated teacher to supervise
the next student rollouts.

This recipe lives in the top-level `scout/` directory. It uses the synchronous V1
trainer and keeps the teacher trainable throughout the run. The external OPD
teacher in [PR #77](https://github.com/verl-project/verl-recipe/pull/77) and the
sparse top-k teacher in [GKD](../gkd/megatron/) remain independent.

## Training loop

1. V1 samples single-turn student responses, verifies them and recomputes the
   old student's token log probabilities. The teacher scores exactly those tokens.
   For every valid response token, the student advantage is
   `opd_kl_coef * stop_gradient(log p_teacher - log p_student_old)`.
   V1's vanilla clipped policy loss uses this sampled reverse-KL signal
   ([Appendix B.2](https://arxiv.org/html/2609.38360v1#A2.SS2)).
2. Store verified student trajectories in bounded CPU replay before V1 clears the
   TransferQueue batch. Keep higher rewards first and evict the oldest ties.
   Sampling is uniform without replacement among retained rows.
3. After each scheduled student update, sample replay rows and increase the prefix
   fraction linearly with student training progress. For each prompt plus student
   prefix, the frozen teacher snapshot samples a fresh group of continuations.
   The verifier sees the prefix **and** continuation. GRPO normalizes the new
   rewards within each prefix group using the sample standard deviation plus
   `1e-6`. Only continuation tokens through the first EOS enter the teacher loss.
4. Apply one token-mean clipped policy update across the sampled groups. Copy the
   updated weights into the inference snapshot and wait for its version before
   the next student step. An empty buffer or entirely constant group rewards
   skip the update and leave the version unchanged.

The paper uses current student prefixes. **Prioritized replay** extends that
selection to earlier high-reward trajectories. This is the off-policy part of
the recipe. The retained student's original reward only selects a prefix.
Fresh continuations can earn different rewards even when every retained student
answer is correct. Mixed student advantages and configurable advantage clipping
are also recipe options.

## Required `verl` version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) pins the V1 API used here. Start in an
environment with the matching verl GPU dependencies, including vLLM and FlashAttention.
From the root of `verl-recipe`, install the pinned core and TransferQueue.

```bash
bash install_verl.sh --recipe scout --yes
python3 -m pip install 'TransferQueue==0.1.12' orjson cachetools
```

## Launch

Use the pinned verl checkout's [GSM8K preprocessor](https://github.com/verl-project/verl/blob/5444681aca8382dab4839aa9dfced1d44dcd6893/examples/data_preprocess/gsm8k.py).
The script expects `train.parquet` and `test.parquet` with chat prompts,
`data_source` and `reward_model.ground_truth`. Set `VERL_ROOT` to that checkout.

```bash
export DATA_DIR="$HOME/data/gsm8k"
mkdir -p "$DATA_DIR"
python3 "$VERL_ROOT/examples/data_preprocess/gsm8k.py" --local_save_dir "$DATA_DIR"
bash scout/run_scout.sh
```

The five-step example uses one student GPU (FSDP and vLLM) and **one additional
GPU** for a Ray teacher worker. Reserve enough teacher memory for two FP32 model
copies, gradients, AdamW states, activations and generation. For 1.5B parameters
the five FP32 parameter-sized tensors alone need about 30 GB. Use a larger-memory
teacher GPU. `trainer.n_gpus_per_node` counts student GPUs only.

Look for `scout/buffer_size`, `scout/opd_k1`, `scout/active_groups`,
`scout/refreshed`, `scout/teacher_version` and `scout/scoring_version`.
On steps 2 and 4, an informative refresh increments the teacher version. The
next step must report that version for scoring. If no student passes the
verifier or all continuations tie, extend the run to observe an actual update.

Hydra overrides pass through the launcher. For example, to mix in student GRPO
and refresh every four steps, run

```bash
bash scout/run_scout.sh scout.opd_loss_mode=mixed scout.teacher_refresh_interval=4 trainer.total_training_steps=20
```

## Configuration

All fields below are under `scout` in [scout_trainer.yaml](config/scout_trainer.yaml).

| Field | Default | Meaning |
| --- | --- | --- |
| `teacher_model` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face causal LM with the student's vocabulary and EOS token |
| `teacher_lr` | `1e-6` | Teacher AdamW learning rate |
| `teacher_refresh_interval` | `2` | Attempt a refresh after this many student steps, starting at step 2 by default |
| `off_policy_buffer_size` | `256` | Maximum number of retained trajectories |
| `min_reward` | `1.0` | Inclusive student reward threshold for replay |
| `refresh_batch_size` | `2` | Maximum replayed prefixes per refresh |
| `grpo_group_size` | `4` | Teacher continuations per prefix, at least two |
| `opd_kl_coef` | `1.0` | Positive weight on the sampled log-probability difference |
| `opd_loss_mode` | `reverse_kl` | `mixed` adds the student's prompt-group GRPO advantage and needs `rollout.n >= 2` |
| `advantage_clip` | `5.0` | Symmetric bound on GRPO advantages and final student advantages |
| `prefix_ratio_start`, `prefix_ratio_end` | `0.1`, `0.8` | Initial and final fractions of the student response, leaving room to continue |
| `seed` | `42` | Replay and teacher sampling seed |

The example supports single-turn text and verl's built-in rule-based verifiers.
Use untruncated sampling at temperature one. The teacher is unsharded and scores
one trajectory at a time. V1 can save student checkpoints. The teacher optimizer,
snapshot and replay buffer are in memory, so joint resume is disabled.

## CPU checks

With the pinned core, CPU PyTorch, TransferQueue and pytest installed, run

```bash
CUDA_VISIBLE_DEVICES="" python3 -m pytest -q scout/tests/test_scout.py
CUDA_VISIBLE_DEVICES="" bash scout/run_scout.sh --cfg job --resolve
```

These checks exercise the V1 step loop with mock RPCs, token and group math,
and a randomly initialized one-layer Qwen2 with controlled verifier rewards.
They require no model downloads or running Ray cluster. The multi-GPU launch
above is a separate integration check.
