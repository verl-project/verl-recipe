# Recipe: Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)
## Required `verl` version

See [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt) for the upstream repository, install mode (rolling `main`, pinned release tag, or pinned git commit), and copy-pastable `pip` / `git` instructions where they exist.


> Open-Source Algorithm Implementation & Expriement Running: [Yuxuan Tong](https://tongyx361.github.io/), [Guangming Sheng](https://hk.linkedin.com/in/guangming-sheng-b50640211)

> [!IMPORTANT]
>
> **🔥 News!!!**
>
> - [2025/04] We reproduced the results of two versions of DAPO ([Full](./run_dapo_qwen2.5_32b.sh) & [w/o Dynamic Sampling](./run_dapo_wo_ds_qwen2.5_32b.sh)), achieving 52% and 50% on AIME 2024 respectively, based on [the latest codebase on `recipe/dapo`](https://github.com/volcengine/verl/tree/recipe/dapo/recipe/dapo). Please check the details in [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n).
> - [2025/03] We published the training record of [an early version of DAPO (w/o Token-level PG Loss & Dynamic Sampling)](./run_dapo_early_qwen2.5_32b.sh), achieving 44% on AIME 2024, in [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n).

🏠 [Homepage](https://dapo-sia.github.io/) | 📝 [Paper@arXiv](https://arxiv.org/abs/2503.14476) | 🤗 [Datasets&Models@HF](https://huggingface.co/collections/BytedTsinghua-SIA/dapo-67d7f1517ee33c8aed059da0) | 🐱 [Code@GitHub](https://github.com/volcengine/verl/tree/recipe/dapo/recipe/dapo) | 🐱 [Repo@GitHub](https://github.com/BytedTsinghua-SIA/DAPO)

> We propose the **D**ecoupled Clip and Dynamic s**A**mpling **P**olicy **O**ptimization (DAPO) algorithm. By making our work publicly available, we provide the broader research community and society with practical access to scalable reinforcement learning, enabling all to benefit from these advancements. Our system is based on the awesome [verl](https://github.com/volcengine/verl) framework. Thanks for their great work! Applying DAPO training to Qwen2.5-32B base model proves to outperform the previous state-of-the-art DeepSeek-R1-Zero-Qwen-32B on AIME 2024, achieving **50%** accuracy with **50%** less training steps.
>
> ![dapo-main-result](https://dapo-sia.github.io/static/images/score.png)

## Quickstart

1. Prepare the datasets **on the Ray cluster**:

```bash
bash prepare_dapo_data.sh # This downloads the datasets to ${HOME}/verl/data by default
```

2. Submit the job to the Ray cluster **from any machine**:

```bash
cd verl # Repo root
export RAY_ADDRESS="http://${RAY_IP:-localhost}:8265" # The Ray cluster address to connect to
export WORKING_DIR="${PWD}" # The local directory to package to the Ray cluster
# Set the runtime environment like env vars and pip packages for the Ray cluster in yaml
export RUNTIME_ENV="./recipe/dapo/runtime_env.yaml" # This sets environment variables for the Ray cluster
bash recipe/dapo/run_dapo_qwen2.5_32b.sh # or other scripts
```

### TPU v7x Quickstart (`Qwen3.5-35B-A3B-Base`, 8K Reasoning)

The TPU recipe ([`run_dapo_qwen3_5_35b_base_tpu.sh`](./run_dapo_qwen3_5_35b_base_tpu.sh)) reuses this directory's `DAPO-Math-17k` dataset and `math_dapo` verifier together with upstream `verl`'s TPU V1 separate-async launcher (`examples/tpu/grpo/run_qwen3_5_torchtitan.sh`, TorchTitan `TpuGraphTrainer` + vLLM-TorchTPU rollout + `tpu-sync`). All required PRs are merged upstream (zero local patches). Exact verified revisions used for the 3-seed runs below:

| Component | Verified revision / version | Notes |
|---|---|---|
| `verl` | `03b3027d23` | Verified only on `03b3027d23` (pre-`verl#8855`, includes `verl#8203` `max_outstanding_batches`); `verl` `main` containing `#8855` with `verl-hardware-plugin@6ed3a4e699` has not been validated |
| `verl-hardware-plugin` | `6ed3a4e699` | Includes `#200`, `#201`, `#202`, `#204`, `#220`, `#222` (typed `engine_kwargs.tpu.*`), `#223`, `#224`, and `#236` |
| `google-pytorch/torchtitan` | `cd319b1491` | Includes `#272`, `#273`, `#281`, `#282`, `#283`, `#289`, and `#308` (pre-`#353`) |
| `vLLM` / `vllm-torchtpu` | `0.34.0` / `4b8c3cb32a` | Includes `vllm-project/vllm-torchtpu#3648` (fused MoE decode) and `#3735` (native `async_scheduling=True` fix) |
| Core TPU runtime | `torch==2.13.0`, `torch-tpu==0.2.0`, `jax==0.12.0.1`, `libtpu==0.0.51`, `tokamax==0.0.19.dev20261205`, `tpu-sync-torch==0.1.1`, `TransferQueue==0.1.12` | `tokamax>=0.0.19.dev20261205` provides `tokamax.ops.gated_delta_net` |

> **Algorithm scope & why V1 `main_ppo` instead of `dapo/main_dapo.py`:** `main_dapo.py` subclasses the legacy V0 synchronous/hybrid `RayPPOTrainer`, whereas TPU v7x MoE training uses V1 separate-async overlap (`trainer.v1.trainer_mode=separate_async`) with TorchTitan `TpuGraphTrainer` (`split=1`) and `tpu-sync`. The reported 3-seed TPU results below (`66.3%` FP8 / `67.5%` BF16 `AIME24+25` pooled across steps `160/180/200`) come from **DAPO-Math-17k data + `math_dapo` verifier + zero KL + `token-mean` loss + off-policy `bypass-REINFORCE` with token TIS (`3.0`)** (`watermark_batches=2`, `max_outstanding_batches=4`, `max_off_policy_threshold=6`, `wait` strategy), rather than full DAPO: in the default `BYPASS_LOSS_TYPE=reinforce` mode, no PPO clipping runs (so Clip-Higher `0.2`/`0.28` and `CLIP_RATIO_C` only take effect if you switch to `BYPASS_LOSS_TYPE=ppo_clip` or `BYPASS_MODE=False`), and dynamic sampling (`ENABLE_FILTER_GROUPS=True`, using V1's `algorithm.filter_groups.max_inflight_gen_batches`) is off by default and **experimental / unverified under `separate_async`**. Both `BYPASS_MODE=False` and `ENABLE_FILTER_GROUPS=True` were not validated in the reported 3-seed runs. Setting `MAX_OUTSTANDING_BATCHES=2` lowers realized staleness (`1.45` vs. `2.88` in FP8), but was tested on `n=1` (`33.99 s/step`, `+41%` slower) with no measured KL (`0.0013` vs. `0.0013`) or AIME gain — only use it if you strictly require staleness `< 2.0`.

1. Prepare the deduplicated training dataset and 3-set evaluation suite (`17,398` unique train prompts + `AIME25×16`, `AIME24×16`, `MATH-500`) on shared storage (`${RAY_DATA_HOME:-/data}`) to reproduce the table below:
   ```bash
   python3 dapo/prepare_dapo_eval_data.py --download --out-data-dir "${RAY_DATA_HOME:-/data}/data"
   ```
   *(Minimal smoke-test alternative only: `VERL_HOME="${RAY_DATA_HOME:-/data}" bash dapo/prepare_dapo_data.sh` downloads the raw 1.79M-row duplicated `dapo-math-17k.parquet` + `aime-2024.parquet`; launch with `TRAIN_FILE=${RAY_DATA_HOME}/data/dapo-math-17k.parquet TEST_FILE=${RAY_DATA_HOME}/data/aime-2024.parquet VAL_FILES=""`. That smoke path will not reproduce the deduplicated 3-set benchmark table below.)*

2. Stage a text-only `Qwen/Qwen3.5-35B-A3B-Base` checkpoint (`Qwen3_5MoeForCausalLM`, without the vision encoder — see upstream [`verl/examples/tpu/grpo/README.md`](https://github.com/verl-project/verl/blob/main/examples/tpu/grpo/README.md#7-qwen35-on-tpu-v7x)) at `${MODEL_PATH}` and launch from a `verl` checkout (32 TPU v7x chips = 64 TensorCores: `8T` `2×8` trainer + `24R` `6×8` rollout). On GKE clusters where the Ray head pod has no allocatable CPU, set `TQ_REQUIRED_NODE_RESOURCE=TPU`:

```bash
export VERL_ROOT=/path/to/verl
export RAY_DATA_HOME=/data
export MODEL_PATH="${RAY_DATA_HOME}/assets/hf/Qwen3.5-35B-A3B-Base-text"

# Default: 8T+24R TpuGraphTrainer (split=1) + FP8 MoE rollout + fused_moe_decode + async_scheduling
# Uses deduplicated train_base.parquet + [aime25, aime24, math500] from step 1.
# Set ROLLOUT_FP8_MOE=False for the matched BF16 rollout control arm.
TQ_REQUIRED_NODE_RESOURCE=TPU bash dapo/run_dapo_qwen3_5_35b_base_tpu.sh
```

## Reproduction Runs

| Setup                                        | AIME 2024 Acc. | Hardware  | Image                                                                | Commit                                                                                       | Environment Variables                                                                                                             | Training Script                                                                                                                                             | Training Record                                                                           |
| -------------------------------------------- | -------------- | --------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| DAPO                                         | 52%            | 16x8xH800 | `hiyouga/verl:ngc-th2.6.0-cu126-vllm0.8.3-flashinfer0.2.2-cxx11abi0` | [`4f80e4`](https://github.com/volcengine/verl/tree/4f80e465c2ec79ab9c3c30ec74b9745de61d0490) | [runtime_env.yaml](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/runtime_env.yaml) | [run_dapo_qwen2.5_32b.sh](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/run_dapo_qwen2.5_32b.sh)             | [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n) |
| DAPO w/o Dynamic Sampling                    | 50%            | 16x8xH800 | `hiyouga/verl:ngc-th2.6.0-cu126-vllm0.8.3-flashinfer0.2.2-cxx11abi0` | [`4f80e4`](https://github.com/volcengine/verl/tree/4f80e465c2ec79ab9c3c30ec74b9745de61d0490) | [runtime_env.yaml](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/runtime_env.yaml) | [run_dapo_wo_ds_qwen2.5_32b.sh](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/run_dapo_wo_ds_qwen2.5_32b.sh) | [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n) |
| DAPO w/o Token-level Loss & Dynamic Sampling | 44%            | 16x8xH20  | `hiyouga/verl:ngc-th2.5.1-cu120-vllm0.7.4-hotfix`                    | [`4f80e4`](https://github.com/volcengine/verl/tree/4f80e465c2ec79ab9c3c30ec74b9745de61d0490) | [runtime_env.yaml](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/runtime_env.yaml) | [run_dapo_early_qwen2.5_32b.sh](https://github.com/volcengine/verl/blob/4f80e465c2ec79ab9c3c30ec74b9745de61d0490/recipe/dapo/run_dapo_early_qwen2.5_32b.sh) | [W&B](https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=wmb4qxfht0n) |
| Qwen3.5-35B-A3B-Base DAPO-Math-17k 8K (FP8 MoE Rollout, 3-seed, 200 steps) | 66.3% ± 2.0% (AIME24+25 pooled 160/180/200; AIME24 70.6% / AIME25 62.0%) | 32-chip TPU v7x (8T + 24R) | `vLLM 0.34.0` + `libtpu 0.0.51` + `tokamax 0.0.19.dev20261205` + `TransferQueue 0.1.12` | `verl@03b3027d23`, `vhp@6ed3a4e699`, `torchtitan@cd319b1491`, `vllm-torchtpu@4b8c3cb32a` | `ROLLOUT_FP8_MOE=True`, `TQ_REQUIRED_NODE_RESOURCE=TPU`, `TpuGraphTrainer split=1`, `wm/mo/th=2/4/6 wait` (`23.79 ± 0.37 s/step` across-seed SD; pooled 477-step SD `6.29 s`, `80.0k tok/s`, `0/477` compile spikes) | [run_dapo_qwen3_5_35b_base_tpu.sh](./run_dapo_qwen3_5_35b_base_tpu.sh) | 3-seed verified (200 steps) |
| Qwen3.5-35B-A3B-Base DAPO-Math-17k 8K (BF16 Rollout, 3-seed, 200 steps) | 67.5% ± 1.4% (AIME24+25 pooled 160/180/200; AIME24 72.7% / AIME25 62.3%) | 32-chip TPU v7x (8T + 24R) | `vLLM 0.34.0` + `libtpu 0.0.51` + `tokamax 0.0.19.dev20261205` + `TransferQueue 0.1.12` | `verl@03b3027d23`, `vhp@6ed3a4e699`, `torchtitan@cd319b1491`, `vllm-torchtpu@4b8c3cb32a` | `ROLLOUT_FP8_MOE=False`, `TQ_REQUIRED_NODE_RESOURCE=TPU`, `TpuGraphTrainer split=1`, `wm/mo/th=2/4/6 wait` (`30.64 ± 0.41 s/step` across-seed SD; pooled 477-step SD `3.53 s`, `60.8k tok/s`, `0/477` compile spikes) | [run_dapo_qwen3_5_35b_base_tpu.sh](./run_dapo_qwen3_5_35b_base_tpu.sh) | 3-seed verified (200 steps) |

> [!IMPORTANT]
>
> **📢 Call for Contribution!**
>
> Welcome to submit your reproduction runs and setups!

## Configuration

### Separated Clip Epsilons (-> Clip-Higher)

An example configuration:

```yaml
actor_rollout_ref:
  actor:
    clip_ratio_low: 0.2
    clip_ratio_high: 0.28
```

`clip_ratio_low` and `clip_ratio_high` specify the $\varepsilon_{\text {low }}$ and $\varepsilon_{\text {high }}$ in the DAPO objective.

Core relevant code:

```python
pg_losses1 = -advantages * ratio
pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)
pg_losses = torch.maximum(pg_losses1, pg_losses2)
```

### Dynamic Sampling (with Group Filtering)

An example configuration:

```yaml
data:
  gen_batch_size: 1536
  train_batch_size: 512
algorithm:
  filter_groups:
    enable: True
    metric: acc # score / seq_reward / seq_final_reward / ...
    max_num_gen_batches: 10 # Non-positive values mean no upper limit
```

Setting `filter_groups.enable` to `True` will filter out groups whose outputs' `metric` are all the same, e.g., for `acc`, groups whose outputs' accuracies are all 1 or 0.

The trainer will repeat sampling with `gen_batch_size` until there are enough qualified groups for `train_batch_size` or reaching the upper limit specified by `max_num_gen_batches`.

Core relevant code:

```python
prompt_bsz = self.config.data.train_batch_size
if num_prompt_in_batch < prompt_bsz:
    print(f'{num_prompt_in_batch=} < {prompt_bsz=}')
    num_gen_batches += 1
    max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
    if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
        print(f'{num_gen_batches=} < {max_num_gen_batches=}. Keep generating...')
        continue
    else:
        raise ValueError(
            f'{num_gen_batches=} >= {max_num_gen_batches=}. Generated too many. Please check your data.'
        )
else:
    # Align the batch
    traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
    batch = batch[:traj_bsz]
```

### Flexible Loss Aggregation Mode (-> Token-level Loss)

An example configuration:

```yaml
actor_rollout_ref:
  actor:
    loss_agg_mode: "token-mean" # / "seq-mean-token-sum" / "seq-mean-token-mean"
    # NOTE: "token-mean" is the default behavior
```

Setting `loss_agg_mode` to `token-mean` will mean the (policy gradient) loss across all the tokens in all the sequences in a mini-batch.

Core relevant code:

```python
if loss_agg_mode == "token-mean":
    loss = verl_F.masked_mean(loss_mat, loss_mask)
elif loss_agg_mode == "seq-mean-token-sum":
    seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)  # token-sum
    loss = torch.mean(seq_losses)  # seq-mean
elif loss_agg_mode == "seq-mean-token-mean":
    seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / torch.sum(loss_mask, dim=-1)  # token-mean
    loss = torch.mean(seq_losses)  # seq-mean
else:
    raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")
```

### Overlong Reward Shaping

An example configuration:

```yaml
data:
  max_response_length: 20480 # 16384 + 4096
reward_model:
  overlong_buffer:
    enable: True
    len: 4096
    penalty_factor: 1.0
```

Setting `overlong_buffer.enable` to `True` will penalize the outputs whose lengths are overlong but still within the hard context limit.

Specifically, the penalty increases linearly from `0` to `overlong_buffer.penalty_factor` when the length of the output exceeds the `max_response_length - overlong_buffer.len` by `0` to `overlong_buffer.len` tokens.

Core relevant code:

```python
if self.overlong_buffer_cfg.enable:
    overlong_buffer_len = self.overlong_buffer_cfg.len
    expected_len = self.max_resp_len - overlong_buffer_len
    exceed_len = valid_response_length - expected_len
    overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
    overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
    reward += overlong_reward
```

## FAQ

### Where is the "Overlong Filtering" in the paper?

Most experiments in the paper, including the best-performant one, are run without Overlong Filtering because it's somehow overlapping with Overlong Reward Shaping in terms of properly learning from the longest outputs. So we don't implement it here.

### What's the difference between [the `recipe/dapo` directory in the `main` branch](https://github.com/volcengine/verl-recipe/tree/main/dapo) and the [`recipe/dapo` branch](https://github.com/volcengine/verl/tree/recipe/dapo/recipe/dapo)?

[The `recipe/dapo` branch](https://github.com/volcengine/verl/tree/recipe/dapo/recipe/dapo) is for **as-is reproduction** and thus won't be updated with new features.

[The `recipe/dapo` directory in the `main` branch](https://github.com/volcengine/verl-recipe/tree/main/dapo) works as an example of how to extend the latest `verl` to implement an algorithm recipe, which will be maintained with new features.

### Why can't I produce similar results after modifications?

RL infrastructures nowadays still have inherent unrobustness, on which we are still working hard to improve.

We strongly recommend to only modify one thing at a time.

We also list some known problems here:

1. Enabling CUDA graph (`enforce_eager=False`) might cause model performance degradation, whose cause is still under investigation.
