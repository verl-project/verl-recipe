# GenCache

GenCache is an experimental recipe for reusing response prefixes across GRPO epochs.
When a training prompt returns, GenCache scores a previous response under the current
policy and asks vLLM to continue from the first rejected token. Validation always
uses the standard single-turn loop.

## Required veRL version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) targets veRL 0.8.0. Use a Linux training
environment with compatible PyTorch, Ray, TensorBoard and vLLM packages. Ascend
also requires a compatible torch-npu and vLLM-Ascend stack. The recipe uses
the upstream dataset and PPO trainer. No core source edits are needed.

Run from the **verl-recipe root** with the pinned veRL package on the Python path.
If this repository is a submodule, make sure a local parent checkout does not
shadow the installed package.

```bash
python3 -m pip install -r generate_cache/REQUIRED_VERL.txt
python3 -c 'import verl; print(verl.__file__)'
```

## Entry points

- [Launcher](grpo_generate_cache.sh) runs the native PPO entry point with GRPO.
- [Trainer configuration](config/generate_cache_trainer.yaml) extends the upstream Hydra configuration.
- [Agent registration](config/agent.yaml) selects the [single-turn implementation](agent_loop.py) for training.
- [Prefix selection and storage](generation_reuse.py) handle scoring, continuation and cache writes.

## Run Qwen3-8B on GSM8K

Prepare `train.parquet` and `test.parquet` using the [veRL GSM8K preprocessing script](https://github.com/verl-project/verl/blob/v0.8.0/examples/data_preprocess/gsm8k.py).
The example uses one node with 16 NPUs, tensor parallel size 2, 256 prompts per
step, eight responses per prompt and four epochs. Prompt and response limits are
512 and 1,024 tokens. Adjust resource settings for your environment.

```bash
export DATA_DIR="$HOME/data/gsm8k"
export MODEL_PATH="$HOME/models/Qwen3-8B"
export DEVICE=npu

USE_GEN_CACHE=false bash generate_cache/grpo_generate_cache.sh trainer.experiment_name=baseline
USE_GEN_CACHE=true bash generate_cache/grpo_generate_cache.sh trainer.experiment_name=reuse \
    trainer.gen_cache.reuse_factor=0.1 trainer.gen_cache.reuse_max_len=256
```

The Hydra default is off. The launcher enables reuse unless `USE_GEN_CACHE=false`.
It creates a new cache under `$HOME` unless `CACHE_DIR` is set. Use a private,
empty directory visible to all workers for each experiment. Cached token IDs can
reveal training text. Do not share a cache across models, tokenizers or runs.

## How it works

1. Before worker dispatch, the manager assigns a slot to each of the repeated samples.
   Reads and writes use the same model path, templated prompt token IDs and slot.
   A miss generates a full response. Writes use atomic replacement on disk.
2. On a hit from an earlier step, vLLM returns the prompt log probabilities of
   the cached candidate with `prompt_logprobs=0`. The one generated probe token
   is discarded. Token IDs must match before any score is used.
3. Each token passes with probability `min(1, exp(new_logp - old_logp + reuse_factor))`.
   Selection stops at the first rejection. A factor of zero still allows reuse.
   Optional `p_abs_thresh` sets a probability floor. With positive
   `max_staleness_steps`, the factor decreases by
   `staleness_beta * min(age / max_staleness_steps, 1)`.
4. For an accepted prefix of length `k`, the next request contains the prompt
   plus those tokens and has a budget of `max_response_length - k`. A fully
   accepted response needs no continuation. The agent returns the original prompt,
   the complete response and aligned scores before reward calculation.

The manager logs `hit_ratio`, `avg_cut_idx` and `skip_ratio` (fraction needing no
continuation). Set `trainer.gen_cache.dry_run=true` to check lookups while always
generating fresh responses. Cache writes remain enabled.

## Preliminary results from the earlier trainer implementation

**These are historical measurements, not benchmarks of this agent loop.**
The earlier implementation used a separate actor scoring pass. Its fastest
generation stage saved 10.83 s/step, while cache processing added 19.25 s/step.
No setting reduced aggregate rollout time.

| Reuse factor | Accepted tokens per response | Generation (s/step) | Generation speedup | Cache overhead (s/step) | Rollout (s/step) | Rollout speedup | Final GSM8K acc@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cache off | 0 | 70.99 | 1.00× | 0.00 | 70.99 | 1.00× | 73.54% |
| 0.1 | 157.5 | 66.82 | 1.06× | 19.33 | 86.15 | 0.82× | 76.80% |
| 0.3 | 223.5 | 63.09 | 1.13× | 19.14 | 82.23 | 0.86× | 80.74% |
| 0.5 | 296.4 | 60.16 | 1.18× | 19.25 | 79.41 | 0.89× | 83.24% |

Qwen3-8B BF16 on GSM8K, one TensorBoard run per row, steps 30–116 inclusive.
The first 29 steps precede recorded reuse. Generation is the mean of
`timing_s/gen`. Historical overhead adds `timing_s/pre_log_probs` and
`timing_s/post-rollout`. Each speedup divides the baseline mean by the
corresponding run mean. Accuracy is measured at step 116. Response lengths
varied and these runs do not establish a quality gain.

## Validation and limitations

```bash
python3 -m unittest discover -s generate_cache/tests -v
bash -n generate_cache/grpo_generate_cache.sh
```

CPU tests use mock backends and NumPy. A distributed run with hardware is
still needed. For the current implementation, `timing_s/gen` includes the
probe, disk access and continuation. Compare that timer and validation accuracy
over matched steps with and without reuse. Do not add the old timers again.

Scope is single-turn text GRPO with unfiltered vLLM sampling at temperature 1.
The backend must expose prompt scores and have room for one probe token after
the longest candidate. Keep vLLM prefix caching disabled. Reuse changes the
sampling distribution. Returned scores are current policy scores and do not
correct for the acceptance procedure. Evaluate task quality before adoption.
