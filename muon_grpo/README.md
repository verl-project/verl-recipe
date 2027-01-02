# Muon vs AdamW for GRPO

Does Muon reach a higher reward than AdamW in GRPO, or reach it in fewer steps, when each optimizer gets its own
tuned learning rate? Qwen2.5-0.5B-Instruct on GSM8K, one GPU, VeOmni training backend, vLLM rollout.

**Status: first results from one RTX PRO 4000 (24 GB) under WSL2, 2026-12-31.** One small model and short runs; see
[Limits](#limits).

## Results

Seed 1, 40 training steps, 128 prompts x 4 samples per step, constant learning rate. Test accuracy is greedy decoding
on the 1319 GSM8K test questions. The untrained model scored between 0.451 and 0.472 across these runs, so
differences of about 0.02 are noise.

| optimizer | lr | test acc at step 0 / 20 / 40 | train reward, last 20 steps | actor update s | peak GPU MiB |
|---|---|---|---|---|---|
| AdamW | 1e-6 | 0.451 / 0.506 / 0.506 | 0.566 | 28.6 | 20824 |
| AdamW | **3e-6** | 0.457 / 0.517 / 0.528 | **0.639** | 26.5 | 21106 |
| AdamW | 1e-5 | 0.472 / 0.431 / 0.386 | 0.438 | 23.5 | 22860 |
| Muon | 3e-6 | 0.456 / 0.490 / 0.528 | 0.587 | 28.9 | 18113 |
| Muon | **1e-5** | 0.455 / 0.523 / 0.513 | **0.615** | 25.7 | 19670 |
| Muon | 3e-5 | 0.460 / 0.423 / 0.307 | 0.415 | 25.4 | 20365 |

Bold rates are the ones the rule under [Design](#design) picks.

### At the chosen rates, over seeds

| optimizer | lr | seeds | test acc at step 20 | test acc at step 40 | train reward, last 20 steps |
|---|---|---|---|---|---|
| AdamW | 3e-6 | 3 | 0.518 ± 0.004 | 0.541 ± 0.011 | 0.646 ± 0.007 |
| Muon | 1e-5 | 2 | 0.528 ± 0.007 | 0.510 ± 0.004 | 0.614 ± 0.001 |

± is the standard deviation over seeds. Muon's third seed was not run (time ran out).

### What this shows

- **Muon did not reach a higher reward.** AdamW ended ahead, 0.541 against 0.510, and every AdamW seed was above
  every Muon seed. With three seeds against two this is weak evidence, not a settled result.
- **Nor did it get there in fewer steps.** Mean train reward was 0.495 (AdamW) against 0.486 (Muon) over steps 1 to
  10, and 0.597 against 0.585 over steps 11 to 20. At step 20 test accuracy was within noise.
- **The gap depends on Muon's rate.** At 3e-6 its one seed reached 0.528 on the test set, above both seeds at 1e-5.
  The rule picked 1e-5 by train reward, and rates between the two were not tried.
- **Muon works at a higher rate than AdamW** (seed 1). At 1e-5 AdamW ended below the untrained model and Muon did
  not. Muon broke too, at 3e-5.
- **A comparison at one shared rate would mislead.** At 1e-5 alone, Muon looks far better (0.513 against 0.386).
- **Muon used less GPU memory** at both shared rates: a peak of 18.1 and 19.7 GB against 21.1 and 22.9 GB (the whole
  card, vLLM included). At 1e-5 the actor had 7.8 GB allocated against 9.1 GB. Muon keeps one momentum buffer for
  each hidden matrix where AdamW keeps two.
- **AdamW at 1e-5 had an entropy spike**: 0.52 to 1.00 nats in the first three steps, then a fall to 0.16. Muon at
  the same rate only fell. The embeddings are on AdamW in both arms, so AdamW updating them is not enough to cause it.

## One GPU needs a small verl patch

At the pinned commits, verl's VeOmni engine cannot start in one process
([verl#9723](https://github.com/verl-project/verl/issues/9723)). The engine always asks VeOmni for
FSDP2; VeOmni's FSDP2 config requires `init_device=meta`, and with one process it applies no wrapper and
rejects `meta`. [`veomni_single_gpu.patch`](veomni_single_gpu.patch) switches that one case to `ddp`. The
rule comes from the open pull request [verl#8307](https://github.com/verl-project/verl/pull/8307).

```bash
git apply recipe/muon_grpo/veomni_single_gpu.patch    # from the verl root
```

The script keeps vLLM resident (`enable_sleep_mode=False`, `free_cache_engine=False`, 20% of the GPU): on WSL2,
vLLM's sleep mode failed at start-up with a CUDA error in its cuMem allocator, with 22 GiB free.

On WSL2 also `git apply recipe/muon_grpo/wsl2_expandable_segments.patch`: verl turns expandable segments on
after each weight sync, and on the test PC that made the next allocation fail with `CUDA driver error`.

Two more things WSL2 needed: the script sets `NCCL_CUMEM_ENABLE=0` (NCCL failed with CUDA error 999 otherwise),
and Ubuntu needs a C compiler and Python headers for vLLM (`apt-get install build-essential python3-dev`).

With it, the launch script also sets `init_device=cuda`, `attn_implementation=sdpa` and
`use_fused_kernels=False`, and leaves `mixed_precision` on: weights are float32 and verl runs the forward pass
under bfloat16 autocast. Turning mixed precision off, as VeOmni's error message suggests, gives bfloat16 weights,
where steps near 1e-6 mostly round away. `flash_attention_2` and the fused kernels were not tried. Both arms use
these settings.

Earlier work: [verl#7120](https://github.com/verl-project/verl/pull/7120) added Muon to the Megatron backend and
ran two 30-step GSM8K comparisons on Qwen3-30B-A3B. Reward was level within run-to-run spread.

## Required `verl` version

See [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt).

## Run

From the root of a verl checkout with this folder at `recipe/muon_grpo`, on Linux with `uv`:

```bash
UV="uv run --frozen --all-packages --extra vllm --extra veomni --extra math"
$UV python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k
$UV hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir ~/models/Qwen2.5-0.5B-Instruct

# smoke run first: does it start, fit in memory and write metrics?
OPTIMIZER=muon STEPS=3 OUT_DIR=$PWD/runs/smoke_muon bash recipe/muon_grpo/run_muon_grpo.sh

bash recipe/muon_grpo/sweep.sh lr                      # 1e-5, 3e-6 and 3e-5 for each optimizer
OPTIMIZER=adamw LR=1e-6 bash recipe/muon_grpo/run_muon_grpo.sh   # AdamW's best was at 3e-6: look below it
bash recipe/muon_grpo/sweep.sh seeds 3e-6 1e-5         # 2 more seeds at the chosen AdamW and Muon rates
$UV python3 recipe/muon_grpo/compare.py runs/muon_grpo --plot runs/muon_grpo/curves.png
```

The rates in the `seeds` line are the ones picked above. The table leaves out AdamW at 3e-5 (1e-5 was already too
high) and Muon at 1e-6.

## Design

**Held fixed:** model, data, seeds, batch sizes, rollout settings, weight decay, step count. Mini-batches of 64
prompts, so 2 optimizer steps per training step; no warmup, no KL loss, no entropy bonus.

**Scoring.** A sample scores 1 when the last number in the answer equals the ground truth ([`reward.py`](reward.py)).
verl's default for GSM8K requires `#### 42`, which this model rarely writes: at step 0 it scored 1 of 1319 test
questions although sampled answers were correct.

**Memory.** `ppo_max_token_len_per_gpu=2048`, entropy in chunks of 256 rows, vLLM at 20% of the GPU. With
verl's default of 16384 tokens the actor peaked at 35 GB allocated on a 24 GB GPU, spilled into system memory,
and a step took 186 s. 4096 tokens also filled the card.

**What the Muon arm changes:** VeOmni puts the 2D hidden matrices on Muon and keeps embeddings, norms and biases
on AdamW.

**Weight decay.** verl passes no `muon_kwargs` to VeOmni by default, and VeOmni then gives the Muon-routed weights
weight decay 0.0 while the AdamW side gets `optim.weight_decay` (0.01). The launch script passes 0.01 to both.
`test_muon_grpo_on_cpu.py` builds both optimizers on a tiny model and checks this.

**Learning rate.** By default Muon inherits `optim.lr` and VeOmni rescales its step to be comparable with AdamW's
(`match_rms_adamw`). The match is approximate: with noise gradients on a tiny model the Muon step was 0.77 times
the AdamW step at the same `lr`. So each optimizer gets its own sweep.

**Choosing the learning rate.** For each optimizer, the rate whose seed-1 run has the highest mean training reward
over its last 20 steps. Validation uses the GSM8K test split, so it is not used to choose.

**Reading the result.** Three seeds per arm is few. A difference smaller than the spread between seeds counts as no
difference.

## Limits

One small model, one dataset, 40 steps, one machine under WSL2, two or three seeds. The rate was picked on seed 1,
which is also one of the seeds averaged. Rates are a factor of 3 apart, so
the best rate is only known that coarsely. Nothing here says how the optimizers compare at large scale or over long
runs.

## Files

| file | purpose |
|---|---|
| `run_muon_grpo.sh` | one run; `OPTIMIZER`, `LR`, `SEED`, `STEPS`, `WEIGHT_DECAY`, `OUT_DIR` |
| `sweep.sh` | the runs above, one after another, skipping finished ones |
| `reward.py` | the scorer |
| `compare.py` | results table and curves from each run's `metrics.jsonl` and `gpu.csv` |
| `veomni_single_gpu.patch` | lets verl's VeOmni engine start on one GPU |
| `wsl2_expandable_segments.patch` | WSL2 only: keeps PyTorch's expandable segments off |
| `test_muon_grpo_on_cpu.py` | CPU checks of the launch settings and the table |
