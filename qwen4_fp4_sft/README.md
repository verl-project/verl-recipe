# Qwen4 MoE text SFT with packed FP4 experts

Train a Qwen4 MoE text decoder with FSDP2, the verl SFT loss and an optional FP8 policy for attention and shared experts. The recipe includes a two-process CPU check with a randomly initialized model. It needs no changes to the core verl engine.

## Required `verl` version

Use [the tested revision](REQUIRED_VERL.txt) in a fresh Python 3.12 environment. Qwen4 requires Transformers 5.26.0, outside the declared range of this verl revision. The recipe installs a limited set of dependencies first and then the pinned verl package without dependency resolution. Use this environment only for this text recipe. Other verl features can require additional packages.

Run from this directory.

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps 'verl@git+https://github.com/verl-project/verl.git@35065c5b1ecb5278f967ea33c8e4a4b99ec63ea3'
.venv/bin/python train.py
```

The check writes a tiny local Hugging Face model with linear and indexed attention. Two Gloo ranks read their shards, save after one AdamW step and finish a second step. Fresh processes restore the checkpoint and repeat the second step. A successful run prints `"restart_match": true` after comparing the loss, master parameters, optimizer moments and step counts. Temporary test files are removed on exit.

Run the tests with `.venv/bin/python -m pytest -q -rs`. The CPU tests compare the verl loss and gradients to prompt-masked cross-entropy across unequal completion lengths. Grouped multiplication uses a CPU reference. CUDA checks skip without suitable hardware.

## Local model and data

Use a trusted, unquantized HF checkpoint with safetensors and untied embeddings. For a multimodal checkpoint, only the text decoder is loaded. Supply pretokenized JSONL in training order. Each line holds one complete sequence, including any chat markers and EOS. For example, if two tokens form the prompt, the remaining three tokens are targets.

```json
{"input_ids":[1,7,3,9,2],"prompt_length":2}
```

Set the model and data paths to local inputs. Each optimizer step consumes `world_size × microbatches` consecutive records. The following example needs eight records across two steps. All ranks must see the same files. Omitting `--data` selects synthetic tokens for testing.

```bash
.venv/bin/torchrun --master-port=29500 --nproc-per-node=2 train.py \
  --model-dir ./model --data ./train.jsonl --microbatches 2 --steps 1 --save ./step1
.venv/bin/torchrun --master-port=29500 --nproc-per-node=2 train.py \
  --model-dir ./model --data ./train.jsonl --microbatches 2 --steps 2 --resume ./step1 --save ./step2
```

The default device is CPU. For an experimental CUDA run, add `--device cuda` to both commands on a host with a matching CUDA PyTorch build, Triton, NCCL and BF16 support. The optional `--cpu-offload` keeps FP32 master shards and optimizer state in host memory. Select a new output directory for each save. The checkpoint is a PyTorch distributed training checkpoint. Resume with the same source, data order, world size, microbatches, embedding budget and precision settings. The step count is the target total.

## Precision and trainability

- Expert gate/up and down weights, expert inputs and gated intermediate activations use E2M1 pairs with 16-value E4M3-scaled blocks and an FP32 scale per expert matrix or activation row. Autograd saves packed operands and recomputes intermediate activations. Backward uses straight-through gradients. Router scores stay outside FP4.
- Selected attention and shared expert linear layers use optional FP8. Matrix multiplies use BF16. Use `--no-expert-fp4` or `--no-dense-fp8` independently. Disable both for a BF16 reference with the same table layout.
- All text parameters are trainable and passed to AdamW. Master parameters, gradients and moments use FP32. A discrete top-k indexer can receive no gradient from the text objective. The script reports the affected query/key projection and normalization weights. They stay unchanged without an auxiliary objective.
- Each rank reads its own safetensors rows into local CPU shards. The loader supports numbered n-gram parts and split or fused expert weights. Per-layer embedding tables use row chunks, with a default FP32 weight budget of 256 MiB per chunk. Each rank visits every chunk. The budget excludes host shards, collective buffers, activations and decoded expert workspaces. Decoder layers containing partitioned tables skip activation replay.

## Validation limits

The recipe has been exercised on small synthetic inputs using CPU/Gloo. CUDA packing, NCCL, CPU offload with CUDA and full-size training still need validation. No throughput, convergence, serving-format parity or GPU peak-memory claim is made. The recipe uses one sequence per microbatch on a 1D mesh and has no expert parallelism, rollout or quantized inference export.

Related discussions cover [trainable embeddings](https://github.com/verl-project/verl/issues/9328) and [packed expert operands](https://github.com/ByteDance-Seed/VeOmni/issues/1360#issuecomment-7800112613).
