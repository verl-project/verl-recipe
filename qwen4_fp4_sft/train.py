# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Full-parameter Qwen4-MoE text SFT. Run without a model for a two-rank CPU restart check.

For training, use torchrun with --model-dir pointing to local HF safetensors.
Each JSONL record has input_ids and prompt_length. Include any special tokens
in input_ids. One rank consumes one complete record per microbatch, in order.
"""

import argparse
import json
import os
import re
import tempfile
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from accelerate import init_empty_weights
from fp4_sft.checkpoint import load_cpu_shards
from fp4_sft.embedding import ChunkedEmbedding
from fp4_sft.qwen4 import prepare_model
from loss import sft_loss
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig


def _tiny_source(directory):
    config = Qwen4MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=3,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "indexed_attention"],
        indexer_budget=8,
        indexer_compress_ratio=2,
        indexer_head_dim=16,
        indexer_n_heads=1,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        ngram_size=2,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=2,
        eos_token_id=2,
    )
    torch.manual_seed(6)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.save_pretrained(directory, max_shard_size="64KB")


def _build(args, device):
    source = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    config = source.get_text_config()
    if not isinstance(config, Qwen4MoeTextConfig) or config.tie_word_embeddings:
        raise ValueError("Expected a Qwen4 MoE text model with untied input and output embeddings")
    if any(getattr(c, "quantization_config", None) for c in (source, config)):
        raise ValueError("Start from unquantized floating-point weights")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    # The adapter leaves PLE layers outside activation replay.
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    counts = prepare_model(model, args.embedding_chunk_bytes, expert_fp4=args.expert_fp4, dense_fp8=args.dense_fp8)
    options = {
        "mesh": init_device_mesh(device.type, (dist.get_world_size(),)),
        "mp_policy": MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
    }
    if args.cpu_offload:
        options["offload_policy"] = CPUOffloadPolicy(pin_memory=False)
    for table in [m for m in model.modules() if isinstance(m, ChunkedEmbedding)]:
        table.shard_children(**options)
    for layer in model.model.layers:
        fully_shard(layer, **options)
    fully_shard(model, **options)
    load_cpu_shards(model, args.model_dir, buffer_device=device)
    if device.type == "cuda" and not args.cpu_offload:
        model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0, foreach=False)
    if dist.get_rank() == 0:
        print(json.dumps({"modules": counts, "world_size": dist.get_world_size()}), flush=True)
    return model, optimizer


def _records(args, start, vocab_size):
    rank, world = dist.get_rank(), dist.get_world_size()
    first = start * args.microbatches
    stop = args.steps * args.microbatches
    if args.data is None:
        for index in range(first, stop):
            gen = torch.Generator().manual_seed(index * world + rank)
            ids = torch.randint(0, vocab_size, (7 + index % 2 + rank % 2,), generator=gen)
            yield ids, 3
        return
    with args.data.open(encoding="utf-8") as stream:
        # Skip complete optimizer steps on resume. All ranks require a full
        # group so a short final batch cannot leave a peer in a collective.
        lines = islice(stream, first * world, stop * world)
        for index in range(first, stop):
            group = list(islice(lines, world))
            if len(group) != world:
                raise ValueError("Not enough JSONL records for the requested number of steps")
            row = json.loads(group[rank])
            ids, prompt = row["input_ids"], row["prompt_length"]
            if (
                not isinstance(ids, list)
                or type(prompt) is not int
                or not 1 <= prompt < len(ids)
                or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
            ):
                raise ValueError(f"Invalid token IDs or prompt length at record {index * world + rank + 1}")
            yield torch.tensor(ids), prompt


def _is_indexer(name):
    # Qwen4's discrete top-k selection has no differentiable path from the SFT loss.
    return (
        re.fullmatch(r"model\.layers\.\d+\.self_attn\.indexer\.(index_qk_proj|q_layernorm|k_layernorm)\.weight", name)
        is not None
    )


def _step(args, model, optimizer, records, device, step, check):
    batch = [next(records) for _ in range(args.microbatches)]
    tokens = torch.tensor(sum(len(ids) - prompt for ids, prompt in batch), device=device)
    dist.all_reduce(tokens)
    torch.manual_seed(step * dist.get_world_size() + dist.get_rank())
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for ids, prompt in batch:
        ids = ids.to(device)
        positions = torch.arange(prompt - 1, len(ids) - 1, device=device)
        logits = model(input_ids=ids[None], logits_to_keep=positions, use_cache=False).logits
        loss = sft_loss(logits[0], ids[prompt:], tokens)
        loss.backward()
        total += loss.detach()
        del loss, logits
    dist.all_reduce(total)
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite loss")
    no_grad = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.dtype != torch.float32:
            raise RuntimeError(f"Expected trainable FP32 master for {name}")
        if p.grad is None and _is_indexer(name):
            no_grad.append(name)
        elif p.grad is None or p.grad.dtype != torch.float32:
            raise RuntimeError(f"Expected FP32 gradient for {name}")
    if no_grad and dist.get_rank() == 0 and step == 1:
        print(json.dumps({"parameters_without_gradient": no_grad}), flush=True)
    if check:
        before = {name: p.detach().to_local().clone() for name, p in model.named_parameters()}
    optimizer.step()
    metrics = {"step": step, "loss": total.item() / dist.get_world_size(), "supervised_tokens": tokens.item()}
    if check:
        # Only the tiny check keeps a copy of local shards to verify updates.
        groups = ("ngram_embedding", "experts.gate_up_proj", "mlp.gate.weight", "lm_head")
        changed = torch.zeros(len(groups), dtype=torch.long)
        for name, p in model.named_parameters():
            for i, key in enumerate(groups):
                if key in name:
                    changed[i] += (before[name] != p.detach().to_local()).sum()
        dist.all_reduce(changed)
        if (changed == 0).any():
            raise RuntimeError("Missing updates in the tiny Qwen4 check")
        metrics["changed_values"] = dict(zip(groups, changed.tolist(), strict=True))
    return metrics


def _checkpoint(path, model, optimizer, args, step=None):
    weights, moments = get_state_dict(model, optimizer)
    layout = [dist.get_world_size(), args.microbatches, args.embedding_chunk_bytes, args.expert_fp4, args.dense_fp8]
    state = {"model": weights, "optimizer": moments, "progress": torch.tensor([step or 0, *layout])}
    if step is not None:
        dcp.save(state, checkpoint_id=path)
        return
    # DCP's optimizer template eagerly creates moments for every trainable
    # parameter. Restore an empty state for disconnected indexers only.
    reader = dcp.FileSystemReader(path)
    keys = reader.read_metadata().state_dict_metadata
    for name in moments["state"]:
        if _is_indexer(name) and f"optimizer.state.{name}.step" not in keys:
            moments["state"][name] = {}
    dcp.load(state, storage_reader=reader)
    step, *saved = state["progress"].tolist()
    if saved != layout:
        raise ValueError("Resume requires the original world size, microbatch count, embedding layout and precision")
    set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=moments)
    return step


def _snapshot(model, optimizer):
    result = {}
    for name, p in model.named_parameters():
        state = optimizer.state.get(p, {})
        fields = {"master": p}
        if state or not _is_indexer(name):
            fields.update(exp_avg=state["exp_avg"], exp_avg_sq=state["exp_avg_sq"])
            result[f"{name}/step"] = state["step"]
        for key, tensor in fields.items():
            value = tensor.detach().to_local()
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise RuntimeError(f"Invalid {key} for {name}")
            result[f"{name}/{key}"] = value
    return result


def _train(args, device, check=False):
    model, optimizer = _build(args, device)
    start = _checkpoint(args.resume, model, optimizer, args) if args.resume else 0
    if start >= args.steps:
        raise ValueError("--steps must exceed the saved optimizer step")
    records = _records(args, start, model.config.vocab_size)
    for step in range(start + 1, args.steps + 1):
        metrics = _step(args, model, optimizer, records, device, step, check)
        if dist.get_rank() == 0:
            print(json.dumps(metrics), flush=True)
        if args.save and step == (1 if check else args.steps):
            _checkpoint(args.save, model, optimizer, args, step)
    if check:
        expected = args.model_dir / f"reference-{dist.get_rank()}.pt"
        actual = {"metrics": metrics, "state": _snapshot(model, optimizer)}
        if args.resume:
            torch.testing.assert_close(actual, torch.load(expected, weights_only=True), atol=0, rtol=0)
            dist.barrier()
            if dist.get_rank() == 0:
                print(json.dumps({"restart_match": True}), flush=True)
        else:
            torch.save(actual, expected)


def _worker(rank, args):
    torch.set_num_threads(1)
    rendezvous = args.model_dir / ("restart" if args.resume else "initial")
    dist.init_process_group("gloo", init_method=rendezvous.as_uri(), rank=rank, world_size=2)
    try:
        _train(args, torch.device("cpu"), check=True)
    finally:
        dist.destroy_process_group()


def main():
    # Transformers 5.26 from_config forwards use_kernels to the model constructor.
    # Disable automatic Hub downloads for the local recipe via its environment switch.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local Qwen4 MoE HF model. Omit for the CPU check.")
    parser.add_argument("--data", type=Path, help="Pretokenized JSONL. Omit for synthetic IDs.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-offload", action="store_true", help="Keep FP32 shards and AdamW state on CPU with CUDA.")
    parser.add_argument("--steps", type=int, default=2, help="Total optimizer steps including any resumed steps.")
    parser.add_argument("--microbatches", type=int, default=2, help="Sequences per rank per optimizer step.")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--embedding-chunk-bytes", type=int)
    parser.add_argument("--expert-fp4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dense-fp8", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save", type=Path, help="New directory for the final DCP checkpoint.")
    parser.add_argument("--resume", type=Path, help="Trusted DCP checkpoint from this recipe.")
    args = parser.parse_args()
    if min(args.microbatches, args.steps) < 1 or not args.lr > 0:
        parser.error("Steps, microbatches and learning rate must be positive")
    if args.cpu_offload and args.device != "cuda":
        parser.error("--cpu-offload requires --device cuda")
    if args.embedding_chunk_bytes is None:
        args.embedding_chunk_bytes = 256 if args.model_dir is None else 256 * 1024**2
    if args.model_dir is None:
        if args.data or args.save or args.resume or args.steps != 2 or args.device != "cpu" or "RANK" in os.environ:
            parser.error("Use python train.py for the two-step CPU check, or specify --model-dir with torchrun")
        with tempfile.TemporaryDirectory() as directory:
            args.model_dir = Path(directory).resolve()
            _tiny_source(args.model_dir)
            args.save = args.model_dir / "step_one"
            torch.multiprocessing.spawn(_worker, args=(args,), nprocs=2)
            args.resume, args.save = args.save, None
            torch.multiprocessing.spawn(_worker, args=(args,), nprocs=2)
        return
    if args.save and args.save.exists():
        parser.error("Choose a new --save directory")
    if args.device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    try:
        _train(args, torch.device(args.device))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
