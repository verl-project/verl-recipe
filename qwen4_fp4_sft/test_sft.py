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

"""Verify the CPU reference, mixed precision update, and FSDP2 restart."""

from pathlib import Path

import pytest
import torch
from fp4_sft import checkpoint
from fp4_sft import packed as qat
from fp4_sft.audit import finish_update_audit, sample_master_updates
from fp4_sft.embedding import ChunkedEmbedding
from fp4_sft.qwen4 import prepare_model
from torch import nn
from torch.nn import functional as F


def qdq(x, bits=4, per_token=False):
    q = qat.unpack_operand(qat.pack_operand(x, bits, per_token=per_token))
    # Exact QDQ forward and identity gradient, reference graph for STE.
    return q + (x.to(torch.bfloat16) - x.to(torch.bfloat16).detach())


@pytest.mark.parametrize("per_token", [True, False])
def test_fp4_scale_underflow_uses_zero_bytes(per_token):
    x = torch.ones(2, 32)
    x[:, 16:] = -1e-7
    packed = qat.pack_operand(x, per_token=per_token)
    assert torch.count_nonzero(packed.scales[:, 1]) == 0
    assert torch.count_nonzero(packed.data[:, 8:]) == 0
    assert torch.count_nonzero(qat.unpack_operand(packed)[:, 16:]) == 0


def test_fp4_codebook_and_rounding_ties():
    x = torch.tensor([[0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.75, -0.0]])
    assert qat._fp4_codes(x).tolist() == [[0, 0, 2, 2, 4, 4, 6, 6, 7, 10, 8]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA codec parity needs an NVIDIA GPU")
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_token", [True, False])
def test_cuda_codec_matches_eager_bytes(bits, per_token):
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(97, 256, generator=generator).to(torch.bfloat16)[:, :128]
    x[0].zero_()
    x[0, 0] = -0.0
    x[1].mul_(1e-8)
    x = x.to("cuda")
    expected = qat._pack_operand_eager(x, bits, per_token)
    actual = qat.pack_operand(x, bits, per_token=per_token)
    for tensor, reference in zip(actual.tensors(), expected.tensors(), strict=True):
        torch.testing.assert_close(tensor, reference, rtol=0, atol=0)
    torch.testing.assert_close(qat.unpack_operand(actual), qat._unpack_operand_eager(expected), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("per_token", [True, False])
def test_packing_padding_zero_rows_and_storage(bits, per_token):
    torch.manual_seed(1)
    x = torch.randn(23, 131, dtype=torch.bfloat16)
    x[0] = 0
    p = qat.pack_operand(x, bits, per_token=per_token, row_chunk=7)
    out = qat.unpack_operand(p, row_chunk=5)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.count_nonzero(out[0]) == 0
    relative_rmse = ((out.float() - x.float()).square().mean() / x.float().square().mean()).sqrt()
    assert relative_rmse < (0.15 if bits == 4 else 0.05)
    if bits == 4:
        assert sum(t.numel() * t.element_size() for t in p.tensors()) < x.numel()
    empty = qat.pack_operand(x[:0], bits, per_token=per_token)
    assert qat.unpack_operand(empty).shape == (0, 131)


@pytest.mark.parametrize("bits", [4, 8])
def test_linear_forward_gradients_and_packed_saved_tensors(bits):
    torch.manual_seed(2)
    x = torch.randn(2, 3, 32, requires_grad=True)
    w = torch.randn(16, 32, requires_grad=True)
    b = torch.randn(16, requires_grad=True)
    saved = []

    def save(t):
        saved.append(t)
        return t

    with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
        actual = qat.packed_linear(x, w, b, bits)
    assert any(t.dtype == torch.uint8 for t in saved)
    assert not any(t.shape == w.shape and t.dtype in (torch.float32, torch.bfloat16) for t in saved)
    reference = F.linear(qdq(x.reshape(-1, 32), bits, True), qdq(w, bits), b.to(torch.bfloat16)).reshape(2, 3, 16)
    torch.testing.assert_close(actual, reference)
    dy = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, (x, w, b), dy)
    gr = torch.autograd.grad(reference, (x, w, b), dy)
    for a, r in zip(ga, gr, strict=True):
        torch.testing.assert_close(a, r, atol=0.04, rtol=0.02)


class Qwen4MoeTextExperts(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(3, 32, 16, device=device) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(3, 16, 16, device=device) * 0.1)
        self.act_fn = nn.SiLU()

    def forward(self, x, ids, routing):
        out = torch.zeros_like(x, dtype=torch.bfloat16)
        for expert in range(3):
            token, slot = torch.where(ids == expert)
            gate, up = F.linear(qdq(x[token], per_token=True), qdq(self.gate_up_proj[expert])).chunk(2, -1)
            h = F.silu(gate) * up
            y = F.linear(qdq(h, per_token=True), qdq(self.down_proj[expert]))
            out = out.index_add(0, token, (y * routing[token, slot, None]).to(out.dtype))
        return out


@pytest.mark.parametrize(
    "routes",
    [
        [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
        [[1, 1], [1, 0], [1, 1], [1, 1], [0, 1]],
    ],
    ids=["balanced", "uneven-and-repeated"],
)
def test_moe_forward_all_gradients_including_router_and_unhit_experts(routes):
    torch.manual_seed(3)
    model = Qwen4MoeTextExperts()
    x = torch.randn(5, 16, requires_grad=True)
    ids = torch.tensor(routes)
    routing = torch.rand(5, 2, requires_grad=True)
    reference = model(x, ids, routing)
    actual = qat._PackedExperts.apply(x, model.gate_up_proj, model.down_proj, ids, routing)
    torch.testing.assert_close(actual, reference)
    params = x, model.gate_up_proj, model.down_proj, routing
    dy = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, params, dy)
    gr = torch.autograd.grad(reference, params, dy)
    for a, r in zip(ga, gr, strict=True):
        torch.testing.assert_close(a, r, atol=0.003, rtol=0.03)
        assert torch.count_nonzero(a) > 0
    assert torch.count_nonzero(ga[1][2]) == 0
    assert torch.count_nonzero(ga[2][2]) == 0


@pytest.mark.parametrize("ids", [[[0, 3, 18], [8, 8, 1]], [[], []]], ids=["mixed", "empty"])
def test_chunked_embedding_matches_full_embedding_and_gradients(ids):
    torch.manual_seed(4)
    base = nn.Embedding(19, 16, padding_idx=3)
    chunks = ChunkedEmbedding(base, 5 * 16 * 4)
    ids = torch.tensor(ids, dtype=torch.long)
    reference, actual = base(ids), chunks(ids)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    dy = torch.randn_like(reference)
    reference.backward(dy)
    actual.backward(dy)
    assert all(shard.weight.grad is not None for shard in chunks.chunks)
    torch.testing.assert_close(
        torch.cat([s.weight.grad for s in chunks.chunks]),
        base.weight.grad,
        rtol=0,
        atol=0,
    )


class TinyBlock(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.ngram_embedding = nn.Embedding(19, 16, device=device)
        self.experts = Qwen4MoeTextExperts(device)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(16, 16, device=device)

    def forward(self, ids):
        from torch.utils.checkpoint import checkpoint as recompute

        return recompute(self.compute, self.ngram_embedding(ids), use_reentrant=False)

    def compute(self, x):
        routes = x.float().softmax(-1)[:, :2]
        experts = torch.tensor([[0, 1]], device=x.device).expand(x.shape[0], -1)
        x = self.experts(x, experts, routes)
        return self.self_attn.q_proj(x)


class TinyModel(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.block = TinyBlock(device)
        self.register_buffer("hash_constant", torch.tensor([7]), persistent=False)

    def forward(self, ids):
        return self.block(ids)


def _fsdp_worker(rank, world, directory):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{directory}/init", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

        def make_model():
            model = TinyModel("meta")
            prepare_model(model, 5 * 16 * 4)
            model.block.ngram_embedding.shard_children(mesh=mesh, mp_policy=policy)
            fully_shard(model.block, mesh=mesh, mp_policy=policy)
            fully_shard(model, mesh=mesh, mp_policy=policy)
            checkpoint.load_cpu_shards(model, directory, buffer_device="cpu")
            assert model.hash_constant.item() == 7
            return model

        model = make_model()
        source = TinyModel()
        # Check every materialized row, including the final partial chunk.
        original = torch.load(Path(directory) / "original.pt", weights_only=True)
        source.load_state_dict(original)
        prepare_model(source, 5 * 16 * 4)
        for (name, p), (expected_name, expected) in zip(
            model.named_parameters(), source.named_parameters(), strict=True
        ):
            assert name == expected_name and p.dtype == torch.float32
            torch.testing.assert_close(p.full_tensor(), expected)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
        # The ranks query different shards. Unhit shards still participate in FSDP.
        ids = torch.tensor([0, 3, 4, 8] if rank == 0 else [5, 8, 11, 18])
        before = model.block.experts.gate_up_proj.detach().to_local().clone()
        # Real two-microbatch gradient accumulation with synchronization.
        for _ in range(2):
            model(ids).float().square().mean().backward()
        assert all(p.grad is None or p.grad.dtype == torch.float32 for p in model.parameters())
        samples = sample_master_updates(model)
        optimizer.step()
        audit = finish_update_audit(samples, optimizer)
        assert audit["sampled_nonzero_gradients"] > 0
        assert audit["sampled_changed_values"] > 0
        optimizer.zero_grad()
        assert (model.block.experts.gate_up_proj.to_local() - before).abs().max() > 0
        for state in optimizer.state.values():
            assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32
        path = Path(directory) / f"resume{rank}.pt"
        torch.save({"model": model.state_dict(), "optim": optimizer.state_dict()}, path)
        resumed = make_model()
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-4, foreach=False)
        saved = torch.load(path, weights_only=False)
        resumed.load_state_dict(saved["model"])
        resumed_optimizer.load_state_dict(saved["optim"])
        # Same next step must produce identical master weights after resume.
        for current, opt in ((model, optimizer), (resumed, resumed_optimizer)):
            current(ids).float().square().mean().backward()
            opt.step()
        for left, right in zip(model.parameters(), resumed.parameters(), strict=True):
            torch.testing.assert_close(left.to_local(), right.to_local(), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_two_rank_cpu_fsdp_streaming_update_and_resume(tmp_path):
    from safetensors.torch import save_file

    torch.manual_seed(5)
    state = TinyModel().state_dict()
    torch.save(state, tmp_path / "original.pt")
    # Use HF-style PLE shards with boundaries different from training chunks.
    key = "block.ngram_embedding.weight"
    table = state.pop(key)
    for i, (start, end) in enumerate(((0, 7), (7, 19))):
        state[f"block.ngram_embedding.shard_{i}.weight"] = table[start:end].contiguous()
    save_file(state, tmp_path / "model.safetensors")
    torch.multiprocessing.spawn(_fsdp_worker, args=(2, str(tmp_path)), nprocs=2, join=True)


@pytest.mark.parametrize("expert_fp4,dense_fp8", [(False, False), (True, False), (False, True), (True, True)])
def test_real_qwen4_meta_construction_and_tiny_cpu_update(expert_fp4, dense_fp8):
    options = {"expert_fp4": expert_fp4, "dense_fp8": dense_fp8}
    pytest.importorskip("accelerate")
    pytest.importorskip("transformers.models.qwen4_moe")
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    config = Qwen4MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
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
        layer_types=["linear_attention"],
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        ngram_size=2,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        eos_token_id=2,
    )
    with init_empty_weights(include_buffers=False):
        meta = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    counts = prepare_model(meta, 1024, **options)
    assert counts["fp4_experts"] == int(expert_fp4) and counts["embedding_tables"] == 1
    assert (counts["fp8_linears"] > 0) == dense_fp8
    assert all(p.is_meta for p in meta.parameters())
    assert all(not b.is_meta for b in meta.buffers())

    torch.manual_seed(6)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    assert prepare_model(model, 1024, **options) == counts
    ple_layers = [m for m in model.modules() if isinstance(getattr(m, "ple", None), nn.Module)]
    assert ple_layers and all(not layer.gradient_checkpointing for layer in ple_layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
    tokens = torch.tensor([[1, 4, 5, 2]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(input_ids=tokens, labels=tokens, use_cache=False)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    targets = [(n, p) for n, p in model.named_parameters() if "ngram_embedding" in n or "experts.gate_up" in n]
    assert all(p.requires_grad for p in model.parameters())
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for _, p in targets)
    assert any(p.grad.count_nonzero() > 0 for n, p in targets if "ngram_embedding" in n)
    before = {n: p.detach().clone() for n, p in targets}
    optimizer.step()
    assert any(not torch.equal(p, before[n]) for n, p in targets if "ngram_embedding" in n)
    assert any(not torch.equal(p, before[n]) for n, p in targets if "experts.gate_up" in n)
