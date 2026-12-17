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

"""Check trainable row chunks without a quantizer or a model dependency."""

import pytest
import torch
import torch.distributed as dist
from fp4_sft.embedding import ChunkedEmbedding
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


def _worker(rank, directory, dtype):
    dist.init_process_group("gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2)
    try:
        torch.set_num_threads(1)
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(74)
        base = nn.Embedding(21, 8, padding_idx=5)
        chunked = ChunkedEmbedding(base, max_chunk_bytes=5 * 8 * 4)
        chunked.shard_children(
            mesh=mesh,
            mp_policy=MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32),
        )
        fully_shard(chunked, mesh=mesh)
        ref_opt = torch.optim.AdamW(base.parameters(), lr=2e-3, foreach=False)
        opt = torch.optim.AdamW(chunked.parameters(), lr=2e-3, foreach=False)
        # One rank has no rows in the last shard. Both ranks must enter
        # the same collectives even when they never read a given chunk.
        # Observe output gradients and each sharded parameter's accumulation
        # separately. Dense parity alone misses delayed end-of-backward reductions.
        events = []
        for i, child in enumerate(chunked.chunks):

            def watch_output(_module, _args, output, i=i):
                if output.requires_grad:
                    output.register_hook(lambda _grad: events.append(("start", i)))

            child.register_forward_hook(watch_output)
            child.weight.register_post_accumulate_grad_hook(lambda _, i=i: events.append(("reduced", i)))
        for step in range(2):
            ref_opt.zero_grad(set_to_none=True)
            opt.zero_grad(set_to_none=True)
            for micro in range(2):
                cases = ([0, 5, 4, 4, 9], [20, 10, 13, 20, 18])
                ids = torch.tensor(cases[(rank + step + micro) % 2])
                expected, actual = base(ids).to(dtype), chunked(ids)
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                grad = torch.arange(40, dtype=torch.float32).reshape(5, 8) + rank + 2 * micro
                expected.backward(grad.to(dtype))
                events.clear()
                actual.backward(grad.to(dtype))
                assert len(events) == 2 * len(chunked.chunks)
                assert set(events[::2]) == {("start", i) for i in range(len(chunked.chunks))}
                assert events[1::2] == [("reduced", i) for _, i in events[::2]]
            dist.all_reduce(base.weight.grad)
            base.weight.grad.div_(2)
            full_grad = torch.cat([p.weight.grad.full_tensor() for p in chunked.chunks])
            torch.testing.assert_close(full_grad, base.weight.grad, rtol=0, atol=0)
            ref_opt.step()
            opt.step()
            full_weight = torch.cat([p.weight.full_tensor() for p in chunked.chunks])
            torch.testing.assert_close(full_weight, base.weight, rtol=0, atol=0)
            for name in ("exp_avg", "exp_avg_sq"):
                moments = torch.cat([opt.state[p.weight][name].full_tensor() for p in chunked.chunks])
                torch.testing.assert_close(moments, ref_opt.state[base.weight][name], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_two_ranks_match_dense_embedding_and_adamw(tmp_path, dtype):
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path), dtype), nprocs=2, join=True)


@pytest.mark.parametrize("indices", [[], [[], []], 2, [[1, 7, 3], [2, 3, 1]]])
def test_shapes_repeats_and_padding(indices):
    table = nn.Embedding(8, 4, padding_idx=3)
    model = ChunkedEmbedding(table, max_chunk_bytes=48)
    ids = torch.tensor(indices, dtype=torch.int32)
    y = model(ids)
    ref = table(ids)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    y.sum().backward()
    ref.sum().backward()
    torch.testing.assert_close(
        torch.cat([m.weight.grad for m in model.chunks]),
        table.weight.grad,
        rtol=0,
        atol=0,
    )
    with torch.no_grad():
        assert torch.equal(model(ids), ref)


def test_unsupported_modes_and_invalid_ids():
    with pytest.raises(ValueError, match="at least one row"):
        ChunkedEmbedding(nn.Embedding(8, 4), 15)
    with pytest.raises(ValueError, match="dense"):
        ChunkedEmbedding(nn.Embedding(8, 4, sparse=True), 32)
    with pytest.raises(ValueError, match="trainable"):
        ChunkedEmbedding(nn.Embedding(8, 4).requires_grad_(False), 32)
    model = ChunkedEmbedding(nn.Embedding(8, 4), 32)
    with pytest.raises(IndexError):
        model(torch.tensor([-1]))
    with pytest.raises(IndexError):
        model(torch.tensor([8]))
    with pytest.raises(TypeError):
        model(torch.tensor([2.0]))


def test_meta_construction_preserves_shapes():
    model = ChunkedEmbedding(nn.Embedding(7, 4, device="meta"), 48)
    assert all(p.is_meta for p in model.parameters())
    assert [p.shape for p in model.parameters()] == [(3, 4), (3, 4), (1, 4)]


def test_load_arbitrarily_named_table_and_reject_wrong_layout(tmp_path):
    from fp4_sft.checkpoint import load_cpu_shards
    from safetensors.torch import save_file

    def make():
        model = nn.Module()
        model.lookup = ChunkedEmbedding(nn.Embedding(5, 4, device="meta"), 2 * 4 * 4)
        return model

    table = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    dest = tmp_path / "model.safetensors"
    save_file({"lookup.weight": table}, dest)
    model = make()
    load_cpu_shards(model, tmp_path, buffer_device="cpu")
    torch.testing.assert_close(model.lookup(torch.arange(5)), table, rtol=0, atol=0)
    save_file({"lookup.weight": torch.cat((table, table))}, dest)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_cpu_shards(make(), tmp_path, buffer_device="cpu")
    save_file({"lookup.shard_0.weight": table[:3], "lookup.shard_2.weight": table[3:]}, dest)
    with pytest.raises(ValueError, match="Non-contiguous"):
        load_cpu_shards(make(), tmp_path, buffer_device="cpu")
