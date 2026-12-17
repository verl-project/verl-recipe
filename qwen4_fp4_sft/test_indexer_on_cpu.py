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

"""Protect the distinction between a discrete indexer and a broken SFT gradient path."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import train


@pytest.mark.parametrize(
    "name",
    [
        "model.layers.1.self_attn.q_layernorm.weight",
        "model.layers.1.self_attn.indexer.index_qk_proj.bias",
        "model.layers.1.self_attn.indexer.other.weight",
        "model.layers.1.mlp.indexer.k_layernorm.weight",
        "model.layers.1.self_attn.indexer.k_layernorm.weight.extra",
    ],
)
def test_unrelated_parameters_never_match_indexer(name):
    assert not train._is_indexer(name)


def test_discrete_indexer_checkpoint_preserves_only_existing_moments(tmp_path):
    """Use one local rank to inspect individual gradient and checkpoint entries."""
    train._tiny_source(tmp_path)
    args = SimpleNamespace(
        model_dir=tmp_path,
        lr=1e-4,
        cpu_offload=False,
        expert_fp4=True,
        dense_fp8=True,
        embedding_chunk_bytes=256,
        microbatches=1,
    )
    device = torch.device("cpu")
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        model, optimizer = train._build(args, device)
        records = iter([(torch.tensor([1, 5, 7, 9, 11, 3, 4, 2]), 3)])
        train._step(args, model, optimizer, records, device, step=1, check=False)
        params = dict(model.named_parameters())
        expected = {
            f"model.layers.1.self_attn.indexer.{part}.weight"
            for part in ("index_qk_proj", "q_layernorm", "k_layernorm")
        }
        assert {name for name in params if train._is_indexer(name)} == expected
        assert {name for name, p in params.items() if p.grad is None} == expected
        assert all(not optimizer.state.get(params[name]) for name in expected)

        # Simulate an auxiliary loss reaching just one indexer tensor. A restore
        # must preserve those real moments without inventing any for its peers.
        optimizer.zero_grad(set_to_none=True)
        connected = params["model.layers.1.self_attn.indexer.index_qk_proj.weight"]
        connected.grad = torch.ones_like(connected)
        optimizer.step()
        path = tmp_path / "restart"
        train._checkpoint(path, model, optimizer, args, step=2)
        restored, restored_optimizer = train._build(args, device)
        assert train._checkpoint(path, restored, restored_optimizer, args) == 2
        torch.testing.assert_close(
            train._snapshot(restored, restored_optimizer), train._snapshot(model, optimizer), rtol=0, atol=0
        )
    finally:
        dist.destroy_process_group()
