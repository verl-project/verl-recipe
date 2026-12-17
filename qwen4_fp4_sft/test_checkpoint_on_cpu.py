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

"""Check streaming from standard, split and multimodal safetensors checkpoints."""

import json

import pytest
import torch
from fp4_sft.checkpoint import SafeTensorRows, load_cpu_shards
from fp4_sft.embedding import ChunkedEmbedding
from fp4_sft.qwen4 import prepare_model
from safetensors.torch import save_file
from torch import nn


def test_qwen4_save_pretrained_roundtrip(tmp_path):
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
        split_ngram_parts=2,
    )
    reference = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    reference.save_pretrained(tmp_path, max_shard_size=8192)
    keys = SafeTensorRows(tmp_path).files
    assert any(k.endswith(".experts.0.gate_proj.weight") for k in keys)
    assert any(k.endswith(".ngram_embedding.shard_1.weight") for k in keys)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    for module in (reference, model):
        prepare_model(module, 5 * 8 * 4)
    load_cpu_shards(model, tmp_path, buffer_device="cpu")
    assert all(not b.is_meta for b in model.buffers())
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)


def test_multimodal_hub_snapshot(tmp_path):
    blobs, root = tmp_path / "blobs", tmp_path / "snapshots" / "revision"
    blobs.mkdir()
    root.mkdir(parents=True)
    table = torch.arange(20).reshape(5, 4).bfloat16()
    head = torch.ones(3, 4)
    parts = [
        {"model.language_model.lookup.shard_1.weight": table[2:], "model.visual.proj": torch.ones(1)},
        {"model.language_model.lookup.shard_0.weight": table[:2], "lm_head.weight": head},
    ]
    weights = {}
    for i, tensors in enumerate(parts):
        name = f"part-{i}.safetensors"
        save_file(tensors, blobs / str(i))
        (root / name).symlink_to(f"../../blobs/{i}")
        weights.update(dict.fromkeys(tensors, name))
    (blobs / "index").write_text(json.dumps({"weight_map": weights}))
    (root / "model.safetensors.index.json").symlink_to("../../blobs/index")

    model = nn.Module()
    model.model = nn.Module()
    model.model.lookup = ChunkedEmbedding(nn.Embedding(5, 4, device="meta"), 48)
    model.lm_head = nn.Linear(4, 3, bias=False, device="meta")
    load_cpu_shards(model, root, buffer_device="cpu")
    torch.testing.assert_close(model.model.lookup(torch.arange(5)), table.float(), rtol=0, atol=0)
    torch.testing.assert_close(model.lm_head.weight, head, rtol=0, atol=0)


def test_expert_row_offset_reads_only_local_matrices(tmp_path, monkeypatch):
    prefix = "model.layers.0.mlp.experts"
    weights = {
        f"{prefix}.{i}.{name}_proj.weight": torch.full((2, 2), 10.0 * i + j)
        for i in range(3)
        for j, name in enumerate(("gate", "up", "down"))
    }
    save_file(weights, tmp_path / "model.safetensors")
    reader = SafeTensorRows(tmp_path)
    read = reader.read
    seen = []

    def record(key, start, end):
        seen.append(key)
        return read(key, start, end)

    monkeypatch.setattr(reader, "read", record)
    target = torch.empty(1, 4, 2)
    reader.copy_parameter(target, f"{prefix}.gate_up_proj", (3, 4, 2), 2)
    assert seen == [f"{prefix}.2.gate_proj.weight", f"{prefix}.2.up_proj.weight"]
    torch.testing.assert_close(target[0], torch.cat([weights[key] for key in seen]), rtol=0, atol=0)


@pytest.mark.parametrize("issue", ["duplicate", "escape", "absolute", "wrong_key", "symlink"])
def test_reject_invalid_index(tmp_path, issue):
    root = tmp_path / "model"
    root.mkdir()
    index = root / "model.safetensors.index.json"
    outside = tmp_path / "weights.safetensors"
    save_file({"x": torch.ones(1)}, outside)
    if issue == "duplicate":
        index.write_text('{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}')
    else:
        name = "weights.safetensors"
        if issue == "escape":
            name = "../weights.safetensors"
        elif issue == "absolute":
            name = str(outside)
        elif issue == "symlink":
            (root / name).symlink_to(outside)
        else:
            save_file({"y": torch.ones(1)}, root / name)
        index.write_text(json.dumps({"weight_map": {"x": name}}))
    with pytest.raises(ValueError, match="Duplicate|filename|outside|disagrees"):
        SafeTensorRows(root)


@pytest.mark.parametrize("issue", ["table", "prefix", "dtype", "scalar", "meta", "buffer", "part"])
def test_invalid_layout_leaves_model_unmodified(tmp_path, issue):
    model = nn.Module()
    model.model = nn.Module()
    model.model.lookup = ChunkedEmbedding(nn.Embedding(4, 2, device="meta"), 16)
    model.register_buffer("count", torch.empty((), device="meta"))
    table = torch.ones(4, 2)
    state = {"model.lookup.weight": table, "count": torch.tensor(3.0)}
    if issue == "table":
        state["model.lookup.shard_0.weight"] = table.clone()
    elif issue == "prefix":
        state["model.language_model.lookup.weight"] = table.clone()
    elif issue == "dtype":
        state["model.lookup.weight"] = table.long()
    elif issue == "scalar":
        state["model.lookup.weight"] = torch.tensor(1.0)
    elif issue == "meta":
        model.register_buffer("rotary", torch.empty(2, device="meta"), persistent=False)
    elif issue == "buffer":
        state["count"] = torch.ones(1)
    else:
        del state["model.lookup.weight"]
        state["model.lookup.shard_00.weight"] = table
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Ambiguous|dtype|shape mismatch|still meta|Non-contiguous"):
        load_cpu_shards(model, tmp_path, buffer_device="cpu")
    assert all(p.is_meta for p in model.parameters())


def test_out_of_bounds_slices_and_missing_experts(tmp_path):
    save_file({"mlp.experts.0.gate_proj.weight": torch.ones(2, 3)}, tmp_path / "model.safetensors")
    reader = SafeTensorRows(tmp_path)
    for start, end in ((-1, 0), (1, 0), (2, 3)):
        with pytest.raises(ValueError, match="outside"):
            reader.read("mlp.experts.0.gate_proj.weight", start, end)
    with pytest.raises(ValueError, match="Incomplete"):
        reader.copy_parameter(torch.empty(1, 4, 3), "mlp.experts.gate_up_proj", (1, 4, 3), 0)
