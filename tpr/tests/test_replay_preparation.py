# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""CPU contracts for replay preparation, state-type inference, and the GDN guard."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from gdn_test_helpers import segment
from gdn_tree_model import build_tiny_gdn_model
from megatron.core.transformer.spec_utils import ModuleSpec
from torch.nn import functional as F
from verl_tpr.adapter import replace_self_attention_with_tpr
from verl_tpr.context import TPRAttentionContext
from verl_tpr.executor import (
    SegmentExecutor,
    _infer_layer_numbers,
    build_sharded_rotary_pos_emb,
    prepare_replay_model,
)
from verl_tpr.ring import SequenceShard
from verl_tpr.tree import SegmentPlan


def test_tiny_gdn_model_is_prepared_and_backpropagates() -> None:
    model = build_tiny_gdn_model()
    prepared = prepare_replay_model(model, expected_layers_by_state_type={"gdn": (1,)})

    assert prepared.layer_numbers == (1,)
    assert [layer.self_attention.layer_number for layer in model.decoder.layers] == [1]

    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    logits = model(input_ids=input_ids, position_ids=torch.arange(5).unsqueeze(0), attention_mask=None)
    assert logits.shape == (1, 5, 64)
    assert bool(torch.isfinite(logits).all())

    loss = F.cross_entropy(logits.reshape(-1, 64), torch.tensor([2, 3, 4, 5, 6]))
    loss.backward()
    assert all(param.grad is not None for param in model.parameters())

    rotary_pos_emb = build_sharded_rotary_pos_emb(model.rotary_pos_emb, position_start=0, shard=SequenceShard.full(5))
    assert rotary_pos_emb.shape == (5, 1, 1, model.rotary_pos_emb.inv_freq.numel() * 2)
    assert torch.equal(rotary_pos_emb, model.rotary_pos_emb(5))


class _StubAttention(nn.Module):
    """Decoder attention stub carrying only the state_type classification and layer number."""

    def __init__(self, layer_number: int, state_type: str | None) -> None:
        super().__init__()
        self.layer_number = layer_number
        if state_type is not None:
            self.tpr_state_type = state_type
        self.weight = nn.Parameter(torch.zeros(1))


class _StubLayer(nn.Module):
    """Expose one attention stub under Megatron's ``self_attention`` attribute."""

    def __init__(self, attention: nn.Module) -> None:
        super().__init__()
        self.self_attention = attention


def _stub_rotary_pos_emb() -> None:
    """Placeholder; replay preflight only requires a callable ``rotary_pos_emb``."""


class _StubModel(nn.Module):
    """Decoder shell accepted by ``prepare_replay_model`` without real weights."""

    def __init__(self, attentions: tuple[_StubAttention, ...]) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(_StubLayer(attention) for attention in attentions)
        self.rotary_pos_emb = _stub_rotary_pos_emb


def _stub_model(*layers: tuple[int, str | None]) -> _StubModel:
    """Build a decoder shell from ``(layer_number, state_type)`` pairs."""

    return _StubModel(tuple(_StubAttention(layer_number, state_type) for layer_number, state_type in layers))


class _UnsupportedAttention:
    """Attention class that belongs to no registered state type."""


def test_pure_kv_model_infers_only_kv_layers() -> None:
    """A dense model groups every layer under kv and leaves gdn empty."""

    model = _stub_model((1, "kv"), (2, "kv"), (3, "kv"))
    prepared = prepare_replay_model(model)

    assert prepared.layers_by_state_type == {"kv": (1, 2, 3), "gdn": ()}
    assert prepared.layer_numbers == (1, 2, 3)
    assert _infer_layer_numbers(model) == {"kv": (1, 2, 3), "gdn": ()}


def test_pure_gdn_model_infers_only_gdn_layers() -> None:
    """A GDN-only model groups every layer under gdn and leaves kv empty."""

    model = _stub_model((1, "gdn"), (2, "gdn"))
    prepared = prepare_replay_model(model)

    assert prepared.layers_by_state_type == {"kv": (), "gdn": (1, 2)}
    assert prepared.layer_numbers == (1, 2)


def test_mixed_model_infers_disjoint_state_types() -> None:
    """Interleaved dense/GDN layers are sorted per state type and stay disjoint."""

    model = _stub_model((4, "gdn"), (1, "kv"), (3, "kv"), (2, "gdn"))
    prepared = prepare_replay_model(model)

    assert prepared.layers_by_state_type == {"kv": (1, 3), "gdn": (2, 4)}
    assert set(prepared.layers_by_state_type["kv"]).isdisjoint(prepared.layers_by_state_type["gdn"])
    assert prepared.layer_numbers == (1, 2, 3, 4)


def test_spec_replacement_rejects_unknown_attention_module() -> None:
    """An unregistered attention class fails and names the registered state types."""

    attention_spec = ModuleSpec(module=_UnsupportedAttention)
    layer_spec = ModuleSpec(module=nn.Module, submodules=SimpleNamespace(self_attention=attention_spec))

    with pytest.raises(TypeError) as excinfo:
        replace_self_attention_with_tpr(layer_spec)

    message = str(excinfo.value)
    assert "_UnsupportedAttention" in message
    assert "kv" in message and "gdn" in message


def test_inference_rejects_attention_without_state_type() -> None:
    """A layer that omits ``tpr_state_type`` fails and reports its layer number."""

    model = _stub_model((1, "kv"), (7, None))

    with pytest.raises(ValueError) as excinfo:
        _infer_layer_numbers(model)

    message = str(excinfo.value)
    assert "7" in message
    assert "tpr_state_type" in message


def test_prepare_rejects_layer_assigned_to_two_state_types() -> None:
    """Explicit per-state-type layer numbers may not overlap across state_types."""

    model = _stub_model((1, "kv"))

    with pytest.raises(ValueError, match="layer 2"):
        prepare_replay_model(model, expected_layers_by_state_type={"kv": (1, 2), "gdn": (2, 3)})


def test_empty_gdn_state_type_skips_collection_check() -> None:
    """A pure KV model never reaches the GDN collection guard."""

    model = _stub_model((1, "kv"), (2, "kv"))
    prepared = prepare_replay_model(model)
    executor = SegmentExecutor(
        model,
        SegmentPlan(segments=[segment(0, None, 0, 2)], root_id=0),
        prepared_model=prepared,
        segment_loss_fn=lambda spec, logits: (logits.sum(), {}),
        segment_loss_term_counts={0: 0},
    )

    assert executor.layers_by_state_type == {"kv": (1, 2), "gdn": ()}
    assert executor.ring_layer_numbers == (1, 2)
    context = TPRAttentionContext(prefix_length=0, suffix_length=1)
    for layer_number in executor.ring_layer_numbers:
        context.set_new_kv(layer_number, torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))
    executor._assert_collected_layers(context)

    # The guard is reachable; a GDN layer that recorded no final state is reported as missing.
    executor.layers_by_state_type = {"kv": (), "gdn": (3,)}
    with pytest.raises(RuntimeError, match=r"new GDN layer mismatch: missing=\[3\]"):
        executor._assert_collected_layers(context)


def _stub_executor(model: _StubModel) -> SegmentExecutor:
    return SegmentExecutor(
        model,
        SegmentPlan(segments=[segment(0, None, 0, 2)], root_id=0),
        prepared_model=prepare_replay_model(model),
        segment_loss_fn=lambda spec, logits: (logits.sum(), {}),
        segment_loss_term_counts={0: 0},
    )


def test_gdn_only_model_has_no_ring_layers() -> None:
    """A model without dense attention must not ask Ring CP to serve any layer."""

    executor = _stub_executor(_stub_model((1, "gdn"), (2, "gdn")))

    assert executor.ring_layer_numbers == ()


def test_mixed_model_routes_only_kv_layers_through_ring() -> None:
    """Ring CP keeps consuming dense KV only; interleaved GDN layers stay out."""

    executor = _stub_executor(_stub_model((4, "gdn"), (1, "kv"), (3, "kv"), (2, "gdn")))

    assert executor.ring_layer_numbers == (1, 3)
