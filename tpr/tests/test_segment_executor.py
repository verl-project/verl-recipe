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

"""CPU contracts for SegmentExecutor Push/Pop routing through state-type strategies."""

import pytest
import torch
import torch.nn as nn
from gdn_test_helpers import segment
from gdn_tree_model import DeterministicRotaryEmbedding
from torch.nn import functional as F
from verl_tpr.context import TPRAttentionContext, get_tpr_attention_context, use_tpr_attention_context
from verl_tpr.executor import SegmentExecutor, prepare_replay_model
from verl_tpr.tree import SegmentPlan


class _TinyKVAttention(nn.Module):
    """One dense-attention layer that obeys the TPR attention-context contract."""

    def __init__(self, layer_number: int, hidden_size: int) -> None:
        super().__init__()
        self.layer_number = layer_number
        self.tpr_state_type = "kv"
        self.hidden_size = hidden_size
        self.key_scale = nn.Parameter(torch.tensor(1.0))
        self.value_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        context = get_tpr_attention_context()
        if context is None:
            raise RuntimeError("the tiny KV model requires an active TPR attention context")
        length = hidden.shape[1]
        key = (hidden[0] * self.key_scale).reshape(length, 1, 1, self.hidden_size)
        value = (hidden[0] * self.value_scale).reshape(length, 1, 1, self.hidden_size)
        context.set_new_kv(self.layer_number, key, value)
        past = context.get_past_kv(self.layer_number)
        keys = key if past is None else torch.cat((past[0], key), dim=0)
        values = value if past is None else torch.cat((past[1], value), dim=0)
        query = hidden[0].reshape(length, self.hidden_size)
        scores = query @ keys.reshape(keys.shape[0], self.hidden_size).T / self.hidden_size**0.5
        prefix = keys.shape[0] - length
        future = torch.arange(keys.shape[0])[None, :] > (prefix + torch.arange(length))[:, None]
        weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        attended = weights @ values.reshape(values.shape[0], self.hidden_size)
        return hidden + attended.unsqueeze(0)


class _KVDecoderLayer(nn.Module):
    """Expose one dense attention stub under Megatron's ``self_attention`` attribute."""

    def __init__(self, self_attention: nn.Module) -> None:
        super().__init__()
        self.self_attention = self_attention


class _TinyKVModel(nn.Module):
    """Embedding, dense TPR-contract layers, and an output projection for executor tests."""

    def __init__(self, layer_numbers: tuple[int, ...], *, hidden_size: int = 8, vocab_size: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(
            _KVDecoderLayer(_TinyKVAttention(layer_number, hidden_size)) for layer_number in layer_numbers
        )
        self.embedding = nn.Parameter(
            torch.linspace(-0.1, 0.1, vocab_size * hidden_size).reshape(vocab_size, hidden_size)
        )
        self.output_projection = nn.Parameter(
            torch.linspace(-0.1, 0.1, vocab_size * hidden_size).reshape(vocab_size, hidden_size)
        )
        self.rotary_pos_emb = DeterministicRotaryEmbedding(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = F.embedding(input_ids, self.embedding)
        for layer in self.decoder.layers:
            hidden = layer.self_attention(hidden)
        return F.linear(hidden, self.output_projection)


def test_executor_push_and_pop_relay_kv_gradients() -> None:
    """Executor Push/Pop route dense KV through the strategy hooks unchanged.

    The tree run must reproduce the whole-sequence gradient: Push caches the root KV,
    VisitLeaf relays the child's dKV into that cache, and Pop seeds the replayed root
    with the relayed gradients.
    """

    model = _TinyKVModel((1,))
    prepared = prepare_replay_model(model)
    executor = SegmentExecutor(
        model,
        SegmentPlan(segments=[segment(0, None, 0, 2), segment(1, 0, 2, 2)], root_id=0),
        prepared_model=prepared,
        segment_loss_fn=lambda spec, logits: (logits.float().pow(2).sum(), {}),
        segment_loss_term_counts={0: 1, 1: 1},
    )

    whole = torch.arange(4, dtype=torch.long).unsqueeze(0)
    with use_tpr_attention_context(TPRAttentionContext(prefix_length=0, suffix_length=4)):
        logits = model(input_ids=whole, position_ids=whole, attention_mask=None)
    logits.float().pow(2).sum().backward()
    expected = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    executor.push(0)
    assert set(executor.kv_stack.top().states) == {"kv"}
    assert tuple(executor.kv_stack.top().state("kv").key_values) == (1,)

    executor.visit_leaf(1)
    loss = executor.pop(0)

    executor.kv_stack.assert_empty()
    assert torch.allclose(loss, logits[:, :2].float().pow(2).sum())
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.allclose(parameter.grad, expected[name], atol=1e-6, rtol=1e-5), name


def test_forward_rejects_unknown_context_inputs() -> None:
    """A strategy that invents a context field must fail closed, not be ignored."""

    model = _TinyKVModel((1,))
    executor = SegmentExecutor(
        model,
        SegmentPlan(segments=[segment(0, None, 0, 2)], root_id=0),
        prepared_model=prepare_replay_model(model),
        segment_loss_fn=lambda spec, logits: (logits.sum(), {}),
        segment_loss_term_counts={0: 0},
    )

    with pytest.raises(TypeError, match="unknown"):
        executor._forward(executor.plan.get(0), no_grad=True, inputs={"unknown": object()})


def test_forward_inputs_reject_overlapping_state_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two state types must not silently overwrite the same context input."""

    model = _TinyKVModel((1,))
    executor = SegmentExecutor(
        model,
        SegmentPlan(segments=[segment(0, None, 0, 2)], root_id=0),
        prepared_model=prepare_replay_model(model),
        segment_loss_fn=lambda spec, logits: (logits.sum(), {}),
        segment_loss_term_counts={0: 0},
    )

    class _Strategy:
        """A state type that contributes one shared context key."""

        def __init__(self, state_type: str) -> None:
            self.tpr_state_type = state_type

        def forward_inputs(self, stack, anchors, *, cp_enabled, expected_layers):
            return {"shared": self.tpr_state_type}

    monkeypatch.setattr(
        "verl_tpr.executor.registered_state_strategies",
        lambda: (_Strategy("kv"), _Strategy("gdn")),
    )

    with pytest.raises(RuntimeError, match="overlap"):
        executor._forward_inputs({})
