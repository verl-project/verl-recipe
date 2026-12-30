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

"""End-to-end CPU contracts for GDN state through SegmentExecutor.

Every tree run is compared with one whole-sequence forward/backward.  The
synthetic GDN recurrence is mathematically segment-invariant, so the split
schedule must reproduce the whole loss and parameter gradients; only GEMM
shape rounding differs.  Bit-exact checks are reserved for values whose
contract is exact: the cached Push snapshot and the strategy anchor
accumulation.
"""

import pytest
import torch
import torch.nn as nn
from gdn_test_helpers import segment
from gdn_tree_model import (
    DeterministicRotaryEmbedding,
    SyntheticGDNLayer,
    build_tiny_gdn_model,
)
from test_segment_executor import _KVDecoderLayer, _TinyKVAttention
from torch.nn import functional as F
from verl_tpr.context import TPRAttentionContext, use_tpr_attention_context
from verl_tpr.executor import SegmentExecutor, prepare_replay_model
from verl_tpr.gdn_state import GDNLayerState
from verl_tpr.tree import SegmentPlan

WHOLE_SEQUENCE_TOLERANCE = {"atol": 1e-6, "rtol": 1e-5}


def _squared_logits(spec, logits):
    return logits.float().pow(2).sum(), {}


def _executor(
    model: nn.Module,
    segments,
    counts: dict[int, int],
) -> SegmentExecutor:
    return SegmentExecutor(
        model,
        SegmentPlan(segments=list(segments), root_id=0),
        prepared_model=prepare_replay_model(model),
        segment_loss_fn=_squared_logits,
        segment_loss_term_counts=counts,
    )


def _clone_and_clear_gradients(model: nn.Module) -> dict[str, torch.Tensor]:
    gradients = {}
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        gradients[name] = parameter.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    return gradients


def _whole_gdn_reference(
    model: nn.Module,
    token_ids: torch.Tensor,
    *,
    loss_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run the whole sequence once from a zero root state and clone its gradients."""

    model.zero_grad(set_to_none=True)
    logits = model(
        input_ids=token_ids.unsqueeze(0),
        position_ids=torch.arange(token_ids.numel()).unsqueeze(0),
        attention_mask=None,
    )
    selected = logits if loss_positions is None else logits[:, loss_positions]
    selected.float().pow(2).sum().backward()
    return selected.detach(), _clone_and_clear_gradients(model)


def _whole_mixed_reference(
    model: nn.Module,
    token_ids: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The dense KV layer needs a root context; the GDN layer then runs natively."""

    model.zero_grad(set_to_none=True)
    with use_tpr_attention_context(TPRAttentionContext(prefix_length=0, suffix_length=token_ids.numel())):
        logits = model(
            input_ids=token_ids.unsqueeze(0),
            position_ids=torch.arange(token_ids.numel()).unsqueeze(0),
            attention_mask=None,
        )
    logits.float().pow(2).sum().backward()
    return logits.detach(), _clone_and_clear_gradients(model)


def _assert_matches_whole(model: nn.Module, expected: dict[str, torch.Tensor]) -> None:
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, expected[name], **WHOLE_SEQUENCE_TOLERANCE)


def _two_segment_plan():
    return [segment(0, None, 0, 2), segment(1, 0, 2, 2)]


def test_push_caches_the_direct_parent_gdn_state_exactly() -> None:
    """Push must snapshot the same per-layer state a direct forward produces."""

    model = build_tiny_gdn_model(hidden_size=8, num_layers=1)
    executor = _executor(model, _two_segment_plan(), {0: 1, 1: 1})

    executor.push(0)
    entry = executor.kv_stack.top()
    assert set(entry.states) == {"gdn"}
    state = entry.state("gdn")
    assert state is not None and state.layer_numbers == (1,)

    hidden = F.embedding(torch.arange(2).unsqueeze(0), model.embedding).transpose(0, 1)
    with torch.no_grad():
        _, expected = model.decoder.layers[0].self_attention.forward_with_state(
            hidden, None, logical_length=2, output_final_state=True
        )

    torch.testing.assert_close(state.layer_states[1].conv, expected.conv, atol=0, rtol=0)
    torch.testing.assert_close(state.layer_states[1].recurrent, expected.recurrent, atol=0, rtol=0)
    executor.kv_stack.clear()


def test_forward_threads_the_model_dtype_to_the_gdn_strategy() -> None:
    """The context carries the prepared model's hidden dtype for Push to enforce."""

    model = build_tiny_gdn_model(hidden_size=8, num_layers=1)
    executor = _executor(model, _two_segment_plan(), {0: 1, 1: 1})

    context, _ = executor._forward(executor.plan.get(0), no_grad=True, inputs=executor._forward_inputs({}))

    assert context.gdn_conv_dtype is torch.float32


def test_push_rejects_a_gdn_conv_that_differs_from_the_model_dtype() -> None:
    """The snapshot is created at Push, so a wrong conv dtype must fail before the stack write."""

    model = build_tiny_gdn_model(hidden_size=8, num_layers=1)
    layer = model.decoder.layers[0].self_attention
    forward_with_state = layer.forward_with_state

    def wrong_conv_dtype(hidden_states, initial_state, *, logical_length, output_final_state):
        output, state = forward_with_state(
            hidden_states,
            initial_state,
            logical_length=logical_length,
            output_final_state=output_final_state,
        )
        if state is None:
            return output, None
        return output, GDNLayerState(conv=state.conv.double(), recurrent=state.recurrent)

    layer.forward_with_state = wrong_conv_dtype
    executor = _executor(model, _two_segment_plan(), {0: 1, 1: 1})

    with pytest.raises(ValueError, match=r"layer 1 GDN conv dtype.*torch\.float32.*torch\.float64"):
        executor.push(0)
    assert len(executor.kv_stack) == 0


def test_two_segment_gdn_tree_matches_the_whole_sequence() -> None:
    """VisitLeaf continues from the root snapshot and Pop replays the root with its dState."""

    model = build_tiny_gdn_model(hidden_size=8, num_layers=2)
    expected_logits, expected_gradients = _whole_gdn_reference(model, torch.arange(4))
    executor = _executor(model, _two_segment_plan(), {0: 1, 1: 1})

    executor.push(0)
    assert executor.kv_stack.top().state("gdn") is not None
    executor.visit_leaf(1)
    loss = executor.pop(0)

    executor.kv_stack.assert_empty()
    torch.testing.assert_close(loss, expected_logits.float().pow(2).sum(), **WHOLE_SEQUENCE_TOLERANCE)
    _assert_matches_whole(model, expected_gradients)


def test_three_level_tree_relays_grandchild_gradients_through_the_middle_pop() -> None:
    """The grandchild dState must cross the middle Pop into the root state and parameters."""

    model = build_tiny_gdn_model(hidden_size=8, num_layers=2)
    expected_logits, expected_gradients = _whole_gdn_reference(model, torch.arange(6))
    executor = _executor(
        model,
        [segment(0, None, 0, 2), segment(1, 0, 2, 2), segment(2, 1, 4, 2)],
        {0: 1, 1: 1, 2: 1},
    )

    loss = executor.run()

    executor.kv_stack.assert_empty()
    torch.testing.assert_close(loss, expected_logits.float().pow(2).sum(), **WHOLE_SEQUENCE_TOLERANCE)
    _assert_matches_whole(model, expected_gradients)


def test_unsupervised_middle_segment_still_relays_the_grandchild() -> None:
    """A segment with no own loss must still seed its replay from the relayed dState alone."""

    model = build_tiny_gdn_model(hidden_size=8, num_layers=2)
    positions = torch.tensor([0, 1, 4, 5])
    expected_logits, expected_gradients = _whole_gdn_reference(model, torch.arange(6), loss_positions=positions)
    executor = _executor(
        model,
        [segment(0, None, 0, 2), segment(1, 0, 2, 2), segment(2, 1, 4, 2)],
        {0: 1, 1: 0, 2: 1},
    )

    loss = executor.run()

    executor.kv_stack.assert_empty()
    torch.testing.assert_close(loss, expected_logits.float().pow(2).sum(), **WHOLE_SEQUENCE_TOLERANCE)
    _assert_matches_whole(model, expected_gradients)


def test_unsupervised_leaf_branch_matches_the_whole_sequence() -> None:
    """A zero-loss leaf still runs a connected backward and must not disturb the other branch."""

    model = build_tiny_gdn_model(hidden_size=8, num_layers=2)
    expected_logits, expected_gradients = _whole_gdn_reference(
        model, torch.arange(4), loss_positions=torch.tensor([0, 1])
    )
    executor = _executor(
        model,
        [segment(0, None, 0, 2), segment(1, 0, 2, 2)],
        {0: 1, 1: 0},
    )

    loss = executor.run()

    executor.kv_stack.assert_empty()
    torch.testing.assert_close(loss, expected_logits.float().pow(2).sum(), **WHOLE_SEQUENCE_TOLERANCE)
    _assert_matches_whole(model, expected_gradients)


class _MixedModel(nn.Module):
    """Sequence-first embedding, one dense KV layer, one GDN layer, and a head."""

    def __init__(self, *, hidden_size: int = 8, vocab_size: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Parameter(
            torch.linspace(-0.1, 0.1, vocab_size * hidden_size).reshape(vocab_size, hidden_size)
        )
        self.decoder = nn.Module()
        gdn_holder = nn.Module()
        gdn_holder.self_attention = SyntheticGDNLayer(2, hidden_size)
        self.decoder.layers = nn.ModuleList(
            [
                _KVDecoderLayer(_TinyKVAttention(1, hidden_size)),
                gdn_holder,
            ]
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
        hidden = F.embedding(input_ids, self.embedding).transpose(0, 1)
        for layer in self.decoder.layers:
            attention = layer.self_attention
            if isinstance(attention, SyntheticGDNLayer):
                hidden = attention(hidden)
            else:
                hidden = attention(hidden.transpose(0, 1)).transpose(0, 1)
        return F.linear(hidden.transpose(0, 1), self.output_projection)


def test_mixed_kv_and_gdn_entry_relays_both_state_gradients() -> None:
    """One stack entry carries both types; each anchor set must receive its own gradients."""

    model = _MixedModel()
    prepared = prepare_replay_model(model)
    assert prepared.layers_by_state_type == {"kv": (1,), "gdn": (2,)}
    expected_logits, expected_gradients = _whole_mixed_reference(model, torch.arange(4))
    executor = _executor(model, _two_segment_plan(), {0: 1, 1: 1})

    executor.push(0)
    entry = executor.kv_stack.top()
    assert set(entry.states) == {"kv", "gdn"}
    assert entry.state("kv") is not None and entry.state("kv").layer_numbers == (1,)
    assert entry.state("gdn").layer_numbers == (2,)

    executor.visit_leaf(1)
    loss = executor.pop(0)

    executor.kv_stack.assert_empty()
    torch.testing.assert_close(loss, expected_logits.float().pow(2).sum(), **WHOLE_SEQUENCE_TOLERANCE)
    _assert_matches_whole(model, expected_gradients)


class _ExplodeOnBackward(torch.autograd.Function):
    """Identity forward whose backward optionally raises, to test failure cleanup."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, explode: bool) -> torch.Tensor:
        ctx.explode = explode
        return tensor.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.explode:
            raise RuntimeError("synthetic GDN backward failure")
        return grad_output, None


class _ExplodingGDNLayer(SyntheticGDNLayer):
    """Synthetic GDN layer whose output can be made to fail during backward."""

    explode = False

    def forward_with_state(self, hidden_states, initial_state, *, logical_length, output_final_state):
        output, final_state = super().forward_with_state(
            hidden_states,
            initial_state,
            logical_length=logical_length,
            output_final_state=output_final_state,
        )
        return _ExplodeOnBackward.apply(output, self.explode), final_state


def _exploding_model() -> nn.Module:
    native = build_tiny_gdn_model(hidden_size=8, num_layers=1)
    layer = native.decoder.layers[0].self_attention
    exploding = _ExplodingGDNLayer(layer.layer_number, layer.hidden_size, conv_kernel_size=layer.conv_kernel_size)
    native.decoder.layers[0].self_attention = exploding
    return native


def test_visit_leaf_backward_failure_clears_the_path_and_fails_the_executor() -> None:
    model = _exploding_model()
    executor = _executor(model, _two_segment_plan(), {0: 1, 1: 1})
    executor.push(0)
    entry = executor.kv_stack.top()
    model.decoder.layers[0].self_attention.explode = True

    with pytest.raises(RuntimeError, match="synthetic GDN backward failure"):
        executor.visit_leaf(1)

    assert executor.failed
    assert len(executor.kv_stack) == 0
    with pytest.raises(RuntimeError, match="released"):
        _ = entry.state("gdn").layer_states
    with pytest.raises(RuntimeError, match="failed and cannot continue"):
        executor.visit_leaf(1)


def test_pop_backward_failure_marks_the_executor_failed() -> None:
    model = _exploding_model()
    executor = _executor(model, _two_segment_plan(), {0: 1, 1: 1})
    executor.push(0)
    executor.visit_leaf(1)
    model.decoder.layers[0].self_attention.explode = True

    with pytest.raises(RuntimeError, match="synthetic GDN backward failure"):
        executor.pop(0)

    assert executor.failed
    assert len(executor.kv_stack) == 0
    with pytest.raises(RuntimeError, match="failed and cannot continue"):
        executor.push(0)
