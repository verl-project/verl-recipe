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

"""CPU contracts for the GDN strategy registry hooks."""

import pytest
import torch
import verl_tpr.state_strategies as state_strategies
from gdn_test_helpers import HIDDEN, KERNEL, backward_state, layer_state, segment
from megatron.core.ssm.gated_delta_net import GatedDeltaNet
from megatron.core.transformer.attention import SelfAttention
from verl_tpr.attention import TPRSelfAttention
from verl_tpr.context import TPRAttentionContext
from verl_tpr.gdn import TPRGatedDeltaNet
from verl_tpr.gdn_state import GDNLayerState
from verl_tpr.ring import SequenceShard
from verl_tpr.state import GDNPrefixState, KVPrefixState, KVStack
from verl_tpr.state_strategies import (
    is_wrapper_module,
    register_native_wrapper,
    registered_state_strategies,
    registered_state_type_names,
    strategy_for_name,
    wrapper_for_module,
)


def _gdn_strategy():
    return strategy_for_name("gdn")


def test_collected_state_snapshots_the_context_states() -> None:
    context = TPRAttentionContext(prefix_length=0, suffix_length=4, capture_gdn_final_state=True)
    context.set_new_gdn_state(1, layer_state(2.0))

    state = _gdn_strategy().collected_state(segment(0, None, 0, 4), context, SequenceShard.full(4))

    assert isinstance(state, GDNPrefixState)
    assert state.segment_id == 0 and state.layer_numbers == (1,)
    assert torch.equal(state.layer_states[1].conv, torch.full_like(state.layer_states[1].conv, 2.0))


def test_collected_state_is_none_without_collected_states() -> None:
    context = TPRAttentionContext(prefix_length=0, suffix_length=4)

    assert _gdn_strategy().collected_state(segment(0, None, 0, 4), context, SequenceShard.full(4)) is None


def test_collected_state_enforces_the_context_conv_dtype() -> None:
    """The snapshot built at Push must keep the model's hidden dtype."""

    context = TPRAttentionContext(
        prefix_length=0,
        suffix_length=4,
        capture_gdn_final_state=True,
        gdn_conv_dtype=torch.bfloat16,
    )
    context.set_new_gdn_state(1, layer_state())

    with pytest.raises(ValueError, match=r"layer 1 GDN conv dtype.*torch\.bfloat16.*torch\.float32"):
        _gdn_strategy().collected_state(segment(0, None, 0, 4), context, SequenceShard.full(4))


def test_assert_collected_checks_every_expected_layer() -> None:
    context = TPRAttentionContext(prefix_length=0, suffix_length=4, capture_gdn_final_state=True)
    context.set_new_gdn_state(1, layer_state())
    strategy = _gdn_strategy()

    strategy.assert_collected(context, (1,))
    with pytest.raises(RuntimeError, match=r"missing=\[2\]"):
        strategy.assert_collected(context, (1, 2))


def _kv_strategy():
    return strategy_for_name("kv")


def test_relayed_gradients_reads_the_gdn_entry() -> None:
    stack = KVStack()
    entry = stack.push(segment(0, None, 0, 4), {"gdn": GDNPrefixState(0, {1: layer_state()})})
    strategy = _gdn_strategy()
    anchors = strategy.build_anchors(stack)
    backward_state(anchors.layer_states[1])
    strategy.accumulate_anchor_gradients(stack, anchors, consume=True)

    relayed = strategy.relayed_gradients(entry)

    assert tuple(relayed) == (1,)
    assert torch.equal(relayed[1][0], torch.ones_like(relayed[1][0]))
    assert torch.equal(relayed[1][1], torch.ones_like(relayed[1][1]))
    assert anchors.layer_states[1].conv.grad is None


def test_relayed_conv_gradient_returns_to_the_snapshot_dtype() -> None:
    """Accumulation is FP32, but a BF16 replay conv root only accepts BF16 seeds."""

    stack = KVStack()
    state = GDNPrefixState(
        0,
        {
            1: GDNLayerState(
                conv=torch.zeros(1, HIDDEN, KERNEL, dtype=torch.bfloat16),
                recurrent=torch.zeros(1, HIDDEN, HIDDEN, dtype=torch.float32),
            )
        },
    )
    entry = stack.push(segment(0, None, 0, 4), {"gdn": state})
    strategy = _gdn_strategy()
    anchors = strategy.build_anchors(stack)
    backward_state(anchors.layer_states[1])
    strategy.accumulate_anchor_gradients(stack, anchors, consume=True)

    relayed = strategy.relayed_gradients(entry)

    assert state.gradients[1].conv.dtype is torch.float32
    assert relayed[1][0].dtype is torch.bfloat16
    assert relayed[1][1].dtype is torch.float32
    assert torch.equal(relayed[1][0], torch.ones_like(relayed[1][0]))


def test_gdn_build_anchors_is_none_without_a_parent_state() -> None:
    assert _gdn_strategy().build_anchors(KVStack()) is None

    stack = KVStack()
    key = torch.zeros(4, 1, 1, 2)
    stack.push(segment(0, None, 0, 4), {"kv": KVPrefixState(0, 4, {1: (key, key)})})

    assert _gdn_strategy().build_anchors(stack) is None


def test_gdn_forward_inputs_for_push_use_the_direct_parent_snapshot() -> None:
    stack = KVStack()
    parent = GDNPrefixState(0, {1: layer_state(2.0)})
    stack.push(segment(0, None, 0, 4), {"gdn": parent})
    strategy = _gdn_strategy()

    inputs = strategy.forward_inputs(stack, None, cp_enabled=False, expected_layers=(1,))

    assert inputs["capture_gdn_final_state"] is True
    assert torch.equal(inputs["initial_gdn_states"][1].conv, parent.layer_states[1].conv)
    assert torch.equal(inputs["initial_gdn_states"][1].recurrent, parent.layer_states[1].recurrent)


def test_gdn_forward_inputs_for_a_replay_use_the_anchor_leaves() -> None:
    stack = KVStack()
    stack.push(segment(0, None, 0, 4), {"gdn": GDNPrefixState(0, {1: layer_state()})})
    strategy = _gdn_strategy()
    anchors = strategy.build_anchors(stack)

    inputs = strategy.forward_inputs(stack, anchors, cp_enabled=False, expected_layers=(1,))

    assert inputs["capture_gdn_final_state"] is True
    assert inputs["initial_gdn_states"][1].conv is anchors.layer_states[1].conv
    assert inputs["initial_gdn_states"][1].recurrent is anchors.layer_states[1].recurrent


def test_gdn_forward_inputs_start_a_root_without_a_parent() -> None:
    inputs = _gdn_strategy().forward_inputs(KVStack(), None, cp_enabled=False, expected_layers=(1,))

    assert dict(inputs["initial_gdn_states"]) == {}
    assert inputs["capture_gdn_final_state"] is True


def test_forward_inputs_are_empty_without_layers_of_that_type() -> None:
    stack = KVStack()

    assert dict(_gdn_strategy().forward_inputs(stack, None, cp_enabled=False, expected_layers=())) == {}
    assert dict(_kv_strategy().forward_inputs(stack, None, cp_enabled=False, expected_layers=())) == {}


def test_ring_layer_numbers_are_declared_per_state_type() -> None:
    """Only dense KV opts into Ring CP; the base strategy opts a new type out."""

    layers = {"kv": (1, 3), "gdn": (2, 4)}

    assert _kv_strategy().ring_layer_numbers(layers) == (1, 3)
    assert _gdn_strategy().ring_layer_numbers(layers) == ()


def test_kv_build_anchors_and_forward_inputs_cover_every_ancestor() -> None:
    stack = KVStack()
    root_key = torch.full((3, 1, 1, 2), 1.0)
    root_value = torch.full((3, 1, 1, 2), 2.0)
    stack.push(segment(0, None, 0, 3), {"kv": KVPrefixState(0, 3, {1: (root_key, root_value)})})
    child_key = torch.full((2, 1, 1, 2), 3.0)
    child_value = torch.full((2, 1, 1, 2), 4.0)
    strategy = _kv_strategy()

    push_inputs = strategy.forward_inputs(stack, None, cp_enabled=False, expected_layers=(1,))
    assert torch.equal(push_inputs["past_key_values"][1][0], root_key)
    assert torch.equal(push_inputs["past_key_values"][1][1], root_value)

    stack.push(segment(1, 0, 3, 2), {"kv": KVPrefixState(1, 2, {1: (child_key, child_value)})})
    anchors = strategy.build_anchors(stack)
    replay_inputs = strategy.forward_inputs(stack, anchors, cp_enabled=False, expected_layers=(1,))
    assert replay_inputs["past_key_values"][1][0].shape == (5, 1, 1, 2)
    assert replay_inputs["past_key_values"][1][0].requires_grad
    assert "sharded_past_anchors" not in replay_inputs

    sharded_inputs = strategy.forward_inputs(stack, anchors, cp_enabled=True, expected_layers=(1,))
    assert dict(sharded_inputs["past_key_values"]) == {}
    assert sharded_inputs["sharded_past_anchors"] is anchors


def test_kv_accumulate_anchor_gradients_submits_every_ancestor() -> None:
    stack = KVStack()
    key = torch.full((3, 1, 1, 2), 1.0)
    value = torch.full((3, 1, 1, 2), 2.0)
    entry = stack.push(segment(0, None, 0, 3), {"kv": KVPrefixState(0, 3, {1: (key, value)})})
    strategy = _kv_strategy()
    anchors = strategy.build_anchors(stack)
    anchor = anchors.entries[0].key_values[1]
    (anchor[0].sum() + anchor[1].sum()).backward()

    strategy.accumulate_anchor_gradients(stack, anchors, consume=True)

    assert torch.equal(entry.state("kv").gradients[1][0], torch.ones_like(key))
    assert torch.equal(entry.state("kv").gradients[1][1], torch.ones_like(value))


def test_relayed_gradients_is_empty_for_a_kv_only_segment() -> None:
    stack = KVStack()
    key = torch.zeros(4, 1, 1, 2)
    entry = stack.push(segment(0, None, 0, 4), {"kv": KVPrefixState(0, 4, {1: (key, key)})})

    assert dict(_gdn_strategy().relayed_gradients(entry)) == {}


def test_backward_roots_returns_the_replay_state_tensors() -> None:
    state = layer_state()
    context = TPRAttentionContext(prefix_length=0, suffix_length=4, capture_gdn_final_state=True)
    context.set_new_gdn_state(1, state)

    roots = _gdn_strategy().backward_roots(context)

    assert tuple(roots) == (1,)
    assert roots[1][0] is state.conv and roots[1][1] is state.recurrent


def test_backward_roots_is_empty_without_collected_states() -> None:
    context = TPRAttentionContext(prefix_length=0, suffix_length=4)

    assert dict(_gdn_strategy().backward_roots(context)) == {}


class _AttrAttention(SelfAttention):
    """A class that declares no protocol attributes."""


class _AttrWrapper(_AttrAttention):
    """A wrapper class that declares a state type."""

    tpr_state_type = "kv"


def test_wrapper_matches_its_strategy() -> None:
    """Every registered wrapper must subclass its native and declare a known state type."""
    for native, wrapper in state_strategies._NATIVE_WRAPPERS.items():
        assert issubclass(wrapper, native)
        assert wrapper.tpr_state_type in registered_state_type_names()
        # A wrapper is a module class that declares a state type.
        assert is_wrapper_module(wrapper)


def test_built_in_modules_keep_their_registered_wrappers() -> None:
    """Built-in Megatron module types must map to their TPR wrappers."""
    assert wrapper_for_module(SelfAttention) is TPRSelfAttention
    assert wrapper_for_module(GatedDeltaNet) is TPRGatedDeltaNet


def test_register_native_wrapper_binds_the_exact_native_class(monkeypatch) -> None:
    """register_native_wrapper binds a wrapper to its exact native class."""
    monkeypatch.setattr(state_strategies, "_NATIVE_WRAPPERS", dict(state_strategies._NATIVE_WRAPPERS))
    register_native_wrapper(_AttrAttention, _AttrWrapper)
    assert wrapper_for_module(_AttrAttention) is _AttrWrapper


def test_state_type_without_a_wrapper_is_unregistered() -> None:
    """A native class with no registered wrapper returns None."""
    # _AttrAttention is not registered by default
    assert wrapper_for_module(_AttrAttention) is None


def test_declared_state_type_marks_a_wrapper_module() -> None:
    """is_wrapper_module reads tpr_state_type from the class body."""
    assert is_wrapper_module(_AttrWrapper) is True
    assert is_wrapper_module(_AttrAttention) is False
    assert wrapper_for_module(_AttrWrapper) is None


def test_register_native_wrapper_rejects_non_subclass(monkeypatch) -> None:
    """register_native_wrapper requires wrapper to subclass native."""
    monkeypatch.setattr(state_strategies, "_NATIVE_WRAPPERS", dict(state_strategies._NATIVE_WRAPPERS))

    class NotASubclass:
        tpr_state_type = "kv"

    with pytest.raises(TypeError, match="must subclass"):
        register_native_wrapper(SelfAttention, NotASubclass)


def test_register_native_wrapper_rejects_unregistered_state_type(monkeypatch) -> None:
    """register_native_wrapper requires wrapper to declare a registered state type."""
    monkeypatch.setattr(state_strategies, "_NATIVE_WRAPPERS", dict(state_strategies._NATIVE_WRAPPERS))

    class BadWrapper(_AttrAttention):
        tpr_state_type = "unknown"

    with pytest.raises(ValueError, match="registered tpr_state_type"):
        register_native_wrapper(_AttrAttention, BadWrapper)


def test_register_native_wrapper_rejects_conflict(monkeypatch) -> None:
    """register_native_wrapper rejects binding the same native to two different wrappers."""
    monkeypatch.setattr(state_strategies, "_NATIVE_WRAPPERS", dict(state_strategies._NATIVE_WRAPPERS))

    class FirstWrapper(_AttrAttention):
        tpr_state_type = "kv"

    class SecondWrapper(_AttrAttention):
        tpr_state_type = "kv"

    register_native_wrapper(_AttrAttention, FirstWrapper)
    with pytest.raises(ValueError, match="already wrapped"):
        register_native_wrapper(_AttrAttention, SecondWrapper)


def test_register_native_wrapper_allows_rebinding_same_pair(monkeypatch) -> None:
    """register_native_wrapper allows re-registering the same (native, wrapper) pair."""
    monkeypatch.setattr(state_strategies, "_NATIVE_WRAPPERS", dict(state_strategies._NATIVE_WRAPPERS))
    register_native_wrapper(_AttrAttention, _AttrWrapper)
    register_native_wrapper(_AttrAttention, _AttrWrapper)  # Should not raise
    assert wrapper_for_module(_AttrAttention) is _AttrWrapper


def test_register_native_wrapper_requires_a_registered_state_type(monkeypatch) -> None:
    """A wrapper that declares no state type cannot be registered."""
    monkeypatch.setattr(state_strategies, "_NATIVE_WRAPPERS", dict(state_strategies._NATIVE_WRAPPERS))

    class NoStateType(_AttrAttention):
        """A wrapper class that declares no state type."""

    with pytest.raises(ValueError, match="registered tpr_state_type"):
        register_native_wrapper(_AttrAttention, NoStateType)


@pytest.mark.parametrize("strategy", registered_state_strategies())
def test_registered_strategy_contract(strategy) -> None:
    """Every registered strategy must declare a valid tpr_state_type."""
    assert strategy.tpr_state_type
    assert isinstance(strategy.tpr_state_type, str)
