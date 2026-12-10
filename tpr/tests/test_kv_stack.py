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

"""CPU contracts for the DFS stack entry: per-state-type Push, Pop, and anchors."""

import pytest
import torch
from gdn_test_helpers import backward_state, layer_state, segment
from verl_tpr.gdn_state import GDNLayerState
from verl_tpr.state import GDNPrefixState, KVPrefixState, KVStack, KVStackEntry
from verl_tpr.state_strategies import strategy_for_name


def _push(
    stack: KVStack,
    spec,
    *,
    key_values: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    gdn_states: dict[int, GDNLayerState] | None = None,
) -> KVStackEntry:
    """Push one segment with the state types this test provides."""

    states = {}
    if key_values is not None:
        states["kv"] = KVPrefixState(spec.segment_id, spec.length, key_values)
    if gdn_states is not None:
        states["gdn"] = GDNPrefixState(spec.segment_id, gdn_states)
    return stack.push(spec, states)


def test_pure_gdn_segment_pushes_without_kv() -> None:
    stack = KVStack()
    root = segment(0, None, 0, 4)
    entry = _push(stack, root, gdn_states={1: layer_state()})

    assert entry.state("kv") is None
    assert entry.state("gdn") is not None
    past = strategy_for_name("kv").forward_inputs(stack, None, cp_enabled=False, expected_layers=(1,))
    assert dict(past["past_key_values"]) == {}
    assert dict(entry.state("gdn").gradients) == {}

    gdn = strategy_for_name("gdn")
    anchors = gdn.build_anchors(stack)
    assert anchors is not None and anchors.segment_id == 0
    state = anchors.layer_states[1]
    backward_state(state)
    gdn.accumulate_anchor_gradients(stack, anchors, consume=True)
    assert state.conv.grad is None

    gradients = entry.state("gdn").consume_gradients()
    assert torch.equal(gradients[1].conv, torch.ones_like(gradients[1].conv))

    child = segment(1, 0, 4, 2)
    child_entry = _push(stack, child, gdn_states={1: layer_state(2.0)})
    assert child_entry.state("kv") is None
    assert stack.prefix_length == 6

    stack.clear()
    assert len(stack) == 0
    with pytest.raises(RuntimeError, match="released"):
        _ = entry.state("gdn").layer_states


def test_gdn_only_entry_can_be_popped_and_released() -> None:
    stack = KVStack()
    _push(stack, segment(0, None, 0, 4), gdn_states={1: layer_state()})

    entry = stack.pop(0)
    assert entry.state("kv") is None
    assert len(stack) == 0
    # A segment may cache GDN state without any KV, so releasing must not dereference the KV field.
    entry.release()
    entry.release()
    with pytest.raises(RuntimeError, match="released"):
        _ = entry.state("gdn").layer_states


def test_segment_without_any_state_is_rejected() -> None:
    with pytest.raises(ValueError, match="must provide at least one continuation state"):
        _push(KVStack(), segment(7, None, 0, 1))


def test_cross_segment_layer_numbers_must_match() -> None:
    stack = KVStack()
    _push(stack, segment(0, None, 0, 4), gdn_states={1: layer_state()})

    with pytest.raises(ValueError, match="segment 1 GDN layers .* parent segment 0 GDN layers"):
        _push(stack, segment(1, 0, 4, 2), gdn_states={2: layer_state()})

    with pytest.raises(ValueError, match="segment 2 KV layers .* parent segment 0 KV layers"):
        _push(
            stack,
            segment(2, 0, 4, 2),
            key_values={1: (torch.zeros(2, 1, 1, 2), torch.zeros(2, 1, 1, 2))},
            gdn_states={1: layer_state()},
        )


def test_kv_only_stack_behavior_is_unchanged() -> None:
    stack = KVStack()
    key = torch.full((3, 1, 2, 3), 1.0)
    value = torch.full((3, 1, 2, 3), 2.0)
    entry = _push(stack, segment(0, None, 0, 3), key_values={1: (key, value)})

    assert entry.state("gdn") is None
    kv = strategy_for_name("kv")
    past = kv.forward_inputs(stack, None, cp_enabled=False, expected_layers=(1,))["past_key_values"]
    assert torch.equal(past[1][0], key) and torch.equal(past[1][1], value)

    anchors = kv.build_anchors(stack)
    assert anchors.stack_signature == (0,)
    anchor = anchors.entries[0].key_values[1]
    (anchor[0].sum() + anchor[1].sum()).backward()
    kv.accumulate_anchor_gradients(stack, anchors, consume=True)

    relayed = dict(entry.state("kv").gradients)
    assert torch.equal(relayed[1][0], torch.ones_like(key))
    assert torch.equal(relayed[1][1], torch.ones_like(value))


def _kv_state_with_gradients(*, consume: bool):
    """Push one KV segment, backpropagate through its anchors, and submit once."""

    stack = KVStack()
    key = torch.full((3, 1, 1, 2), 1.0)
    value = torch.full((3, 1, 1, 2), 2.0)
    entry = _push(stack, segment(0, None, 0, 3), key_values={1: (key, value)})
    kv = strategy_for_name("kv")
    anchors = kv.build_anchors(stack)
    anchor = anchors.entries[0].key_values[1]
    (anchor[0].sum() + anchor[1].sum()).backward()
    kv.accumulate_anchor_gradients(stack, anchors, consume=consume)
    return stack, entry, kv, anchors


def test_kv_repeated_anchor_submission_is_rejected() -> None:
    stack, _, kv, anchors = _kv_state_with_gradients(consume=False)

    with pytest.raises(RuntimeError, match="already submitted"):
        kv.accumulate_anchor_gradients(stack, anchors, consume=False)


def test_kv_consumed_anchor_rejects_a_later_submission() -> None:
    stack, _, kv, anchors = _kv_state_with_gradients(consume=True)

    for consume in (False, True):
        with pytest.raises(RuntimeError, match="already submitted"):
            kv.accumulate_anchor_gradients(stack, anchors, consume=consume)


def test_kv_repeated_gradient_extraction_is_rejected() -> None:
    _, entry, _, _ = _kv_state_with_gradients(consume=True)
    state = entry.state("kv")

    gradients = state.consume_gradients()
    assert torch.equal(gradients[1][0], torch.ones(3, 1, 1, 2))
    assert torch.equal(gradients[1][1], torch.ones(3, 1, 1, 2))
    with pytest.raises(RuntimeError, match="already consumed"):
        state.consume_gradients()
    with pytest.raises(RuntimeError, match="no longer accepts gradients"):
        state.accumulate_anchor_gradients(state.make_anchors())


def test_kv_sibling_anchors_accumulate_once_each() -> None:
    """The one-shot rule binds one anchor set, so siblings from the same snapshot still sum."""

    stack = KVStack()
    key = torch.full((3, 1, 1, 2), 1.0)
    value = torch.full((3, 1, 1, 2), 2.0)
    entry = _push(stack, segment(0, None, 0, 3), key_values={1: (key, value)})
    kv = strategy_for_name("kv")

    for _ in range(2):
        anchors = kv.build_anchors(stack)
        anchor = anchors.entries[0].key_values[1]
        (anchor[0].sum() + anchor[1].sum()).backward()
        kv.accumulate_anchor_gradients(stack, anchors, consume=True)

    gradients = entry.state("kv").consume_gradients()
    assert torch.equal(gradients[1][0], torch.full_like(key, 2.0))
    assert torch.equal(gradients[1][1], torch.full_like(value, 2.0))


def test_kv_missing_layer_gradient_aborts_before_any_accumulation() -> None:
    """A later layer with no gradient must not leave earlier layers summed twice."""

    stack = KVStack()
    key = torch.full((3, 1, 1, 2), 1.0)
    value = torch.full((3, 1, 1, 2), 2.0)
    entry = _push(stack, segment(0, None, 0, 3), key_values={1: (key, value), 2: (key, value)})
    kv = strategy_for_name("kv")
    anchors = kv.build_anchors(stack)
    # Backprop only through layer 1 so layer 2's leaves keep a missing gradient.
    anchor = anchors.entries[0].key_values[1]
    (anchor[0].sum() + anchor[1].sum()).backward()

    with pytest.raises(RuntimeError, match="layer 2 KV prefix anchor gradient is missing"):
        kv.accumulate_anchor_gradients(stack, anchors, consume=False)

    # Nothing was accumulated, so completing the anchors must not double layer 1.
    layer_two = anchors.entries[0].key_values[2]
    layer_two[0].grad = torch.ones_like(layer_two[0])
    layer_two[1].grad = torch.ones_like(layer_two[1])
    kv.accumulate_anchor_gradients(stack, anchors, consume=False)

    gradients = entry.state("kv").consume_gradients()
    assert torch.equal(gradients[1][0], torch.ones_like(key))
    assert torch.equal(gradients[2][0], torch.ones_like(key))
