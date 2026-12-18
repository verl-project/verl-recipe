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

"""CPU contracts for the GDN fields of ``TPRAttentionContext``."""

import pytest
import torch
from gdn_test_helpers import layer_state
from verl_tpr.context import TPRAttentionContext
from verl_tpr.gdn_state import GDNLayerState


def _context(
    *,
    initial: dict[int, GDNLayerState] | None = None,
    capture: bool = False,
) -> TPRAttentionContext:
    """A context whose prefix length reflects whether it carries parent GDN state."""

    initial = {} if initial is None else initial
    return TPRAttentionContext(
        prefix_length=4 if initial else 0,
        suffix_length=2,
        initial_gdn_states=initial,
        capture_gdn_final_state=capture,
    )


def test_root_context_returns_no_initial_gdn_state() -> None:
    assert _context().get_initial_gdn_state(1) is None


def test_child_context_returns_the_layer_initial_state() -> None:
    first, second = layer_state(1.0), layer_state(2.0)
    context = _context(initial={1: first, 2: second})

    assert context.get_initial_gdn_state(1) is first
    assert context.get_initial_gdn_state(2) is second


def test_missing_initial_gdn_layer_names_the_layer() -> None:
    context = _context(initial={1: layer_state()})

    with pytest.raises(KeyError, match="missing initial GDN state for layer 2"):
        context.get_initial_gdn_state(2)


@pytest.mark.parametrize("layer_number", [0, -1, True, 1.5])
def test_invalid_initial_layer_lookup_is_rejected(layer_number: int) -> None:
    with pytest.raises(ValueError, match="layer_number must be a positive integer"):
        _context().get_initial_gdn_state(layer_number)


def test_initial_gdn_states_are_read_only() -> None:
    context = _context(initial={1: layer_state()})

    with pytest.raises(TypeError):
        context.initial_gdn_states[2] = layer_state(2.0)


def test_registration_requires_capture_to_be_enabled() -> None:
    with pytest.raises(RuntimeError, match="capture_gdn_final_state is False"):
        _context().set_new_gdn_state(1, layer_state())


def test_registration_rejects_a_non_gdn_state() -> None:
    with pytest.raises(TypeError, match="must be GDNLayerState"):
        _context(capture=True).set_new_gdn_state(1, torch.zeros(1))


def test_duplicate_registration_is_rejected() -> None:
    context = _context(capture=True)
    context.set_new_gdn_state(1, layer_state())

    with pytest.raises(RuntimeError, match="already recorded"):
        context.set_new_gdn_state(1, layer_state(2.0))


def test_new_gdn_states_are_read_only_after_registration() -> None:
    state = layer_state()
    context = _context(capture=True)
    context.set_new_gdn_state(1, state)

    assert context.new_gdn_states[1] is state
    with pytest.raises(TypeError):
        context.new_gdn_states[2] = layer_state(2.0)


def test_assert_new_gdn_layers_reports_missing_and_unexpected() -> None:
    context = _context(capture=True)
    context.set_new_gdn_state(1, layer_state())

    context.assert_new_gdn_layers((1,))
    with pytest.raises(RuntimeError, match=r"new GDN layer mismatch: missing=\[2\]"):
        context.assert_new_gdn_layers((1, 2))
    with pytest.raises(RuntimeError, match=r"unexpected=\[1\]"):
        context.assert_new_gdn_layers((2,))


def test_new_collector_copies_gdn_state_and_starts_empty() -> None:
    initial = {1: layer_state()}
    context = _context(initial=initial, capture=True)
    context.set_new_gdn_state(1, layer_state(2.0))

    collector = context.new_collector()

    assert dict(collector.initial_gdn_states) == initial
    assert collector.capture_gdn_final_state is True
    assert collector.new_gdn_states == {}
    assert _context(capture=False).new_collector().capture_gdn_final_state is False


@pytest.mark.parametrize("layer_number", [0, -1, True, 1.5])
def test_post_init_rejects_invalid_initial_layer_numbers(layer_number: int) -> None:
    with pytest.raises(ValueError, match="layer_number must be a positive integer"):
        TPRAttentionContext(prefix_length=4, suffix_length=1, initial_gdn_states={layer_number: layer_state()})


def test_post_init_rejects_non_gdn_initial_values() -> None:
    with pytest.raises(TypeError, match="must be GDNLayerState"):
        TPRAttentionContext(prefix_length=4, suffix_length=1, initial_gdn_states={1: torch.zeros(1)})


def test_post_init_rejects_a_non_mapping_initial_state_set() -> None:
    with pytest.raises(TypeError, match="initial_gdn_states must be a mapping"):
        TPRAttentionContext(prefix_length=4, suffix_length=1, initial_gdn_states=[(1, layer_state())])


def test_post_init_rejects_a_non_bool_capture_flag() -> None:
    with pytest.raises(TypeError, match="capture_gdn_final_state must be a bool"):
        TPRAttentionContext(prefix_length=0, suffix_length=1, capture_gdn_final_state=1)
