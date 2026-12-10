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

"""CPU contracts for ``GDNPrefixState`` snapshots, anchors, and delayed gradients."""

import pytest
import torch
from gdn_test_helpers import HIDDEN, KERNEL, backward_state, layer_state
from verl_tpr.gdn_state import GDNLayerState
from verl_tpr.state import GDNPrefixState


def test_sibling_anchor_gradients_are_independent_and_sum_exactly() -> None:
    state = GDNPrefixState(0, {1: layer_state()})
    first = state.make_anchors()
    second = state.make_anchors()
    snapshot = state.layer_states[1]

    assert first.layer_states[1].conv.data_ptr() == snapshot.conv.data_ptr()
    assert second.layer_states[1].conv.data_ptr() == snapshot.conv.data_ptr()
    assert first.layer_states[1].conv is not second.layer_states[1].conv
    assert first.layer_states[1].conv.is_leaf and second.layer_states[1].conv.is_leaf

    backward_state(first.layer_states[1], scale=2.0)
    assert second.layer_states[1].conv.grad is None
    state.accumulate_anchor_gradients(first)

    backward_state(second.layer_states[1], scale=3.0)
    state.accumulate_anchor_gradients(second)

    gradients = state.consume_gradients()
    assert tuple(gradients) == (1,)
    assert torch.equal(gradients[1].conv, torch.full_like(gradients[1].conv, 5.0))
    assert torch.equal(gradients[1].recurrent, torch.full_like(gradients[1].recurrent, 5.0))


def test_sibling_gradients_accumulate_in_float32() -> None:
    state = GDNPrefixState(0, {1: layer_state()})
    first = state.make_anchors()
    second = state.make_anchors()

    backward_state(first.layer_states[1], scale=1.0)
    state.accumulate_anchor_gradients(first)
    # 2**-9 is below the BF16 resolution at 1.0, so a BF16 accumulator would round the sum back to 1.0.
    backward_state(second.layer_states[1], scale=2.0**-9)
    state.accumulate_anchor_gradients(second)

    gradients = state.consume_gradients()
    assert gradients[1].conv.dtype == torch.float32 and gradients[1].recurrent.dtype == torch.float32
    assert torch.equal(gradients[1].conv, torch.full_like(gradients[1].conv, 1.0 + 2.0**-9))
    assert torch.equal(gradients[1].recurrent, torch.full_like(gradients[1].recurrent, 1.0 + 2.0**-9))


def test_repeated_anchor_submission_is_rejected() -> None:
    state = GDNPrefixState(0, {1: layer_state()})
    anchors = state.make_anchors()
    backward_state(anchors.layer_states[1])
    state.accumulate_anchor_gradients(anchors)

    with pytest.raises(RuntimeError, match="already submitted"):
        state.accumulate_anchor_gradients(anchors)


def test_repeated_gradient_extraction_is_rejected() -> None:
    state = GDNPrefixState(0, {1: layer_state()})
    anchors = state.make_anchors()
    backward_state(anchors.layer_states[1])
    state.accumulate_anchor_gradients(anchors)

    assert tuple(state.consume_gradients()) == (1,)
    with pytest.raises(RuntimeError, match="already consumed"):
        state.consume_gradients()

    state.release()
    state.release()
    with pytest.raises(RuntimeError, match="released"):
        _ = state.gradients


def test_multi_layer_gradients_stay_per_layer() -> None:
    state = GDNPrefixState(0, {2: layer_state(2.0), 1: layer_state(1.0)})
    anchors = state.make_anchors()
    # Conv and recurrent receive different gradients so that swapping the two accumulation targets, or
    # mixing layers, changes the observed values.
    backward_state(anchors.layer_states[1], scale=2.0, conv_scale=5.0)
    backward_state(anchors.layer_states[2], scale=3.0, conv_scale=7.0)
    state.accumulate_anchor_gradients(anchors)

    gradients = state.consume_gradients()
    assert tuple(gradients) == (1, 2)
    assert torch.equal(gradients[1].conv, torch.full_like(gradients[1].conv, 5.0))
    assert torch.equal(gradients[1].recurrent, torch.full_like(gradients[1].recurrent, 2.0))
    assert torch.equal(gradients[2].conv, torch.full_like(gradients[2].conv, 7.0))
    assert torch.equal(gradients[2].recurrent, torch.full_like(gradients[2].recurrent, 3.0))


def test_stale_anchors_and_closed_snapshot_are_rejected() -> None:
    state = GDNPrefixState(0, {1: layer_state()})
    other = GDNPrefixState(0, {1: layer_state()})
    stale = other.make_anchors()
    backward_state(stale.layer_states[1])

    with pytest.raises(RuntimeError, match="stale"):
        state.accumulate_anchor_gradients(stale)

    pending = state.make_anchors()
    state.consume_gradients()
    with pytest.raises(RuntimeError, match="no longer accepts gradients"):
        state.accumulate_anchor_gradients(pending)


def test_release_is_idempotent_and_rejects_later_access() -> None:
    state = GDNPrefixState(5, {1: layer_state()})
    pending = state.make_anchors()
    state.release()
    state.release()

    with pytest.raises(RuntimeError, match="released"):
        _ = state.layer_states
    with pytest.raises(RuntimeError, match="released"):
        _ = state.gradients
    with pytest.raises(RuntimeError, match="released"):
        state.make_anchors()
    with pytest.raises(RuntimeError, match="released"):
        state.consume_gradients()
    with pytest.raises(RuntimeError, match="released"):
        state.accumulate_anchor_gradients(pending)


def test_snapshot_is_detached_compact_and_layer_ordered() -> None:
    conv_backing = (torch.arange(HIDDEN * 7, dtype=torch.float32).reshape(1, HIDDEN, 7) * 2.0).requires_grad_()
    recurrent_backing = (
        torch.arange(HIDDEN * HIDDEN * 9, dtype=torch.float32).reshape(1, HIDDEN, HIDDEN, 9) * 3.0
    ).requires_grad_()
    graph_state = GDNLayerState(
        conv=conv_backing[..., :KERNEL],
        recurrent=recurrent_backing[..., :HIDDEN],
    )

    state = GDNPrefixState(3, {5: graph_state, 1: graph_state})

    assert state.layer_numbers == (1, 5)
    assert tuple(state.layer_states) == (1, 5)
    for layer_number in state.layer_numbers:
        for tensor, backing in (
            (state.layer_states[layer_number].conv, conv_backing),
            (state.layer_states[layer_number].recurrent, recurrent_backing),
        ):
            assert not tensor.requires_grad
            assert tensor.grad_fn is None
            assert tensor.is_contiguous()
            assert tensor.data_ptr() != backing.data_ptr()


def test_gradient_accumulation_promotes_to_float32() -> None:
    state = GDNPrefixState(
        0,
        {
            1: GDNLayerState(
                conv=torch.ones(1, HIDDEN, KERNEL, dtype=torch.bfloat16), recurrent=layer_state().recurrent
            )
        },
    )
    anchors = state.make_anchors()
    backward_state(anchors.layer_states[1])
    state.accumulate_anchor_gradients(anchors)

    gradients = state.consume_gradients()
    assert gradients[1].conv.dtype == torch.float32
    assert gradients[1].recurrent.dtype == torch.float32
    assert torch.equal(gradients[1].conv, torch.ones(1, HIDDEN, KERNEL))


def test_missing_anchor_gradient_is_rejected() -> None:
    state = GDNPrefixState(0, {1: layer_state(), 2: layer_state(2.0)})
    anchors = state.make_anchors()
    anchors.layer_states[1].conv.sum().backward()

    with pytest.raises(RuntimeError, match="gradient is missing"):
        state.accumulate_anchor_gradients(anchors)


def test_conv_dtype_must_match_the_expected_model_dtype() -> None:
    """A push snapshot is rejected when its conv dtype cannot continue the model."""

    state = GDNLayerState(
        conv=torch.ones(1, HIDDEN, KERNEL, dtype=torch.float32),
        recurrent=torch.ones(1, HIDDEN, HIDDEN, dtype=torch.float32),
    )

    with pytest.raises(ValueError, match=r"layer 1 GDN conv dtype.*torch\.bfloat16.*torch\.float32"):
        GDNPrefixState(0, {1: state}, expected_conv_dtype=torch.bfloat16)


def test_recurrent_dtype_must_be_float32() -> None:
    state = GDNLayerState(
        conv=torch.ones(1, HIDDEN, KERNEL, dtype=torch.bfloat16),
        recurrent=torch.ones(1, HIDDEN, HIDDEN, dtype=torch.bfloat16),
    )

    with pytest.raises(ValueError, match=r"layer 1 GDN recurrent dtype must be torch\.float32"):
        GDNPrefixState(0, {1: state})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matching_conv_and_recurrent_dtypes_are_accepted(dtype: torch.dtype) -> None:
    state = GDNLayerState(
        conv=torch.ones(1, HIDDEN, KERNEL, dtype=dtype),
        recurrent=torch.ones(1, HIDDEN, HIDDEN, dtype=torch.float32),
    )

    accepted = GDNPrefixState(0, {1: state}, expected_conv_dtype=dtype)

    assert accepted.layer_states[1].conv.dtype is dtype
    assert accepted.layer_states[1].recurrent.dtype is torch.float32
