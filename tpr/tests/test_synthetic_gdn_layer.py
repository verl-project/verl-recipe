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

"""CPU contracts for the deterministic synthetic GDN layer used by tree tests."""

import pytest
import torch
from gdn_tree_model import SyntheticGDNLayer
from verl_tpr.gdn_state import GDNLayerState


def test_synthetic_layer_continuation_matches_a_whole_segment() -> None:
    layer = SyntheticGDNLayer(1, hidden_size=8)
    hidden = torch.linspace(-1.0, 1.0, 10 * 8).reshape(10, 1, 8).requires_grad_(True)

    full_output, full_state = layer.forward_with_state(hidden, None, logical_length=10, output_final_state=True)
    first_output, first_state = layer.forward_with_state(hidden[:4], None, logical_length=4, output_final_state=True)
    second_output, second_state = layer.forward_with_state(
        hidden[4:], first_state, logical_length=6, output_final_state=True
    )

    assert full_state is not None and second_state is not None
    # The convolution state is pure concatenation and slicing, so it must match
    # bit for bit. Projections run through GEMMs with different batch shapes
    # for the split and whole cases, which can differ at ~1e-11 on the outputs.
    assert torch.equal(second_state.conv, full_state.conv)
    torch.testing.assert_close(torch.cat((first_output, second_output)), full_output, atol=1e-9, rtol=0)
    torch.testing.assert_close(second_state.recurrent, full_state.recurrent, atol=1e-9, rtol=0)
    assert second_state.recurrent.requires_grad and second_state.conv.grad_fn is not None

    output, final_state = layer.forward_with_state(hidden, None, logical_length=10, output_final_state=False)
    assert final_state is None
    assert output.requires_grad
    assert torch.equal(output, full_output)

    repeated_output, repeated_state = layer.forward_with_state(hidden, None, logical_length=10, output_final_state=True)
    assert repeated_state is not None
    assert torch.equal(repeated_output, full_output)
    assert torch.equal(repeated_state.conv, full_state.conv)
    assert torch.equal(repeated_state.recurrent, full_state.recurrent)


def test_synthetic_layer_rejects_invalid_inputs() -> None:
    layer = SyntheticGDNLayer(1, hidden_size=8)
    hidden = torch.zeros(5, 1, 8)

    with pytest.raises(ValueError, match="logical_length"):
        layer.forward_with_state(hidden, None, logical_length=0, output_final_state=False)
    with pytest.raises(ValueError, match="logical_length"):
        layer.forward_with_state(hidden, None, logical_length=5.0, output_final_state=False)
    with pytest.raises(ValueError, match="hidden_states"):
        layer.forward_with_state(hidden, None, logical_length=4, output_final_state=False)
    with pytest.raises(TypeError, match="hidden_states"):
        layer.forward_with_state([[0.0] * 8] * 5, None, logical_length=5, output_final_state=False)
    with pytest.raises(TypeError, match="initial_state"):
        layer.forward_with_state(hidden, object(), logical_length=5, output_final_state=False)

    mismatched_conv = GDNLayerState(conv=torch.zeros(1, 4, 4), recurrent=torch.zeros(1, 4, 4, dtype=torch.float32))
    with pytest.raises(ValueError, match="conv state"):
        layer.forward_with_state(hidden, mismatched_conv, logical_length=5, output_final_state=False)

    # The recurrent state is FP32 by contract; a BF16 copy must be rejected rather than silently cast.
    fp32_shape = (1, layer.hidden_size, layer.hidden_size)
    mismatched_recurrent = GDNLayerState(
        conv=torch.zeros(1, layer.hidden_size, layer.conv_kernel_size),
        recurrent=torch.zeros(1, 4, 4, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="recurrent state"):
        layer.forward_with_state(hidden, mismatched_recurrent, logical_length=5, output_final_state=False)

    bf16_recurrent = GDNLayerState(
        conv=torch.zeros(1, layer.hidden_size, layer.conv_kernel_size),
        recurrent=torch.zeros(fp32_shape, dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="recurrent state"):
        layer.forward_with_state(hidden, bf16_recurrent, logical_length=5, output_final_state=False)

    # The Conv history must keep the input dtype; a widened copy is a wiring error.
    wide_conv = GDNLayerState(
        conv=torch.zeros(1, layer.hidden_size, layer.conv_kernel_size, dtype=torch.float64),
        recurrent=torch.zeros(fp32_shape, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="conv state"):
        layer.forward_with_state(hidden, wide_conv, logical_length=5, output_final_state=False)
