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

"""CPU contracts for the GDN layer's TPR-context forward dispatch."""

import pytest
import torch
from gdn_test_helpers import layer_state
from verl_tpr.context import TPRAttentionContext, use_tpr_attention_context
from verl_tpr.gdn import _dispatch_to_tpr_context
from verl_tpr.gdn_state import GDNLayerState


class _StubGDNLayer:
    """Stand-in exposing exactly the attributes the dispatch is allowed to touch."""

    def __init__(
        self,
        layer_number: int,
        *,
        output: torch.Tensor,
        final_state: GDNLayerState | None,
    ) -> None:
        self.layer_number = layer_number
        self.output = output
        self.final_state = final_state
        self.calls: list[tuple[torch.Tensor, GDNLayerState | None, int, bool]] = []

    def forward_with_state(
        self,
        hidden_states: torch.Tensor,
        initial_state: GDNLayerState | None,
        *,
        logical_length: int,
        output_final_state: bool,
    ) -> tuple[tuple[torch.Tensor, None], GDNLayerState | None]:
        self.calls.append((hidden_states, initial_state, logical_length, output_final_state))
        if output_final_state:
            return (self.output, None), self.final_state
        return (self.output, None), None


def _hidden(length: int = 3) -> torch.Tensor:
    return torch.zeros(length, 1, 4)


def test_no_context_requests_the_native_path() -> None:
    layer = _StubGDNLayer(1, output=_hidden(), final_state=None)

    assert _dispatch_to_tpr_context(layer, _hidden()) is None
    assert layer.calls == []


def test_dispatch_passes_the_parent_state_and_logical_length() -> None:
    initial = layer_state()
    output = _hidden()
    layer = _StubGDNLayer(5, output=output, final_state=None)
    context = TPRAttentionContext(prefix_length=4, suffix_length=3, initial_gdn_states={5: initial})

    with use_tpr_attention_context(context):
        result = _dispatch_to_tpr_context(layer, _hidden())

    assert result is not None
    assert result[0] is output and result[1] is None
    assert len(layer.calls) == 1
    hidden_states, observed_initial, logical_length, output_final_state = layer.calls[0]
    assert hidden_states.shape == (3, 1, 4)
    assert observed_initial is initial
    assert logical_length == 3
    assert output_final_state is False


def test_capture_on_registers_the_final_state_once() -> None:
    final_state = layer_state(3.0)
    layer = _StubGDNLayer(5, output=_hidden(), final_state=final_state)
    context = TPRAttentionContext(prefix_length=0, suffix_length=3, capture_gdn_final_state=True)

    with use_tpr_attention_context(context):
        result = _dispatch_to_tpr_context(layer, _hidden())

    assert result is not None
    assert context.new_gdn_states[5] is final_state
    assert layer.calls[0][3] is True

    # A second forward for the same layer must fail at registration, not silently overwrite.
    with use_tpr_attention_context(context), pytest.raises(RuntimeError, match="already recorded"):
        _dispatch_to_tpr_context(layer, _hidden())


def test_capture_off_registers_nothing() -> None:
    layer = _StubGDNLayer(1, output=_hidden(), final_state=layer_state())
    context = TPRAttentionContext(prefix_length=0, suffix_length=3)

    with use_tpr_attention_context(context):
        _dispatch_to_tpr_context(layer, _hidden())

    assert context.new_gdn_states == {}


def test_capture_on_without_a_final_state_is_rejected() -> None:
    layer = _StubGDNLayer(1, output=_hidden(), final_state=None)
    context = TPRAttentionContext(prefix_length=0, suffix_length=3, capture_gdn_final_state=True)

    with use_tpr_attention_context(context), pytest.raises(RuntimeError, match="layer 1 .* GDN final state"):
        _dispatch_to_tpr_context(layer, _hidden())


def test_forward_delegates_to_the_native_path_without_a_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from verl_tpr.gdn import TPRGatedDeltaNet

    native_result = (torch.zeros(3, 1, 4), None)
    observed: dict[str, object] = {}

    def native_forward(self, hidden_states, attention_mask=None, **kwargs):
        observed["hidden_states"] = hidden_states
        observed["attention_mask"] = attention_mask
        return native_result

    monkeypatch.setattr(GatedDeltaNet, "forward", native_forward)
    layer = object.__new__(TPRGatedDeltaNet)
    hidden = _hidden()

    assert TPRGatedDeltaNet.forward(layer, hidden, attention_mask=None) is native_result
    assert observed["hidden_states"] is hidden


def test_forward_returns_the_dispatch_result_when_a_context_is_active(monkeypatch: pytest.MonkeyPatch) -> None:
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from verl_tpr import gdn as gdn_module
    from verl_tpr.gdn import TPRGatedDeltaNet

    sentinel = object()
    monkeypatch.setattr(gdn_module, "_dispatch_to_tpr_context", lambda layer, hidden: sentinel)
    monkeypatch.setattr(GatedDeltaNet, "forward", lambda *args, **kwargs: pytest.fail("native path must not run"))
    layer = object.__new__(TPRGatedDeltaNet)

    assert TPRGatedDeltaNet.forward(layer, _hidden(), attention_mask=None) is sentinel
