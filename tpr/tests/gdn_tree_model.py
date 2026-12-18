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

"""Deterministic tiny GDN model for driving tree execution tests on CPU.

The model depends only on PyTorch: no Megatron, Bridge, MindSpeed, or real
weights.  ``SyntheticGDNLayer`` mirrors the continuation-state protocol of
``TPRGatedDeltaNet.forward_with_state`` so ``SegmentExecutor`` can drive it,
and ``build_tiny_gdn_model`` assembles the embedding, decoder layers, and
output projection that ``prepare_replay_model`` expects.

The recurrent state is the single-head ``[1, hidden, hidden]`` layout: one
value head whose key and value dimensions both equal ``hidden_size``.  The
convolution state is ``[1, hidden_size, conv_kernel_size]`` and stores the most
recent convolution inputs; only the newest ``conv_kernel_size - 1`` of them
participate in continuing the causal convolution.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from verl_tpr.context import get_tpr_attention_context
from verl_tpr.gdn_state import GDNLayerState

DEFAULT_VOCAB_SIZE = 64
DEFAULT_CONV_KERNEL_SIZE = 4


def _deterministic_parameter(*shape: int, scale: float) -> Tensor:
    """Build a deterministic parameter tensor without touching global RNG state."""

    count = 1
    for dimension in shape:
        count *= dimension
    return torch.linspace(-scale, scale, count, dtype=torch.float32).reshape(shape)


class SyntheticGDNLayer(nn.Module):
    """A causal convolution plus gated recursion with real GDN state semantics.

    Args:
        layer_number: Positive Megatron layer number reported to the executor.
        hidden_size: Channel count of the convolution and recurrence.
        conv_kernel_size: Causal convolution width, four by default.
    """

    def __init__(
        self, layer_number: int, hidden_size: int, *, conv_kernel_size: int = DEFAULT_CONV_KERNEL_SIZE
    ) -> None:
        super().__init__()
        if type(layer_number) is not int or layer_number <= 0:
            raise ValueError(f"layer_number must be a positive integer, got {layer_number!r}")
        if type(hidden_size) is not int or hidden_size <= 0:
            raise ValueError(f"hidden_size must be a positive integer, got {hidden_size!r}")
        if type(conv_kernel_size) is not int or conv_kernel_size <= 0:
            raise ValueError(f"conv_kernel_size must be a positive integer, got {conv_kernel_size!r}")
        self.layer_number = layer_number
        self.tpr_state_type = "gdn"
        self.hidden_size = hidden_size
        self.conv_kernel_size = conv_kernel_size
        self.conv_weight = nn.Parameter(_deterministic_parameter(hidden_size, 1, conv_kernel_size, scale=0.5))
        self.query_weight = nn.Parameter(_deterministic_parameter(hidden_size, hidden_size, scale=0.1))
        self.key_weight = nn.Parameter(_deterministic_parameter(hidden_size, hidden_size, scale=0.1))
        self.value_weight = nn.Parameter(_deterministic_parameter(hidden_size, hidden_size, scale=0.1))
        self.gate_weight = nn.Parameter(_deterministic_parameter(hidden_size, hidden_size, scale=0.1))
        self.output_weight = nn.Parameter(_deterministic_parameter(hidden_size, hidden_size, scale=0.1))

    def forward(self, hidden_states: Tensor, attention_mask: Tensor | None = None, **kwargs: Any) -> Tensor:
        """Continue from the active TPR context, mirroring ``TPRGatedDeltaNet.forward``.

        ``SegmentExecutor`` supplies the direct parent's per-layer state through
        its context; without one this layer is a root segment.  A no-grad Push
        requests the final state, and a replay requests it as the root that
        receives a child's relayed gradients.
        """

        context = get_tpr_attention_context()
        logical_length = hidden_states.shape[0]
        if context is None:
            output, _ = self.forward_with_state(
                hidden_states,
                None,
                logical_length=logical_length,
                output_final_state=False,
            )
            return output
        output, final_state = self.forward_with_state(
            hidden_states,
            context.get_initial_gdn_state(self.layer_number),
            logical_length=logical_length,
            output_final_state=context.capture_gdn_final_state,
        )
        if context.capture_gdn_final_state:
            if final_state is None:
                raise RuntimeError(f"layer {self.layer_number} requested a GDN final state but returned none")
            context.set_new_gdn_state(self.layer_number, final_state)
        return output

    def forward_with_state(
        self,
        hidden_states: Tensor,
        initial_state: GDNLayerState | None,
        *,
        logical_length: int,
        output_final_state: bool,
    ) -> tuple[Tensor, GDNLayerState | None]:
        """Run one segment and optionally return its graph-carrying final state.

        Args:
            hidden_states: Unpadded ``[logical_length, 1, hidden_size]`` input.
            initial_state: Direct parent's final state, or ``None`` for a root.
            logical_length: True token count of this segment.
            output_final_state: Whether to return the segment's final state.

        Returns:
            ``(output, None)`` or ``(output, GDNLayerState(conv, recurrent))``
            with the final state still attached to the autograd graph.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If the logical length or tensor layout is invalid, or
                the initial state does not match this layer.
        """

        if type(logical_length) is not int or logical_length <= 0:
            raise ValueError(f"logical_length must be a positive integer, got {logical_length!r}")
        if not isinstance(hidden_states, Tensor):
            raise TypeError(f"hidden_states must be a torch tensor, got {type(hidden_states).__name__}")
        if hidden_states.shape != (logical_length, 1, self.hidden_size):
            raise ValueError(
                f"hidden_states must be [{logical_length}, 1, {self.hidden_size}], got {tuple(hidden_states.shape)}"
            )
        if not hidden_states.is_floating_point():
            raise ValueError("hidden_states must be a floating-point tensor")
        conv_state = recurrent_state = None
        if initial_state is not None:
            if not isinstance(initial_state, GDNLayerState):
                raise TypeError(f"initial_state must be GDNLayerState, got {type(initial_state).__name__}")
            conv_state, recurrent_state = self._validate_state(initial_state, hidden_states)
        hidden = hidden_states.reshape(logical_length, self.hidden_size)
        convolved, final_conv = self._causal_convolution(hidden, conv_state)
        output, final_recurrent = self._gated_recursion(convolved, recurrent_state)
        output = F.linear(output, self.output_weight).reshape(logical_length, 1, self.hidden_size)
        if not output_final_state:
            return output, None
        return output, GDNLayerState(conv=final_conv, recurrent=final_recurrent)

    def _validate_state(self, state: GDNLayerState, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
        expected_conv = (1, self.hidden_size, self.conv_kernel_size)
        expected_recurrent = (1, self.hidden_size, self.hidden_size)
        if not isinstance(state.conv, Tensor) or not isinstance(state.recurrent, Tensor):
            raise TypeError("GDN conv and recurrent states must be torch tensors")
        if tuple(state.conv.shape) != expected_conv or state.conv.dtype != hidden_states.dtype:
            raise ValueError(
                f"GDN conv state must be {expected_conv} with dtype {hidden_states.dtype}, "
                f"got {tuple(state.conv.shape)} and {state.conv.dtype}"
            )
        if tuple(state.recurrent.shape) != expected_recurrent or state.recurrent.dtype != torch.float32:
            raise ValueError(
                f"GDN recurrent state must be {expected_recurrent} with dtype torch.float32, "
                f"got {tuple(state.recurrent.shape)} and {state.recurrent.dtype}"
            )
        if state.conv.device != hidden_states.device or state.recurrent.device != hidden_states.device:
            raise ValueError("GDN continuation states must live on the input device")
        return state.conv, state.recurrent

    def _causal_convolution(self, hidden: Tensor, conv_state: Tensor | None) -> tuple[Tensor, Tensor]:
        sequence = hidden.transpose(0, 1).unsqueeze(0)
        if conv_state is None:
            conv_state = sequence.new_zeros((1, self.hidden_size, self.conv_kernel_size))
        padded = torch.cat((conv_state, sequence), dim=-1)
        convolved = F.conv1d(padded, self.conv_weight, groups=self.hidden_size)
        return F.silu(convolved[:, :, 1:].transpose(1, 2)[0]), padded[:, :, -self.conv_kernel_size :]

    def _gated_recursion(self, convolved: Tensor, recurrent_state: Tensor | None) -> tuple[Tensor, Tensor]:
        query = F.linear(convolved, self.query_weight)
        key = F.linear(convolved, self.key_weight)
        value = F.linear(convolved, self.value_weight)
        gate = torch.sigmoid(F.linear(convolved, self.gate_weight)).to(torch.float32)
        state = (
            torch.zeros((self.hidden_size, self.hidden_size), dtype=torch.float32, device=convolved.device)
            if recurrent_state is None
            else recurrent_state[0]
        )
        outputs = []
        for index in range(convolved.shape[0]):
            decay = gate[index].unsqueeze(-1)
            update = key[index].to(torch.float32).unsqueeze(-1) * value[index].to(torch.float32).unsqueeze(0)
            state = decay * state + (1.0 - decay) * update
            outputs.append(query[index].to(torch.float32) @ state)
        return torch.stack(outputs, dim=0).to(convolved.dtype), state.unsqueeze(0)


class _RMSNorm(nn.Module):
    """Deterministic RMSNorm with a learnable scale and no bias."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: Tensor) -> Tensor:
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance + self.eps).to(hidden_states.dtype)
        return normalized * self.weight


class _GDNDecoderLayer(nn.Module):
    """Expose one GDN layer under Megatron's ``self_attention`` attribute."""

    def __init__(self, self_attention: SyntheticGDNLayer) -> None:
        super().__init__()
        self.self_attention = self_attention


class _GDNDecoder(nn.Module):
    """Hold the decoder layers that ``prepare_replay_model`` inspects."""

    def __init__(self, layers: Sequence[SyntheticGDNLayer]) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_GDNDecoderLayer(layer) for layer in layers])


class DeterministicRotaryEmbedding(nn.Module):
    """Deterministic 1D rotary frequencies shaped ``[length, 1, 1, rotary_dim]``.

    ``prepare_replay_model`` currently requires a callable ``rotary_pos_emb``
    even for a pure GDN model; stage 1B.3 removes that requirement.  The extra
    arguments follow the Megatron ``RotaryEmbedding`` call convention used by
    ``build_suffix_rotary_pos_emb`` and are ignored here.
    """

    def __init__(self, rotary_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if type(rotary_dim) is not int or rotary_dim <= 0 or rotary_dim % 2:
            raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim!r}")
        exponents = torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim
        self.register_buffer("inv_freq", 1.0 / base**exponents, persistent=False)

    def forward(
        self,
        length: int,
        offset: int = 0,
        packed_seq: bool = False,
        cp_group: object | None = None,
    ) -> Tensor:
        if type(length) is not int or length <= 0:
            raise ValueError(f"length must be a positive integer, got {length!r}")
        if type(offset) is not int or offset < 0:
            raise ValueError(f"offset must be a non-negative integer, got {offset!r}")
        positions = torch.arange(offset, offset + length, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        frequencies = torch.outer(positions, self.inv_freq)
        return torch.cat((frequencies, frequencies), dim=-1)[:, None, None, :]


class TinyGDNModel(nn.Module):
    """Embedding, synthetic GDN decoder layers, RMSNorm, and an output projection.

    Args:
        hidden_size: Channel count shared by the embedding and every layer.
        vocab_size: Fake vocabulary size; the output projection uses it too.
        layer_numbers: Megatron layer numbers, in decoder order.
        conv_kernel_size: Causal convolution width of every GDN layer.
        rotary_dim: Even rotary dimension of the dummy ``rotary_pos_emb``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        layer_numbers: Sequence[int],
        conv_kernel_size: int,
        rotary_dim: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.embedding = nn.Parameter(_deterministic_parameter(vocab_size, hidden_size, scale=0.1))
        self.decoder = _GDNDecoder(
            [
                SyntheticGDNLayer(layer_number, hidden_size, conv_kernel_size=conv_kernel_size)
                for layer_number in layer_numbers
            ]
        )
        self.final_norm = _RMSNorm(hidden_size)
        self.output_projection = nn.Parameter(_deterministic_parameter(vocab_size, hidden_size, scale=0.1))
        self.rotary_pos_emb = DeterministicRotaryEmbedding(rotary_dim)

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Return fake-vocabulary logits ``[1, sequence, vocab_size]``.

        ``position_ids`` and ``attention_mask`` are accepted for the executor's
        call signature and ignored: the synthetic GDN recurrence has no
        positional encoding and always attends causally.
        """

        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("input_ids must be a [1, sequence] token tensor")
        if input_ids.numel() == 0:
            raise ValueError("input_ids must contain at least one token")
        hidden = F.embedding(input_ids, self.embedding).transpose(0, 1)
        for layer in self.decoder.layers:
            hidden = layer.self_attention(hidden)
        hidden = self.final_norm(hidden.transpose(0, 1))
        return F.linear(hidden, self.output_projection)


def build_tiny_gdn_model(
    *,
    hidden_size: int = 32,
    num_layers: int = 1,
    layer_numbers: Sequence[int] | None = None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    conv_kernel_size: int = DEFAULT_CONV_KERNEL_SIZE,
    rotary_dim: int | None = None,
) -> TinyGDNModel:
    """Build a deterministic GDN-only replay model.

    Args:
        hidden_size: Channel count of the embedding and every GDN layer.
        num_layers: Decoder depth used when ``layer_numbers`` is omitted.
        layer_numbers: Explicit Megatron layer numbers, overriding
            ``num_layers``; defaults to ``1..num_layers``.
        vocab_size: Fake vocabulary size.
        conv_kernel_size: Causal convolution width of every GDN layer.
        rotary_dim: Dummy rotary dimension; defaults to an even size derived
            from ``hidden_size``.

    Returns:
        A :class:`TinyGDNModel` with ``decoder.layers`` and a callable
        ``rotary_pos_emb``, ready for ``prepare_replay_model``.

    Raises:
        ValueError: If the hidden size, vocabulary size, layer numbers, or
            convolution width are invalid.
    """

    if type(hidden_size) is not int or hidden_size < 2:
        raise ValueError(f"hidden_size must be an integer >= 2, got {hidden_size!r}")
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
    if type(conv_kernel_size) is not int or conv_kernel_size <= 0:
        raise ValueError(f"conv_kernel_size must be a positive integer, got {conv_kernel_size!r}")
    numbers = tuple(range(1, num_layers + 1)) if layer_numbers is None else tuple(layer_numbers)
    if not numbers or any(type(number) is not int or number <= 0 for number in numbers):
        raise ValueError(f"layer_numbers must contain positive integers, got {numbers}")
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"layer_numbers must be unique, got {numbers}")
    if rotary_dim is None:
        rotary_dim = hidden_size if hidden_size % 2 == 0 else hidden_size - 1
    return TinyGDNModel(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        layer_numbers=numbers,
        conv_kernel_size=conv_kernel_size,
        rotary_dim=rotary_dim,
    )
