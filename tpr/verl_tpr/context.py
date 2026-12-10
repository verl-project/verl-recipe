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

"""Per-forward bridge between the Engine executor and Megatron attention layers.

The Engine state.py owns long-lived KV and delayed gradients. Push forwards
can compact graph-free KV as each layer completes, avoiding QKV storage pinned
by value views until the end of the entire model forward. Pop forwards retain
the original tensors and their autograd graphs.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

import torch
from torch import Tensor

from .gdn_state import GDNLayerState

KVPair = tuple[Tensor, Tensor]
RotaryPosEmb = Tensor | tuple[Tensor, Tensor]


def _compact_kv_tensor(tensor: Tensor) -> Tensor:
    """Release oversized/view storage without copying an already compact tensor."""

    if (
        tensor.is_contiguous()
        and tensor.storage_offset() == 0
        and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    ):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


class TPRAttentionBackend(Protocol):
    """Rank-local backend supplied by Engine Ring CP when CP > 1."""

    @property
    def global_prefix_length(self) -> int: ...

    @property
    def global_suffix_length(self) -> int: ...

    @property
    def local_suffix_length(self) -> int: ...

    @property
    def parallel_size(self) -> int: ...

    def attention(
        self,
        layer_number: int,
        query: Tensor,
        new_key: Tensor,
        new_value: Tensor,
        *,
        softmax_scale: float | None,
    ) -> Tensor: ...


def _validate_layer_number(layer: int) -> None:
    if type(layer) is not int or layer <= 0:
        raise ValueError(f"layer_number must be a positive integer, got {layer!r}")


def _validate_kv_pair(
    layer: int,
    key: Tensor,
    value: Tensor,
    *,
    expected_sequence_length: int,
    kind: str,
) -> None:
    if not isinstance(key, Tensor) or not isinstance(value, Tensor):
        raise TypeError(f"layer {layer} {kind} K/V must be torch tensors")
    if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
        raise ValueError(f"layer {layer} {kind} K/V must share shape [sequence, batch, heads, head_dim]")
    if key.shape[0] != expected_sequence_length:
        raise ValueError(
            f"layer {layer} {kind} KV sequence length must be {expected_sequence_length}, got {key.shape[0]}"
        )
    if key.shape[1] != 1:
        raise ValueError(f"layer {layer} {kind} KV batch size must be 1, got {key.shape[1]}")
    if key.device != value.device or key.dtype != value.dtype:
        raise ValueError(f"layer {layer} {kind} K/V device and dtype must match")


def _assert_layers(actual: Mapping[int, object], expected: Iterable[int], *, kind: str) -> None:
    expected_set = set(expected)
    for layer in expected_set:
        _validate_layer_number(layer)
    if set(actual) != expected_set:
        raise RuntimeError(
            f"new {kind} layer mismatch: missing={sorted(expected_set - set(actual))}, "
            f"unexpected={sorted(set(actual) - expected_set)}"
        )


@dataclass(slots=True, weakref_slot=True)
class TPRAttentionContext:
    """One Segment forward: Prefix KV in, RoPE/backend in, per-layer new KV out."""

    prefix_length: int
    suffix_length: int
    past_key_values: Mapping[int, KVPair] = field(default_factory=dict)
    suffix_rotary_pos_emb: RotaryPosEmb | None = None
    attention_backend: TPRAttentionBackend | None = None

    compact_new_kv: bool = False
    # CP1 SP may pad the physical suffix; suffix_length stays logical.
    local_physical_suffix_length: int | None = None
    # A GDN segment continues from its direct parent's per-layer final state.
    initial_gdn_states: Mapping[int, GDNLayerState] = field(default_factory=dict)
    capture_gdn_final_state: bool = False
    # Expected convolution-state dtype; the model's hidden dtype, so Push can
    # reject a snapshot that would not feed back into the layer.
    gdn_conv_dtype: torch.dtype | None = None
    _new_key_values: dict[int, KVPair] = field(default_factory=dict, init=False, repr=False)
    _new_gdn_states: dict[int, GDNLayerState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("prefix_length", self.prefix_length, 0),
            ("suffix_length", self.suffix_length, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
        if self.local_physical_suffix_length is not None:
            if type(self.local_physical_suffix_length) is not int or self.local_physical_suffix_length < 1:
                raise ValueError("local_physical_suffix_length must be a positive integer")
            if self.attention_backend is None and self.local_physical_suffix_length < self.suffix_length:
                raise ValueError("CP1 local physical suffix length cannot be shorter than its logical Segment")
        if not isinstance(self.compact_new_kv, bool):
            raise TypeError("compact_new_kv must be a bool")
        if not isinstance(self.capture_gdn_final_state, bool):
            raise TypeError("capture_gdn_final_state must be a bool")
        if self.gdn_conv_dtype is not None and not isinstance(self.gdn_conv_dtype, torch.dtype):
            raise TypeError(f"gdn_conv_dtype must be a torch.dtype or None, got {type(self.gdn_conv_dtype).__name__}")
        if self.prefix_length == 0:
            if self.past_key_values:
                raise ValueError("past_key_values must be empty when prefix_length is 0")

        if not isinstance(self.initial_gdn_states, Mapping):
            raise TypeError(f"initial_gdn_states must be a mapping, got {type(self.initial_gdn_states).__name__}")
        for layer_number, gdn_state in self.initial_gdn_states.items():
            _validate_layer_number(layer_number)
            if not isinstance(gdn_state, GDNLayerState):
                raise TypeError(
                    f"layer {layer_number} initial GDN state must be GDNLayerState, got {type(gdn_state).__name__}"
                )
        self.initial_gdn_states = MappingProxyType(dict(self.initial_gdn_states))

        backend = self.attention_backend
        if backend is not None:
            required = (
                "global_prefix_length",
                "global_suffix_length",
                "local_suffix_length",
                "parallel_size",
                "attention",
            )
            missing = [name for name in required if not hasattr(backend, name)]
            if missing or not callable(getattr(backend, "attention", None)):
                raise TypeError(f"attention_backend must implement TPRAttentionBackend; missing={missing}")
            if self.past_key_values:
                raise ValueError("past_key_values must be empty when an attention_backend is active")
            if (backend.global_prefix_length, backend.global_suffix_length) != (self.prefix_length, self.suffix_length):
                raise ValueError("attention backend Prefix/Suffix lengths must match TPRAttentionContext")
            if backend.local_suffix_length <= 0:
                raise ValueError("attention backend local suffix length must be positive")

        for layer, pair in self.past_key_values.items():
            _validate_layer_number(layer)
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(f"layer {layer} past KV must be a (key, value) tuple")
            _validate_kv_pair(layer, *pair, expected_sequence_length=self.prefix_length, kind="past")
        self.past_key_values = MappingProxyType(dict(self.past_key_values))

    @property
    def local_suffix_length(self) -> int:
        if self.attention_backend is not None:
            return self.attention_backend.local_suffix_length
        return self.suffix_length if self.local_physical_suffix_length is None else self.local_physical_suffix_length

    def new_collector(self) -> TPRAttentionContext:
        """Collect checkpoint K/V while sharing immutable prefix state.

        The no-grad Push context owns any KV compaction. Replay collectors
        must keep their gradient-carrying side outputs without compaction.
        GDN state follows the same rule: a replay that dropped the initial
        states would rerun the segment as a root and silently lose the
        continuation, so the GDN fields are copied as-is.
        """
        return TPRAttentionContext(
            prefix_length=self.prefix_length,
            suffix_length=self.suffix_length,
            past_key_values=self.past_key_values,
            suffix_rotary_pos_emb=self.suffix_rotary_pos_emb,
            attention_backend=self.attention_backend,
            compact_new_kv=False,
            local_physical_suffix_length=self.local_physical_suffix_length,
            initial_gdn_states=self.initial_gdn_states,
            capture_gdn_final_state=self.capture_gdn_final_state,
            gdn_conv_dtype=self.gdn_conv_dtype,
        )

    @property
    def new_key_values(self) -> Mapping[int, KVPair]:
        return MappingProxyType(self._new_key_values)

    def get_past_kv(self, layer_number: int) -> KVPair | None:
        _validate_layer_number(layer_number)
        if self.attention_backend is not None:
            raise RuntimeError("sharded attention must obtain prefix state from its attention backend")
        if self.prefix_length == 0:
            return None
        try:
            return self.past_key_values[layer_number]
        except KeyError as exc:
            raise KeyError(f"missing past KV for layer {layer_number}") from exc

    def set_new_kv(self, layer_number: int, key: Tensor, value: Tensor) -> None:
        _validate_layer_number(layer_number)
        if layer_number in self._new_key_values:
            raise RuntimeError(f"new KV for layer {layer_number} was already recorded")
        _validate_kv_pair(
            layer_number,
            key,
            value,
            expected_sequence_length=self.local_suffix_length,
            kind="new",
        )
        if self.compact_new_kv:
            if torch.is_grad_enabled():
                raise RuntimeError("compact_new_kv requires a no-grad Push forward")
            key, value = (_compact_kv_tensor(tensor.detach()) for tensor in (key, value))
        self._new_key_values[layer_number] = (key, value)

    def assert_new_kv_layers(self, expected_layer_numbers: Iterable[int]) -> None:
        _assert_layers(self._new_key_values, expected_layer_numbers, kind="KV")

    @property
    def new_gdn_states(self) -> Mapping[int, GDNLayerState]:
        """This forward's recorded per-layer final states, read-only."""

        return MappingProxyType(self._new_gdn_states)

    def get_initial_gdn_state(self, layer_number: int) -> GDNLayerState | None:
        """The direct parent's final state for ``layer_number``, or ``None`` for a root.

        A GDN layer can only continue from the same layer's parent state. Raising
        on a missing layer keeps a mis-classified decoder from silently rerunning
        the segment from a fresh state.
        """
        _validate_layer_number(layer_number)
        if not self.initial_gdn_states:
            return None
        try:
            return self.initial_gdn_states[layer_number]
        except KeyError as exc:
            raise KeyError(f"missing initial GDN state for layer {layer_number}") from exc

    def set_new_gdn_state(self, layer_number: int, state: GDNLayerState) -> None:
        """Record this forward's final state for ``layer_number`` exactly once."""
        _validate_layer_number(layer_number)
        if not isinstance(state, GDNLayerState):
            raise TypeError(f"layer {layer_number} new GDN state must be GDNLayerState, got {type(state).__name__}")
        if not self.capture_gdn_final_state:
            raise RuntimeError(
                f"layer {layer_number} cannot record a GDN final state when capture_gdn_final_state is False"
            )
        if layer_number in self._new_gdn_states:
            raise RuntimeError(f"new GDN state for layer {layer_number} was already recorded")
        self._new_gdn_states[layer_number] = state

    def assert_new_gdn_layers(self, expected_layer_numbers: Iterable[int]) -> None:
        _assert_layers(self._new_gdn_states, expected_layer_numbers, kind="GDN")


_CURRENT: ContextVar[TPRAttentionContext | None] = ContextVar("tpr_attention_context", default=None)


def get_tpr_attention_context() -> TPRAttentionContext | None:
    return _CURRENT.get()


@contextmanager
def use_tpr_attention_context(context: TPRAttentionContext) -> Iterator[TPRAttentionContext]:
    if not isinstance(context, TPRAttentionContext):
        raise TypeError(f"context must be TPRAttentionContext, got {type(context).__name__}")
    token = _CURRENT.set(context)
    try:
        yield context
    finally:
        _CURRENT.reset(token)
