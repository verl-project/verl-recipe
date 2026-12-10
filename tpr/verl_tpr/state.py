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

"""Graph-free continuation states on the DFS path, one gradient relay per segment.

A stack entry holds whatever state types its segment produced, keyed by
state-type name.  Each snapshot is graph-free, hands out independent anchors per
backward, and accumulates descendant gradients until the owning segment is
popped; the state type itself decides how its ancestors are anchored.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import count
from types import MappingProxyType
from typing import Any

import torch
from torch import Tensor

from verl_tpr.context import KVPair
from verl_tpr.context import _compact_kv_tensor as _compact_graph_free_tensor

from .gdn_state import GDNLayerState
from .ring import SequenceShard
from .tree import SegmentId, SegmentSpec, _validate_segment_id

_generations = count()


def _validate_layer_number(layer_number: int) -> None:
    if not isinstance(layer_number, int) or isinstance(layer_number, bool) or layer_number <= 0:
        raise ValueError(f"layer_number must be a positive integer, got {layer_number!r}")


def _normalize_local_kv(key_values: Mapping[int, KVPair], *, local_length: int) -> dict[int, KVPair]:
    if not isinstance(key_values, Mapping) or not key_values:
        raise ValueError("key_values must be a non-empty mapping")
    normalized, placement = {}, None
    for layer, pair in key_values.items():
        _validate_layer_number(layer)
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError(f"layer {layer} KV must be a (key, value) tuple")
        key, value = pair
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            raise TypeError(f"layer {layer} K/V must be torch tensors")
        if key.ndim != 4 or key.shape != value.shape:
            raise ValueError(f"layer {layer} K/V shapes must match [sequence, batch, heads, head_dim]")
        if key.shape[0] != local_length:
            raise ValueError(f"layer {layer} KV local sequence length must be {local_length}, got {key.shape[0]}")
        if key.shape[1] != 1:
            raise ValueError(f"layer {layer} KV batch size must be 1, got {key.shape[1]}")
        if (key.device, key.dtype) != (value.device, value.dtype):
            raise ValueError(f"layer {layer} K/V device and dtype must match")
        if any(t.requires_grad or t.grad_fn is not None for t in pair):
            raise ValueError(f"layer {layer} cached K/V must be detached and graph-free")
        if placement is not None and placement != (key.device, key.dtype):
            raise ValueError("all KV layers in a prefix state must use the same device and dtype")
        placement = key.device, key.dtype
        normalized[layer] = tuple(_compact_graph_free_tensor(t) for t in pair)
    return dict(sorted(normalized.items()))


def _normalize_gdn_layer_states(
    layer_states: Mapping[int, GDNLayerState],
    *,
    expected_conv_dtype: torch.dtype | None = None,
) -> dict[int, GDNLayerState]:
    """Detach, compact, and sort one segment's per-layer GDN continuation states.

    The convolution history must keep the model's hidden dtype while the
    recurrent state is always FP32, matching
    ``TPRGatedDeltaNet.forward_with_state``; a snapshot that violates either
    contract cannot continue the layer and is rejected here, before it reaches
    the stack.  The recurrent tensor accepts both the production
    ``[batch, heads, key, value]`` layout and the single-head
    ``[batch, key, value]`` layout used by the tree test model.

    Args:
        layer_states: Per-layer GDN states keyed by Megatron layer number.
        expected_conv_dtype: Hidden dtype of the model that will consume the
            snapshot.  ``None`` skips the conv dtype check for callers that
            build a state outside an execution context.

    Returns:
        A new mapping ordered by layer number whose tensors are graph-free and
        compactly stored.

    Raises:
        TypeError: If a value is not a :class:`GDNLayerState`, holds a
            non-tensor component, or ``expected_conv_dtype`` is not a dtype.
        ValueError: If the mapping is empty, a layer number is invalid, the
            tensor metadata is inconsistent within the segment, or a dtype
            violates the continuation contract.
    """

    if expected_conv_dtype is not None and not isinstance(expected_conv_dtype, torch.dtype):
        raise TypeError(f"expected_conv_dtype must be a torch.dtype or None, got {type(expected_conv_dtype).__name__}")
    if not isinstance(layer_states, Mapping) or not layer_states:
        raise ValueError("gdn_states must be a non-empty mapping")
    normalized: dict[int, GDNLayerState] = {}
    placement: tuple[torch.device, int] | None = None
    for layer_number, layer_state in layer_states.items():
        _validate_layer_number(layer_number)
        if not isinstance(layer_state, GDNLayerState):
            raise TypeError(f"layer {layer_number} GDN state must be GDNLayerState, got {type(layer_state).__name__}")
        conv, recurrent = layer_state.conv, layer_state.recurrent
        if not isinstance(conv, Tensor) or not isinstance(recurrent, Tensor):
            raise TypeError(f"layer {layer_number} GDN conv and recurrent must be torch tensors")
        if conv.ndim != 3:
            raise ValueError(
                f"layer {layer_number} GDN conv must have shape [batch, channels, history], got {tuple(conv.shape)}"
            )
        if recurrent.ndim not in (3, 4):
            raise ValueError(
                f"layer {layer_number} GDN recurrent must have shape [batch, heads, key, value] or "
                f"[batch, key, value], got {tuple(recurrent.shape)}"
            )
        if any(dimension <= 0 for dimension in (*conv.shape, *recurrent.shape)):
            raise ValueError(f"layer {layer_number} GDN state dimensions must be positive")
        if conv.shape[0] != recurrent.shape[0]:
            raise ValueError(f"layer {layer_number} GDN conv and recurrent batch sizes must match")
        if not conv.is_floating_point() or not recurrent.is_floating_point():
            raise ValueError(f"layer {layer_number} GDN conv and recurrent must be floating-point tensors")
        if expected_conv_dtype is not None and conv.dtype != expected_conv_dtype:
            raise ValueError(
                f"layer {layer_number} GDN conv dtype must match the model hidden dtype "
                f"{expected_conv_dtype}, got {conv.dtype}"
            )
        if recurrent.dtype != torch.float32:
            raise ValueError(f"layer {layer_number} GDN recurrent dtype must be torch.float32, got {recurrent.dtype}")
        if conv.device != recurrent.device:
            raise ValueError(f"layer {layer_number} GDN conv and recurrent devices must match")
        if placement is not None and placement != (conv.device, conv.shape[0]):
            raise ValueError("all GDN layers in a prefix state must use the same device and batch size")
        placement = conv.device, conv.shape[0]
        normalized[layer_number] = GDNLayerState(
            _compact_graph_free_tensor(conv.detach()),
            _compact_graph_free_tensor(recurrent.detach()),
        )
    return dict(sorted(normalized.items()))


@dataclass(slots=True)
class KVPrefixAnchors:
    """Independent autograd leaves sharing one segment's compact KV storage.

    Attributes:
        segment_id: Segment whose snapshot produced the leaves.
        shard: Sequence shard owned by that segment.
        generation: Snapshot generation the leaves were created from.
        key_values: Per-layer detached K/V leaves.
        consumed: Whether these leaves already submitted their gradients.
    """

    segment_id: SegmentId
    shard: SequenceShard
    generation: int
    key_values: Mapping[int, KVPair]
    consumed: bool = False


@dataclass(frozen=True, slots=True)
class PastKVAnchors:
    """The same per-segment anchors serve both local and Ring attention.

    Local attention concatenates the leaves through autograd. Ring attention
    consumes each entry directly; both relay gradients through the same stack.
    """

    entries: tuple[KVPrefixAnchors, ...]
    stack_signature: tuple[SegmentId, ...]

    @property
    def prefix_length(self) -> int:
        return sum(entry.shard.global_length for entry in self.entries)

    global_prefix_length = prefix_length

    @property
    def key_values(self) -> Mapping[int, KVPair]:
        return _concatenate_kv(tuple((entry.shard, entry.key_values) for entry in self.entries))


def _logical_cp1_kv_tensor(tensor: Tensor, shard: SequenceShard) -> Tensor:
    """Trim CP1's trailing physical padding without breaking autograd."""

    if shard.cp_size != 1:
        raise RuntimeError("logical CP1 KV trimming requires a size-one shard")
    if shard.valid_local_length != shard.global_length:
        raise RuntimeError(
            "CP1 Prefix shard must own every logical token: "
            f"valid={shard.valid_local_length}, logical={shard.global_length}"
        )
    if shard.local_length == shard.global_length:
        return tensor
    return tensor[: shard.global_length]


def _concatenate_kv(entries: tuple[tuple[SequenceShard, Mapping[int, KVPair]], ...]) -> Mapping[int, KVPair]:
    if any(shard.cp_size != 1 for shard, _ in entries):
        raise RuntimeError("sharded KV must be consumed through a context-parallel attention backend")
    if not entries:
        return MappingProxyType({})
    if len(entries) == 1:
        shard, key_values = entries[0]
        if shard.local_length == shard.global_length:
            return key_values
        return MappingProxyType(
            {
                layer: tuple(_logical_cp1_kv_tensor(tensor, shard) for tensor in pair)
                for layer, pair in key_values.items()
            }
        )

    # Trim each Segment's tail before concatenating its logical Prefix KV.
    return MappingProxyType(
        {
            layer: tuple(
                torch.cat(
                    [_logical_cp1_kv_tensor(key_values[layer][index], shard) for shard, key_values in entries],
                    dim=0,
                )
                for index in (0, 1)
            )
            for layer in entries[0][1]
        }
    )


class KVPrefixState:
    """One segment's compact post-RoPE KV and delayed descendant gradients."""

    state_kind = "kv"

    def __init__(
        self,
        segment_id: SegmentId,
        sequence_length: int,
        key_values: Mapping[int, KVPair],
        *,
        shard: SequenceShard | None = None,
    ) -> None:
        _validate_segment_id(segment_id)
        if not isinstance(sequence_length, int) or isinstance(sequence_length, bool) or sequence_length <= 0:
            raise ValueError(f"sequence_length must be positive, got {sequence_length!r}")
        self.segment_id = segment_id
        self.shard = SequenceShard.full(sequence_length) if shard is None else shard
        if not isinstance(self.shard, SequenceShard):
            raise TypeError(f"shard must implement SequenceShard, got {type(self.shard).__name__}")
        if self.shard.global_length != sequence_length:
            raise ValueError("sequence_length must match shard global_length")
        self._key_values = _normalize_local_kv(key_values, local_length=self.local_length)
        self.layer_numbers = tuple(self._key_values)
        self._gradients: dict[int, KVPair] = {}
        self.released = False
        self._gradients_consumed = False
        self._generation = next(_generations)

    @property
    def global_length(self) -> int:
        return self.shard.global_length

    @property
    def local_length(self) -> int:
        return self.shard.local_length

    @property
    def key_values(self) -> Mapping[int, KVPair]:
        self._ensure_live()
        return MappingProxyType(self._key_values)

    @classmethod
    def concatenate(cls, states: Iterable[KVPrefixState]) -> Mapping[int, KVPair]:
        """Concatenate consecutive prefix segments into one logical past KV."""

        return _concatenate_kv(tuple((state.shard, state.key_values) for state in states))

    @property
    def gradients(self) -> Mapping[int, KVPair]:
        self._ensure_live()
        return MappingProxyType(self._gradients)

    def validate(self) -> None:
        self._ensure_live()
        normalized = _normalize_local_kv(self._key_values, local_length=self.local_length)
        if tuple(normalized) != self.layer_numbers or any(
            old is not new
            for layer, pair in normalized.items()
            for old, new in zip(self._key_values[layer], pair, strict=True)
        ):
            raise RuntimeError(f"segment {self.segment_id} KV storage or layers changed")

    def validate_against_parent(self, parent: KVPrefixState) -> None:
        """Reject KV whose per-layer non-sequence shape, device, or dtype moved.

        Args:
            parent: KV state of the direct parent segment.

        Raises:
            ValueError: If a layer's K/V layout differs from the parent's.
        """

        for layer, (key, _) in self.key_values.items():
            previous = parent.key_values[layer][0]
            if key.shape[1:] != previous.shape[1:]:
                raise ValueError(f"layer {layer} KV non-sequence shape differs across segments")
            if (key.device, key.dtype) != (previous.device, previous.dtype):
                raise ValueError(f"layer {layer} KV device or dtype differs across segments")

    def make_anchors(self) -> KVPrefixAnchors:
        leaves = MappingProxyType(
            {layer: tuple(t.detach().requires_grad_(True) for t in pair) for layer, pair in self.key_values.items()}
        )
        return KVPrefixAnchors(self.segment_id, self.shard, self._generation, leaves)

    def accumulate_layer_gradients(self, layer_number: int, key_grad: Tensor, value_grad: Tensor) -> None:
        pair = self.key_values[layer_number]
        gradients = key_grad, value_grad
        for tensor, gradient in zip(pair, gradients, strict=True):
            if gradient.shape != tensor.shape:
                raise ValueError(f"segment {self.segment_id} layer {layer_number} gradient shape mismatch")
            if (gradient.device, gradient.dtype) != (tensor.device, tensor.dtype):
                raise ValueError(f"segment {self.segment_id} layer {layer_number} gradient device or dtype mismatch")
        if layer_number not in self._gradients:
            self._gradients[layer_number] = tuple(
                t.detach().clone(memory_format=torch.contiguous_format) for t in gradients
            )
        else:
            for buffer, gradient in zip(self._gradients[layer_number], gradients, strict=True):
                buffer.add_(gradient.detach())

    def accumulate_anchor_gradients(self, anchors: KVPrefixAnchors, *, consume: bool = False) -> None:
        """Accumulate dKV, optionally taking ownership of executor-only grads.

        A set of anchors submits once: a second submission would double-count a
        child's dKV, so it is rejected instead of being silently accumulated.

        Args:
            anchors: Leaves returned by :meth:`make_anchors` for this snapshot.
            consume: Take ownership of the leaf gradient storage instead of
                cloning it, then clear every leaf ``.grad``.

        Raises:
            TypeError: If ``anchors`` is not a :class:`KVPrefixAnchors`.
            RuntimeError: If the state has handed off its gradients, the
                anchors are stale, already submitted, or a gradient is missing.
        """

        self._ensure_live()
        if self._gradients_consumed:
            raise RuntimeError(f"KV prefix state for segment {self.segment_id} no longer accepts gradients")
        if not isinstance(anchors, KVPrefixAnchors):
            raise TypeError(f"anchors must be KVPrefixAnchors, got {type(anchors).__name__}")
        if anchors.consumed:
            raise RuntimeError(f"KV prefix anchors for segment {anchors.segment_id} were already submitted")
        if (anchors.segment_id, anchors.shard, anchors.generation) != (self.segment_id, self.shard, self._generation):
            raise RuntimeError(f"KV prefix anchors for segment {anchors.segment_id} are stale")
        if tuple(anchors.key_values) != self.layer_numbers:
            raise RuntimeError(f"KV prefix anchor layers must be {self.layer_numbers}")
        owned_storage = (
            {
                (tensor.device, tensor.untyped_storage().data_ptr())
                for mapping in (self._key_values, self._gradients)
                for pair in mapping.values()
                for tensor in pair
            }
            if consume
            else set()
        )
        # Validate every layer before mutating anything: a missing gradient must
        # not leave earlier layers accumulated, which a retry would double-count.
        for layer, (key, value) in anchors.key_values.items():
            if key.grad is None or value.grad is None:
                raise RuntimeError(f"layer {layer} KV prefix anchor gradient is missing")
        for layer, (key, value) in anchors.key_values.items():
            if consume and layer not in self._gradients:
                buffers = []
                for gradient in (key.grad, value.grad):
                    buffer = _compact_graph_free_tensor(gradient.detach())
                    # Custom backward functions may reuse a buffer for K/V or
                    # multiple layers. Future accumulation needs separate owners.
                    if (buffer.device, buffer.untyped_storage().data_ptr()) in owned_storage:
                        buffer = buffer.clone(memory_format=torch.contiguous_format)
                    owned_storage.add((buffer.device, buffer.untyped_storage().data_ptr()))
                    buffers.append(buffer)
                self._gradients[layer] = tuple(buffers)
            else:
                self.accumulate_layer_gradients(layer, key.grad, value.grad)
            if consume:
                key.grad = value.grad = None
        anchors.consumed = True

    def consume_gradients(self) -> Mapping[int, KVPair]:
        """Hand the accumulated gradients to the executor exactly once.

        Returns:
            Per-layer dKV; layers that never received a gradient may be omitted.

        Raises:
            RuntimeError: If the gradients were already consumed, the snapshot
                was released, or only some layers received gradients.
        """

        self._ensure_live()
        if self._gradients_consumed:
            raise RuntimeError(f"KV prefix gradients for segment {self.segment_id} were already consumed")
        if self._gradients and set(self._gradients) != set(self.layer_numbers):
            raise RuntimeError(f"segment {self.segment_id} gradient layers must be {self.layer_numbers}")
        gradients, self._gradients = self._gradients, {}
        self._gradients_consumed = True
        self._generation = next(_generations)
        return MappingProxyType(gradients)

    def release(self) -> None:
        self._key_values.clear()
        self._gradients.clear()
        self.released = True
        self._generation = next(_generations)

    def _ensure_live(self) -> None:
        if self.released:
            raise RuntimeError(f"KV prefix state for segment {self.segment_id} has been released")


@dataclass(slots=True)
class GDNPrefixAnchors:
    """Independent autograd leaves sharing one segment's read-only GDN snapshot.

    Attributes:
        segment_id: Segment whose graph-free final states produced the leaves.
        generation: Snapshot generation the leaves were created from.
        layer_states: Per-layer GDN leaves keyed by Megatron layer number.
        consumed: Whether these leaves already submitted their gradients.
    """

    segment_id: SegmentId
    generation: int
    layer_states: Mapping[int, GDNLayerState]
    consumed: bool = False


class GDNPrefixState:
    """One segment's graph-free GDN continuation states and delayed gradients.

    The snapshot is detached, compact, and ordered by layer number.  Every
    child backward gets independent leaves from :meth:`make_anchors`; the
    resulting gradients are summed in FP32 until :meth:`consume_gradients`
    hands them to the executor exactly once.
    """

    state_kind = "gdn"

    def __init__(
        self,
        segment_id: SegmentId,
        layer_states: Mapping[int, GDNLayerState],
        *,
        expected_conv_dtype: torch.dtype | None = None,
    ) -> None:
        """Snapshot one segment's per-layer GDN continuation states.

        Args:
            segment_id: Segment that produced the states.
            layer_states: Per-layer final states keyed by Megatron layer number.
            expected_conv_dtype: Hidden dtype of the model that will continue
                from this snapshot.  When given, a conv state of any other
                dtype is rejected here rather than failing at replay.

        Raises:
            TypeError: If a state or one of its tensors has the wrong type.
            ValueError: If the mapping is empty, the tensor metadata is
                inconsistent, or a dtype violates the continuation contract.
        """

        _validate_segment_id(segment_id)
        self.segment_id = segment_id
        self._layer_states = _normalize_gdn_layer_states(layer_states, expected_conv_dtype=expected_conv_dtype)
        self.layer_numbers = tuple(self._layer_states)
        self._gradients: dict[int, GDNLayerState] = {}
        self.released = False
        self._gradients_consumed = False
        self._generation = next(_generations)

    @property
    def layer_states(self) -> Mapping[int, GDNLayerState]:
        """Read-only access to the graph-free per-layer snapshot."""

        self._ensure_live()
        return MappingProxyType(self._layer_states)

    @property
    def gradients(self) -> Mapping[int, GDNLayerState]:
        """Read-only access to the accumulated FP32 state gradients."""

        self._ensure_live()
        return MappingProxyType(self._gradients)

    def validate_against_parent(self, parent: GDNPrefixState) -> None:
        """Reject GDN states whose tensor layout, device, or dtype moved.

        Args:
            parent: GDN state of the direct parent segment.

        Raises:
            ValueError: If a layer's conv or recurrent tensor differs from the
                parent's.
        """

        for layer, state in self.layer_states.items():
            previous = parent.layer_states[layer]
            for name in ("conv", "recurrent"):
                current_tensor = getattr(state, name)
                previous_tensor = getattr(previous, name)
                if current_tensor.shape != previous_tensor.shape:
                    raise ValueError(f"layer {layer} GDN {name} shape differs across segments")
                if (current_tensor.device, current_tensor.dtype) != (previous_tensor.device, previous_tensor.dtype):
                    raise ValueError(f"layer {layer} GDN {name} device or dtype differs across segments")

    def make_anchors(self) -> GDNPrefixAnchors:
        """Create independent leaves for one child backward.

        The leaves share the snapshot's read-only storage but own separate
        ``.grad`` fields, so sibling branches never interfere.

        Returns:
            Anchors tagged with this snapshot's segment and generation.
        """

        self._ensure_live()
        leaves = {
            layer_number: GDNLayerState(
                layer_state.conv.detach().requires_grad_(True),
                layer_state.recurrent.detach().requires_grad_(True),
            )
            for layer_number, layer_state in self._layer_states.items()
        }
        return GDNPrefixAnchors(self.segment_id, self._generation, MappingProxyType(leaves))

    def accumulate_anchor_gradients(self, anchors: GDNPrefixAnchors, *, consume: bool = False) -> None:
        """Validate and accumulate one child backward's state gradients.

        Args:
            anchors: Leaves returned by :meth:`make_anchors` for this snapshot.
            consume: Take ownership of the leaf gradient storage instead of
                cloning it, then clear every leaf ``.grad``.

        Raises:
            TypeError: If ``anchors`` is not a :class:`GDNPrefixAnchors`.
            RuntimeError: If the anchors are stale, already submitted, the
                snapshot has handed off its gradients, or any component
                gradient is missing.
            ValueError: If a gradient shape, device, or dtype mismatches the
                snapshot.
        """

        self._ensure_live()
        if self._gradients_consumed:
            raise RuntimeError(f"GDN prefix state for segment {self.segment_id} no longer accepts gradients")
        if not isinstance(anchors, GDNPrefixAnchors):
            raise TypeError(f"anchors must be GDNPrefixAnchors, got {type(anchors).__name__}")
        if anchors.consumed:
            raise RuntimeError(f"GDN prefix anchors for segment {anchors.segment_id} were already submitted")
        if (anchors.segment_id, anchors.generation) != (self.segment_id, self._generation):
            raise RuntimeError(f"GDN prefix anchors for segment {anchors.segment_id} are stale")
        if tuple(anchors.layer_states) != self.layer_numbers:
            raise RuntimeError(
                f"GDN prefix anchor layers must be {self.layer_numbers}, got {tuple(anchors.layer_states)}"
            )
        for layer_number, layer_state in anchors.layer_states.items():
            snapshot = self._layer_states[layer_number]
            if layer_state.conv.grad is None or layer_state.recurrent.grad is None:
                raise RuntimeError(f"layer {layer_number} GDN prefix anchor gradient is missing")
            self._validate_gradient(layer_number, "conv", layer_state.conv.grad, snapshot.conv)
            self._validate_gradient(layer_number, "recurrent", layer_state.recurrent.grad, snapshot.recurrent)

        owned_storage = (
            {
                (tensor.device, tensor.untyped_storage().data_ptr())
                for mapping in (self._layer_states, self._gradients)
                for state in mapping.values()
                for tensor in (state.conv, state.recurrent)
            }
            if consume
            else set()
        )
        for layer_number, layer_state in anchors.layer_states.items():
            self._accumulate_layer_gradients(
                layer_number,
                layer_state.conv.grad,
                layer_state.recurrent.grad,
                consume=consume,
                owned_storage=owned_storage,
            )
            if consume:
                layer_state.conv.grad = layer_state.recurrent.grad = None
        anchors.consumed = True

    def consume_gradients(self) -> Mapping[int, GDNLayerState]:
        """Hand the accumulated gradients to the executor exactly once.

        Returns:
            FP32 per-layer gradients; layers that never received a gradient may
            be omitted.

        Raises:
            RuntimeError: If the gradients were already consumed, the snapshot
                was released, or only some layers received gradients.
        """

        self._ensure_live()
        if self._gradients_consumed:
            raise RuntimeError(f"GDN prefix gradients for segment {self.segment_id} were already consumed")
        if self._gradients and set(self._gradients) != set(self.layer_numbers):
            raise RuntimeError(f"segment {self.segment_id} GDN gradient layers must be {self.layer_numbers}")
        gradients, self._gradients = self._gradients, {}
        self._gradients_consumed = True
        self._generation = next(_generations)
        return MappingProxyType(gradients)

    def release(self) -> None:
        """Release the snapshot and any unclaimed gradients; safe to repeat."""

        if self.released:
            return
        self._layer_states.clear()
        self._gradients.clear()
        self.released = True
        self._generation = next(_generations)

    def _accumulate_layer_gradients(
        self,
        layer_number: int,
        conv_grad: Tensor,
        recurrent_grad: Tensor,
        *,
        consume: bool,
        owned_storage: set[tuple[torch.device, int]],
    ) -> None:
        if layer_number in self._gradients:
            accumulated = self._gradients[layer_number]
            accumulated.conv.add_(conv_grad.detach().to(accumulated.conv.dtype))
            accumulated.recurrent.add_(recurrent_grad.detach().to(accumulated.recurrent.dtype))
            return
        buffers = []
        for gradient in (conv_grad, recurrent_grad):
            if consume:
                buffer = _compact_graph_free_tensor(gradient.detach().to(torch.float32))
                key = (buffer.device, buffer.untyped_storage().data_ptr())
                # A custom backward may reuse one buffer for Conv/Recurrent or
                # several layers; future accumulation needs separate owners.
                if key in owned_storage:
                    buffer = buffer.clone(memory_format=torch.contiguous_format)
                    key = (buffer.device, buffer.untyped_storage().data_ptr())
                owned_storage.add(key)
            else:
                buffer = gradient.detach().to(torch.float32).clone(memory_format=torch.contiguous_format)
            buffers.append(buffer)
        self._gradients[layer_number] = GDNLayerState(buffers[0], buffers[1])

    def _validate_gradient(self, layer_number: int, name: str, gradient: Tensor, snapshot: Tensor) -> None:
        if not isinstance(gradient, Tensor):
            raise TypeError(f"layer {layer_number} GDN {name} gradient must be a torch tensor")
        if gradient.shape != snapshot.shape:
            raise ValueError(
                f"segment {self.segment_id} layer {layer_number} GDN {name} gradient shape mismatch: "
                f"expected {tuple(snapshot.shape)}, got {tuple(gradient.shape)}"
            )
        if (gradient.device, gradient.dtype) != (snapshot.device, snapshot.dtype):
            raise ValueError(
                f"segment {self.segment_id} layer {layer_number} GDN {name} gradient device or dtype mismatch"
            )
        if not gradient.is_floating_point():
            raise ValueError(
                f"segment {self.segment_id} layer {layer_number} GDN {name} gradient must be floating point"
            )

    def _ensure_live(self) -> None:
        if self.released:
            raise RuntimeError(f"GDN prefix state for segment {self.segment_id} has been released")


@dataclass(slots=True)
class KVStackEntry:
    """One DFS path segment with its per-state-type continuation states.

    ``states`` is keyed by the state type each layer caches, so adding a state
    type never changes this class: the executor asks each
    :class:`~verl_tpr.state_strategies.PrefixStateStrategy` what it collected
    and puts the non-empty results here.
    """

    segment: SegmentSpec
    states: dict[str, Any] = field(default_factory=dict)

    def state(self, state_type: str) -> Any | None:
        """The cached state of ``state_type``, or ``None`` when the segment has none."""

        return self.states.get(state_type)

    def release(self) -> None:
        """Release every cached state; safe to repeat."""

        for state in self.states.values():
            state.release()


class KVStack:
    """Own only the active root-to-parent path and its continuation states."""

    def __init__(self) -> None:
        self._entries: dict[SegmentId, KVStackEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def segment_ids(self) -> tuple[SegmentId, ...]:
        return tuple(self._entries)

    @property
    def entries(self) -> tuple[KVStackEntry, ...]:
        """The active root-to-top path as a read-only snapshot, in DFS order."""

        return tuple(self._entries.values())

    @property
    def prefix_length(self) -> int:
        return sum(entry.segment.length for entry in self._entries.values())

    def top(self) -> KVStackEntry:
        if not self._entries:
            raise RuntimeError("state stack is empty")
        return next(reversed(self._entries.values()))

    def get(self, segment_id: SegmentId) -> KVStackEntry:
        try:
            return self._entries[segment_id]
        except KeyError as exc:
            raise KeyError(f"segment {segment_id} is not on the state stack") from exc

    def push(self, segment: SegmentSpec, states: Mapping[str, Any]) -> KVStackEntry:
        """Validate and store one segment's per-state-type continuation state.

        Args:
            segment: Segment that just ran and produced ``states``.
            states: State-type name to the state object that type collected.

        Returns:
            The new stack entry holding the requested state types.

        Raises:
            RuntimeError: If the segment is already on the stack.
            ValueError: If the parent or prefix length disagrees with the active
                path, no state was collected, a state type's layer set differs
                from the parent segment's, or a state's tensor metadata changed.
        """

        if segment.segment_id in self._entries:
            raise RuntimeError(f"segment {segment.segment_id} is already on the state stack")
        parent = self.top() if self._entries else None
        if segment.parent_id != (parent.segment.segment_id if parent else None):
            raise ValueError(f"cannot push segment {segment.segment_id}: wrong parent {segment.parent_id}")
        if segment.prefix_length != self.prefix_length or segment.position_start != self.prefix_length:
            raise ValueError(f"cannot push segment {segment.segment_id}: stack prefix length is {self.prefix_length}")
        if not states:
            raise ValueError(f"segment {segment.segment_id} must provide at least one continuation state")
        if parent is not None:
            self._validate_states_against_parent(segment, parent, states)
        entry = KVStackEntry(segment, dict(states))
        self._entries[segment.segment_id] = entry
        return entry

    @staticmethod
    def _validate_states_against_parent(segment: SegmentSpec, parent: KVStackEntry, states: Mapping[str, Any]) -> None:
        """Require the same state types, layers, and tensor metadata along a path."""

        for state_type in sorted(set(states) | set(parent.states)):
            state = states.get(state_type)
            parent_state = parent.states.get(state_type)
            layers = state.layer_numbers if state is not None else ()
            parent_layers = parent_state.layer_numbers if parent_state is not None else ()
            if layers != parent_layers:
                raise ValueError(
                    f"segment {segment.segment_id} {state_type.upper()} layers {layers} must match parent "
                    f"segment {parent.segment.segment_id} {state_type.upper()} layers {parent_layers}"
                )
            if state is not None:
                state.validate_against_parent(parent_state)

    def pop(self, segment_id: SegmentId) -> KVStackEntry:
        if self.top().segment.segment_id != segment_id:
            raise RuntimeError(f"cannot pop segment {segment_id}: stack top is {self.top().segment.segment_id}")
        return self._entries.pop(segment_id)

    def assert_empty(self) -> None:
        if self._entries:
            raise RuntimeError(f"state stack is not empty: {self.segment_ids}")

    def clear(self) -> None:
        """Release every state type on the path and its delayed gradients after a failure."""

        for entry in self._entries.values():
            entry.release()
        self._entries.clear()
