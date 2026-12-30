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

"""Registry of TPR continuation-state strategies and their Megatron wrappers.

Each decoder layer caches one type of continuation state: Dense Full
Attention KV or GDN convolution/recurrent state.  This module maps the native
Megatron module class to the TPR wrapper and keeps the state-type-specific spec,
collection, anchor, and gradient-relay behavior in one place.  It deliberately
does not import :mod:`verl_tpr.adapter` or :mod:`verl_tpr.executor` so both
modules can depend on the registry without a cycle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

from megatron.core.ssm.gated_delta_net import GatedDeltaNet
from megatron.core.transformer.attention import SelfAttention
from torch import Tensor

from .attention import TPRSelfAttention
from .context import TPRAttentionContext
from .gdn import TPRGatedDeltaNet
from .ring import SequenceShard
from .state import GDNPrefixState, KVPrefixState, KVStack, PastKVAnchors
from .tree import SegmentSpec


class PrefixStateStrategy(ABC):
    """One TPR continuation state type and its Megatron/TPR module pair.

    Attributes:
        tpr_state_type: Stable state type name, also declared on the TPR wrapper
            class and used as a ``PreparedReplayModel.layers_by_state_type`` key.
    """

    tpr_state_type: ClassVar[str]

    @abstractmethod
    def assert_collected(self, context: TPRAttentionContext, layer_numbers: Iterable[int]) -> None:
        """Assert that one forward collected this state type's state for every layer.

        Args:
            context: Context of the forward that just ran.
            layer_numbers: Layer numbers expected to belong to this state type.
        """

    @abstractmethod
    def collected_state(self, segment: SegmentSpec, context: TPRAttentionContext, shard: SequenceShard) -> Any | None:
        """Snapshot this state type's collected state for ``segment``.

        Args:
            segment: Segment that just ran.
            context: Context of the no-grad forward that produced the state.
            shard: Sequence shard describing the segment's token layout.

        Returns:
            A graph-free state object, or ``None`` when this type collected
            nothing for the segment.
        """

    @abstractmethod
    def relayed_gradients(self, entry: Any) -> Mapping[int, object]:
        """Return the gradients a descendant relayed to ``entry`` for this state type.

        Args:
            entry: ``KVStackEntry`` popped for the segment being replayed.

        Returns:
            Layer number to state-type-specific gradient.  Empty when the segment
            cached no state of this type.
        """

    @abstractmethod
    def backward_roots(self, context: TPRAttentionContext) -> Mapping[int, tuple[Tensor, ...]]:
        """Return the graph-connected tensors that receive relayed gradients.

        Args:
            context: Context of the replay forward that recorded this state type.

        Returns:
            Layer number to the tensors whose ``.grad`` takes the relayed
            gradient tuple, in the same order as :meth:`relayed_gradients`.
        """

    def build_anchors(self, stack: KVStack) -> Any | None:
        """Create leaves for the direct parent's state of this type.

        This is the default for state types whose continuation is exactly the
        direct parent's per-segment snapshot (GDN).  Types that aggregate
        several ancestors, such as dense KV, override it.

        Args:
            stack: Active root-to-parent path of the segment being replayed.

        Returns:
            A state-type-specific anchor object, or ``None`` when the path is
            empty or the direct parent holds no state of this type.
        """

        if not len(stack):
            return None
        state = stack.top().state(self.tpr_state_type)
        return None if state is None else state.make_anchors()

    @abstractmethod
    def forward_inputs(
        self,
        stack: KVStack,
        anchors: Any | None,
        *,
        cp_enabled: bool,
        expected_layers: Iterable[int],
    ) -> Mapping[str, Any]:
        """Return this state type's keyword arguments for ``SegmentExecutor._forward``.

        ``anchors`` is ``None`` for a no-grad Push, which still has to read the
        direct parent's snapshot, and the object returned by
        :meth:`build_anchors` for a replay, so the child forward consumes the
        same leaves its backward will submit.

        Args:
            stack: Active root-to-parent path.
            anchors: :meth:`build_anchors` result for a replay, else ``None``.
            cp_enabled: Whether the executor routes dense past state through a
                Ring context-parallel backend.
            expected_layers: Layer numbers this state type owns in the model.

        Returns:
            A fresh mapping merged into the ``_forward`` call.  Empty when the
            model has no layer of this type.
        """

    def ring_layer_numbers(self, layers_by_state_type: Mapping[str, tuple[int, ...]]) -> tuple[int, ...]:
        """Layer numbers this state type routes through the Ring CP backend.

        Only state types that cache dense K/V are consumed by Ring attention.
        A new state type stays out of the backend until it declares itself.

        Args:
            layers_by_state_type: Prepared per-state-type layer numbers.

        Returns:
            The subset of this state type's layers the Ring backend must serve.
        """

        return ()

    def accumulate_anchor_gradients(self, stack: KVStack, anchors: Any, *, consume: bool) -> None:
        """Submit one backward's state gradients to the direct parent.

        The default for direct-parent state types.  Types that anchor several
        ancestors, such as dense KV, override it.

        Args:
            stack: Active root-to-parent path the anchors were built from.
            anchors: Object returned by :meth:`build_anchors`.
            consume: Take ownership of the leaf gradient storage instead of
                cloning it.

        Raises:
            RuntimeError: If the anchor's segment no longer holds this state type.
        """

        state = stack.get(anchors.segment_id).state(self.tpr_state_type)
        if state is None:
            raise RuntimeError(f"segment {anchors.segment_id} holds no {self.tpr_state_type.upper()} state")
        state.accumulate_anchor_gradients(anchors, consume=consume)


class _DenseKVStrategy(PrefixStateStrategy):
    """Dense Full Attention state type: post-RoPE key/value pairs collected per layer."""

    tpr_state_type = "kv"

    def assert_collected(self, context: TPRAttentionContext, layer_numbers: Iterable[int]) -> None:
        """Assert that ``TPRSelfAttention`` recorded new KV for every expected layer."""

        context.assert_new_kv_layers(layer_numbers)

    def collected_state(
        self, segment: SegmentSpec, context: TPRAttentionContext, shard: SequenceShard
    ) -> KVPrefixState | None:
        """Snapshot the compact per-layer KV the no-grad forward collected."""

        if not context.new_key_values:
            return None
        return KVPrefixState(segment.segment_id, segment.length, context.new_key_values, shard=shard)

    def relayed_gradients(self, entry: Any) -> Mapping[int, object]:
        """Return the accumulated dKV, or an empty mapping for a KV-free segment."""

        state = entry.state(self.tpr_state_type)
        return state.gradients if state is not None else {}

    def backward_roots(self, context: TPRAttentionContext) -> Mapping[int, tuple[Tensor, ...]]:
        """The replay's own KV tensors are where the relayed dKV lands."""

        return context.new_key_values

    def build_anchors(self, stack: KVStack) -> Any | None:
        """Anchor every KV ancestor, in stack order, for one backward."""

        pairs = ((entry.segment.segment_id, entry.state(self.tpr_state_type)) for entry in stack.entries)
        kv_states = tuple((segment_id, state) for segment_id, state in pairs if state is not None)
        return PastKVAnchors(
            tuple(state.make_anchors() for _, state in kv_states),
            tuple(segment_id for segment_id, _ in kv_states),
        )

    def forward_inputs(
        self,
        stack: KVStack,
        anchors: Any | None,
        *,
        cp_enabled: bool,
        expected_layers: Iterable[int],
    ) -> Mapping[str, Any]:
        """Feed all KV ancestors, as concatenated tensors or Ring anchor entries."""

        if not tuple(expected_layers):
            return {}
        if anchors is None:
            if cp_enabled:
                return {"past_key_values": {}}
            states = (entry.state(self.tpr_state_type) for entry in stack.entries)
            return {"past_key_values": KVPrefixState.concatenate(state for state in states if state is not None)}
        if cp_enabled:
            return {"past_key_values": {}, "sharded_past_anchors": anchors}
        return {"past_key_values": anchors.key_values}

    def ring_layer_numbers(self, layers_by_state_type: Mapping[str, tuple[int, ...]]) -> tuple[int, ...]:
        """Dense KV is the state the Ring attention backend consumes."""

        return layers_by_state_type.get(self.tpr_state_type, ())

    def accumulate_anchor_gradients(self, stack: KVStack, anchors: Any, *, consume: bool) -> None:
        """Submit every ancestor's dKV through the stack signature check."""

        signature = tuple(
            entry.segment.segment_id for entry in stack.entries if entry.state(self.tpr_state_type) is not None
        )
        if anchors.stack_signature != signature:
            raise RuntimeError("stale Prefix anchor stack signature")
        if tuple(entry.segment_id for entry in anchors.entries) != signature:
            raise RuntimeError("Prefix anchor entries do not match stack signature")
        for anchor in anchors.entries:
            state = stack.get(anchor.segment_id).state(self.tpr_state_type)
            if state is None:
                raise RuntimeError(f"segment {anchor.segment_id} no longer holds {self.tpr_state_type.upper()} state")
            state.accumulate_anchor_gradients(anchor, consume=consume)


class _GDNStrategy(PrefixStateStrategy):
    """GDN state type: per-layer convolution and recurrent continuation state."""

    tpr_state_type = "gdn"

    def assert_collected(self, context: TPRAttentionContext, layer_numbers: Iterable[int]) -> None:
        """Assert that ``TPRGatedDeltaNet`` recorded a final state for every expected layer."""

        context.assert_new_gdn_layers(layer_numbers)

    def collected_state(
        self, segment: SegmentSpec, context: TPRAttentionContext, shard: SequenceShard
    ) -> GDNPrefixState | None:
        """Snapshot the per-layer GDN final states the no-grad forward collected."""

        if not context.new_gdn_states:
            return None
        return GDNPrefixState(
            segment.segment_id,
            context.new_gdn_states,
            expected_conv_dtype=context.gdn_conv_dtype,
        )

    def relayed_gradients(self, entry: Any) -> Mapping[int, object]:
        """Return the accumulated dConv/dRecurrent, or an empty mapping for a GDN-free segment.

        Each value is ``(conv_grad, recurrent_grad)`` in the same order as
        :meth:`backward_roots`, so the executor pairs roots and seeds uniformly
        across state types.  Accumulation stores both components in FP32; the
        conv seed is cast back to the snapshot dtype because a production BF16
        replay root only accepts a BF16 gradient.
        """

        state = entry.state(self.tpr_state_type)
        if state is None:
            return {}
        snapshot = state.layer_states
        return {
            layer: (
                gradient.conv.to(snapshot[layer].conv.dtype),
                gradient.recurrent.to(snapshot[layer].recurrent.dtype),
            )
            for layer, gradient in state.gradients.items()
        }

    def backward_roots(self, context: TPRAttentionContext) -> Mapping[int, tuple[Tensor, ...]]:
        """The replay's own GDN states are where the relayed state gradients land."""

        return {layer: (state.conv, state.recurrent) for layer, state in context.new_gdn_states.items()}

    def forward_inputs(
        self,
        stack: KVStack,
        anchors: Any | None,
        *,
        cp_enabled: bool,
        expected_layers: Iterable[int],
    ) -> Mapping[str, Any]:
        """Continue every GDN layer from its direct parent's per-layer state.

        A root has no parent state, so the empty mapping makes
        ``get_initial_gdn_state`` return ``None``.  Every GDN forward captures
        its final state: Push collects it, and a replay needs it as the root
        for the gradients a child relays.
        """

        if not tuple(expected_layers):
            return {}
        if anchors is not None:
            initial_states = anchors.layer_states
        else:
            parent_state = stack.top().state(self.tpr_state_type) if len(stack) else None
            if len(stack) and parent_state is None:
                raise RuntimeError(f"segment {stack.top().segment.segment_id} holds no GDN state to continue from")
            initial_states = {} if parent_state is None else parent_state.layer_states
        return {"initial_gdn_states": initial_states, "capture_gdn_final_state": True}


# Insertion order is the executor's iteration order: kv first, then gdn.
_STRATEGIES: dict[str, PrefixStateStrategy] = {
    strategy.tpr_state_type: strategy for strategy in (_DenseKVStrategy(), _GDNStrategy())
}


def registered_state_strategies() -> tuple[PrefixStateStrategy, ...]:
    """Every registered state strategy, in registration order."""

    return tuple(_STRATEGIES.values())


def registered_state_type_names() -> tuple[str, ...]:
    """Registered state-type names, for example ``("kv", "gdn")``."""

    return tuple(_STRATEGIES)


# Native Megatron attention class -> TPR wrapper.  Keys are exact classes, so a
# subclass of a registered class is not registered and fails closed.  Classes
# whose modules import Bridge are added lazily by register_native_wrapper().
_NATIVE_WRAPPERS: dict[type, type] = {
    SelfAttention: TPRSelfAttention,
    GatedDeltaNet: TPRGatedDeltaNet,
}


def register_native_wrapper(native: type, wrapper: type) -> None:
    """Bind ``wrapper`` to the exact native class it subclasses.

    Args:
        native: Native Megatron module class.
        wrapper: TPR wrapper that subclasses ``native``.

    Raises:
        TypeError: If ``wrapper`` is not a subclass of ``native``.
        ValueError: If ``wrapper`` does not declare a registered
            ``tpr_state_type`` or ``native`` is already wrapped by a different
            class.
    """
    if not issubclass(wrapper, native):
        raise TypeError(f"{wrapper.__name__} must subclass {native.__name__}")
    if not is_registered_state_type(getattr(wrapper, "tpr_state_type", None)):
        raise ValueError(f"{wrapper.__name__} must declare a registered tpr_state_type")
    existing = _NATIVE_WRAPPERS.get(native)
    if existing is not None and existing is not wrapper:
        # Same module/qualname is a reload rebinding, not a conflict.
        same_declaration = (existing.__module__, existing.__qualname__) == (
            wrapper.__module__,
            wrapper.__qualname__,
        )
        if not same_declaration:
            raise ValueError(f"{native.__name__} is already wrapped by {existing.__name__}")
    _NATIVE_WRAPPERS[native] = wrapper


def wrapper_for_module(module_type: type) -> type | None:
    """TPR wrapper registered for the exact native module class, if any.

    Args:
        module_type: Native Megatron module class.

    Returns:
        The registered TPR wrapper for ``module_type``, or ``None`` if not found.
    """
    return _NATIVE_WRAPPERS.get(module_type)


def strategy_for_name(state_type: str) -> PrefixStateStrategy:
    """Strategy registered under ``state_type``.

    Args:
        state_type: State-type name, for example ``"kv"``.

    Returns:
        The registered strategy.

    Raises:
        ValueError: If ``state_type`` is not registered.
    """

    try:
        return _STRATEGIES[state_type]
    except KeyError:
        names = ", ".join(registered_state_type_names())
        raise ValueError(f"unknown TPR state type {state_type!r}; registered state types are {names}") from None


def is_registered_state_type(state_type: Any) -> bool:
    """Whether ``state_type`` names a registered strategy."""

    return state_type in _STRATEGIES


def is_wrapper_module(module_type: type) -> bool:
    """Whether ``module_type`` is already a TPR wrapper class.

    A TPR wrapper is a module class that declares ``tpr_state_type``; the
    registry maps only native classes to wrappers, so an already replaced spec
    resolves here instead of through :func:`wrapper_for_module`.
    """

    return getattr(module_type, "tpr_state_type", None) is not None
