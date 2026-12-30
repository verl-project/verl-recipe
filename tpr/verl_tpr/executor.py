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

"""Push/pop execution of one TPR segment against a Megatron GPT model."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor, nn

from verl_tpr.context import TPRAttentionContext, use_tpr_attention_context

from .ring import (
    RingCPBackend,
    SequenceShard,
    make_ring_sequence_shard,
    resolve_cp_group,
)
from .ring_layout import make_cp1_sp_sequence_shard
from .state import KVStack
from .state_strategies import (
    is_registered_state_type,
    registered_state_strategies,
    registered_state_type_names,
)
from .tree import SegmentId, SegmentPlan, SegmentSpec


class _RotaryEmbedding(Protocol):
    def __call__(
        self,
        max_seq_len: int,
        offset: int = 0,
        packed_seq: bool = False,
        cp_group: object | None = None,
    ) -> Tensor: ...


class _UnshardedContextParallelGroup:
    """Size-one sentinel that prevents RotaryEmbedding using its bound CP group."""

    @staticmethod
    def size() -> int:
        return 1


_UNSHARDED_CP_GROUP = _UnshardedContextParallelGroup()


@contextmanager
def disable_bound_context_parallel_sharding(rotary_embedding: _RotaryEmbedding):
    """Temporarily stop implicit CP slicing by a bound RotaryEmbedding group.

    GPTModel builds a rotary embedding in ``_preprocess`` even though TPR
    attention consumes the rank-local embedding stored in its execution
    context.  For padded, non-divisible sequence lengths that unused build can
    fail in MindSpeed before TPR attention is reached.  The executor wraps both
    the Segment RoPE build and the model forward, so neither path slices an
    already rank-local layout.  Override the embedding's bound group only for
    that span and restore it on every exit path.
    """

    if not hasattr(rotary_embedding, "cp_group"):
        yield
        return
    cp_group = rotary_embedding.cp_group
    rotary_embedding.cp_group = _UNSHARDED_CP_GROUP
    try:
        yield
    finally:
        rotary_embedding.cp_group = cp_group


def build_suffix_rotary_pos_emb(
    rotary_embedding: _RotaryEmbedding,
    *,
    prefix_length: int,
    suffix_length: int,
    disable_context_parallel_sharding: bool = False,
) -> Tensor:
    """Build standard 1D RoPE frequencies for positions ``[P, P+b)``.

    This delegates frequency generation to the model's existing Megatron
    ``RotaryEmbedding`` instance, preserving its rotary dimension, base,
    interpolation, interleaving, and scaling settings.  The MVP deliberately
    requests neither packed-sequence nor context-parallel sharding.
    """

    _validate_length("prefix_length", prefix_length, allow_zero=True)
    _validate_length("suffix_length", suffix_length, allow_zero=False)
    if not callable(rotary_embedding):
        raise TypeError("rotary_embedding must be callable")

    rotary_pos_emb = rotary_embedding(
        suffix_length,
        offset=prefix_length,
        packed_seq=False,
        cp_group=_UNSHARDED_CP_GROUP if disable_context_parallel_sharding else None,
    )
    if not isinstance(rotary_pos_emb, Tensor):
        raise TypeError(
            f"TPR RoPE MVP requires standard RotaryEmbedding to return one tensor; got {type(rotary_pos_emb).__name__}"
        )
    if rotary_pos_emb.ndim != 4:
        raise ValueError(
            f"suffix rotary embedding must have shape [suffix, 1, 1, rotary_dim], got {rotary_pos_emb.shape}"
        )
    if rotary_pos_emb.shape[0] != suffix_length:
        raise ValueError(
            f"suffix rotary embedding sequence length must be {suffix_length}, got {rotary_pos_emb.shape[0]}"
        )
    if rotary_pos_emb.shape[1] != 1 or rotary_pos_emb.shape[2] != 1:
        raise ValueError(f"TPR RoPE MVP requires singleton batch/head broadcast dimensions, got {rotary_pos_emb.shape}")
    if rotary_pos_emb.shape[3] <= 0:
        raise ValueError("suffix rotary embedding must have a positive rotary dimension")
    return rotary_pos_emb


def build_sharded_rotary_pos_emb(
    rotary_embedding: _RotaryEmbedding,
    *,
    position_start: int,
    shard: SequenceShard,
    disable_context_parallel_sharding: bool = False,
) -> Tensor:
    """Build RoPE in the local-token order described by ``shard``."""

    _validate_length("position_start", position_start, allow_zero=True)
    if not isinstance(shard, SequenceShard):
        raise TypeError(f"shard must implement SequenceShard, got {type(shard).__name__}")
    chunks = []
    for physical_start, physical_end in shard.physical_global_ranges:
        valid_end = min(physical_end, shard.global_length)
        valid_length = max(0, valid_end - physical_start)
        physical_length = physical_end - physical_start
        chunk = build_suffix_rotary_pos_emb(
            rotary_embedding,
            prefix_length=position_start + min(physical_start, shard.global_length - 1),
            suffix_length=max(valid_length, 1),
            disable_context_parallel_sharding=disable_context_parallel_sharding,
        )
        if valid_length < physical_length:
            padding = chunk[-1:].expand(physical_length - valid_length, *chunk.shape[1:])
            chunk = torch.cat((chunk if valid_length else chunk[:0], padding), dim=0)
        chunks.append(chunk)
    rotary_pos_emb = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    if rotary_pos_emb.shape[0] != shard.local_length:
        raise RuntimeError(
            f"sharded rotary embedding length must be {shard.local_length}, got {rotary_pos_emb.shape[0]}"
        )
    return rotary_pos_emb


def build_mrope_suffix_rotary_pos_emb(
    rotary_embedding: Any,
    position_ids: Tensor,
    *,
    mrope_section: Iterable[int],
    local_length: int,
) -> Tensor:
    """Build multimodal RoPE for positions ``position_ids`` in one call.

    mRoPE is defined by an absolute position vector, not by a
    ``(length, offset)`` pair, so the segment's already-computed 2D
    ``[1, local_length]`` positions are passed straight to the model's
    embedding.  Bridge's ``Qwen3VLMultimodalRotaryEmbedding`` expands a 2D
    position tensor to three identical axes, and for pure text the interleaved
    result is bit-identical to single-axis RoPE.  Padding reuses the last real
    position because the same clamped position tensor is also fed to the model.
    """

    _validate_length("local_length", local_length, allow_zero=False)
    if not callable(rotary_embedding):
        raise TypeError("rotary_embedding must be callable")
    if not isinstance(position_ids, Tensor) or position_ids.ndim != 2 or position_ids.shape[0] != 1:
        raise ValueError(f"mrope position_ids must have shape [1, length], got {getattr(position_ids, 'shape', None)}")
    if position_ids.shape[1] != local_length:
        raise ValueError(f"mrope position_ids length must be {local_length}, got {position_ids.shape[1]}")
    if mrope_section is None:
        raise ValueError("mrope rotary embedding requires mrope_section")
    rotary_pos_emb = rotary_embedding(position_ids, list(mrope_section))
    return _validate_suffix_rotary_pos_emb(rotary_pos_emb, local_length, kind="mrope")


def _validate_suffix_rotary_pos_emb(rotary_pos_emb: object, length: int, *, kind: str) -> Tensor:
    """Require one ``[length, 1, 1, rotary_dim]`` tensor with a positive width."""

    if not isinstance(rotary_pos_emb, Tensor):
        raise TypeError(f"{kind} rotary embedding must return one tensor; got {type(rotary_pos_emb).__name__}")
    if rotary_pos_emb.ndim != 4:
        raise ValueError(
            f"{kind} rotary embedding must have shape [suffix, 1, 1, rotary_dim], got {rotary_pos_emb.shape}"
        )
    if rotary_pos_emb.shape[0] != length:
        raise ValueError(f"{kind} rotary embedding sequence length must be {length}, got {rotary_pos_emb.shape[0]}")
    if rotary_pos_emb.shape[1] != 1 or rotary_pos_emb.shape[2] != 1:
        raise ValueError(
            f"{kind} rotary embedding requires singleton batch/head broadcast dimensions, got {rotary_pos_emb.shape}"
        )
    if rotary_pos_emb.shape[-1] <= 0:
        raise ValueError(f"{kind} rotary embedding must have a positive rotary dimension")
    return rotary_pos_emb


def _validate_length(name: str, value: int, *, allow_zero: bool) -> None:
    lower_bound = 0 if allow_zero else 1
    if not isinstance(value, int) or isinstance(value, bool) or value < lower_bound:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer, got {value!r}")


@dataclass(frozen=True, slots=True)
class TextDecoderRoot:
    """The module that owns the text decoder and its positional embedding.

    A plain Megatron ``GPTModel`` exposes ``decoder`` and ``rotary_pos_emb`` at
    the top level, while a multimodal outer model such as Bridge's
    ``Qwen3VLModel`` keeps both under ``language_model``.  Resolving the root
    once keeps preparation, layer inference and the executor on the same
    module instead of repeating the fallback rule.
    """

    module: nn.Module
    decoder: nn.Module | None
    rotary_pos_emb: Any
    config: Any


def resolve_text_decoder_root(model: nn.Module) -> TextDecoderRoot:
    """Resolve the text decoder root, rotary embedding and config of ``model``.

    ``model.language_model`` wins when it exposes a ``decoder``; otherwise
    ``model`` itself is the root.  Missing attributes are reported as ``None``
    so every caller keeps its own error message and validation.
    """

    language_model = getattr(model, "language_model", None)
    if language_model is not None and getattr(language_model, "decoder", None) is not None:
        root = language_model
    else:
        root = model
    return TextDecoderRoot(
        module=root,
        decoder=getattr(root, "decoder", None),
        rotary_pos_emb=getattr(root, "rotary_pos_emb", None),
        config=getattr(root, "config", None),
    )


# Bridge's multimodal embedding class name; the fallback checks below also
# recognise it when the class is re-exported under another module path.
_MROPE_ROTARY_CLASS_NAMES = frozenset({"Qwen3VLMultimodalRotaryEmbedding"})


def _is_mrope_rotary_embedding(rotary_embedding: object) -> bool:
    """Whether ``rotary_embedding`` produces three-axis (multimodal) RoPE."""

    if type(rotary_embedding).__name__ in _MROPE_ROTARY_CLASS_NAMES:
        return True
    if hasattr(rotary_embedding, "mrope_section"):
        return True
    forward = getattr(rotary_embedding, "forward", None)
    if not callable(forward):
        forward = rotary_embedding if callable(rotary_embedding) else None
    if forward is None:
        return False
    try:
        parameters = tuple(inspect.signature(forward).parameters)
    except (TypeError, ValueError):
        return False
    return bool(parameters) and parameters[0] == "position_ids"


def _resolve_mrope_section(model: nn.Module) -> tuple[int, ...]:
    """Read ``mrope_section`` from ``model.language_model`` and validate it.

    Bridge modules carry a ``[24, 20, 20]`` default for Qwen3-VL, which is
    wrong for Qwen3.5's partial-rotary ``[11, 11, 10]``.  The model's own
    language-model attribute is authoritative; a missing section fails closed
    instead of silently using the module default.
    """

    language_model = getattr(model, "language_model", None)
    section = getattr(language_model, "mrope_section", None)
    if section is None:
        raise ValueError(
            "mrope replay requires model.language_model.mrope_section; Bridge's module-level default must not be used"
        )
    if isinstance(section, (str, bytes)) or not isinstance(section, Iterable):
        raise TypeError(f"model.language_model.mrope_section must be an iterable of integers, got {section!r}")
    values = tuple(section)
    if len(values) != 3 or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values):
        raise ValueError(f"model.language_model.mrope_section must be three positive integers, got {values}")
    return values


def _describe_rotary_embedding(model: nn.Module, rotary_embedding: Any) -> tuple[str, tuple[int, ...] | None]:
    """Return ``("mrope", section)`` or ``("1d", None)`` for one embedding."""

    if _is_mrope_rotary_embedding(rotary_embedding):
        return "mrope", _resolve_mrope_section(model)
    return "1d", None


@dataclass(frozen=True, slots=True)
class PreparedReplayModel:
    """Batch-scoped static model facts and live stochastic-setting references.

    The model structure must not be replaced during a batch. Settings on the
    registered configs and Dropout modules are rechecked before execution.
    """

    model: nn.Module
    device: torch.device
    layers_by_state_type: Mapping[str, tuple[int, ...]]
    configs: tuple[Any, ...]
    dropouts: tuple[nn.Module, ...]
    rotary_kind: str = "1d"
    rotary_embedding: Any = None
    mrope_section: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.rotary_kind not in ("1d", "mrope"):
            raise ValueError(f"rotary_kind must be '1d' or 'mrope', got {self.rotary_kind!r}")
        if not callable(self.rotary_embedding):
            raise TypeError("PreparedReplayModel requires a callable rotary_embedding")
        if self.rotary_kind == "mrope":
            if not self.mrope_section:
                raise ValueError("mrope replay requires a non-empty mrope_section")
        elif self.mrope_section is not None:
            raise ValueError("mrope_section is only valid for rotary_kind='mrope'")
        state_type_by_layer: dict[int, str] = {}
        for state_type, layer_numbers in self.layers_by_state_type.items():
            for layer_number in layer_numbers:
                if layer_number not in state_type_by_layer:
                    state_type_by_layer[layer_number] = state_type
                    continue
                previous = state_type_by_layer[layer_number]
                if previous == state_type:
                    raise ValueError(f"layer {layer_number} is listed more than once in state type {state_type!r}")
                raise ValueError(
                    f"layer {layer_number} is assigned to both state types {previous!r} and {state_type!r}"
                )

    @property
    def layer_numbers(self) -> tuple[int, ...]:
        """Union of every state_type's layer numbers, sorted ascending."""

        union = {layer_number for layer_numbers in self.layers_by_state_type.values() for layer_number in layer_numbers}
        return tuple(sorted(union))

    @property
    def model_dtype(self) -> torch.dtype:
        """Floating-point dtype of the model parameters, i.e. its hidden-state dtype."""

        try:
            return next(self.model.parameters()).dtype
        except StopIteration as exc:
            raise ValueError("model must contain at least one parameter") from exc

    def validate(self) -> None:
        _validate_replay_settings(self.configs, self.dropouts)


def _validate_state_type_layer_numbers(layer_numbers: Iterable[int], *, state_type: str) -> list[int]:
    """Validate one state_type's layer numbers and return them as a list."""

    values = list(layer_numbers)
    if any(not isinstance(layer, int) or isinstance(layer, bool) or layer <= 0 for layer in values):
        raise ValueError(
            f"expected_layers_by_state_type[{state_type!r}] must contain positive integers, got {tuple(values)}"
        )
    return values


def _normalize_layers_by_state_type(expected: Mapping[str, Iterable[int]]) -> dict[str, tuple[int, ...]]:
    """Validate explicit per-state-type layer numbers and fill omitted state_types.

    Args:
        expected: State type to layer numbers.  Registered state_types that are
            omitted are filled with an empty tuple.

    Returns:
        Every registered state_type, with its layer numbers sorted ascending.

    Raises:
        TypeError: If ``expected`` is not a mapping or a value is not iterable.
        ValueError: If a state_type is unknown, a layer number is not a positive
            integer, or a layer number is assigned more than once.
    """

    if not isinstance(expected, Mapping):
        raise TypeError(f"expected_layers_by_state_type must be a mapping, got {type(expected).__name__}")
    registered = ", ".join(registered_state_type_names())
    normalized: dict[str, list[int]] = {name: [] for name in registered_state_type_names()}
    for state_type, layer_numbers in expected.items():
        if not is_registered_state_type(state_type):
            raise ValueError(f"unknown TPR state type {state_type!r}; registered state_types are {registered}")
        if isinstance(layer_numbers, (str, bytes)) or not isinstance(layer_numbers, Iterable):
            raise TypeError(f"expected_layers_by_state_type[{state_type!r}] must be an iterable of layer numbers")
        normalized[state_type].extend(_validate_state_type_layer_numbers(layer_numbers, state_type=state_type))

    state_type_by_layer: dict[int, str] = {}
    for state_type, layer_numbers in normalized.items():
        for layer_number in layer_numbers:
            if layer_number not in state_type_by_layer:
                state_type_by_layer[layer_number] = state_type
                continue
            previous = state_type_by_layer[layer_number]
            if previous == state_type:
                raise ValueError(f"expected_layers_by_state_type[{state_type!r}] repeats layer {layer_number}")
            raise ValueError(f"layer {layer_number} is assigned to both state types {previous!r} and {state_type!r}")
    return {state_type: tuple(sorted(layer_numbers)) for state_type, layer_numbers in normalized.items()}


def prepare_replay_model(
    model: nn.Module,
    *,
    expected_layers_by_state_type: Mapping[str, Iterable[int]] | None = None,
) -> PreparedReplayModel:
    """Inspect the model once per PPO batch, rather than twice for every tree.

    Args:
        model: Model whose decoder slots expose
            ``self_attention.tpr_state_type``.  The decoder and rotary
            embedding are resolved from ``language_model`` when that outer
            module exists, as on Bridge's ``Qwen3VLModel``.
        expected_layers_by_state_type: Explicit state_type name to layer numbers.
            When omitted, every decoder layer is classified from its attention
            module.

    Returns:
        The validated, batch-scoped replay description.

    Raises:
        TypeError: If ``model`` lacks a callable ``rotary_pos_emb`` or an
            explicit mapping has the wrong type.
        ValueError: If a layer number is invalid or duplicated, a state_type is
            unknown, no layer is registered at all, or a multimodal rotary
            embedding has no authoritative ``mrope_section``.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be torch.nn.Module, got {type(model).__name__}")
    root = resolve_text_decoder_root(model)
    if root.rotary_pos_emb is None or not callable(root.rotary_pos_emb):
        raise TypeError("model must expose a callable rotary_pos_emb")
    if expected_layers_by_state_type is None:
        layers_by_state_type = _infer_layer_numbers(model)
    else:
        layers_by_state_type = _normalize_layers_by_state_type(expected_layers_by_state_type)
    if not any(layers_by_state_type.values()):
        raise ValueError("expected_layers_by_state_type must contain at least one layer")
    rotary_kind, mrope_section = _describe_rotary_embedding(model, root.rotary_pos_emb)
    configs, dropouts = _replay_settings(model)
    prepared = PreparedReplayModel(
        model,
        _model_device(model),
        layers_by_state_type,
        configs,
        dropouts,
        rotary_kind=rotary_kind,
        rotary_embedding=root.rotary_pos_emb,
        mrope_section=mrope_section,
    )
    prepared.validate()
    return prepared


def validate_replay_plan(
    plan: SegmentPlan,
    prepared_model: PreparedReplayModel,
    *,
    cp_size: int = 1,
    active_segment_ids: frozenset[SegmentId] | None = None,
) -> None:
    """Validate each Segment's physical sequence alignment before collectives.

    CP>1 uses joint Zigzag Ring / native SP alignment. CP1 owns the full
    Segment and uses contiguous trailing padding only when native SP is on.
    """
    config = getattr(prepared_model.model, "config", None)
    tp_size = getattr(config, "tensor_model_parallel_size", 1)
    if tp_size <= 1 or not getattr(config, "sequence_parallel", False):
        return
    for segment in plan.segments.values():
        if active_segment_ids is not None and segment.segment_id not in active_segment_ids:
            continue
        if cp_size > 1:
            physical_length = make_ring_sequence_shard(
                segment.length,
                cp_rank=0,
                cp_size=cp_size,
                sp_tp_size=tp_size,
            ).local_length
        else:
            physical_length = make_cp1_sp_sequence_shard(
                segment.length,
                sp_tp_size=tp_size,
            ).local_length
        if physical_length % tp_size:
            raise ValueError(
                f"segment {segment.segment_id} logical_length={segment.length} "
                f"has physical local_length={physical_length} not divisible by TP={tp_size}"
            )


class SegmentExecutor:
    """Execute graph-free Push and gradient-carrying Pop for a SegmentPlan.

    One iterative DFS owns the traversal and KV lifetime. The engine adapter
    owns gradient synchronization and optimizer steps across the forest.
    """

    def __init__(
        self,
        model: nn.Module,
        plan: SegmentPlan,
        *,
        expected_layers_by_state_type: Mapping[str, Iterable[int]] | None = None,
        kv_stack: KVStack | None = None,
        loss_scale_func: Callable[[Tensor], Tensor] | None = None,
        cp_group: Any | None = None,
        ring_runtime: RingCPBackend | None = None,
        segment_loss_fn: Callable[[SegmentSpec, Tensor], tuple[Tensor, dict[str, Any]]] | None = None,
        segment_loss_term_counts: Mapping[SegmentId, int] | None = None,
        active_segment_ids: frozenset[SegmentId] | None = None,
        prepared_model: PreparedReplayModel | None = None,
    ) -> None:
        if not isinstance(plan, SegmentPlan):
            raise TypeError(f"plan must be SegmentPlan, got {type(plan).__name__}")
        self._external_preparation = prepared_model is not None
        if prepared_model is None:
            prepared_model = prepare_replay_model(model, expected_layers_by_state_type=expected_layers_by_state_type)
        elif prepared_model.model is not model:
            raise ValueError("prepared_model belongs to a different model")
        elif (
            expected_layers_by_state_type is not None
            and _normalize_layers_by_state_type(expected_layers_by_state_type) != prepared_model.layers_by_state_type
        ):
            raise ValueError("expected_layers_by_state_type differ from prepared_model")
        self.prepared_model = prepared_model

        if not callable(segment_loss_fn):
            raise TypeError("Production TPR requires a callable segment_loss_fn")
        counts = dict(segment_loss_term_counts or {})
        if not counts or any(segment_id not in plan.segments or count < 0 for segment_id, count in counts.items()):
            raise ValueError("invalid PPO segment objective counts")
        if active_segment_ids is not None:
            active_segment_ids = frozenset(active_segment_ids)
            if (
                not active_segment_ids.issubset(plan.segments)
                or any(
                    plan.get(segment_id).parent_id not in active_segment_ids
                    for segment_id in active_segment_ids
                    if segment_id != plan.root_id
                )
                or any(count and segment_id not in active_segment_ids for segment_id, count in counts.items())
            ):
                raise ValueError("active_segment_ids must contain objective owners and all their ancestors")
        self.active_segment_ids = active_segment_ids
        self.segment_loss_fn = segment_loss_fn
        self.segment_loss_term_counts = counts
        self.segment_loss_metrics: list[tuple[SegmentId, dict[str, Any]]] = []

        self.model = model
        self.plan = plan
        self.layers_by_state_type = prepared_model.layers_by_state_type
        # Each strategy declares whether Ring CP must serve its layers, so the
        # executor never has to name a state type to configure the backend.
        self.ring_layer_numbers = tuple(
            sorted(
                {
                    layer_number
                    for strategy in registered_state_strategies()
                    for layer_number in strategy.ring_layer_numbers(self.layers_by_state_type)
                }
            )
        )
        self.kv_stack = KVStack() if kv_stack is None else kv_stack
        self.loss_scale_func = loss_scale_func
        self.cp_group = cp_group
        config = getattr(prepared_model.model, "config", None)
        self.sp_tp_size = (
            getattr(config, "tensor_model_parallel_size", 1) if getattr(config, "sequence_parallel", False) else 1
        )
        if cp_group is None:
            if ring_runtime is not None:
                raise ValueError("ring_runtime requires a cp_group")
            self.cp_size, self.cp_rank = 1, 0
            self.ring_runtime = None
        else:
            self.cp_size, self.cp_rank = resolve_cp_group(cp_group)
            if self.cp_size <= 1:
                raise ValueError(f"cp_group must contain more than one rank, got {self.cp_size}")
            if ring_runtime is not None:
                if not isinstance(ring_runtime, RingCPBackend):
                    raise TypeError("ring_runtime must be a RingCPBackend")
                if (ring_runtime.parallel_size, ring_runtime.parallel_rank) != (self.cp_size, self.cp_rank):
                    raise ValueError("RingCPBackend coordinates do not match initialized CP group")
                if ring_runtime.sp_tp_size != self.sp_tp_size:
                    raise ValueError(
                        "RingCPBackend TP/SP alignment does not match the prepared model: "
                        f"expected {self.sp_tp_size}, got {ring_runtime.sp_tp_size}"
                    )
                self.ring_runtime = ring_runtime
            else:
                self.ring_runtime = RingCPBackend(
                    cp_group,
                    parallel_size=self.cp_size,
                    parallel_rank=self.cp_rank,
                    sp_tp_size=self.sp_tp_size,
                )
            for segment in plan.segments.values():
                try:
                    self.ring_runtime.validate_segment_length(segment.length)
                except ValueError as exc:
                    raise ValueError(f"segment {segment.segment_id} {exc}") from exc
        validate_replay_plan(plan, prepared_model, cp_size=self.cp_size, active_segment_ids=active_segment_ids)
        self._failed = False
        self._ran = False
        self._operation_depth = 0

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def cp_enabled(self) -> bool:
        return self.cp_group is not None

    def run(self) -> Tensor:
        """Execute each branch, then replay its ancestors in postorder."""
        self._ensure_healthy()
        if self._ran:
            raise RuntimeError("SegmentExecutor.run is single-use")
        losses = []
        with self._operation():
            self._ran = True
            self.kv_stack.assert_empty()
            if self.active_segment_ids == frozenset():
                return torch.zeros((), device=self.prepared_model.device)
            pending = [(self.plan.root_id, False)]
            while pending:
                segment_id, exiting = pending.pop()
                children = () if exiting else self._children_of(segment_id)
                if exiting:
                    losses.append(self.pop(segment_id))
                elif children:
                    self.push(segment_id)
                    pending.append((segment_id, True))
                    pending.extend((child.segment_id, False) for child in reversed(children))
                else:
                    losses.append(self.visit_leaf(segment_id))
            self.kv_stack.assert_empty()
            total = losses[0]
            for loss in losses[1:]:
                total = total + loss
            return total

    def push(self, segment_id: SegmentId) -> None:
        """Save graph-free per-layer continuation states without owning loss."""

        with self._operation():
            segment = self.plan.get(segment_id)
            context, logits = self._forward(segment, no_grad=True, inputs=self._forward_inputs({}))
            del logits
            self._assert_collected_layers(context)
            # The Push context already detaches and compacts each collected state.
            self.kv_stack.push(segment, self._collected_states(segment, context))

    def _forward_inputs(self, anchors_by_state_type: Mapping[str, object | None]) -> dict[str, Any]:
        """Ask every state type which context inputs this forward needs.

        Push passes no anchors; a replay passes the leaves built from the
        ancestor path.  Each strategy owns the meaning of its slice so the
        executor never inspects a state type by name.
        """

        inputs: dict[str, Any] = {}
        for strategy in registered_state_strategies():
            state_type = strategy.tpr_state_type
            contributed = strategy.forward_inputs(
                self.kv_stack,
                anchors_by_state_type.get(state_type),
                cp_enabled=self.cp_enabled,
                expected_layers=self.layers_by_state_type.get(state_type, ()),
            )
            for name, value in contributed.items():
                if name in inputs:
                    raise RuntimeError(f"state types overlap on forward input {name!r}")
                inputs[name] = value
        return inputs

    def _collected_states(self, segment: SegmentSpec, context: TPRAttentionContext) -> dict[str, object]:
        """Ask every state type what it collected during this no-grad forward."""

        shard = self._segment_shard(segment)
        states = {}
        for strategy in registered_state_strategies():
            state = strategy.collected_state(segment, context, shard)
            if state is not None:
                states[strategy.tpr_state_type] = state
        return states

    def pop(self, segment_id: SegmentId) -> Tensor:
        """Recompute the popped segment and relay its descendants' state gradients."""

        with self._operation():
            entry = self.kv_stack.top()
            if entry.segment.segment_id != segment_id:
                raise RuntimeError(f"cannot pop segment {segment_id}: stack top is {entry.segment.segment_id}")

            relayed_by_state_type: dict[str, dict[int, object]] = {}
            for strategy in registered_state_strategies():
                relayed = dict(strategy.relayed_gradients(entry))
                expected_layers = self.layers_by_state_type.get(strategy.tpr_state_type, ())
                if relayed and tuple(relayed) != expected_layers:
                    raise RuntimeError(
                        f"segment {segment_id} relayed {strategy.tpr_state_type.upper()} gradient layers "
                        f"must be {expected_layers}, got {tuple(relayed)}"
                    )
                relayed_by_state_type[strategy.tpr_state_type] = relayed
            popped_entry = self.kv_stack.pop(segment_id)
            segment = popped_entry.segment
            del entry
            # The popped segment's cached state is dead before recompute: its
            # relayed gradients and metadata were copied above, while the
            # replay consumes only the remaining ancestor path as past state.
            # Release it for CP=1 as well as CP>1 so cached current state does
            # not overlap with the graph-connected state recreated by this
            # forward.  A segment may cache GDN state without any KV, so release
            # every state type through the entry rather than one optional field.
            popped_entry.release()
            return self._backward_segment(segment, relayed_by_state_type)

    def visit_leaf(self, segment_id: SegmentId) -> Tensor:
        """Forward/backward one leaf without writing its new state to the path stack."""

        with self._operation():
            segment = self.plan.get(segment_id)
            if self._children_of(segment_id):
                raise ValueError(f"segment {segment_id} is not a leaf")

            expected_parent = self.kv_stack.top().segment.segment_id if len(self.kv_stack) else None
            if segment.parent_id != expected_parent:
                raise RuntimeError(
                    f"cannot visit leaf {segment_id}: expected parent on stack {segment.parent_id}, "
                    f"got {expected_parent}"
                )
            if segment.prefix_length != self.kv_stack.prefix_length:
                raise RuntimeError(
                    f"cannot visit leaf {segment_id}: stack prefix length is {self.kv_stack.prefix_length}, "
                    f"got {segment.prefix_length}"
                )

            return self._backward_segment(segment, leaf=True)

    def _backward_segment(
        self,
        segment: SegmentSpec,
        relayed_by_state_type: Mapping[str, Mapping[int, object]] | None = None,
        *,
        leaf: bool = False,
    ) -> Tensor:
        """Replay against independent ancestor anchors, then return their dState."""
        relayed_by_state_type = relayed_by_state_type or {}
        strategies = registered_state_strategies()
        anchors_by_state_type = {
            strategy.tpr_state_type: strategy.build_anchors(self.kv_stack) for strategy in strategies
        }
        context, logits = self._forward(segment, no_grad=False, inputs=self._forward_inputs(anchors_by_state_type))
        self._assert_collected_layers(context)
        normalized_loss = self._compute_loss(segment, logits)
        count = self._owned_loss_count(segment)
        roots, gradients = [], []
        # Empty CP objectives must still traverse Attention's collectives.
        # Frozen current KV, however, has no graph to relay through.
        if leaf or count or self.cp_enabled:
            loss_root = self._prepare_backward_loss(
                normalized_loss,
                logits=logits,
                has_owned_loss=count > 0,
            )
            if loss_root.requires_grad:
                roots.append(loss_root)
                gradients.append(None)
        for strategy in strategies:
            relayed = relayed_by_state_type.get(strategy.tpr_state_type) or {}
            if not relayed:
                continue
            state_roots = strategy.backward_roots(context)
            for layer, layer_gradient in relayed.items():
                for root, grad in zip(state_roots[layer], layer_gradient, strict=True):
                    if root.requires_grad:
                        roots.append(root)
                        gradients.append(grad)
        if roots:
            torch.autograd.backward(roots, grad_tensors=gradients)
            # The segment loss also flows into ancestors through every anchor;
            # submit both dKV and dConv/dRecurrent through the same hooks.
            for strategy in strategies:
                anchors = anchors_by_state_type[strategy.tpr_state_type]
                if anchors is not None:
                    strategy.accumulate_anchor_gradients(self.kv_stack, anchors, consume=True)
        return normalized_loss.detach()

    def _forward(
        self,
        segment: SegmentSpec,
        *,
        no_grad: bool,
        inputs: Mapping[str, Any],
    ) -> tuple[TPRAttentionContext, Tensor]:
        """Run one Segment forward from the merged state-type context inputs.

        ``inputs`` is what every registered strategy returned from
        :meth:`PrefixStateStrategy.forward_inputs`.  Its one reserved key,
        ``sharded_past_anchors``, belongs to the Ring CP attention backend; the
        rest is passed straight to :class:`TPRAttentionContext`, so an unknown
        key raises ``TypeError`` instead of being silently ignored.
        """
        if not isinstance(inputs, Mapping):
            raise TypeError(f"forward inputs must be a mapping, got {type(inputs).__name__}")
        context_inputs = dict(inputs)
        sharded_past_anchors = context_inputs.pop("sharded_past_anchors", None)
        device = self.prepared_model.device
        shard = self._segment_shard(segment)
        local_token_ids = shard.select(segment.token_ids)
        input_ids = local_token_ids.to(device=device).unsqueeze(0)
        position_ids = shard.global_indices(device=device).add(segment.position_start).unsqueeze(0)
        mrope = self.prepared_model.rotary_kind == "mrope"
        if mrope:
            self._assert_mrope_segment_supported(segment)
        attention_backend = None
        if self.cp_enabled:
            if self.ring_runtime is None:
                raise RuntimeError("Ring CP execution is missing its runtime")
            attention_backend = self.ring_runtime.make_attention_backend(
                self.kv_stack,
                expected_layer_numbers=self.ring_layer_numbers,
                current_shard=shard,
                past_anchors=sharded_past_anchors,
            )
        rotary_embedding = self.prepared_model.rotary_embedding
        rope_context = disable_bound_context_parallel_sharding(rotary_embedding) if self.cp_enabled else nullcontext()
        # One bound-group override covers both the segment RoPE build and the
        # model forward, so neither slices a rank-local layout a second time.
        with rope_context:
            if mrope:
                # Reuse the exact position tensor handed to the model, so pad
                # rows inherit the last real position without a copy loop.
                suffix_rotary_pos_emb = build_mrope_suffix_rotary_pos_emb(
                    rotary_embedding,
                    position_ids,
                    mrope_section=self.prepared_model.mrope_section,
                    local_length=shard.local_length,
                )
            else:
                suffix_rotary_pos_emb = build_sharded_rotary_pos_emb(
                    rotary_embedding,
                    position_start=segment.position_start,
                    shard=shard,
                    disable_context_parallel_sharding=self.cp_enabled,
                )
            context = TPRAttentionContext(
                prefix_length=segment.prefix_length,
                suffix_length=segment.length,
                suffix_rotary_pos_emb=suffix_rotary_pos_emb,
                attention_backend=attention_backend,
                compact_new_kv=no_grad,
                local_physical_suffix_length=(
                    shard.local_length if not self.cp_enabled and self.sp_tp_size > 1 else None
                ),
                gdn_conv_dtype=self.prepared_model.model_dtype,
                **context_inputs,
            )
            with torch.set_grad_enabled(not no_grad), use_tpr_attention_context(context):
                logits = self.model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise ValueError(f"model must return logits [batch, sequence, vocab], got {type(logits).__name__}")
        expected_shape = (1, shard.local_length)
        if tuple(logits.shape[:2]) != expected_shape:
            raise ValueError(f"model logits must start with shape {expected_shape}, got {tuple(logits.shape)}")
        return context, logits

    def _assert_mrope_segment_supported(self, segment: SegmentSpec) -> None:
        """Fail closed before a pure-text mRoPE Segment reaches the model.

        The mRoPE branch defines absolute positions itself and does not build
        vision grids, so multimodal tokens, scaling and fused RoPE are rejected
        instead of being silently mishandled.
        """

        root = resolve_text_decoder_root(self.prepared_model.model)
        config = root.config
        position_embedding_type = getattr(config, "position_embedding_type", None)
        if position_embedding_type is None:
            position_embedding_type = getattr(root.module, "position_embedding_type", None)
        if position_embedding_type is not None and position_embedding_type != "mrope":
            raise ValueError(
                f"TPR mRoPE replay requires position_embedding_type='mrope', got {position_embedding_type!r}"
            )
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling is None:
            rope_scaling = getattr(root.module, "rotary_scaling", False)
        if rope_scaling:
            raise ValueError("TPR mRoPE replay does not support rope_scaling")
        if getattr(config, "apply_rope_fusion", False):
            raise ValueError("TPR mRoPE replay does not support apply_rope_fusion")
        for name in ("image_token_id", "video_token_id", "vision_start_token_id"):
            token_id = getattr(config, name, None)
            if token_id is None:
                continue
            if bool((segment.token_ids == token_id).any()):
                raise ValueError(
                    f"TPR mRoPE replay supports text-only segments; segment {segment.segment_id} "
                    f"contains {name}={token_id}"
                )

    def _compute_loss(self, segment: SegmentSpec, logits: Tensor) -> Tensor:
        """Delegate all policy math to VERL's original PPO callback."""
        if not self._owned_loss_count(segment):
            return _connected_zero(logits)
        loss, metrics = self.segment_loss_fn(segment, logits)
        if not isinstance(loss, Tensor) or loss.numel() != 1 or not loss.requires_grad:
            raise TypeError("PPO objective must return a differentiable scalar Tensor")
        self.segment_loss_metrics.append((segment.segment_id, metrics))
        return loss

    def _owned_loss_count(self, segment: SegmentSpec) -> int:
        return self.segment_loss_term_counts.get(segment.segment_id, 0)

    def _prepare_backward_loss(
        self,
        normalized_loss: Tensor,
        *,
        logits: Tensor,
        has_owned_loss: bool,
    ) -> Tensor:
        backward_loss = normalized_loss * self.cp_size if has_owned_loss else _connected_zero(logits)
        if self.loss_scale_func is not None:
            backward_loss = self.loss_scale_func(backward_loss)
        if not isinstance(backward_loss, Tensor) or backward_loss.numel() != 1:
            raise TypeError("loss_scale_func must return a scalar tensor")
        return backward_loss

    def _segment_shard(self, segment: SegmentSpec) -> SequenceShard:
        if not self.cp_enabled:
            if self.sp_tp_size > 1:
                return make_cp1_sp_sequence_shard(
                    segment.length,
                    sp_tp_size=self.sp_tp_size,
                )
            return SequenceShard.full(segment.length)
        if self.ring_runtime is None:
            raise RuntimeError("CP execution is missing its backend")
        return self.ring_runtime.make_sequence_shard(segment.length)

    def _ensure_healthy(self) -> None:
        if self._failed:
            raise RuntimeError("SegmentExecutor is failed and cannot continue")

    def _children_of(self, segment_id: SegmentId) -> tuple[SegmentSpec, ...]:
        children = self.plan.children_of(segment_id)
        if self.active_segment_ids is None:
            return children
        return tuple(child for child in children if child.segment_id in self.active_segment_ids)

    @contextmanager
    def _operation(self):
        self._ensure_healthy()
        outermost = self._operation_depth == 0
        self._operation_depth += 1
        try:
            if outermost:
                if self._external_preparation:
                    self.prepared_model.validate()
                else:
                    # Standalone users may change modules between construction
                    # and execution; the adapter's batch-scoped token is stricter.
                    _assert_deterministic_replay(self.model)
            yield
        except BaseException:
            self._failed = True
            if outermost:
                self.kv_stack.clear()
            raise
        finally:
            self._operation_depth -= 1

    def _assert_collected_layers(self, context: TPRAttentionContext) -> None:
        for strategy in registered_state_strategies():
            layer_numbers = self.layers_by_state_type.get(strategy.tpr_state_type, ())
            if layer_numbers:
                strategy.assert_collected(context, layer_numbers)


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("model must contain at least one parameter") from exc


def _connected_zero(logits: Tensor) -> Tensor:
    # A zero-width view keeps the entire logits graph reachable (including CP
    # collectives), without casting/reducing the vocabulary or reading NaNs.
    return logits[..., :0].sum()


def _assert_deterministic_replay(model: nn.Module) -> None:
    """Push and Pop must see the same KV; RNG replay is not implemented."""
    _validate_replay_settings(*_replay_settings(model))


def _replay_settings(model: nn.Module) -> tuple[tuple[Any, ...], tuple[nn.Module, ...]]:
    configs, dropouts = {}, []
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None:
            configs[id(config)] = config
        if isinstance(module, nn.modules.dropout._DropoutNd):
            dropouts.append(module)
    return tuple(configs.values()), tuple(dropouts)


def _validate_replay_settings(configs, dropouts) -> None:
    for config in configs:
        for name in ("hidden_dropout", "embedding_dropout", "attention_dropout"):
            value = getattr(config, name, 0.0)
            if value is not None and float(value) != 0.0:
                raise ValueError(f"TPR replay requires {name}=0; stochastic Push/Pop is unsupported")
    for module in dropouts:
        if module.training and module.p != 0:
            raise ValueError("TPR replay requires training Dropout p=0; stochastic Push/Pop is unsupported")


def _infer_layer_numbers(model: nn.Module) -> dict[str, tuple[int, ...]]:
    """Classify decoder layers by their ``self_attention.tpr_state_type``.

    Args:
        model: Model exposing ``decoder.layers[*].self_attention``, either at
            the top level or under ``language_model``.

    Returns:
        Every registered state type mapped to its sorted layer numbers.
        Families that do not occur are present with an empty tuple.

    Raises:
        ValueError: If the decoder layers are missing, a layer has no numeric
            ``layer_number``, an attention module does not declare
            ``tpr_state_type``, or it declares an unregistered state_type.
    """

    decoder = resolve_text_decoder_root(model).decoder
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise ValueError("cannot infer TPR layer numbers; pass expected_layers_by_state_type explicitly")
    grouped: dict[str, list[int]] = {name: [] for name in registered_state_type_names()}
    registered = ", ".join(registered_state_type_names())
    for layer in layers:
        attention = getattr(layer, "self_attention", None)
        layer_number = getattr(attention, "layer_number", None)
        if not isinstance(layer_number, int) or isinstance(layer_number, bool) or layer_number <= 0:
            raise ValueError(f"cannot infer a positive layer_number from model.decoder.layers, got {layer_number!r}")
        state_type_name = getattr(attention, "tpr_state_type", None)
        if state_type_name is None:
            raise ValueError(
                f"layer {layer_number} self_attention must declare tpr_state_type; "
                f"registered state types are {registered}"
            )
        if not is_registered_state_type(state_type_name):
            raise ValueError(
                f"layer {layer_number} declares unregistered tpr_state_type {state_type_name!r}; "
                f"registered state types are {registered}"
            )
        grouped[state_type_name].append(layer_number)
    return {state_type: tuple(sorted(layer_numbers)) for state_type, layer_numbers in grouped.items()}
