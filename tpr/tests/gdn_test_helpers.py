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

"""Shared deterministic fixtures for the TPR GDN CPU contract tests."""

import torch

from verl_tpr.gdn_state import GDNLayerState
from verl_tpr.tree import SegmentSpec

HIDDEN = 4
KERNEL = 4


def layer_state(value: float = 1.0) -> GDNLayerState:
    """A filled GDN state whose conv and recurrent parts are easy to tell apart."""

    return GDNLayerState(
        conv=torch.full((1, HIDDEN, KERNEL), value, dtype=torch.float32),
        recurrent=torch.full((1, HIDDEN, HIDDEN), value + 10.0, dtype=torch.float32),
    )


def segment(segment_id: int, parent_id: int | None, start: int, length: int) -> SegmentSpec:
    """A contiguous segment starting at ``start``; prefix length equals the start."""

    return SegmentSpec(
        segment_id=segment_id,
        parent_id=parent_id,
        token_ids=torch.arange(start, start + length, dtype=torch.long),
        position_start=start,
        prefix_length=start,
    )


def backward_state(
    layer_state: GDNLayerState, scale: float = 1.0, *, conv_scale: float | None = None
) -> None:
    """Backpropagate a weighted sum of both components.

    ``conv_scale`` lets the two components receive different gradients, which is what makes a
    swapped accumulation target visible; leaving it ``None`` keeps both at ``scale``.
    """

    conv_weight = scale if conv_scale is None else conv_scale
    (conv_weight * layer_state.conv.sum() + scale * layer_state.recurrent.sum()).backward()
