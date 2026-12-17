# Copyright 2026 Individual Contributor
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

"""Opt-in adapter for the Transformers Qwen4-MoE text model."""

from dataclasses import dataclass
from types import MethodType

import torch
from torch import nn

from .embedding import ChunkedEmbedding
from .packed import _experts_forward, _linear_forward


@dataclass(frozen=True)
class _WeightLocation:
    device: torch.device


class _NgramEmbedding(ChunkedEmbedding):
    @property
    def weight(self) -> _WeightLocation:
        # Transformers reads weight.device to place lookup IDs. No single
        # parameter represents the entire partitioned table.
        return _WeightLocation(self.chunks[0].weight.device)


def prepare_model(model, embedding_chunk_bytes=256 * 1024**2, *, expert_fp4=True, dense_fp8=True):
    """Adapt a fresh FP32 Qwen4 model before sharding and optimizer construction.

    The two switches let a reference run keep the same trainable table layout.
    With both off, the caller controls compute precision through FSDP or autocast.
    """
    if any(isinstance(m, ChunkedEmbedding) for m in model.modules()):
        raise ValueError("Expected a fresh model with unpartitioned tables")
    for parameter in model.parameters():
        if not parameter.requires_grad or parameter.dtype != torch.float32:
            raise ValueError("Expected trainable FP32 master weights at initialization")
    experts, linears, tables = [], [], []
    for name, module in model.named_modules():
        if module.__class__.__name__ == "Qwen4MoeTextExperts":
            if expert_fp4:
                if not isinstance(module.act_fn, nn.SiLU) and module.act_fn.__class__.__name__ != "SiLUActivation":
                    raise ValueError("Packed Qwen4 experts currently require SiLU")
                gate, down = module.gate_up_proj, module.down_proj
                if down.ndim != 3 or gate.shape != (
                    down.shape[0],
                    2 * down.shape[2],
                    down.shape[1],
                ):
                    raise ValueError("Expected fused gate/up and down matrices per expert")
                experts.append(module)
        elif (
            dense_fp8
            and isinstance(module, nn.Linear)
            and any(part in name.split(".") for part in ("self_attn", "linear_attn", "shared_expert"))
        ):
            linears.append(module)
        elif name.rsplit(".", 1)[-1] == "ngram_embedding" and isinstance(module, nn.Embedding):
            tables.append((name, module))
    if expert_fp4 and not experts:
        raise ValueError("No supported Qwen4 routed experts found")
    if dense_fp8 and not linears:
        raise ValueError("No supported FP8 projections found")

    chunks = [(name, _NgramEmbedding(table, embedding_chunk_bytes)) for name, table in tables]
    for module in experts:
        module.forward = MethodType(_experts_forward, module)
    for module in linears:
        module._qat_bits = 8
        module.forward = MethodType(_linear_forward, module)
    for name, partition in chunks:
        parent_name, _, child_name = name.rpartition(".")
        model.get_submodule(parent_name).add_module(child_name, partition)
        # Avoid gathering every chunk at once during checkpoint replay.
        suffix = ".ple.ple_embedding.ngram_embedding"
        if name.endswith(suffix):
            model.get_submodule(name.removesuffix(suffix)).gradient_checkpointing = False
    return {
        "fp4_experts": len(experts),
        "fp8_linears": len(linears),
        "embedding_tables": len(chunks),
    }
