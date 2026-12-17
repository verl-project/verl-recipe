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

"""Grouped BF16 GEMMs for packed FP4 experts, with the same QAT recipe.

Only CUDA dispatch uses this path. The scalar-expert implementation in ``packed``
remains the CPU reference. All experts are grouped within one layer: BF16 decode
workspace is layer-sized, while autograd still saves only packed operands.
"""

import torch
from torch.nn import functional as F

from .packed import _restore_packed, _save_packed, pack_operand, unpack_operand


def _pack_experts(weight):
    # One flattened row per expert gives each expert its own matrix-wide global
    # scale. Flattening preserves the original aligned 16-value FP4 blocks.
    return pack_operand(weight.reshape(weight.shape[0], -1), per_token=True)


def _decode_experts(packed, shape):
    return unpack_operand(packed).reshape(shape)


def _combine_routes(values, route_order, ids):
    """Accumulate BF16 outputs in the reference's ascending expert/slot order."""
    inverse = torch.empty_like(route_order)
    inverse.scatter_(0, route_order, torch.arange(route_order.numel(), device=ids.device))
    slots = ids.argsort(dim=-1, stable=True)
    slots = slots + torch.arange(ids.shape[0], device=ids.device)[:, None] * ids.shape[1]
    rows = inverse[slots]
    out = values.new_zeros((ids.shape[0], values.shape[-1]))
    # Top-k is small (8 here), independent of the number of experts. Rounding
    # after each contribution matches the existing BF16 index_add_ loop.
    for slot in range(ids.shape[1]):
        out.add_(values[rows[:, slot]])
    return out


class _GroupedPackedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_up, down, ids, routing):
        px = pack_operand(x, per_token=True)
        pg, pd = _pack_experts(gate_up), _pack_experts(down)
        route_order = ids.reshape(-1).argsort(stable=True)
        sorted_experts = ids.reshape(-1)[route_order]
        offsets = torch.searchsorted(sorted_experts, torch.arange(1, gate_up.shape[0] + 1, device=ids.device)).to(
            torch.int32
        )
        token_order = route_order.div(ids.shape[1], rounding_mode="floor")
        qx = unpack_operand(px)[token_order]
        gate, up = F.grouped_mm(qx, _decode_experts(pg, gate_up.shape).transpose(-2, -1), offs=offsets).chunk(2, -1)
        ph = pack_operand(F.silu(gate) * up, per_token=True)
        y = F.grouped_mm(
            unpack_operand(ph),
            _decode_experts(pd, down.shape).transpose(-2, -1),
            offs=offsets,
        )
        r = routing.reshape(-1)[route_order, None]
        out = _combine_routes((y * r).to(torch.bfloat16), route_order, ids)
        ctx.shapes = x.shape, gate_up.shape, down.shape, routing.shape
        ctx.dtypes = x.dtype, gate_up.dtype, down.dtype, routing.dtype
        _save_packed(ctx, (px, pg, pd), (route_order, offsets, routing.reshape(-1)))
        return out

    @staticmethod
    def backward(ctx, grad):
        (px, pg, pd), (route_order, offsets, routing) = _restore_packed(ctx)
        token_order = route_order.div(ctx.shapes[3][1], rounding_mode="floor")
        x = unpack_operand(px)[token_order]
        g = _decode_experts(pg, ctx.shapes[1])
        gate, up = F.grouped_mm(x, g.transpose(-2, -1), offs=offsets).chunk(2, -1)
        activated = F.silu(gate)
        h = unpack_operand(pack_operand(activated * up, per_token=True))
        d = _decode_experts(pd, ctx.shapes[2])
        y = F.grouped_mm(h, d.transpose(-2, -1), offs=offsets)
        # Match autograd's casts through BF16 linear output, routing multiply,
        # and the final BF16 cast, including FP32 router probabilities.
        multiply_dtype = torch.promote_types(torch.bfloat16, ctx.dtypes[3])
        dy = grad[token_order].to(multiply_dtype)
        dr_sorted = (dy * y).sum(-1).to(ctx.dtypes[3])
        dy = (dy * routing[route_order, None]).to(torch.bfloat16)
        del y
        dh = F.grouped_mm(dy, d, offs=offsets)
        dd = F.grouped_mm(dy.T, h, offs=offsets).to(ctx.dtypes[2])
        del d, dy, h
        dgate = torch.ops.aten.silu_backward(dh * up, gate)
        dup = dh * activated
        dgu = torch.cat((dgate, dup), dim=-1)
        del gate, up, activated, dh, dgate, dup
        gx = F.grouped_mm(dgu, g, offs=offsets)
        dg = F.grouped_mm(dgu.T, x, offs=offsets).to(ctx.dtypes[1])
        dx = torch.zeros(ctx.shapes[0], device=grad.device, dtype=torch.float32)
        dx.index_add_(0, token_order, gx.float())
        dr = torch.empty_like(routing)
        dr[route_order] = dr_sorted
        return dx.to(ctx.dtypes[0]), dg, dd, None, dr.reshape(ctx.shapes[3])


def grouped_packed_experts(x, gate_up, down, ids, routing):
    if gate_up.shape[-1] % 16 or down.shape[-1] % 16:
        raise ValueError("Grouped FP4 requires input and intermediate widths divisible by 16")
    # Transformers may use num_experts as a skipped slot. Keep the GEMM
    # dimensions static, but mask both the contribution and its router gradient.
    skipped = ids == gate_up.shape[0]
    return _GroupedPackedExperts.apply(x, gate_up, down, ids.masked_fill(skipped, 0), routing.masked_fill(skipped, 0))
