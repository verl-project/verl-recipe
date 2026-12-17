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

"""Packed FP4/FP8 QAT with BF16 matrix multiplies.

The precision split is inspired by MiniMax-M4 section 2.4.2. FSDP owns
FP32 master parameters. Autograd retains packed operands and uses an
identity straight-through estimator. Backward recomputes intermediate
activations from the quantized inputs and weights.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class PackedOperand:
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    shape: tuple
    bits: int

    def tensors(self):
        return self.data, self.scales, self.global_scale


def _fp4_codes(x):
    """E2M1 round-to-nearest, ties-to-even, including signed zero."""
    a = x.abs()
    code = torch.zeros_like(a, dtype=torch.uint8)
    for index, boundary in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += (a > boundary if index % 2 == 0 else a >= boundary).to(torch.uint8)
    return code | (torch.signbit(x).to(torch.uint8) << 3)


@torch.no_grad()
def pack_operand(x, bits=4, *, per_token=False, row_chunk=256):
    """Pack a matrix; tile temporaries to bound FP32 quantization workspace.

    FP4: 16-value blocks, E4M3 scales and FP32 matrix/per-token global scale.
    FP8: E4M3 values with FP32 128-value block scales (an explicit adaptation).
    Padding is internal and removed on decode. All-zero blocks decode to zero.
    """
    if x.ndim != 2 or not x.is_floating_point() or bits not in (4, 8):
        raise ValueError("QAT operands must be floating-point matrices and bits must be 4 or 8")
    rows, cols = x.shape
    block = 16 if bits == 4 else 128
    if x.is_cuda and torch.version.cuda and x.numel() and cols % block == 0 and x.stride(1) == 1:
        from .kernels import pack_cuda

        return PackedOperand(*pack_cuda(x, bits, per_token), (rows, cols), bits)
    return _pack_operand_eager(x, bits, per_token, row_chunk)


def _pack_operand_eager(x, bits, per_token, row_chunk=256):
    rows, cols = x.shape
    block = 16 if bits == 4 else 128
    padded = (cols + block - 1) // block * block
    data = torch.empty((rows, padded // 2 if bits == 4 else padded), dtype=torch.uint8, device=x.device)
    scales = torch.empty(
        (rows, padded // block),
        dtype=torch.uint8 if bits == 4 else torch.float32,
        device=x.device,
    )
    global_scale = torch.ones((rows, 1) if per_token else (1, 1), dtype=torch.float32, device=x.device)
    if bits == 4 and not per_token and x.numel():
        # amax on BF16 does not allocate a full FP32 copy.
        global_scale = (x.abs().amax().float() / (448 * 6)).clamp_min(1e-30).reshape(1, 1)
    for start in range(0, rows, row_chunk):
        end = min(rows, start + row_chunk)
        part = F.pad(x[start:end].float(), (0, padded - cols)).reshape(end - start, -1, block)
        amax = part.abs().amax(-1)
        if bits == 4:
            if per_token:
                global_scale[start:end] = (amax.amax(-1, keepdim=True) / (448 * 6)).clamp_min(1e-30)
            g = global_scale[start:end] if per_token else global_scale
            s8 = (amax / (6 * g)).clamp(0, 448).to(torch.float8_e4m3fn)
            effective = s8.float() * g
            normalized = part / effective.clamp_min(1e-30).unsqueeze(-1)
            # An E4M3 block scale can underflow even with nonzero inputs.
            # Use canonical zero codes in this case, including for negative inputs.
            normalized.masked_fill_(effective.unsqueeze(-1) == 0, 0.0)
            codes = _fp4_codes(normalized).reshape(end - start, padded)
            data[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
            scales[start:end] = s8.view(torch.uint8)
        else:
            s = (amax / 448).clamp_min(1e-30)
            q = (part / s.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
            data[start:end] = q.reshape(end - start, padded).view(torch.uint8)
            scales[start:end] = s
    return PackedOperand(data, scales, global_scale, tuple(x.shape), bits)


@torch.no_grad()
def unpack_operand(packed, dtype=torch.bfloat16, row_chunk=256):
    cols = packed.shape[1]
    block = 16 if packed.bits == 4 else 128
    if packed.data.is_cuda and torch.version.cuda and packed.data.numel() and cols % block == 0:
        from .kernels import unpack_cuda

        return unpack_cuda(*packed.tensors(), packed.shape, packed.bits, dtype)
    return _unpack_operand_eager(packed, dtype, row_chunk)


def _unpack_operand_eager(packed, dtype=torch.bfloat16, row_chunk=256):
    rows, cols = packed.shape
    output = torch.empty((rows, cols), device=packed.data.device, dtype=dtype)
    levels = torch.tensor((0, 0.5, 1, 1.5, 2, 3, 4, 6), device=output.device, dtype=torch.float32)
    for start in range(0, rows, row_chunk):
        end = min(rows, start + row_chunk)
        data = packed.data[start:end]
        if packed.bits == 4:
            code = torch.stack((data & 15, data >> 4), -1).flatten(-2)
            values = levels[(code & 7).long()] * torch.where(code < 8, 1.0, -1.0)
            g = packed.global_scale if packed.global_scale.shape[0] == 1 else packed.global_scale[start:end]
            scale = packed.scales[start:end].view(torch.float8_e4m3fn).float() * g
            values = (values.reshape(end - start, -1, 16) * scale.unsqueeze(-1)).flatten(-2)
        else:
            values = data.view(torch.float8_e4m3fn).float().reshape(end - start, -1, 128)
            values = (values * packed.scales[start:end].unsqueeze(-1)).flatten(-2)
        output[start:end] = values[:, :cols].to(dtype)
    return output


def _save_packed(ctx, operands, extra=()):
    ctx.packed_metadata = [(p.shape, p.bits) for p in operands]
    ctx.save_for_backward(*(t for p in operands for t in p.tensors()), *extra)


def _restore_packed(ctx):
    ts = ctx.saved_tensors
    count = len(ctx.packed_metadata)
    operands = [
        PackedOperand(*ts[3 * i : 3 * i + 3], shape, bits) for i, (shape, bits) in enumerate(ctx.packed_metadata)
    ]
    return operands, ts[3 * count :]


class _PackedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, bits):
        px = pack_operand(x.reshape(-1, x.shape[-1]), bits, per_token=True)
        pw = pack_operand(weight, bits)
        ctx.input_shape, ctx.dtypes = (
            x.shape,
            (x.dtype, weight.dtype, None if bias is None else bias.dtype),
        )
        _save_packed(ctx, (px, pw))
        y = F.linear(
            unpack_operand(px),
            unpack_operand(pw),
            None if bias is None else bias.to(torch.bfloat16),
        )
        return y.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        (px, pw), _ = _restore_packed(ctx)
        dy = grad.reshape(-1, grad.shape[-1]).to(torch.bfloat16)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ unpack_operand(pw)).reshape(ctx.input_shape).to(ctx.dtypes[0])
        if ctx.needs_input_grad[1]:
            dw = (dy.T @ unpack_operand(px)).to(ctx.dtypes[1])
        if ctx.needs_input_grad[2]:
            db = dy.float().sum(0).to(ctx.dtypes[2])
        return dx, dw, db, None


def packed_linear(x, weight, bias=None, bits=4):
    return _PackedLinear.apply(x, weight, bias, bits)


def _linear_forward(self, x):
    return packed_linear(x, self.weight, self.bias, self._qat_bits)


class _PackedExperts(torch.autograd.Function):
    """Fused-parameter MoE: allocate each 3D weight gradient only once.

    Save packed expert operands and recompute SiLU/gate in backward. Routing
    probabilities remain differentiable, while discrete expert IDs do not.
    """

    @staticmethod
    def forward(ctx, x, gate_up, down, ids, routing):
        px = pack_operand(x, per_token=True)
        operands = [px]
        out = torch.zeros_like(x, dtype=torch.bfloat16)
        qx = unpack_operand(px)
        expert_ids = ids.reshape(-1)
        route_order = expert_ids.argsort(stable=True)
        sorted_experts = expert_ids[route_order]
        boundaries = torch.arange(gate_up.shape[0] + 1, device=ids.device)
        # A stable sort preserves token and slot order within each expert. Copy
        # only the boundaries to the host so the expert loop needs no CUDA sync.
        offsets = torch.searchsorted(sorted_experts, boundaries).tolist()
        token_order = route_order.div(ids.shape[1], rounding_mode="floor")
        route_probabilities = routing.reshape(-1)
        ctx.routing_shape = routing.shape
        ctx.route_spans = []
        for expert in range(gate_up.shape[0]):
            start, end = offsets[expert], offsets[expert + 1]
            if start == end:
                continue
            token = token_order[start:end]
            route = route_order[start:end]
            pg, pd = pack_operand(gate_up[expert]), pack_operand(down[expert])
            operands.extend((pg, pd))
            ctx.route_spans.append((expert, start, end))
            gate, up = F.linear(qx[token], unpack_operand(pg)).chunk(2, -1)
            h = F.silu(gate) * up
            ph = pack_operand(h, per_token=True)
            y = F.linear(unpack_operand(ph), unpack_operand(pd))
            out.index_add_(0, token, (y * route_probabilities[route, None]).to(out.dtype))
        ctx.shapes = x.shape, gate_up.shape, down.shape
        ctx.dtypes = x.dtype, gate_up.dtype, down.dtype, routing.dtype
        _save_packed(ctx, operands, (token_order, route_order, route_probabilities))
        return out

    @staticmethod
    def backward(ctx, grad):
        operands, (token_order, route_order, route_probabilities) = _restore_packed(ctx)
        qx = unpack_operand(operands[0])
        dx = torch.zeros(ctx.shapes[0], device=grad.device, dtype=torch.float32)
        dg = torch.zeros(ctx.shapes[1], device=grad.device, dtype=ctx.dtypes[1])
        dd = torch.zeros(ctx.shapes[2], device=grad.device, dtype=ctx.dtypes[2])
        dr = torch.zeros_like(route_probabilities)
        # Each small expert graph uses the quantized forward values and identity
        # quantizer derivative, avoiding giant SelectBackward allocations.
        for i, (expert, start, end) in enumerate(ctx.route_spans):
            token = token_order[start:end]
            route = route_order[start:end]
            with (
                torch.enable_grad(),
                torch.autocast(device_type=grad.device.type, enabled=False),
            ):
                x = qx[token].detach().requires_grad_()
                g = unpack_operand(operands[1 + 2 * i]).requires_grad_()
                d = unpack_operand(operands[2 + 2 * i]).requires_grad_()
                r = route_probabilities[route, None].detach().requires_grad_()
                gate, up = F.linear(x, g).chunk(2, -1)
                h = F.silu(gate) * up
                qh = unpack_operand(pack_operand(h, per_token=True))
                # Preserve exact quantized forward values; identity backward.
                h_ste = qh.detach() + (h - h.detach())
                y = (F.linear(h_ste, d) * r).to(grad.dtype)
                gx, gg, gd, gr = torch.autograd.grad(y, (x, g, d, r), grad[token])
            dx.index_add_(0, token, gx.float())
            dg[expert], dd[expert] = gg, gd
            dr[route] = gr[:, 0]
        return dx.to(ctx.dtypes[0]), dg, dd, None, dr.reshape(ctx.routing_shape)


def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    if (
        hidden_states.is_cuda
        and torch.version.cuda
        and hidden_states.numel()
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(hidden_states.device)[0] >= 8
        and self.gate_up_proj.shape[-1] % 16 == 0
        and self.down_proj.shape[-1] % 16 == 0
    ):
        from .grouped import grouped_packed_experts

        return grouped_packed_experts(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights)
    return _PackedExperts.apply(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights)
