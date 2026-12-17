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

"""Experimental CUDA packing and decoding for the FSDP QAT recipe."""

import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3_encode(x):
    # E4M3FN uses exponent bias 7 and a subnormal step of 2**-9.
    # Use integer rounding so the same codec runs on GPUs without native FP8.
    magnitude = tl.abs(x)
    bits = magnitude.to(tl.int32, bitcast=True)
    mantissa = bits & 0xFFFFF
    retained = bits >> 20
    round_up = (mantissa > 0x80000) | ((mantissa == 0x80000) & ((retained & 1) != 0))
    normal = retained - (127 - 7) * 8 + round_up.to(tl.int32)
    subnormal = tl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;",
        "=r,f",
        [magnitude * 512.0],
        tl.int32,
        is_pure=True,
        pack=1,
    )
    code = tl.where(magnitude < 0.015625, subnormal, normal)
    code = tl.where(bits > 0x7F800000, 127, tl.minimum(code, 126))
    sign = (x.to(tl.int32, bitcast=True) >> 24) & 128
    return (code | sign).to(tl.uint8)


@triton.jit
def _e4m3_decode(code):
    raw = code.to(tl.int32)
    exponent, mantissa = (raw >> 3) & 15, raw & 7
    normal = (((exponent + (127 - 7)) << 23) | (mantissa << 20)).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, mantissa.to(tl.float32) * (1.0 / 512.0), normal)
    value = tl.where((raw & 127) == 127, float("nan"), value)
    return tl.where(raw < 128, value, -value)


@triton.jit
def _pack(
    X,
    Data,
    Scales,
    Global,
    nblocks,
    blocks_per_row,
    stride,
    FP4: tl.constexpr,
    PER_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    group = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, column = group // blocks_per_row, group % blocks_per_row
    i = tl.arange(0, BLOCK)
    x = tl.load(
        X + row[:, None] * stride + column[:, None] * BLOCK + i[None, :],
        group[:, None] < nblocks,
        0,
    ).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    if FP4:
        if PER_TOKEN:
            g = tl.load(Global + row, group < nblocks, 1.0)
        else:
            g = tl.load(Global)
        scale = _e4m3_encode(tl.clamp(tl.div_rn(amax, 6.0 * g), 0.0, 448.0))
        norm = tl.div_rn(x, tl.maximum(_e4m3_decode(scale) * g, 1e-30)[:, None])
        norm = tl.where(scale[:, None] == 0, 0.0, norm)
        a = tl.abs(norm)
        code = (
            (a > 0.25).to(tl.int32)
            + (a >= 0.75).to(tl.int32)
            + (a > 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32)
            + (a > 2.5).to(tl.int32)
            + (a >= 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32)
        )
        code = code | ((norm.to(tl.int32, bitcast=True) >> 28) & 8)
        low, high = tl.split(tl.reshape(code, (TILE, BLOCK // 2, 2)))
        tl.store(
            Data + group[:, None] * (BLOCK // 2) + tl.arange(0, BLOCK // 2)[None, :],
            low | (high << 4),
            group[:, None] < nblocks,
        )
    else:
        scale = tl.maximum(amax * (1.0 / 448.0), 1e-30)
        code = _e4m3_encode(tl.clamp(tl.div_rn(x, scale[:, None]), -448.0, 448.0))
        tl.store(Data + group[:, None] * BLOCK + i[None, :], code, group[:, None] < nblocks)
    tl.store(Scales + group, scale, group < nblocks)


@triton.jit
def _unpack(
    Data,
    Scales,
    Global,
    Y,
    nblocks,
    blocks_per_row,
    FP4: tl.constexpr,
    PER_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    group = tl.program_id(0) * TILE + tl.arange(0, TILE)
    i = tl.arange(0, BLOCK)
    valid = group < nblocks
    scale = tl.load(Scales + group, valid, 0)
    if FP4:
        raw = tl.load(Data + group[:, None] * (BLOCK // 2) + i[None, :] // 2, valid[:, None], 0)
        code = (raw.to(tl.int32) >> ((i[None, :] & 1) * 4)) & 15
        m = code & 7
        value = tl.where(m < 4, m * 0.5, tl.where(m < 7, m - 2.0, 6.0))
        value = tl.where(code < 8, value, -value)
        if PER_TOKEN:
            g = tl.load(Global + group // blocks_per_row, valid, 1.0)
        else:
            g = tl.load(Global)
        scale = _e4m3_decode(scale) * g
    else:
        raw = tl.load(Data + group[:, None] * BLOCK + i[None, :], valid[:, None], 0)
        value = _e4m3_decode(raw)
    tl.store(Y + group[:, None] * BLOCK + i[None, :], value * scale[:, None], valid[:, None])


def pack_cuda(x, bits, per_token):
    rows, cols = x.shape
    fp4 = bits == 4
    block = 16 if fp4 else 128
    data = torch.empty((rows, cols // 2 if fp4 else cols), dtype=torch.uint8, device=x.device)
    scales = torch.empty(
        (rows, cols // block),
        dtype=torch.uint8 if fp4 else torch.float32,
        device=x.device,
    )
    if fp4:
        amax = x.abs().amax(dim=1, keepdim=True) if per_token else x.abs().amax().reshape(1, 1)
        g = (amax.float() / (448 * 6)).clamp_min_(1e-30)
    else:
        g = torch.ones((rows if per_token else 1, 1), dtype=torch.float32, device=x.device)
    nblocks = scales.numel()
    tile = 64 if fp4 else 16
    _pack[(triton.cdiv(nblocks, tile),)](
        x,
        data,
        scales,
        g,
        nblocks,
        cols // block,
        x.stride(0),
        fp4,
        per_token,
        block,
        tile,
    )
    return data, scales, g


def unpack_cuda(data, scales, global_scale, shape, bits, dtype):
    fp4 = bits == 4
    block = 16 if fp4 else 128
    output = torch.empty(shape, device=data.device, dtype=dtype)
    nblocks = scales.numel()
    tile = 64 if fp4 else 16
    _unpack[(triton.cdiv(nblocks, tile),)](
        data,
        scales,
        global_scale,
        output,
        nblocks,
        shape[1] // block,
        fp4,
        global_scale.shape[0] != 1,
        block,
        tile,
    )
    return output
