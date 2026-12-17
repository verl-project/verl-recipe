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

"""Use a CPU oracle or the native CUDA grouped implementation."""

import pytest
import torch
from fp4_sft import grouped
from fp4_sft import packed as qat
from torch.nn import functional as F


def _cpu_grouped_mm(a, b, *, offs):
    """Portable CPU oracle; exercise the explicit backward without CUDA kernels."""
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    if b.ndim == 3:
        return torch.cat([a[start:end] @ b[i] for i, (start, end) in enumerate(zip(starts, ends, strict=True))])
    return torch.stack([a[:, start:end] @ b[start:end] for start, end in zip(starts, ends, strict=True)])


@pytest.fixture(params=["cpu", "cuda"])
def device(request, monkeypatch):
    if request.param == "cuda":
        if not torch.cuda.is_available() or not hasattr(F, "grouped_mm"):
            pytest.skip("Native grouped_mm requires CUDA and PyTorch >= 2.10")
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Native BF16 grouped_mm requires SM80+")
    else:
        monkeypatch.setattr(F, "grouped_mm", _cpu_grouped_mm, raising=False)
    return request.param


def test_grouped_weight_packing_keeps_each_expert_scale(device):
    torch.manual_seed(73)
    weights = torch.randn(4, 64, 32, device=device, dtype=torch.bfloat16)
    weights[0].zero_()
    weights[1].mul_(0.01)
    weights[3].mul_(100)
    packed = grouped._pack_experts(weights)
    decoded = grouped._decode_experts(packed, weights.shape)
    for expert in range(4):
        reference = qat.pack_operand(weights[expert])
        torch.testing.assert_close(decoded[expert], qat.unpack_operand(reference), rtol=0, atol=0)
        torch.testing.assert_close(packed.data[expert].flatten(), reference.data.flatten(), rtol=0, atol=0)
        torch.testing.assert_close(packed.scales[expert].flatten(), reference.scales.flatten(), rtol=0, atol=0)
        torch.testing.assert_close(
            packed.global_scale[expert].flatten(),
            reference.global_scale.flatten(),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("routing_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_grouped_outputs_and_all_gradients(device, routing_dtype, repeated, checkpointed):
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(83)
    x = torch.randn(13, 64, device=device, dtype=torch.bfloat16).requires_grad_()
    g = (torch.randn(5, 64, 64, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    d = (torch.randn(5, 64, 32, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    ids = torch.randint(0, 4, (13, 3), device=device)
    if repeated:
        ids[:7] = 2
    routing = torch.rand(13, 3, device=device, dtype=routing_dtype).requires_grad_()
    params = x, g, d, routing
    expected = qat._PackedExperts.apply(x, g, d, ids, routing)

    def fn(a, b, c, r):
        return grouped.grouped_packed_experts(a, b, c, ids, r)

    actual = checkpoint(fn, *params, use_reentrant=False) if checkpointed else fn(*params)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.004)
    dy = torch.randn_like(actual)
    grad_actual = torch.autograd.grad(actual, params, dy)
    grad_expected = torch.autograd.grad(expected, params, dy)
    for a, e in zip(grad_actual, grad_expected, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, e, rtol=0.03, atol=0.008)
    for gradients in (grad_actual, grad_expected):
        assert torch.count_nonzero(gradients[1][4]) == 0
        assert torch.count_nonzero(gradients[2][4]) == 0


def test_grouped_autograd_saves_packed_weights(device):
    x = torch.randn(9, 64, device=device, requires_grad=True)
    g = torch.randn(3, 64, 64, device=device, requires_grad=True)
    d = torch.randn(3, 64, 32, device=device, requires_grad=True)
    ids = torch.tensor([[0, 2]], device=device).expand(9, 2)
    r = torch.rand(9, 2, device=device, requires_grad=True)
    saved = []

    def save(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        grouped.grouped_packed_experts(x, g, d, ids, r)
    assert sum(t.dtype == torch.uint8 for t in saved) == 6
    assert not any(t.is_floating_point() and t.numel() in (g.numel(), d.numel()) for t in saved)


@pytest.mark.parametrize("skip_all", [False, True])
def test_grouped_skipped_slots(device, skip_all):
    torch.manual_seed(113)
    x = torch.randn(9, 64, device=device, dtype=torch.bfloat16).requires_grad_()
    g = (torch.randn(3, 64, 64, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    d = (torch.randn(3, 64, 32, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    ids = torch.full((9, 2), 3, device=device)
    if not skip_all:
        ids[::2, 0] = 2
    routing = torch.rand(9, 2, device=device, requires_grad=True)
    params = x, g, d, routing
    expected = qat._PackedExperts.apply(x, g, d, ids, routing)
    actual = grouped.grouped_packed_experts(x, g, d, ids, routing)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.004)
    dy = torch.randn_like(actual)
    grad_actual = torch.autograd.grad(actual, params, dy)
    grad_expected = torch.autograd.grad(expected, params, dy)
    for a, e in zip(grad_actual, grad_expected, strict=True):
        torch.testing.assert_close(a, e, rtol=0.03, atol=0.008)
    assert torch.count_nonzero(grad_actual[-1][ids == 3]) == 0


@pytest.mark.parametrize("hidden,intermediate", [(33, 16), (32, 17)])
def test_grouped_rejects_blocks_across_rows(hidden, intermediate):
    with pytest.raises(ValueError, match="divisible by 16"):
        grouped.grouped_packed_experts(
            torch.ones(2, hidden),
            torch.ones(3, 2 * intermediate, hidden),
            torch.ones(3, hidden, intermediate),
            torch.tensor([[0], [2]]),
            torch.ones(2, 1),
        )
