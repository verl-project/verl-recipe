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

"""Check sampled FP32 master updates after an optimizer step."""

import torch


@torch.no_grad()
def sample_master_updates(model):
    """Bounded audit: sampled values, not a claim that every parameter changed."""
    samples = []
    for p in model.parameters():
        if p.dtype != torch.float32 or p.device.type != "cpu":
            raise RuntimeError("FP4 CPU-offloaded master parameter is not FP32 on CPU")
        if p.grad is None:
            continue
        if p.grad.dtype != torch.float32 or p.grad.device.type != "cpu":
            raise RuntimeError("FP4 CPU-offloaded gradient is not FP32 on CPU")
        value = p.to_local() if hasattr(p, "to_local") else p
        grad = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
        if not value.numel():
            continue
        count = min(64, value.numel())
        indices = torch.arange(count) * (value.numel() - 1) // max(1, count - 1)
        samples.append(
            (
                value,
                indices,
                value.reshape(-1)[indices].clone(),
                grad.reshape(-1)[indices].clone(),
            )
        )
    return samples


@torch.no_grad()
def finish_update_audit(samples, optimizer):
    for state in optimizer.state.values():
        for name in ("exp_avg", "exp_avg_sq"):
            value = state.get(name)
            if value is not None and (value.dtype != torch.float32 or value.device.type != "cpu"):
                raise RuntimeError(f"FP4 optimizer {name} is not FP32 on CPU")
    return {
        "optimizer_step_called": True,
        "sampled_values": sum(before.numel() for _, _, before, _ in samples),
        "sampled_nonzero_gradients": sum(int(g.count_nonzero()) for _, _, _, g in samples),
        "sampled_changed_values": sum(
            int((p.reshape(-1)[idx] != before).count_nonzero()) for p, idx, before, _ in samples
        ),
    }
