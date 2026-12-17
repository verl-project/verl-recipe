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

"""Compare the recipe to full next-token cross-entropy with the prompt masked out."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from loss import sft_loss
from torch.nn import functional as F


def _sequences(rank):
    generator = torch.Generator().manual_seed(100 + rank)
    for length in (7, 9 + rank):
        tokens = torch.randint(3, 64, (length,), generator=generator)
        tokens[0], tokens[-1] = 1, 2
        yield tokens


def _compare_gradients(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=90))
    try:
        # The two ranks have 10 and 11 targets respectively. Each sequence
        # starts with a three-token prompt and ends with a supervised EOS.
        local = list(_sequences(rank))
        global_tokens = torch.tensor(sum(t.numel() - 3 for t in local))
        dist.all_reduce(global_tokens)
        assert global_tokens.item() == 21

        generator = torch.Generator().manual_seed(32)
        weight = torch.randn(64, 64, generator=generator, requires_grad=True)
        total = torch.zeros(())
        for tokens in local:
            positions = torch.arange(2, tokens.numel() - 1)
            loss = sft_loss(weight[tokens[positions]], tokens[positions + 1], global_tokens)
            loss.backward()
            total += loss.detach()

        # Reproduce FSDP's averaging of the accumulated gradients.
        dist.all_reduce(weight.grad)
        dist.all_reduce(total)
        reference = weight.detach().clone().requires_grad_()
        logits, labels = [], []
        for source in range(2):
            for tokens in _sequences(source):
                logits.append(reference[tokens[:-1]])
                shifted = tokens[1:].clone()
                shifted[:2] = -100
                labels.append(shifted)
        expected = F.cross_entropy(torch.cat(logits), torch.cat(labels))
        expected.backward()
        torch.testing.assert_close(total / 2, expected)
        torch.testing.assert_close(weight.grad / 2, reference.grad)
    finally:
        dist.destroy_process_group()


def test_unequal_completions_and_microbatches(tmp_path):
    torch.multiprocessing.spawn(_compare_gradients, args=((tmp_path / "init").as_uri(),), nprocs=2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selected_tokens_match_fp32_cross_entropy(dtype):
    logits = torch.randn(5, 64, dtype=dtype, requires_grad=True)
    targets = torch.tensor([8, 9, 10, 11, 2])
    actual = sft_loss(logits, targets, torch.tensor(5))
    expected = F.cross_entropy(logits.float(), targets)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits), torch.autograd.grad(expected, logits))


def test_reject_bad_shapes_and_counts():
    logits = torch.randn(3, 64)
    targets = torch.tensor([3, 4, 2])
    with pytest.raises(ValueError, match="one nonempty completion"):
        sft_loss(logits.unsqueeze(0), targets.unsqueeze(0), torch.tensor(3))
    with pytest.raises(ValueError, match="one nonempty completion"):
        sft_loss(logits[:0], targets[:0], torch.tensor(0))
    with pytest.raises(ValueError, match="global token count"):
        sft_loss(logits, targets, torch.tensor(2))
