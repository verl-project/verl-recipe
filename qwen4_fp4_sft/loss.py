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

"""Use verl's SFT reduction on one sequence's selected next-token predictions."""

import torch
import torch.distributed as dist

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.tensor.tensordict_utils import get_tensordict
from verl.utils.tensor.torch_functional import logprobs_from_logits
from verl.workers.utils.losses import sft_loss as verl_sft_loss


def sft_loss(logits: torch.Tensor, targets: torch.Tensor, global_tokens: torch.Tensor) -> torch.Tensor:
    """Return the loss contribution to backpropagate before FSDP averages gradients.

    The caller selects logits at supervised positions and targets one token
    later. Count targets over all microbatches and ranks in the optimizer step.
    """
    if logits.ndim != 2 or targets.ndim != 1 or targets.numel() != logits.shape[0] or not targets.numel():
        raise ValueError("Expected [tokens, vocab] logits and [tokens] targets for one nonempty completion")
    if global_tokens.ndim != 0 or global_tokens.dtype != torch.long:
        raise ValueError("Expected a scalar int64 global token count")
    count = global_tokens.item()
    if count < targets.numel():
        raise ValueError("The global token count must cover this completion")

    # Compute log-softmax in FP32 in bounded chunks, including for BF16 logits.
    log_probs = logprobs_from_logits(logits, targets, batch_invariant=True)
    # The compact response already excludes the prompt. The dense mask path
    # therefore uses the supplied alignment without shifting targets again.
    data = get_tensordict(
        tensor_dict={"response_mask": torch.ones_like(targets, dtype=torch.bool).unsqueeze(0)},
        non_tensor_dict={
            "pad_mode": DatasetPadMode.RIGHT,
            "batch_num_tokens": count,
            "dp_size": dist.get_world_size() if dist.is_initialized() else 1,
        },
    )
    loss, _ = verl_sft_loss(config=None, model_output={"log_probs": log_probs.unsqueeze(0)}, data=data)
    return loss
