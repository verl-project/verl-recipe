# SPDX-License-Identifier: Apache-2.0
"""SCOUT's sampled reverse KL and verifiable group rewards."""

from collections import Counter

import numpy as np
import torch

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


@torch.no_grad()
def group_advantages(rewards, groups, mask, clip):
    """Normalize scalar outcomes per prompt (or per replayed prefix) using verl's sample std."""
    if len(groups) != len(rewards) or any(n < 2 for n in Counter(groups).values()):
        raise ValueError("GRPO needs at least two outcomes for each group")
    if not torch.isfinite(rewards).all():
        raise ValueError("Expected finite verifier rewards")
    advantages, _ = compute_grpo_outcome_advantage(rewards[:, None], mask, np.asarray(groups))
    return advantages.clamp(-clip, clip)


@torch.no_grad()
def opd_advantages(old_log_probs, teacher_log_probs, mask, rewards, groups, config):
    """Equation (2) of arXiv:2609.38360. V1's vanilla actor applies the clipped loss in Eq. (3)."""
    if teacher_log_probs.shape != old_log_probs.shape or mask.shape != old_log_probs.shape:
        raise ValueError("Teacher, student and response mask must align token by token")
    advantage = (teacher_log_probs - old_log_probs).masked_fill(~mask.bool(), 0)
    if not torch.isfinite(advantage).all():
        raise ValueError("Non-finite log probabilities on a response token")
    advantage *= config.opd_kl_coef
    if config.opd_loss_mode == "mixed":
        advantage += group_advantages(rewards, groups, mask, config.advantage_clip)
    return advantage.clamp(-config.advantage_clip, config.advantage_clip)
