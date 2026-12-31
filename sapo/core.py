"""SAPO equations 1–10. No trainer, distributed runtime or model dependencies."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class SAPOConfig:
    value_token_ids: tuple[int, int]
    value_temperature: float = 1.0
    return_scale: float = 1.0
    gamma: float = 1.0
    lam: float = 0.95
    normalize_advantages: bool = True
    clip_ratio: float = 0.2
    value_clip: float = 0.2
    q_clip: float = 0.2
    value_coef: float = 0.1
    sarsa_coef: float = 0.1

    def __post_init__(self):
        pos, neg = self.value_token_ids
        if type(pos) is not int or type(neg) is not int or pos == neg or min(pos, neg) < 0:
            raise ValueError("Choose two distinct, nonnegative value token IDs")
        # Detach the pair from Hydra's ListConfig before serializing the frozen config to workers.
        object.__setattr__(self, "value_token_ids", (pos, neg))
        if self.value_temperature <= 0 or self.return_scale <= 0:
            raise ValueError("value_temperature and return_scale must be positive")
        if not (0 <= self.gamma <= 1 and 0 <= self.lam <= 1):
            raise ValueError("gamma and lam must be in [0, 1]")
        if min(self.clip_ratio, self.value_clip, self.q_clip, self.value_coef, self.sarsa_coef) < 0:
            raise ValueError("Loss weights and clip ranges must be nonnegative")


class Predictions(NamedTuple):
    """Response-aligned log probabilities and unscaled pre/post-action readouts."""

    log_probs: Tensor
    v: Tensor
    q: Tensor


class Targets(NamedTuple):
    advantages: Tensor
    returns: Tensor
    q_targets: Tensor
    starts: Tensor
    ends: Tensor


def value_vocab_mask(vocab_size: int, token_ids: tuple[int, int], device: torch.device) -> Tensor:
    """The two readout coordinates are excluded from the policy softmax, including at the first action."""
    if max(token_ids) >= vocab_size or vocab_size <= 2:
        raise ValueError("Value token IDs must be in vocabulary and leave at least one action token")
    reserved = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    reserved[list(token_ids)] = True
    return reserved


def turn_boundaries(mask: Tensor, positions: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """First and last action slots in each span. A prompt gap also separates packed rows."""
    adjacent = mask[..., :-1] & mask[..., 1:]
    if positions is not None:
        adjacent &= positions.diff() == 1
    return mask & ~F.pad(adjacent, (1, 0)), mask & ~F.pad(adjacent, (0, 1))


def extract_sapo_predictions(
    logits: Tensor, labels: Tensor, positions: Tensor, action_mask: Tensor, config: SAPOConfig, temperature: float = 1.0
) -> Predictions:
    """Read one packed causal LM output without inserting tokens or rolling labels across examples.

    logits is [total_input_tokens, vocab]. positions maps each response slot (including observations)
    to its absolute input token. Its *preceding* logit predicts the label and supplies V at turn starts.
    The logit at the position itself supplies Q at turn ends, even for a final EOS.
    """
    if logits.ndim != 2 or labels.ndim != 1 or labels.shape != positions.shape or labels.shape != action_mask.shape:
        raise ValueError("Expected packed [tokens, vocab] logits and matching flat response tensors")
    if (positions <= 0).any() or (positions >= logits.size(0)).any():
        raise ValueError("Each response position needs preceding context and a matching input logit")
    if temperature <= 0:
        raise ValueError("Policy temperature must be positive")
    action_mask = action_mask.bool()
    reserved = value_vocab_mask(logits.size(-1), config.value_token_ids, logits.device)
    action_labels = labels[action_mask]
    if reserved[action_labels].any():
        raise ValueError("A reserved value token was sampled as an action")
    pos, neg = config.value_token_ids
    readout = (logits[:, pos].float() - logits[:, neg].float()) / config.value_temperature

    def log_prob_chunk(inputs, indices, targets):
        scores = inputs.index_select(0, indices).float().masked_fill(reserved, -torch.inf)
        return -F.cross_entropy(scores / temperature, targets, reduction="none")

    # Bound the temporary fp32 softmax and recompute it in backward. Observations have no policy labels.
    rows = positions[action_mask] - 1
    pieces = [
        checkpoint(log_prob_chunk, logits, idx, target, use_reentrant=False)
        for idx, target in zip(rows.split(512), action_labels.split(512), strict=True)
    ]
    log_probs = readout.new_zeros(labels.shape).masked_scatter(action_mask, torch.cat(pieces))
    starts, ends = turn_boundaries(action_mask, positions)
    return Predictions(
        log_probs, readout[positions - 1].masked_fill(~starts, 0), readout[positions].masked_fill(~ends, 0)
    )


@torch.no_grad()
def compute_sapo_turn_gae(
    rewards: Tensor, old_v: Tensor, old_q: Tensor, turn_mask: Tensor, config: SAPOConfig, dones: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Return policy advantages, lambda-returns and SARSA targets in reward units on [batch, turns].

    old_v and old_q are frozen predictions in reward units. A missing successor (including the
    finite horizon) terminates the recursion. An explicit done flag also cuts both bootstraps.
    """
    if rewards.ndim != 2 or any(t.shape != rewards.shape for t in (old_v, old_q, turn_mask)):
        raise ValueError("Rewards, values and turn mask must have the same [batch, turns] shape")
    valid = turn_mask.bool()
    if dones is None:
        dones = torch.zeros_like(valid)
    if dones.shape != valid.shape:
        raise ValueError("dones must match turn_mask")
    live = valid & ~dones.bool() & F.pad(valid[:, 1:], (0, 1), value=False)
    next_v = F.pad(old_v[:, 1:], (0, 1)).masked_fill(~live, 0)
    next_q = F.pad(old_q[:, 1:], (0, 1)).masked_fill(~live, 0)
    delta = (rewards + config.gamma * next_v - old_v).masked_fill(~valid, 0)
    advantages = torch.zeros_like(delta)
    carry = delta.new_zeros(len(delta))
    for t in reversed(range(delta.size(1))):
        carry = delta[:, t] + config.gamma * config.lam * carry.masked_fill(~live[:, t], 0)
        advantages[:, t] = carry
    returns = (advantages + old_v).masked_fill(~valid, 0)
    q_targets = (rewards + config.gamma * next_q).masked_fill(~valid, 0)
    # Match verl's masked_whiten convention, skipping whitening for a singleton.
    if config.normalize_advantages:
        active = advantages[valid]
        if active.numel() > 1:
            advantages[valid] = (active - active.mean()) * torch.rsqrt(active.var() + 1e-8)
    return advantages, returns, q_targets


@torch.no_grad()
def build_sapo_targets(action_mask: Tensor, rewards: Tensor, old: Predictions, config: SAPOConfig) -> Targets:
    """Compact padded response spans to turns once on the controller, then broadcast frozen targets."""
    mask = action_mask.bool()
    starts, ends = turn_boundaries(mask)
    counts = starts.sum(1)
    width = max(1, int(counts.max()))
    valid = torch.arange(width, device=mask.device) < counts[:, None]
    turn = starts.cumsum(1) - 1
    # Rewards on a following observation (including a final tool result) belong to the preceding turn.
    turn_rewards = rewards.new_zeros(valid.shape).scatter_add_(1, turn.clamp_min(0), rewards.masked_fill(turn < 0, 0))
    old_v = old.v.new_zeros(valid.shape).masked_scatter(valid, old.v[starts]) * config.return_scale
    old_q = old.q.new_zeros(valid.shape).masked_scatter(valid, old.q[ends]) * config.return_scale
    adv, returns, q_targets = compute_sapo_turn_gae(turn_rewards, old_v, old_q, valid, config)

    def broadcast(x):
        return x.gather(1, turn.clamp_min(0)).masked_fill(~mask, 0)

    return Targets(broadcast(adv), broadcast(returns), broadcast(q_targets), starts, ends)


def compute_sapo_loss(
    current: Predictions,
    old: Predictions,
    targets: Targets,
    action_mask: Tensor,
    config: SAPOConfig,
    *,
    num_tokens: int | None = None,
    num_turns: int | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Clipped PPO and clipped V/Q regression. Optional counts span the entire optimizer mini-batch."""
    mask = action_mask.bool()
    advantages = targets.advantages.detach().masked_fill(~mask, 0)
    log_ratio = (current.log_probs - old.log_probs.detach()).masked_fill(~mask, 0)
    ratio = log_ratio.clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
    token_count = mask.sum().clamp_min(1) if num_tokens is None else max(1, num_tokens)
    policy = -torch.minimum(ratio * advantages, clipped * advantages).sum() / token_count

    def regression(prediction, anchor, target, boundary, clip):
        x, x_old = prediction[boundary], anchor[boundary].detach()
        y = target[boundary].detach() / config.return_scale
        x_clip = x_old + (x - x_old).clamp(-clip, clip)
        error = torch.maximum((x - y).square(), (x_clip - y).square())
        return 0.5 * error.sum() / max(1, num_turns or x.numel())

    value = regression(current.v, old.v, targets.returns, targets.starts, config.value_clip)
    sarsa = regression(current.q, old.q, targets.q_targets, targets.ends, config.q_clip)
    loss = policy + config.value_coef * value + config.sarsa_coef * sarsa
    return loss, {"policy_loss": policy.detach(), "value_loss": value.detach(), "sarsa_loss": sarsa.detach()}
