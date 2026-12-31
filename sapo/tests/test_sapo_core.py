"""CPU reference tests for SAPO. These require only torch and pytest."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from sapo.core import (
    Predictions,
    SAPOConfig,
    build_sapo_targets,
    compute_sapo_loss,
    compute_sapo_turn_gae,
    extract_sapo_predictions,
    value_vocab_mask,
)

CFG = SAPOConfig((8, 9), normalize_advantages=False)


class TinyLM(nn.Module):
    """One autoregressive backbone and one vocabulary projection."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 8)
        self.backbone = nn.GRU(8, 12, batch_first=True)
        self.head = nn.Linear(12, 10)

    def forward(self, tokens):
        states, _ = self.backbone(self.embedding(tokens))
        return self.head(states)


def trajectory():
    torch.manual_seed(17)
    model = TinyLM()
    tokens = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    mask = torch.tensor([[1, 1, 0, 0, 1, 1]], dtype=torch.bool)
    return model, tokens, mask


def evaluate(logits, tokens, mask, config=CFG):
    flat = extract_sapo_predictions(logits, tokens[2:], torch.arange(2, 8), mask[0], config)
    return Predictions(*(x.unsqueeze(0) for x in flat))


def test_single_turn_matches_clipped_ppo_and_gae():
    config = replace(CFG, sarsa_coef=0.0)
    mask = torch.ones(4, 1, dtype=torch.bool)
    rewards = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]])
    old = Predictions(torch.full((4, 1), -1.0), torch.full((4, 1), 0.125), torch.ones(4, 1))
    ratios = torch.tensor([[1.5], [0.5], [0.9], [1.1]])
    current = Predictions(old.log_probs + ratios.log(), old.v + 0.5, old.q + 2)
    targets = build_sapo_targets(mask, rewards, old, config)
    advantage = rewards - old.v
    torch.testing.assert_close(targets.advantages, advantage, rtol=0, atol=0)
    torch.testing.assert_close(targets.returns, rewards, rtol=0, atol=0)
    expected_pg = -torch.minimum(ratios * advantage, ratios.clamp(0.8, 1.2) * advantage).mean()
    clipped_v = old.v + (current.v - old.v).clamp(-0.2, 0.2)
    expected_v = 0.5 * torch.maximum((current.v - rewards).square(), (clipped_v - rewards).square()).mean()
    loss, components = compute_sapo_loss(current, old, targets, mask, config)
    torch.testing.assert_close(components["policy_loss"], expected_pg)
    torch.testing.assert_close(loss, expected_pg + config.value_coef * expected_v)
    # Turning off the auxiliary objective completely decouples the post-action prediction.
    other, _ = compute_sapo_loss(current._replace(q=-current.q), old, targets, mask, config)
    torch.testing.assert_close(other, loss, rtol=0, atol=0)


def test_padded_turns_terminals_and_frozen_sarsa():
    config = replace(CFG, gamma=0.5, lam=0.5)
    valid = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    dones = torch.tensor([[0, 0, 1], [1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    rewards = torch.tensor([[0.0, 1, 4], [-1, 0, 0], [2, 7, 0], [0, 0, 0]]).masked_fill(~valid, torch.nan)
    v = torch.tensor([[1.0, 2, 3], [2, 0, 0], [1, 3, 0], [0, 0, 0]]).masked_fill(~valid, torch.nan)
    q = torch.tensor([[4.0, 6, 2], [5, 0, 0], [0, 9, 0], [0, 0, 0]]).masked_fill(~valid, torch.nan)
    result = compute_sapo_turn_gae(rewards, v.requires_grad_(), q.requires_grad_(), valid, config, dones)
    expected = (
        [[0.1875, 0.75, 1], [-3, 0, 0], [1, 4, 0], [0, 0, 0]],
        [[1.1875, 2.75, 4], [-1, 0, 0], [2, 7, 0], [0, 0, 0]],
        [[3, 2, 4], [-1, 0, 0], [2, 7, 0], [0, 0, 0]],
    )
    for actual, reference in zip(result, expected, strict=True):
        assert not actual.requires_grad
        torch.testing.assert_close(actual, torch.tensor(reference, dtype=torch.float32), rtol=0, atol=0)


def test_turn_normalization_before_token_broadcast_and_trailing_reward():
    mask = torch.tensor([[1, 1, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    scores = torch.tensor([[0.0, 0, 0, 1, 0, 3], [5, 0, 0, 0, 0, 0]])
    old = Predictions(*(torch.zeros_like(scores) for _ in range(3)))
    targets = build_sapo_targets(mask, scores, old, replace(CFG, gamma=0, normalize_advantages=True))
    torch.testing.assert_close(targets.advantages, torch.tensor([[-1.0, -1, -1, 0, 0, 0], [1, 0, 0, 0, 0, 0]]))
    torch.testing.assert_close(targets.returns[targets.starts], torch.tensor([1.0, 3, 5]))
    torch.testing.assert_close(targets.q_targets[targets.ends], torch.tensor([1.0, 3, 5]))


def test_disjoint_label_support_and_causal_boundaries():
    model, tokens, mask = trajectory()
    logits = model(tokens)
    config = replace(CFG, value_temperature=2.0)
    pred = evaluate(logits, tokens, mask, config)
    targets = build_sapo_targets(mask, mask.float(), pred, config)
    reserved = value_vocab_mask(10, config.value_token_ids, logits.device)
    policy_mask = torch.zeros_like(logits, dtype=torch.bool)
    policy_mask[[1, 2, 5, 6]] = ~reserved
    value_mask = torch.zeros_like(policy_mask)
    value_mask[[1, 3, 5, 7]] = reserved
    assert not (policy_mask & value_mask).any()
    assert pred.v[~targets.starts].count_nonzero() == 0
    assert pred.q[~targets.ends].count_nonzero() == 0
    assert pred.log_probs[~mask].count_nonzero() == 0
    # Check actual gradient support, including the first label, the final Q and both gap edges.
    policy_grad = torch.autograd.grad(pred.log_probs.sum(), logits, retain_graph=True)[0]
    value_grad = torch.autograd.grad(pred.v[targets.starts].sum() + pred.q[targets.ends].sum(), logits)[0]
    assert torch.equal(policy_grad.ne(0), policy_mask)
    assert torch.equal(value_grad.ne(0), value_mask)
    expected = logits[[1, 2, 5, 6], :8].log_softmax(-1)
    torch.testing.assert_close(pred.log_probs[mask], expected[torch.arange(4), tokens[[2, 3, 6, 7]]])
    torch.testing.assert_close(pred.v[targets.starts], (logits[[1, 5], 8] - logits[[1, 5], 9]) / 2)
    torch.testing.assert_close(pred.q[targets.ends], (logits[[3, 7], 8] - logits[[3, 7], 9]) / 2)
    for cut, boundary in [(2, 1), (4, 3), (6, 5)]:
        changed = tokens.clone()
        changed[cut:] = 0
        torch.testing.assert_close(model(changed)[: boundary + 1], logits[: boundary + 1], rtol=0, atol=0)
    tokens[2] = 9
    with pytest.raises(ValueError, match="reserved"):
        evaluate(logits, tokens, mask)


def test_joint_step_improves_both_objectives_on_one_fixed_trajectory():
    model, tokens, mask = trajectory()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    with torch.no_grad():
        old = evaluate(model(tokens), tokens, mask)
        rewards = torch.tensor([[0.0, 0, 0, 0, 0, 1]])
        targets = build_sapo_targets(mask, rewards, old, CFG)
    initial = model.backbone.weight_ih_l0.detach().clone()
    history = []
    for _ in range(4):
        optimizer.zero_grad()
        current = evaluate(model(tokens), tokens, mask)
        loss, terms = compute_sapo_loss(current, old, targets, mask, CFG)
        history.append(torch.stack([loss.detach(), *terms.values()]))
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert model.backbone.weight_ih_l0.grad.norm() > 0
        assert model.head.weight.grad[:8].norm() > 0 and model.head.weight.grad[8:].norm() > 0
        optimizer.step()
    assert not torch.equal(initial, model.backbone.weight_ih_l0)
    assert (torch.stack(history).diff(dim=0) < 0).all(), history
    print("joint / policy / V / SARSA", history[0].tolist(), "->", history[-1].tolist())


def test_value_target_scaling_and_independent_clips():
    config = replace(CFG, return_scale=10.0, value_clip=0.1, q_clip=0.3, sarsa_coef=0.4)
    mask = torch.tensor([[True]])
    old = Predictions(torch.tensor([[-1.0]]), torch.tensor([[0.2]]), torch.tensor([[0.1]]))
    current = Predictions(old.log_probs, torch.tensor([[0.8]]), torch.tensor([[0.9]]))
    targets = build_sapo_targets(mask, torch.tensor([[10.0]]), old, config)
    loss, terms = compute_sapo_loss(current, old, targets, mask, config)
    assert targets.advantages.item() == 8
    assert terms["value_loss"].item() == pytest.approx(0.5 * 0.7**2)
    assert terms["sarsa_loss"].item() == pytest.approx(0.5 * 0.6**2)
    assert loss.item() == pytest.approx(-8 + 0.1 * 0.245 + 0.4 * 0.18)


def test_padding_only_microbatch_is_a_differentiable_no_op():
    scores = torch.randn(3, 10, requires_grad=True)
    mask = torch.zeros(2, dtype=torch.bool)
    pred = extract_sapo_predictions(scores, torch.tensor([8, 9]), torch.tensor([1, 2]), mask, CFG)
    pred = Predictions(*(x[None, :] for x in pred))
    targets = build_sapo_targets(mask[None, :], torch.zeros(1, 2), pred, CFG)
    loss, _ = compute_sapo_loss(pred, pred, targets, mask[None, :], CFG, num_tokens=7, num_turns=3)
    loss.backward()
    assert loss.item() == 0 and scores.grad.count_nonzero() == 0


def test_reserved_logits_do_not_change_policy_at_nonunit_temperature():
    torch.manual_seed(12)
    logits = torch.randn(4, 10)
    mask = torch.tensor([1, 0, 1], dtype=torch.bool)
    args = (torch.tensor([3, 8, 2]), torch.tensor([1, 2, 3]), mask, CFG)
    pred = extract_sapo_predictions(logits, *args, temperature=0.5)
    logits[:, 8] += 100
    other = extract_sapo_predictions(logits, *args, temperature=0.5)
    torch.testing.assert_close(pred.log_probs, other.log_probs, rtol=0, atol=0)
    expected = (2 * logits[[0, 2], :8]).log_softmax(-1)
    torch.testing.assert_close(pred.log_probs[mask], expected[[0, 1], [3, 2]])
    torch.testing.assert_close(other.v[mask] - pred.v[mask], torch.full((2,), 100.0))
    with pytest.raises(ValueError, match="preceding context"):
        extract_sapo_predictions(logits, args[0], torch.arange(3), mask, CFG)
