import ast
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from bidirl.scheduler.partition import TrainerChunkQueue, find_divisible_tail
from bidirl.trainer.gradient_sync import GradientEnvelope, GradientLedger, ParameterSpec, partition_gradient_weights

SPECS = (ParameterSpec("weight", (4, 8), "torch.bfloat16"),)


def envelope(**changes):
    value = GradientEnvelope(3, 7, 0, 1, SPECS, "chunk-0")
    return replace(value, **changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"parameter_version": 2}, "version"),
        ({"lease_epoch": 6}, "epoch"),
        ({"shard_count": 2}, "shard count"),
        ({"shard_id": 1}, "shard id"),
        ({"specs": (ParameterSpec("other", (4, 8), "torch.bfloat16"),)}, "specification"),
    ],
)
def test_gradient_envelope_rejects_mismatched_authority(changes, message):
    ledger = GradientLedger(3, 7, {0: SPECS})
    with pytest.raises(ValueError, match=message):
        ledger.validate(envelope(**changes))


def test_gradient_application_is_idempotent():
    ledger = GradientLedger(3, 7, {0: SPECS})
    assert ledger.begin_apply(envelope())
    assert not ledger.begin_apply(envelope())


@pytest.fixture(scope="module")
def official_agg_loss():
    source = os.environ.get("BIDIRL_VERL_SOURCE")
    if not source:
        pytest.skip("requires the veRL v0.8.0 source checkout")
    torch = pytest.importorskip("torch")

    def load(relative_path, name, namespace):
        path = Path(source) / "verl" / relative_path
        function = next(
            node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[name]

    masked_sum = load("utils/torch_functional.py", "masked_sum", {"torch": torch})
    from typing import Optional

    return load(
        "trainer/ppo/core_algos.py",
        "agg_loss",
        {"torch": torch, "verl_F": SimpleNamespace(masked_sum=masked_sum), "Optional": Optional},
    )


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"])
@pytest.mark.parametrize("divisors", [(4, 12), (12, 4)])
@pytest.mark.parametrize("dynamic", [False, True])
def test_asymmetric_pool_gradient_matches_official_whole_batch(official_agg_loss, mode, divisors, dynamic):
    import torch

    batch_size, horizon, shard_size = 64, 7, 4
    row = torch.arange(batch_size).unsqueeze(1)
    token = torch.arange(horizon)
    mask = (token < 1 + row % horizon) & ((row + token) % 3 != 0) & (row >= 4)
    features = torch.sin(0.13 * (row + 1) * (token + 1)).unsqueeze(-1) / torch.arange(1.0, 9, dtype=torch.float64)
    theta = torch.linspace(-0.5, 0.5, 8, dtype=torch.float64, requires_grad=True)
    losses = (features @ theta - 0.3).square()
    logical_tokens = mask.sum().item()
    expected = torch.autograd.grad(
        official_agg_loss(losses, mask, mode, batch_num_tokens=logical_tokens, global_batch_size=batch_size),
        theta,
        retain_graph=True,
    )[0]

    def pool_shards(indices, world_size, tokens):
        # Model engine dispatch and dp_size scaling, shard reduce-scatter,
        # then all-reduce of each shard across the HSDP replicas.
        per_rank = []
        for rank_indices in torch.as_tensor(list(indices)).chunk(world_size):
            loss = official_agg_loss(
                losses[rank_indices],
                mask[rank_indices],
                mode,
                dp_size=world_size,
                batch_num_tokens=tokens,
                global_batch_size=batch_size,
            )
            per_rank.append(torch.autograd.grad(loss, theta, retain_graph=True)[0])
        replica_count = world_size // shard_size
        per_replica = torch.stack(per_rank).view(replica_count, shard_size, -1).mean(dim=1)
        return per_replica.mean(dim=0).chunk(shard_size)

    if dynamic:
        caps = tuple(2 * divisor for divisor in divisors)
        queue = TrainerChunkQueue(batch_size, divisors, caps)
        contributions = [torch.zeros_like(expected), torch.zeros_like(expected)]
        seen = []
        for side in (0, 1):
            while chunk := queue.pull(side, rates=divisors, backlog_s=(0, 0)):
                seen.extend(chunk)
                contributions[side] += torch.cat(pool_shards(chunk, divisors[side], logical_tokens))
        assert sorted(seen) == list(range(batch_size))
        weights = 1.0, 1.0
    else:
        split = find_divisible_tail(
            batch_size,
            *divisors,
            primary_divisor=divisors[0],
            auxiliary_divisor=divisors[1],
        )
        ranges = range(split.primary_samples), range(split.primary_samples, batch_size)
        weights = partition_gradient_weights(mode, *(mask[list(indices)] for indices in ranges))
        contributions = [
            torch.cat(pool_shards(indices, world_size, mask[list(indices)].sum().item()))
            for indices, world_size in zip(ranges, divisors, strict=True)
        ]

    merged = contributions[0] * weights[0] + contributions[1] * weights[1]
    torch.testing.assert_close(merged, expected, rtol=0, atol=1e-6)
