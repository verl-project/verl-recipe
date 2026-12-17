"""Test reward extraction and group admission with real tensors."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fully_async_policy.group_filter import NormalizedRewardRangeConfig
from fully_async_policy.unittest.test_window_accounting import cleanup, load_class, setup_window


class Batch:
    def __init__(self, rows):
        self.batch = {"rm_scores": torch.zeros(rows, 3)}
        self.non_tensor_batch = {}
        self.rows = rows

    def __len__(self):
        return self.rows


@pytest.mark.parametrize("threshold_mode", [False, True])
@pytest.mark.parametrize("values,accepted", [([0.1, 0.4] * 4, True), ([0.49, 0.51] * 4, False)])
def test_complete_group_shares_accounting(values, accepted, threshold_mode):
    values = list(values)

    async def scenario():
        obj, queue, _, _ = await setup_window()
        await cleanup(obj)
        obj.active_tasks.clear()
        while await queue.get_queue_size():
            await queue.get_sample()
        obj.pass_rate_range = None
        obj.normalized_reward_range = NormalizedRewardRangeConfig(0, 1)
        if threshold_mode:
            from fully_async_policy.group_filter import NormalizedRewardThresholdConfig

            obj.normalized_reward_range = None
            obj.pass_rate_range = [0.2, 0.8]
            obj.normalized_reward_threshold = NormalizedRewardThresholdConfig(0, 1, 0.85)
            values[:] = [0.5, 0.85] * (len(values) // 2) if accepted else [0.9] * len(values)
        obj.pending_group_ids, obj.window_used = {"range"}, 1
        obj._accepts_reward_group.__globals__["torch"] = torch
        output = Batch(8)
        output.batch["rm_scores"][:, -1] = torch.tensor(values)
        before = output.batch["rm_scores"].clone()

        async def generate(batch):
            return output

        obj.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)
        sample = SimpleNamespace(sample_id="range", full_batch=Batch(8), rollout_status={})
        await obj._process_single_sample_streaming(sample)
        assert await queue.get_queue_size() == int(accepted)
        assert obj.filtered_groups == int(not accepted)
        assert obj.window_used == int(accepted) and not obj.pending_group_ids
        torch.testing.assert_close(output.batch["rm_scores"], before)

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def test_conflicting_filter_configuration_fails_at_startup():
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"__init__"})
    config = SimpleNamespace(
        async_training={"pass_rate_range": [0.2, 0.8], "normalized_reward_range": {"lower_bound": 0, "upper_bound": 1}}
    )
    with pytest.raises(ValueError, match="Choose either"):
        cls(config=config, tokenizer=None)


@pytest.mark.parametrize("continuous", [False, True])
def test_complete_group_cannot_silently_shrink(continuous):
    async def scenario():
        obj, queue, _, _ = await setup_window()
        await cleanup(obj)
        obj.active_tasks.clear()
        while await queue.get_queue_size():
            await queue.get_sample()
        obj.pending_group_ids, obj.window_used = {"short"}, 1
        obj._accepts_reward_group.__globals__["torch"] = torch
        if continuous:
            obj.pass_rate_range = None
            obj.normalized_reward_range = NormalizedRewardRangeConfig(0, 1)

        async def generate(batch):
            result = Batch(4)
            result.non_tensor_batch["acc"] = np.array([0, 0, 1, 1])
            result.batch["rm_scores"][:] = 0
            result.batch["rm_scores"][:, -1] = torch.tensor([0.1, 0.4, 0.1, 0.4])
            return result

        obj.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)
        with pytest.raises(ValueError):
            await obj._process_single_sample_streaming(SimpleNamespace(sample_id="short", full_batch=Batch(8)))
        assert await queue.get_queue_size() == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["sum", "missing", "one_dimensional", "nan", "complex", "boolean"])
def test_real_reward_tensor_boundary(kind):
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"_accepts_reward_group"})
    cls._accepts_reward_group.__globals__["torch"] = torch
    obj = cls()
    obj.normalized_reward_threshold = None
    obj.pass_rate_range = None
    obj.normalized_reward_range = NormalizedRewardRangeConfig(0, 1)
    output = Batch(2)
    output.batch["rm_scores"] = torch.tensor([[0.05] * 3, [0.15] * 3])
    if kind == "sum":
        before = output.batch["rm_scores"].clone()
        assert obj._accepts_reward_group([output], 2)
        torch.testing.assert_close(output.batch["rm_scores"], before)
        return
    if kind == "missing":
        del output.batch["rm_scores"]
    elif kind == "one_dimensional":
        output.batch["rm_scores"] = torch.tensor([0.1, 0.4])
    elif kind == "nan":
        output.batch["rm_scores"][0, 0] = float("nan")
    elif kind == "complex":
        output.batch["rm_scores"] = output.batch["rm_scores"].to(torch.complex64)
    else:
        output.batch["rm_scores"] = output.batch["rm_scores"].bool()
    with pytest.raises(ValueError):
        obj._accepts_reward_group([output], 2)


@pytest.mark.parametrize("with_range", [False, True])
def test_threshold_requires_pass_rate_policy(with_range):
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"__init__"})
    options = {"normalized_reward_threshold": {"lower_bound": 0, "upper_bound": 1, "threshold": 0.85}}
    if with_range:
        options["normalized_reward_range"] = {"lower_bound": 0, "upper_bound": 1}
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig

    cls.__init__.__globals__["NormalizedRewardRangeConfig"] = NormalizedRewardRangeConfig
    with pytest.raises(ValueError, match="requires pass_rate_range"):
        cls(config=SimpleNamespace(async_training=options), tokenizer=None)


@pytest.mark.parametrize("strategy", ["pass_rate_range", "normalized_reward_range"])
def test_dynamic_scheduling_rejected_for_filter(strategy):
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"__init__"})
    cls.__init__.__globals__["NormalizedRewardRangeConfig"] = NormalizedRewardRangeConfig
    options = {"use_dynamic_resource_scheduling": True}
    options[strategy] = [0.2, 0.8] if strategy == "pass_rate_range" else {"lower_bound": 0, "upper_bound": 1}
    with pytest.raises(ValueError, match="dynamic resource scheduling"):
        cls(config=SimpleNamespace(async_training=options), tokenizer=None)
