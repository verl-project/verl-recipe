"""Replay finite candidate streams through admission and queue handoff."""

import pytest


@pytest.mark.parametrize(
    "outcomes,limit,window",
    [
        ([True] * 4, 4, 4),
        ([True] * 6, 6, 4),
        ([True, False, True, False], 3, 4),
        ([False] * 5, 8, 4),
        ([], 3, 4),
        ([True], 0, 4),
        ([True], 3, 2),
    ],
)
def test_finite_candidates_reach_eof(outcomes, limit, window):
    import asyncio
    from types import SimpleNamespace

    from fully_async_policy.unittest.test_fit_lifecycle import make_rollouter
    from fully_async_policy.unittest.test_window_accounting import (
        Batch,
        cleanup,
        load_class,
        setup_window,
    )

    async def scenario():
        obj, queue, _, _ = await setup_window()
        await cleanup(obj)
        obj.active_tasks.clear()
        while await queue.get_queue_size():
            await queue.get_sample()
        obj.pending_group_ids.clear()
        obj.window_used = 0
        obj.total_generated_samples = obj.processed_sample_count = 0
        obj.global_steps, obj.total_rollout_steps = 1, limit
        obj.max_concurrent_samples = 2
        obj.required_samples = 2
        obj.max_required_samples = window
        obj.pending_queue = asyncio.Queue(maxsize=2)
        obj._create_continuous_iterator = lambda: iter((0, i) for i in range(len(outcomes)))
        obj.running = True
        obj.feed_task = obj.processor_task = None
        calls = []

        async def generate(batch):
            index = len(calls)
            calls.append(batch.sample_id)
            await asyncio.sleep(0)
            batch.non_tensor_batch["acc"] = [1, 0] * 4 if outcomes[index] else [0] * 8
            return batch

        obj.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)
        namespace = obj._feed_samples.__globals__
        namespace["prepare_single_generation_data"] = lambda index, config: Batch(str(index))
        namespace["RolloutSample"] = SimpleNamespace
        helper, _ = make_rollouter({"fit"})
        namespace["safe_create_task"] = helper.fit.__globals__["safe_create_task"]
        received = []

        async def consume():
            while True:
                item, _ = await queue.get_sample()
                if item is None:
                    break
                received.append(item)
                if limit > window and len(received) % obj.required_samples == 0:
                    await obj.reset_staleness()

        if window == 2:
            cls = load_class("fully_async_trainer.py", "FullyAsyncTrainer", {"_get_samples_from_queue"})
            trainer = cls()
            trainer.dynamic_schedule_enabled = False
            trainer.message_queue_client = queue
            trainer.required_samples = 2
            consumed_before = queue.total_consumed
            produced_before = queue.total_produced
            _, result = await asyncio.wait_for(
                asyncio.gather(obj._streaming_generation_main(), trainer._get_samples_from_queue()), timeout=3
            )
            assert result == (None, None)
            assert queue.total_consumed - consumed_before == 1
            assert queue.total_produced - produced_before == 1
        else:
            await asyncio.wait_for(asyncio.gather(obj._streaming_generation_main(), consume()), timeout=3)
            assert len(received) == sum(outcomes[:limit])
        assert len(calls) == min(len(outcomes), limit)
        assert calls == [str(i) for i in range(min(len(outcomes), limit))]
        assert not obj.pending_group_ids and not obj.active_tasks
        assert obj.pending_queue.empty()

    asyncio.run(scenario())


def test_disabled_zero_budget_and_eof_keep_official_accounting():
    import asyncio
    from types import SimpleNamespace

    from fully_async_policy.unittest.test_window_accounting import cleanup, setup_window

    async def scenario():
        obj, _, _, _ = await setup_window()
        await cleanup(obj)
        obj.active_tasks.clear()
        obj.pass_rate_range = None
        obj.global_steps, obj.total_rollout_steps = 1, 0
        obj.staleness_samples = 0
        obj._create_continuous_iterator = lambda: iter([(0, "candidate")])
        ns = obj._feed_samples.__globals__
        ns["prepare_single_generation_data"] = lambda value, config: value
        ns["RolloutSample"] = SimpleNamespace
        observed = []

        async def observe(sample):
            observed.append(sample.sample_id)

        obj._process_single_sample_streaming = observe
        await obj._feed_samples()
        await obj._processor_worker()
        assert observed == ["sample_0_1"]
        assert obj.staleness_samples == 2
        assert "count/filtered_groups" not in await obj.get_statistics()

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def test_filtered_groups_reports_latest_cumulative_snapshot():
    from fully_async_policy.unittest.test_window_accounting import load_class

    methods = {"_init_aggregation_rules", "_get_aggregation_type", "_aggregate_single_metric"}
    aggregator = load_class("detach_utils.py", "MetricsAggregator", methods)()
    aggregator.aggregation_rules = aggregator._init_aggregation_rules()
    assert aggregator._aggregate_single_metric("fully_async/count/filtered_groups", [1, 2]) == 2
