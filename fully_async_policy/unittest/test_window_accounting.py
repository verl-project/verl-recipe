"""Exercise production accounting methods with controlled generation and queue acknowledgements.

Ray, model workers and the DataProto container are replaced at the process boundary."""

import ast
import asyncio
import logging
import pickle
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fully_async_policy.group_filter import (
    accepts_normalized_range,
    accepts_pass_rate,
    normalized_success_labels,
)

RECIPE_DIR = Path(__file__).resolve().parents[1]


def load_class(filename, name, methods):
    source = RECIPE_DIR / filename
    tree = ast.parse(source.read_text())
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == name)
    node.bases = []
    node.decorator_list = []
    node.body = [
        item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in methods
    ]
    namespace = {
        "__name__": __name__,
        "asyncio": asyncio,
        "time": time,
        "np": np,
        "deque": deque,
        "logger": logging.getLogger(name),
        "normalized_success_labels": normalized_success_labels,
        "accepts_normalized_range": accepts_normalized_range,
        "accepts_pass_rate": accepts_pass_rate,
        "safe_create_task": safe_create_task,
        "ray": SimpleNamespace(cloudpickle=pickle),
    }
    future = ast.parse("from __future__ import annotations").body
    module = ast.Module(body=future + [node], type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[name]


def safe_create_task(coro, name, task_set):
    task = asyncio.create_task(coro, name=name)
    task_set.add(task)
    return task


class Batch:
    def __init__(self, sample_id):
        self.sample_id = sample_id
        self.non_tensor_batch = {}

    def __len__(self):
        return 8


class Generation:
    def __init__(self):
        self.started = {}
        self.results = {}

    def sample(self, sample_id):
        self.started[sample_id] = asyncio.Event()
        self.results[sample_id] = asyncio.get_running_loop().create_future()
        return SimpleNamespace(sample_id=sample_id, full_batch=Batch(sample_id))

    async def generate_sequences_single(self, batch):
        self.started[batch.sample_id].set()
        return await self.results[batch.sample_id]

    def finish(self, sample_id, accepted):
        batch = Batch(sample_id)
        batch.non_tensor_batch["acc"] = [1, 0] * 4 if accepted else [0] * 8
        self.results[sample_id].set_result(batch)


class ObservedLock(asyncio.Lock):
    def __init__(self):
        super().__init__()
        self.blocked = asyncio.Event()

    async def __aenter__(self):
        if self.locked():
            self.blocked.set()
        return await super().__aenter__()


class QueueClient:
    def __init__(self, queue):
        self.queue = queue
        self.query_started = asyncio.Event()
        self.allow_reply = asyncio.Event()
        self.allow_reply.set()
        self.put_committed = asyncio.Event()
        self.allow_put_reply = asyncio.Event()
        self.allow_put_reply.set()

    async def get_queue_size(self):
        self.query_started.set()
        await self.allow_reply.wait()
        return await self.queue.get_queue_size()

    async def get_statistics(self):
        return await self.queue.get_statistics()

    async def put_sample(self, sample):
        result = await self.queue.put_sample(sample)
        self.put_committed.set()
        await self.allow_put_reply.wait()
        return result


async def setup_window():
    queue_type = load_class(
        "message_queue.py",
        "MessageQueue",
        {
            "__init__",
            "put_sample",
            "get_sample",
            "get_queue_size",
            "get_statistics",
        },
    )
    queue = queue_type({"async_training": {"pass_rate_range": [0.2, 0.8]}}, max_queue_size=8)
    for index in range(6):
        await queue.put_sample(pickle.dumps(index))
    for _ in range(4):
        await queue.get_sample()
    rollouter_type = load_class(
        "fully_async_rollouter.py",
        "FullyAsyncRollouter",
        {
            "_accepts_reward_group",
            "_process_single_sample_streaming",
            "reset_staleness",
            "_filtered_processor_worker",
            "_processor_worker",
            "_should_pause_generation",
            "get_statistics",
            "_uses_group_accounting",
            "_reject_group",
            "_window_occupancy",
            "_dispatch_filtered_group",
            "_on_filtered_group_done",
            "_record_active_count",
            "_feed_samples",
            "_streaming_generation_main",
        },
    )
    rollouter = rollouter_type()
    rollouter.__dict__.update(
        normalized_reward_threshold=None,
        normalized_reward_range=None,
        feed_task=None,
        pass_rate_range=[0.2, 0.8],
        filtered_groups=0,
        processed_sample_count=6,
        window_used=8,
        pending_group_ids={"old_a", "old_b"},
        accounting_lock=ObservedLock(),
        accounting_failed=False,
        staleness_samples=8,
        max_required_samples=8,
        max_queue_size=8,
        max_concurrent_samples=8,
        required_samples=4,
        staleness_threshold=1,
        total_generated_samples=6,
        dropped_stale_samples=0,
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=8))),
        lock=asyncio.Lock(),
        _resume_event=asyncio.Event(),
        paused=False,
        active_tasks=set(),
        pending_queue=asyncio.Queue(),
        step_start_time=time.time(),
        idle_start_time=0,
        _step_generated_samples=0,
        _completed_steps=0,
        _step_samples_history=[],
        _STEP_HISTORY_SIZE=10,
        _active_count_history=[],
        _compute_rollout_resource_utilization=lambda: 0.0,
    )
    rollouter.message_queue_client = QueueClient(queue)
    generator = Generation()
    rollouter.async_rollout_manager = generator
    tasks = []
    for sample_id in ("old_a", "old_b"):
        sample = generator.sample(sample_id)
        task = safe_create_task(rollouter._process_single_sample_streaming(sample), sample_id, rollouter.active_tasks)
        tasks.append(task)
        await generator.started[sample_id].wait()
    return rollouter, queue, generator, tasks


async def finish_rejections(generator, tasks):
    generator.finish("old_a", False)
    generator.finish("old_b", False)
    assert await asyncio.gather(*tasks) == [False, False]


async def cleanup(rollouter, processor=None):
    tasks = list(rollouter.active_tasks)
    if processor is not None:
        tasks.append(processor)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("sync_first, admitted", [(False, 2), (True, 6)])
def test_confirmed_refill_windows(sync_first, admitted):
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        processor = None
        try:
            await finish_rejections(generator, tasks)
            assert rollouter._window_occupancy() == 6
            assert await queue.get_queue_size() == 2
            if sync_first:
                await rollouter.reset_staleness()
                assert rollouter._window_occupancy() == 2
            for index in range(admitted + 1):
                await rollouter.pending_queue.put(generator.sample(f"new_{index}"))
            processor = asyncio.create_task(rollouter._processor_worker())
            await generator.started[f"new_{admitted - 1}"].wait()
            assert rollouter._window_occupancy() == 8
            assert await queue.get_queue_size() == 2
            assert not generator.started[f"new_{admitted}"].is_set()
            dispatched = [task for task in rollouter.active_tasks if task.get_name().startswith("new_")]
            for index in range(admitted):
                generator.finish(f"new_{index}", True)
            await asyncio.gather(*dispatched)
            assert rollouter.total_generated_samples == (12 if sync_first else 8)
            assert rollouter.processed_sample_count == (14 if sync_first else 10)
            assert await queue.get_queue_size() == (8 if sync_first else 4)
            assert await rollouter._should_pause_generation()
        finally:
            await cleanup(rollouter, processor)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


@pytest.mark.parametrize("phase", ["before", "during", "after"])
def test_rejections_release_once_across_reset(phase):
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        reset = None
        try:
            if phase == "before":
                await finish_rejections(generator, tasks)
                await rollouter.reset_staleness()
            elif phase == "during":
                rollouter.message_queue_client.allow_reply.clear()
                reset = asyncio.create_task(rollouter.reset_staleness())
                await rollouter.message_queue_client.query_started.wait()
                generator.finish("old_a", False)
                generator.finish("old_b", False)
                await rollouter.accounting_lock.blocked.wait()
                rollouter.message_queue_client.allow_reply.set()
                await reset
                await asyncio.gather(*tasks)
            else:
                await rollouter.reset_staleness()
                assert rollouter._window_occupancy() == 4
                await finish_rejections(generator, tasks)
            assert rollouter._window_occupancy() == 2
            assert rollouter.filtered_groups == 2
            assert await queue.get_queue_size() == 2
        finally:
            await cleanup(rollouter, reset)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


@pytest.mark.parametrize("phase", ["before", "during"])
def test_accepted_group_counts_once_across_reset(phase):
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        reset = None
        try:
            if phase == "during":
                rollouter.message_queue_client.allow_reply.clear()
                reset = asyncio.create_task(rollouter.reset_staleness())
                await rollouter.message_queue_client.query_started.wait()
            generator.finish("old_a", True)
            if reset is not None:
                await rollouter.accounting_lock.blocked.wait()
                assert await queue.get_queue_size() == 2
                rollouter.message_queue_client.allow_reply.set()
                await reset
            await tasks[0]
            assert await queue.get_queue_size() == 3
            assert not tasks[1].done()
            if reset is None:
                await rollouter.reset_staleness()
            assert rollouter.pending_group_ids == {"old_b"}
            assert rollouter._window_occupancy() == 4
        finally:
            await cleanup(rollouter, reset)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_reset_waits_for_committed_put_ack():
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        reset = None
        try:
            client = rollouter.message_queue_client
            client.allow_put_reply.clear()
            generator.finish("old_a", True)
            await client.put_committed.wait()
            assert await queue.get_queue_size() == 3
            assert rollouter.pending_group_ids == {"old_a", "old_b"}
            reset = asyncio.create_task(rollouter.reset_staleness())
            await rollouter.accounting_lock.blocked.wait()
            assert not client.query_started.is_set()
            client.allow_put_reply.set()
            await asyncio.gather(tasks[0], reset)
            assert rollouter._window_occupancy() == 4
            assert rollouter.pending_group_ids == {"old_b"}
        finally:
            await cleanup(rollouter, reset)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_eviction_still_completes_handoff_without_scheduler_lock():
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        try:
            queue.max_queue_size = 2
            async with rollouter.lock:
                generator.finish("old_a", True)
                await tasks[0]
            assert rollouter.pending_group_ids == {"old_b"}
            assert rollouter._window_occupancy() == 8
            assert await queue.get_queue_size() == 2
            assert queue.dropped_samples == 1
            await rollouter.reset_staleness()
            assert rollouter._window_occupancy() == 3
        finally:
            await cleanup(rollouter)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_cancelled_ack_stops_dispatch():
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        try:
            client = rollouter.message_queue_client
            client.allow_put_reply.clear()
            generator.finish("old_a", True)
            await client.put_committed.wait()
            tasks[0].cancel()
            await asyncio.gather(tasks[0], return_exceptions=True)
            assert rollouter.accounting_failed
            assert rollouter._window_occupancy() == 8
            assert "old_a" in rollouter.pending_group_ids
            with pytest.raises(RuntimeError, match="handoff failed"):
                await rollouter._should_pause_generation()
            with pytest.raises(RuntimeError, match="handoff failed"):
                await rollouter.reset_staleness()
        finally:
            await cleanup(rollouter)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_end_marker_does_not_reserve_slot():
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        try:
            await finish_rejections(generator, tasks)
            await rollouter.pending_queue.put(None)
            await rollouter._processor_worker()
            assert rollouter._window_occupancy() == 6
            assert not rollouter.pending_group_ids
        finally:
            await cleanup(rollouter)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_disabled_filter_uses_legacy_counter():
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        try:
            rollouter.pass_rate_range = None
            rollouter.window_used = 100
            rollouter.active_tasks.clear()
            generator.finish("old_a", True)
            generator.finish("old_b", False)
            await asyncio.gather(*tasks)
            await rollouter.reset_staleness()
            assert rollouter.staleness_samples == 4
            assert rollouter._window_occupancy() == 4
            assert rollouter.filtered_groups == 0
        finally:
            await cleanup(rollouter)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


class ObservedEvent(asyncio.Event):
    def __init__(self):
        super().__init__()
        self.cleared = asyncio.Event()

    def clear(self):
        super().clear()
        self.cleared.set()


def test_completed_groups_stop_contributing_to_utilization_before_sync():
    async def scenario():
        rollouter, _, generator, tasks = await setup_window()
        processor = None
        try:
            await finish_rejections(generator, tasks)
            rollouter.active_tasks.clear()  # Start with two free window slots and no running work.
            rollouter._resume_event = ObservedEvent()
            for name in ("C", "D", "E"):
                await rollouter.pending_queue.put(generator.sample(name))
            processor = asyncio.create_task(rollouter._processor_worker())
            await rollouter._resume_event.cleared.wait()  # E is waiting for a slot.
            running = list(rollouter.active_tasks)
            for name in ("C", "D"):
                generator.finish(name, True)
            await asyncio.gather(*running)

            assert (await rollouter.get_statistics())["monitor/active_tasks_size"] == 0
            assert rollouter._active_count_history[-1][1:] == (0, rollouter.max_concurrent_samples)
            assert rollouter.window_used == 8
            assert not generator.started["E"].is_set()
        finally:
            await cleanup(rollouter, processor)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


@pytest.mark.parametrize("cancelled", [False, True])
def test_filtered_processor_propagates_completed_group_errors(cancelled):
    async def scenario():
        rollouter, _, generator, tasks = await setup_window()
        await finish_rejections(generator, tasks)
        await rollouter._dispatch_filtered_group(generator.sample("broken"))
        if cancelled:
            generator.results["broken"].cancel()
        else:
            generator.results["broken"].set_exception(ValueError("generation failed"))
        await asyncio.gather(*rollouter.active_tasks, return_exceptions=True)
        await rollouter.pending_queue.put(None)
        with pytest.raises(asyncio.CancelledError if cancelled else ValueError):
            await rollouter._processor_worker()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_rejection_wakes_paused_processor():
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        processor = None
        try:
            rollouter._resume_event = ObservedEvent()
            await rollouter.pending_queue.put(generator.sample("replacement"))
            processor = asyncio.create_task(rollouter._processor_worker())
            await rollouter._resume_event.cleared.wait()
            generator.finish("old_a", False)
            await generator.started["replacement"].wait()
            assert rollouter._window_occupancy() == 8
            assert rollouter.pending_group_ids == {"old_b", "replacement"}
        finally:
            await cleanup(rollouter, processor)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_dispatch_rechecks_capacity_after_wait():
    async def scenario():
        rollouter, queue, generator, tasks = await setup_window()
        dispatch = None
        try:
            rollouter._resume_event = ObservedEvent()
            sample = generator.sample("waiting")
            dispatch = asyncio.create_task(rollouter._dispatch_filtered_group(sample))
            await rollouter._resume_event.cleared.wait()
            assert not generator.started["waiting"].is_set()
            await rollouter.reset_staleness()
            await dispatch
            await generator.started["waiting"].wait()
            assert rollouter._window_occupancy() == 5
            assert rollouter.pending_group_ids == {"old_a", "old_b", "waiting"}
        finally:
            await cleanup(rollouter, dispatch)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))
