"""Check queue eviction, end-of-stream delivery and consumer wakeup."""

import asyncio

import pytest

from fully_async_policy.unittest.test_window_accounting import load_class


def make_queue(config=None, capacity=1):
    methods = {"__init__", "put_sample", "get_sample", "get_queue_size", "shutdown"}
    return load_class("message_queue.py", "MessageQueue", methods)(config, max_queue_size=capacity)


def test_eof_preserves_full_queue_and_native_eviction():
    async def scenario():
        queue = make_queue({"async_training": {"pass_rate_range": [0.2, 0.8]}})
        assert await queue.put_sample(b"first")
        assert not await queue.put_sample(b"last")
        for _ in range(2):
            assert await queue.put_sample(None)
        assert await queue.get_queue_size() == 1
        assert await queue.get_sample() == (b"last", 0)
        assert await queue.get_sample() == (None, 0)
        assert (queue.total_produced, queue.total_consumed, queue.dropped_samples) == (2, 1, 1)
        with pytest.raises(RuntimeError, match="after EOF"):
            await queue.put_sample(b"late")

    asyncio.run(asyncio.wait_for(scenario(), 2))


@pytest.mark.parametrize("close", ["eof", "shutdown"])
def test_empty_queue_releases_consumer(close):
    async def scenario():
        queue = make_queue({"async_training": {"pass_rate_range": [0.2, 0.8]}})
        read = asyncio.create_task(queue.get_sample())
        await asyncio.sleep(0)
        assert not read.done()
        if close == "eof":
            await queue.put_sample(None)
        else:
            await queue.shutdown()
        assert await read == (None, 0)
        assert await queue.get_sample() == (None, 0)

    asyncio.run(asyncio.wait_for(scenario(), 2))


def test_dynamic_tail_preserves_native_wait_threshold():
    async def scenario():
        queue = make_queue({"async_training": {"use_dynamic_resource_scheduling": True}}, capacity=2)
        cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"wait_for_enough_samples"})
        rollouter = cls()
        rollouter.message_queue_client = queue
        await queue.put_sample(b"tail")
        await queue.put_sample(None)
        assert await rollouter.wait_for_enough_samples(2, timeout=0) == 2
        assert await queue.get_sample() == (b"tail", 1)
        assert await queue.get_sample() == (None, 0)
        await queue.put_sample(None)
        assert await queue.get_queue_size() == 1

    asyncio.run(scenario())


def test_disabled_full_queue_eof_matches_official():
    async def scenario():
        queue = make_queue()
        await queue.put_sample(b"last")
        assert not await queue.put_sample(None)
        assert await queue.get_sample() == (None, 0)
        assert (queue.total_produced, queue.total_consumed, queue.dropped_samples) == (2, 1, 1)
        await queue.shutdown()
        assert await queue.get_sample() is None

    asyncio.run(scenario())
