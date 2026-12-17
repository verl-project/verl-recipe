"""Check that synchronization can proceed while generation tasks drain."""

import asyncio
from types import SimpleNamespace

import pytest

from fully_async_policy.unittest.test_window_accounting import cleanup, setup_window


@pytest.mark.parametrize("eof", [False, True])
def test_sync_can_finish_during_processor_wait(eof):
    async def scenario():
        obj, _, generator, _ = await setup_window()
        await obj.reset_staleness()
        obj.max_concurrent_samples = 2
        reached = asyncio.Event()
        original = asyncio.wait

        async def observe(tasks, **kwargs):
            reached.set()
            return await original(tasks, **kwargs)

        obj._processor_worker.__globals__["asyncio"] = SimpleNamespace(**(vars(asyncio) | {"wait": observe}))
        await obj.pending_queue.put(None if eof else generator.sample("next"))
        worker = asyncio.create_task(obj._processor_worker())
        try:
            await reached.wait()
            await asyncio.wait_for(obj.reset_staleness(), timeout=1)
            assert obj.window_used == 4
        finally:
            await cleanup(obj, worker)

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


@pytest.mark.parametrize("mode", ["fixed", "eof"])
def test_zero_concurrency(mode):
    async def scenario():
        obj, _, generator, _ = await setup_window()
        await cleanup(obj)
        obj.active_tasks.clear()
        obj.staleness_samples = 0
        obj.max_concurrent_samples = 0
        await obj.pending_queue.put(None if mode == "eof" else generator.sample("next"))
        worker = asyncio.create_task(obj._processor_worker())
        try:
            if mode == "fixed":
                with pytest.raises(ValueError, match="concurrent"):
                    await worker
            else:
                await worker
        finally:
            await cleanup(obj, worker)

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))
