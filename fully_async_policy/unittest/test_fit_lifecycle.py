"""Exercise task cleanup and failure propagation without launching Ray."""

import ast
import asyncio
from types import SimpleNamespace

import pytest

from fully_async_policy.unittest.test_window_accounting import RECIPE_DIR, load_class


def make_rollouter(methods):
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", methods)
    tree = ast.parse((RECIPE_DIR / "detach_utils.py").read_text())
    names = {"safe_create_task", "task_exception_handler"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"asyncio": asyncio}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "detach_utils.py", "exec"), namespace)
    tasks = []

    def create(coro, name, task_set=None):
        task = namespace["safe_create_task"](coro, name, task_set)
        tasks.append(task)
        return task

    getattr(cls, next(iter(methods))).__globals__["safe_create_task"] = create
    obj = cls()
    obj._uses_group_accounting = lambda: True
    obj.lock = asyncio.Lock()
    obj._resume_event = asyncio.Event()
    obj.message_queue_client = object()
    obj.active_tasks = set()
    return obj, tasks


@pytest.mark.parametrize("mode", ["generation", "monitor", "both", "normal", "cancel", "cleanup_error"])
def test_fit_lifecycle(mode, capsys):
    async def scenario():
        obj, tasks = make_rollouter({"fit"})
        started = [asyncio.Event(), asyncio.Event()]
        release = asyncio.Event()
        callback_errors = []
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: callback_errors.append(ctx))
        primary = RuntimeError("primary failure")

        async def child(index):
            started[index].set()
            await release.wait()
            if mode == "normal":
                return
            if mode == "both" or (index == 0 and mode in {"generation", "cleanup_error"}):
                raise primary
            if mode == "monitor" and index == 1:
                raise primary
            try:
                await asyncio.Event().wait()
            finally:
                if mode == "cleanup_error":
                    raise ValueError("secondary cleanup failure")

        obj._streaming_generation_main = lambda: child(0)
        obj._async_monitor_loop = lambda: child(1)
        parent = asyncio.create_task(obj.fit())
        try:
            await asyncio.gather(*(event.wait() for event in started))
            if mode == "cancel":
                parent.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await parent
            else:
                release.set()
                if mode == "normal":
                    await parent
                else:
                    with pytest.raises(RuntimeError, match="primary failure") as error:
                        await asyncio.wait_for(asyncio.shield(parent), timeout=0.5)
                    assert error.value is primary
            assert all(task.done() for task in tasks)
        finally:
            for task in [parent, *tasks]:
                task.cancel()
            await asyncio.gather(parent, *tasks, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))
    output = capsys.readouterr().out
    assert ("Rollouter fit completed" in output) == (mode == "normal")
    if mode == "cleanup_error":
        assert "secondary cleanup failure" in output


@pytest.mark.parametrize("mode", ["normal", "failure", "broken_queue", "blocked_queue", "cancel"])
def test_streaming_cleanup(mode):
    async def scenario():
        obj, tasks = make_rollouter({"_streaming_generation_main"})
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: None)
        obj.async_rollout_manager = object()
        obj.max_concurrent_samples = 2
        obj.pending_queue = asyncio.Queue()
        obj.running = True
        sent = []
        entered = asyncio.Event()
        release = asyncio.Event()
        primary = RuntimeError("processor failure")

        async def put_sample(sample):
            sent.append(sample)
            if mode == "broken_queue":
                raise ValueError("queue unavailable")
            if mode == "blocked_queue":
                await asyncio.Event().wait()
            return True

        async def feed():
            return

        async def processor():
            entered.set()
            await release.wait()
            if mode != "normal":
                raise primary

        obj.message_queue_client = SimpleNamespace(put_sample=put_sample)
        obj._feed_samples = feed
        obj._processor_worker = processor
        group = asyncio.create_task(asyncio.Event().wait())
        obj.active_tasks.add(group)
        parent = asyncio.create_task(obj._streaming_generation_main())
        try:
            await entered.wait()
            if mode == "cancel":
                parent.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await parent
            else:
                if mode == "normal":
                    group.cancel()
                    await asyncio.gather(group, return_exceptions=True)
                release.set()
                if mode == "normal":
                    await parent
                else:
                    with pytest.raises(RuntimeError, match="processor failure") as error:
                        await asyncio.wait_for(asyncio.shield(parent), timeout=0.5)
                    assert error.value is primary
            assert sent == ([None] if mode == "normal" else [])
            assert group.done()
            assert all(task.done() for task in tasks)
            assert not obj.running
            assert obj.feed_task is None and obj.processor_task is None
        finally:
            for task in [parent, group, *tasks]:
                task.cancel()
            await asyncio.gather(parent, group, *tasks, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def test_main_reports_rollouter_failure_and_requests_trainer_cancel():
    cls = load_class("fully_async_main.py", "FullyAsyncTaskRunner", {"_run_training_loop"})
    roll, train = object(), object()
    failure = RuntimeError("rollouter failed")
    cancelled, cleared = [], []

    def wait(refs, *, num_returns, timeout):
        assert refs == [roll, train] and num_returns == 1 and timeout is None
        return [roll], [train]

    def get(ref):
        assert ref is roll
        raise failure

    async def clear_queue():
        cleared.append(True)

    cls._run_training_loop.__globals__["ray"] = SimpleNamespace(
        wait=wait,
        get=get,
        cancel=cancelled.append,
    )
    runner = cls()
    runner.components = {
        "rollouter": SimpleNamespace(fit=SimpleNamespace(remote=lambda: roll)),
        "trainer": SimpleNamespace(fit=SimpleNamespace(remote=lambda: train)),
        "message_queue_client": SimpleNamespace(clear_queue=clear_queue),
    }
    with pytest.raises(RuntimeError) as result:
        runner._run_training_loop()
    assert result.value is failure and train in cancelled
    assert cleared == [True]


def test_disabled_fit_keeps_official_error_and_eof_semantics():
    async def scenario():
        obj, _ = make_rollouter({"fit", "_streaming_generation_main"})
        obj._uses_group_accounting = lambda: False
        obj.async_rollout_manager = object()
        messages = []
        obj.max_concurrent_samples = 1

        async def fail():
            raise RuntimeError("feed failed")

        async def block():
            await asyncio.Event().wait()

        async def monitor():
            while obj.running:
                await asyncio.sleep(0)

        async def put(sample):
            messages.append(sample)

        obj._feed_samples, obj._processor_worker = fail, block
        obj._async_monitor_loop = monitor
        obj.message_queue_client = SimpleNamespace(put_sample=put)
        assert await obj.fit() is None
        assert messages == [None]

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))
