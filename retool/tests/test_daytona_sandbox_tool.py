"""Offline tests for the Daytona ReTool tool against the installed Daytona SDK (0.x or 2.x).

Clients are real SDK objects; only their network calls are replaced, and every replacement binds its
arguments to the real SDK signature. Run from the directory that contains ``recipe/``.
"""

import asyncio
import inspect
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.version import Version
from recipe.retool import daytona_sandbox_tool as dst

RETOOL = Path(__file__).resolve().parents[1]
SDK_VERSION = Version(version("daytona"))
SUPPORTS_V2 = SDK_VERSION >= Version("2.20")
needs_v2 = pytest.mark.skipif(not SUPPORTS_V2, reason="needs Daytona SDK 2.20+")


@pytest.fixture(autouse=True)
def daytona_env(monkeypatch):
    for name in ("DAYTONA_API_URL", "DAYTONA_SERVER_URL", "DAYTONA_V0_API_URL", "DAYTONA_V2_API_URL"):
        monkeypatch.delenv(name, raising=False)
    for name in ("DAYTONA_JWT_TOKEN", "DAYTONA_PROJECT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DAYTONA_API_KEY", "test-key")


def bind(real, *args, **kwargs):
    inspect.signature(real).bind(None, *args, **kwargs)


class FakeSandbox:
    """A sandbox whose methods bind to the real SDK sandbox class of the selected service."""

    def __init__(self, real_cls, state="started", sandbox_id="sb-1", reason="exited", error=None, delete_error=None):
        self.real_cls, self.state, self.id, self.error = real_cls, state, sandbox_id, None
        self.process, self.run_error, self.delete_error = SimpleNamespace(reason=reason), error, delete_error
        self.calls = []

    async def delete(self, **kwargs):
        bind(self.real_cls.delete, **kwargs)
        self.calls.append(("delete", kwargs))
        if self.delete_error is not None:
            raise self.delete_error
        self.state, self.error = "destroyed", None  # as the SDK's _observe_destroyed does

    async def run_code(self, code, **kwargs):  # v2 surface
        from daytona.v2 import UnsupportedOperationError

        bind(self.real_cls.run_code, code, **kwargs)
        self.calls.append(("run_code", code, kwargs))
        if kwargs.get("env") and not kwargs.get("isolated") and kwargs.get("context") is None:
            # The live v2 API fixes the shared kernel's env when the kernel starts.
            raise UnsupportedOperationError("env is fixed when the implicit kernel session is created")
        logs = SimpleNamespace(stdout="2\n", stderr="")
        return SimpleNamespace(logs=logs, results=(), error=self.run_error, process=self.process)


def make_tool(**config):
    return dst.CustomDaytonaSandboxTool({"type": "native", **config}, None)


def patch_v2(monkeypatch, tool, sandbox=None, create_error=None):
    """Replace v2 create; ``create_error`` fails only the first call, as a request that committed server-side."""
    from daytona.v2 import AsyncSandbox
    from daytona.v2.daytona import AsyncDaytona as V2

    sandbox = sandbox or FakeSandbox(AsyncSandbox)
    seen = {"create": []}

    async def create(image=None, **kwargs):
        bind(V2.create, image, **kwargs)
        seen["create"].append((image, kwargs))
        if create_error is not None and len(seen["create"]) == 1:
            raise create_error
        return sandbox

    monkeypatch.setattr(tool._daytona, "create", create)
    return sandbox, seen


@pytest.mark.parametrize("config_file", ["daytona_tool_config.yaml", "daytona_v2_tool_config.yaml"])
def test_tool_config_path_entry_point(config_file):
    from verl.tools.utils.tool_registry import initialize_tools_from_config

    expected = "v2" if "v2" in config_file else "v0"
    if expected == "v2" and not SUPPORTS_V2:
        with pytest.raises(ImportError, match=r"api_version='v2' requires Daytona SDK 2\.20"):
            initialize_tools_from_config(str(RETOOL / config_file))
        return
    (tool,) = initialize_tools_from_config(str(RETOOL / config_file))
    assert type(tool).__name__ == "CustomDaytonaSandboxTool"
    assert tool._api_version == expected
    if SDK_VERSION.major == 2:
        assert type(tool._daytona).__module__.startswith(f"daytona.{expected}.")


@needs_v2
def test_v2_create_execute_release_round_trip(monkeypatch):
    tool = make_tool(api_version="v2")
    sandbox, seen = patch_v2(monkeypatch, tool)

    async def run():
        instance_id, _ = await tool.create()
        response, _, metrics = await tool.execute(instance_id, {"code": "```python\n1+1\n```"})
        await tool.release(instance_id)
        await tool.close()
        return instance_id, response, metrics

    instance_id, response, metrics = asyncio.run(run())
    ((image, kwargs),) = seen["create"]
    assert image is None
    assert kwargs["idempotency_key"] == instance_id
    assert kwargs["labels"]["instance_id"] == instance_id
    assert kwargs["lifecycle_policy"] == {
        "timeout_seconds": 1800,
        "on_timeout": "delete",
        "idle_expiry_seconds": 900,
        "on_idle_timeout": "delete",
    }
    assert kwargs["wait_seconds"] == kwargs["create_timeout_seconds"] == 60
    assert sandbox.calls[0] == ("run_code", "print(1+1)", {"language": "python", "timeout": 30})
    assert sandbox.calls[1] == ("delete", {"timeout": 60})
    assert response.text == "2\n"
    assert metrics["daytona_api_version"] == "v2" and metrics["sandbox_id"] == "sb-1"
    assert tool._sandboxes == {} and tool._instance_dict == {}


@needs_v2
def test_v2_lifetime_is_capped_without_idle_expiry(monkeypatch):
    tool = make_tool(api_version="v2", auto_stop_interval=0, auto_delete_interval=45, create_timeout=17)
    _, seen = patch_v2(monkeypatch, tool)
    asyncio.run(tool.create())
    ((_, kwargs),) = seen["create"]
    assert kwargs["wait_seconds"] == kwargs["create_timeout_seconds"] == 17
    assert kwargs["lifecycle_policy"] == {"timeout_seconds": 2700, "on_timeout": "delete"}


@needs_v2
def test_v2_execute_with_envs_runs_in_an_isolated_kernel(monkeypatch):
    tool = make_tool(api_version="v2")
    sandbox, _ = patch_v2(monkeypatch, tool)

    async def run():
        instance_id, _ = await tool.create()
        return await tool.execute(instance_id, {"code": "1+1", "envs": {"A": "1"}})

    response, _, metrics = asyncio.run(run())
    assert response.text == "2\n" and not metrics["had_error"]
    run_kwargs = {"language": "python", "timeout": 30, "env": {"A": "1"}, "isolated": True}
    assert sandbox.calls[0] == ("run_code", "print(1+1)", run_kwargs)


@needs_v2
@pytest.mark.parametrize("delete_error", [None, TimeoutError("delete timed out")])
def test_v2_unstarted_sandbox_is_deleted_and_raises(monkeypatch, delete_error):
    from daytona.v2 import AsyncSandbox

    tool = make_tool(api_version="v2")
    sandbox = FakeSandbox(AsyncSandbox, state="queued", delete_error=delete_error)
    patch_v2(monkeypatch, tool, sandbox=sandbox)
    with pytest.raises(RuntimeError, match="sb-1 is 'queued', not started"):
        asyncio.run(tool.create())
    assert sandbox.calls == [("delete", {"timeout": 60})]
    assert tool._sandboxes == {}


@needs_v2
@pytest.mark.parametrize("error", ["limit", "queue_timeout"])
def test_v2_refused_create_is_not_replayed(monkeypatch, error):
    from daytona.v2 import LimitExceededError, QueueTimeoutError

    exc = {
        "limit": LimitExceededError("max_concurrent_sandboxes"),
        "queue_timeout": QueueTimeoutError("sb-1", "error", reason="queue_timed_out", operation="create"),
    }[error]
    tool = make_tool(api_version="v2")
    sandbox, seen = patch_v2(monkeypatch, tool, create_error=exc)
    with pytest.raises(type(exc)):
        asyncio.run(tool.create())
    assert len(seen["create"]) == 1 and sandbox.calls == []


@needs_v2
def test_failed_release_delete_is_logged_not_raised(monkeypatch, caplog):
    from daytona.v2 import AsyncSandbox

    tool = make_tool(api_version="v2")
    patch_v2(monkeypatch, tool, sandbox=FakeSandbox(AsyncSandbox, delete_error=TimeoutError("delete timed out")))

    async def run():
        instance_id, _ = await tool.create()
        await tool.release(instance_id)

    asyncio.run(run())
    assert "Could not delete Daytona sandbox sb-1: delete timed out" in caplog.text
    assert tool._sandboxes == {} and tool._instance_dict == {}


@needs_v2
@pytest.mark.parametrize("error", ["request_timeout", "connection", "cancelled"])
def test_v2_failed_or_cancelled_create_deletes_committed_sandbox(monkeypatch, error):
    from daytona.v2 import SandboxCreateConnectionError, SandboxCreateRequestTimeoutError

    exc = {
        "request_timeout": SandboxCreateRequestTimeoutError("key"),
        "connection": SandboxCreateConnectionError("key", "reset"),
        "cancelled": asyncio.CancelledError(),
    }[error]
    tool = make_tool(api_version="v2")
    committed, seen = patch_v2(monkeypatch, tool, create_error=exc)
    with pytest.raises(type(exc)):
        asyncio.run(tool.create())
    first, replay = seen["create"]
    assert replay == first  # same idempotency key and arguments, so the API returns the committed sandbox
    assert committed.calls == [("delete", {"timeout": 60})]
    assert tool._sandboxes == {}


@needs_v2
@pytest.mark.parametrize(
    "reason, error, expected",
    [
        ("timed_out", None, "2\nExecution ended early: timed_out"),
        ("exited", ("Traceback:\n", "ZeroDivisionError"), "2\nZeroDivisionError: x\nTraceback:\n\nZeroDivisionError"),
    ],
)
def test_v2_execute_reports_early_end_and_traceback(monkeypatch, reason, error, expected):
    from daytona.v2 import AsyncSandbox

    tool = make_tool(api_version="v2")
    error = error and SimpleNamespace(name="ZeroDivisionError", value="x", traceback=error)
    patch_v2(monkeypatch, tool, sandbox=FakeSandbox(AsyncSandbox, reason=reason, error=error))

    async def run():
        instance_id, _ = await tool.create()
        return await tool.execute(instance_id, {"code": "1"})

    response, _, metrics = asyncio.run(run())
    assert response.text == expected
    assert metrics["had_error"] and metrics["stderr_chars"] == 0


@needs_v2
def test_cancelled_release_still_deletes(monkeypatch):
    from daytona.v2 import AsyncSandbox

    tool = make_tool(api_version="v2")
    gate = asyncio.Event()

    class SlowDelete(FakeSandbox):
        async def delete(self, **kwargs):
            await gate.wait()
            await super().delete(**kwargs)

    sandbox, _ = patch_v2(monkeypatch, tool, sandbox=SlowDelete(AsyncSandbox))

    async def run():
        instance_id, _ = await tool.create()
        release = asyncio.create_task(tool.release(instance_id))
        await asyncio.sleep(0)
        release.cancel()
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await release
        await asyncio.sleep(0)

    asyncio.run(run())
    assert sandbox.calls == [("delete", {"timeout": 60})]


@needs_v2
@pytest.mark.parametrize(
    "config, env, message",
    [
        ({"api_version": "v2", "snapshot": "s"}, {}, "takes an `image`"),
        ({"api_version": "v2", "auto_delete_interval": -1}, {}, "positive auto_delete_interval"),
        ({"api_version": "v2", "api_url": "https://x"}, {}, "set DAYTONA_V2_API_URL"),
        ({"api_version": "v2"}, {"DAYTONA_API_URL": "https://staging.example"}, "set DAYTONA_V2_API_URL"),
        ({"api_version": "v2"}, {"DAYTONA_SERVER_URL": "https://staging.example"}, "ignores DAYTONA_SERVER_URL"),
        ({"api_version": "v2"}, {"DAYTONA_V2_API_URL": " "}, "DAYTONA_V2_API_URL is set but empty"),
        ({"api_version": "v2"}, {"DAYTONA_V2_API_URL": "/"}, "DAYTONA_V2_API_URL is set but empty"),
        ({"api_version": "v0", "image": "i"}, {}, "takes a `snapshot`"),
    ],
)
def test_misrouted_config_fails_instead_of_falling_back(monkeypatch, config, env, message):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        make_tool(**config)


def test_unknown_api_version_is_rejected():
    with pytest.raises(ValueError, match="api_version must be 'v0' or 'v2', got 'V2'"):
        make_tool(api_version="V2")


@needs_v2
def test_v2_explicit_endpoint_is_accepted(monkeypatch):
    monkeypatch.setenv("DAYTONA_API_URL", "https://legacy.example")
    monkeypatch.setenv("DAYTONA_V2_API_URL", "https://v2.example")
    assert make_tool(api_version="v2")._api_version == "v2"


@pytest.mark.skipif(SDK_VERSION.major != 2, reason="needs Daytona SDK 2.x")
def test_project_id_reaches_the_client(monkeypatch):
    monkeypatch.setenv("DAYTONA_PROJECT_ID", "ambient")
    assert make_tool(project_id="chosen")._root._config.project_id == "chosen"


def test_v0_default_keeps_create_params_and_output_format(monkeypatch):
    tool = make_tool(snapshot="snap", env_vars={"A": "1"}, labels={"team": "rl"})
    assert tool._api_version == "v0"
    real_create = type(tool._daytona).create
    seen = {}

    class V0Sandbox:
        id = "sb-v0"

        async def delete(self, **kwargs):
            seen["delete"] = kwargs

        class code_interpreter:  # noqa: N801 - mirrors the SDK attribute
            @staticmethod
            async def run_code(code, **kwargs):
                seen["run_code"] = (code, kwargs)
                error = SimpleNamespace(name="NameError", value="x", traceback="tb")
                return SimpleNamespace(stdout="a\n", stderr="", error=error)

    async def create(params=None, **kwargs):
        bind(real_create, params, **kwargs)
        seen["create"] = (params, kwargs)
        return V0Sandbox()

    monkeypatch.setattr(tool._daytona, "create", create)

    async def run():
        instance_id, _ = await tool.create()
        response, _, metrics = await tool.execute(instance_id, {"code": "x"})
        await tool.release(instance_id)
        return instance_id, response, metrics

    instance_id, response, metrics = asyncio.run(run())
    params, kwargs = seen["create"]
    assert type(params) is tool._create_sandbox_params_cls
    assert (params.name, params.snapshot, params.language) == (f"verl-daytona-{instance_id[:8]}", "snap", "python")
    assert (params.env_vars, params.auto_stop_interval, params.auto_delete_interval) == ({"A": "1"}, 15, 30)
    assert params.labels == {
        "team": "rl",
        "framework": "verl",
        "backend": "daytona",
        "tool": "code_interpreter",
        "instance_id": instance_id,
    }
    assert kwargs == {"timeout": 60}
    assert seen["run_code"] == ("print(x)", {"timeout": 30, "envs": None})
    assert response.text == "a\nNameError: x\ntb"
    assert metrics["daytona_api_version"] == "v0" and metrics["had_error"]
    assert seen["delete"] == {"timeout": 60}
