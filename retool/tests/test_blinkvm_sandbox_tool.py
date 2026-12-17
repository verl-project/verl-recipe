# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline tests for the BlinkVM ReTool tool: a fake SDK, no network, no GPU.

Run from the verl root (where this repository is checked out as ``recipe``):
``pytest recipe/retool/tests/test_blinkvm_sandbox_tool.py``
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from recipe.retool import blinkvm_sandbox_tool
from recipe.retool.blinkvm_sandbox_tool import TIMEOUT_TEXT, CustomBlinkVMSandboxTool

from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.utils.tool_registry import initialize_tools_from_config

CONFIG_PATH = Path(__file__).parents[1] / "blinkvm_tool_config.yaml"


class Limited(Exception):
    """Stands in for the SDK's concurrency and rate limit errors."""


def execution(stdout="", stderr="", error=None):
    return SimpleNamespace(
        logs=SimpleNamespace(stdout=[stdout] if stdout else [], stderr=[stderr] if stderr else []), error=error
    )


class FakeSandbox:
    """Records what the tool does. ``script`` holds the next results of ``create`` and ``run_code``."""

    created: list["FakeSandbox"] = []
    create_script: list = []
    run_script: list = []
    open_now = max_open = 0
    kill_fails = False

    def __init__(self, kwargs):
        self.sandbox_id = f"sbx{len(FakeSandbox.created)}"
        self.create_kwargs = kwargs
        self.codes = []
        self.killed = False
        FakeSandbox.created.append(self)
        FakeSandbox.open_now += 1
        FakeSandbox.max_open = max(FakeSandbox.max_open, FakeSandbox.open_now)

    @classmethod
    async def create(cls, **kwargs):
        step = cls.create_script.pop(0) if cls.create_script else None
        if isinstance(step, BaseException):
            raise step
        return cls(kwargs)

    async def run_code(self, code, **kwargs):
        self.codes.append((code, kwargs))
        step = FakeSandbox.run_script.pop(0) if FakeSandbox.run_script else execution(stdout="ok\n")
        await asyncio.sleep(0.01)
        return step

    async def kill(self):
        self.killed = True
        FakeSandbox.open_now -= 1
        if FakeSandbox.kill_fails:
            raise RuntimeError("delete failed")
        return True


@pytest.fixture
def make_tool(monkeypatch):
    FakeSandbox.created, FakeSandbox.create_script, FakeSandbox.run_script = [], [], []
    FakeSandbox.open_now = FakeSandbox.max_open = 0
    FakeSandbox.kill_fails = False
    monkeypatch.setenv("BLINK_SANDBOX_API_KEY", "test-key")
    monkeypatch.setattr(blinkvm_sandbox_tool, "_load_blinkvm_sdk", lambda: (FakeSandbox, (Limited,)))

    def make(**overrides):
        tool = initialize_tools_from_config(str(CONFIG_PATH))[0]
        for key, value in overrides.items():
            setattr(tool, key, value)
        return tool

    return make


async def call(tool, code="1 + 1"):
    """One tool call, the way verl's ToolAgentLoop makes it: create -> execute -> release."""
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.tools = {tool.name: tool}
    loop.max_tool_response_length = 10000
    loop.tool_response_truncate_side = "middle"
    function_call = FunctionCall(name=tool.name, arguments=json.dumps({"code": code}))
    response, _, metrics = await loop._call_tool(function_call, {})
    return response.text, metrics


def test_config_loads_through_verl_registry(make_tool):
    tool = make_tool()
    assert isinstance(tool, CustomBlinkVMSandboxTool)
    assert tool.name == "code_interpreter"
    assert tool.template == "code-interpreter-v1"
    assert tool.allow_internet_access is False


def test_defaults_without_config(make_tool):
    tool = CustomBlinkVMSandboxTool({"type": "native"}, None)
    assert tool.name == "code_interpreter"
    assert tool.allow_internet_access is False
    assert (tool.default_timeout, tool.sandbox_timeout) == (30, 300)


def test_missing_api_key_is_an_error(make_tool, monkeypatch):
    monkeypatch.delenv("BLINK_SANDBOX_API_KEY")
    with pytest.raises(ValueError, match="BLINK_SANDBOX_API_KEY"):
        make_tool()


def test_correct_code_runs_in_a_fresh_sandbox_that_is_deleted(make_tool):
    tool = make_tool()
    FakeSandbox.run_script = [execution(stdout="4\n")]

    text, metrics = asyncio.run(call(tool, "```python\nx = 2\nx + 2\n```"))

    assert text == "4\n"
    assert metrics == {"sandbox_id": "sbx0", "had_error": False, "error_name": None}
    (sandbox,) = FakeSandbox.created
    assert sandbox.codes == [("x = 2\nprint(x + 2)", {"language": "python", "timeout": 30})]
    assert sandbox.create_kwargs["template"] == "code-interpreter-v1"
    assert sandbox.create_kwargs["allow_internet_access"] is False
    assert sandbox.create_kwargs["timeout"] == 300
    assert sandbox.create_kwargs["metadata"] == {"framework": "verl", "tool": "code_interpreter"}
    assert sandbox.killed
    assert tool._sandboxes == {} and tool._instance_dict == {}


def test_each_call_gets_its_own_sandbox(make_tool):
    tool = make_tool()

    async def two_calls():
        await call(tool, "x = 1")
        await call(tool, "print(x)")

    asyncio.run(two_calls())
    assert [s.sandbox_id for s in FakeSandbox.created] == ["sbx0", "sbx1"]
    assert all(s.killed for s in FakeSandbox.created)


def test_runtime_error_returns_output_and_traceback(make_tool):
    tool = make_tool()
    traceback = "Traceback (most recent call last)\n----> 1 1/0\n\nZeroDivisionError: division by zero"
    error = SimpleNamespace(name="ZeroDivisionError", value="division by zero", traceback=traceback)
    FakeSandbox.run_script = [execution(stdout="before\n", error=error)]

    text, metrics = asyncio.run(call(tool, "print('before')\n1/0"))

    assert text == f"before\n{traceback}"
    assert metrics["had_error"] is True and metrics["error_name"] == "ZeroDivisionError"


def test_timeout_returns_the_timeout_text(make_tool):
    tool = make_tool()
    error = SimpleNamespace(name="TimeoutError", value="execution exceeded 30000 ms", traceback="")
    FakeSandbox.run_script = [execution(error=error)]

    text, _ = asyncio.run(call(tool, "while True: pass"))

    assert text == TIMEOUT_TEXT
    assert FakeSandbox.created[0].killed


def test_create_backs_off_while_at_the_team_limit(make_tool):
    tool = make_tool(retry_delay=0.0)
    FakeSandbox.create_script = [Limited("concurrency limit"), Limited("concurrency limit")]

    text, _ = asyncio.run(call(tool))

    assert text == "ok\n"
    assert len(FakeSandbox.created) == 1


def test_create_gives_up_after_the_retries(make_tool):
    tool = make_tool(retry_delay=0.0, create_retries=1)
    FakeSandbox.create_script = [Limited("limit"), Limited("limit")]

    text, _ = asyncio.run(call(tool))

    assert text.startswith("Error when executing tool:")
    assert FakeSandbox.created == []
    assert tool._slots._value == 32


def test_release_never_raises_and_frees_the_slot(make_tool):
    tool = make_tool()
    FakeSandbox.kill_fails = True

    text, _ = asyncio.run(call(tool))

    assert text == "ok\n"
    assert tool._slots._value == 32


def test_rate_limit_caps_open_sandboxes(make_tool):
    tool = make_tool(_slots=asyncio.Semaphore(2))

    async def many_calls():
        return await asyncio.wait_for(asyncio.gather(*(call(tool) for _ in range(6))), timeout=10)

    results = asyncio.run(many_calls())

    assert [text for text, _ in results] == ["ok\n"] * 6
    assert len(FakeSandbox.created) == 6
    assert FakeSandbox.max_open == 2
