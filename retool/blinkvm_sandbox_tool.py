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
"""BlinkVM-backed ReTool code interpreter."""

import asyncio
import logging
import os
from typing import Any
from uuid import uuid4

from recipe.retool.retool import normalize_code

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import (
    OpenAIFunctionParametersSchema,
    OpenAIFunctionPropertySchema,
    OpenAIFunctionSchema,
    OpenAIFunctionToolSchema,
    ToolResponse,
)
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

TIMEOUT_TEXT = "TimeoutError: Code execution timed out."


def _build_code_interpreter_schema() -> OpenAIFunctionToolSchema:
    """Return the OpenAI tool schema exposed to the model."""
    return OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name="code_interpreter",
            description="A tool for executing Python code.",
            parameters=OpenAIFunctionParametersSchema(
                type="object",
                properties={
                    "code": OpenAIFunctionPropertySchema(
                        type="string",
                        description="The code to execute.",
                    )
                },
                required=["code"],
            ),
        ),
    )


def _load_blinkvm_sdk():
    """Import the BlinkVM SDK lazily so the backend stays optional."""
    try:
        from blinkvm import AsyncSandbox, ConcurrencyLimitException, RateLimitException
    except ImportError as exc:
        raise ImportError(
            "CustomBlinkVMSandboxTool requires the optional 'blinkvm' dependency. "
            "Install it with `pip install blinkvm`."
        ) from exc

    return AsyncSandbox, (ConcurrencyLimitException, RateLimitException)


class CustomBlinkVMSandboxTool(BaseTool):
    """Execute Python code in a fresh BlinkVM sandbox for every tool call.

    ``ToolAgentLoop`` calls ``create -> execute -> release`` for each tool call, so each call gets its own
    sandbox and nothing carries over between calls, as with Sandbox Fusion.
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None):
        tool_schema = tool_schema or _build_code_interpreter_schema()
        super().__init__(config, tool_schema)

        self._sandbox_cls, self._retryable_errors = _load_blinkvm_sdk()
        self._api_key = config.get("api_key") or os.getenv("BLINK_SANDBOX_API_KEY")
        if not self._api_key:
            raise ValueError("CustomBlinkVMSandboxTool requires BLINK_SANDBOX_API_KEY")
        self._api_url = config.get("api_url")

        self.template = config.get("template", "code-interpreter-v1")
        self.default_timeout = config.get("default_timeout", 30)
        self.sandbox_timeout = config.get("sandbox_timeout", 300)
        self.allow_internet_access = config.get("allow_internet_access", False)
        self.create_retries = config.get("create_retries", 5)
        self.retry_delay = config.get("retry_delay", 1.0)
        self.metadata = {**(config.get("metadata") or {}), "framework": "verl", "tool": self.name}
        # Caps the sandboxes this worker keeps open at once; a slot is held from create to release.
        self._slots = asyncio.Semaphore(config.get("rate_limit", 32))

        self._sandboxes: dict[str, Any] = {}
        self._instance_dict: dict[str, dict] = {}

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        """Return the OpenAI tool schema."""
        return self.tool_schema

    async def _create_sandbox(self):
        """Create a sandbox, backing off while the team is at its concurrency or rate limit."""
        for attempt in range(self.create_retries + 1):
            try:
                return await self._sandbox_cls.create(
                    template=self.template,
                    timeout=self.sandbox_timeout,
                    allow_internet_access=self.allow_internet_access,
                    metadata=self.metadata,
                    api_key=self._api_key,
                    api_url=self._api_url,
                )
            except self._retryable_errors as exc:
                if attempt == self.create_retries:
                    raise
                delay = self.retry_delay * 2**attempt
                logger.warning(f"BlinkVM sandbox create was refused ({exc}); retrying in {delay:.1f}s")
                await asyncio.sleep(delay)

    async def create(self, instance_id: str | None = None, **kwargs) -> tuple[str, ToolResponse]:
        """Create the BlinkVM sandbox for one tool call."""
        if instance_id is None:
            instance_id = str(uuid4())

        await self._slots.acquire()
        try:
            sandbox = await self._create_sandbox()
        except BaseException:
            self._slots.release()
            raise

        self._sandboxes[instance_id] = sandbox
        self._instance_dict[instance_id] = {"reward": []}
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Run the normalized code in the call's sandbox and return stdout, stderr and any error."""
        code = normalize_code(parameters.get("code", ""))
        sandbox = self._sandboxes[instance_id]
        execution = await sandbox.run_code(code, language="python", timeout=self.default_timeout)

        output = "".join(execution.logs.stdout) + "".join(execution.logs.stderr)
        error = execution.error
        if error is not None:
            if error.name == "TimeoutError":
                error_text = TIMEOUT_TEXT
            else:
                error_text = error.traceback or f"{error.name}: {error.value}"
            output = f"{output.rstrip()}\n{error_text}".strip()

        self._instance_dict[instance_id]["reward"].append(output)
        metrics = {
            "sandbox_id": sandbox.sandbox_id,
            "had_error": error is not None,
            "error_name": None if error is None else error.name,
        }
        return ToolResponse(text=output), 0.0, metrics

    async def calc_reward(self, instance_id: str, **kwargs) -> list[str]:
        """Return the collected tool outputs for the instance."""
        return self._instance_dict[instance_id]["reward"]

    async def release(self, instance_id: str, **kwargs) -> None:
        """Delete the sandbox. Never raises: a sandbox that cannot be deleted expires after ``sandbox_timeout``."""
        sandbox = self._sandboxes.pop(instance_id, None)
        self._instance_dict.pop(instance_id, None)
        if sandbox is None:
            return
        try:
            await sandbox.kill()
        except Exception as exc:
            logger.warning(f"Failed to delete BlinkVM sandbox {sandbox.sandbox_id}: {exc}")
        finally:
            self._slots.release()
