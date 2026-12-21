"""Daytona-backed ReTool code interpreter."""

import asyncio
import logging
import os
import re
from typing import Any
from uuid import uuid4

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

code_pattern = re.compile(r"```python(.*?)```", re.DOTALL)


def _build_code_interpreter_schema() -> OpenAIFunctionToolSchema:
    """Return the OpenAI tool schema exposed to the model."""
    return OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name="code_interpreter",
            description="A tool for executing Python code in a Daytona sandbox.",
            parameters=OpenAIFunctionParametersSchema(
                type="object",
                properties={
                    "code": OpenAIFunctionPropertySchema(
                        type="string",
                        description="The Python code to execute.",
                    )
                },
                required=["code"],
            ),
        ),
    )


def _load_async_daytona_sdk(api_version: str):
    """Import the async Daytona SDK lazily so the backend stays optional.

    Returns the root client class, its config class, the v0 create-params class (None for v2) and
    the SDK 2.x namespace to select on the root client (None for SDK 0.x, whose root is the v0 client).
    """
    v0_hint = "`pip install 'daytona>=0.210,<1'` or `pip install 'daytona[v0-sdk]>=2,<3'`"
    v2_hint = "Daytona SDK 2.12+: `pip install 'daytona>=2.12,<3'`"
    try:
        from daytona import AsyncDaytona, DaytonaConfig
    except ImportError as exc:
        hint = v2_hint if api_version == "v2" else v0_hint
        raise ImportError(f"api_version={api_version!r} requires {hint}.") from exc

    if api_version == "v2":
        try:
            from daytona.v2 import AsyncSandbox
        except ImportError as exc:
            raise ImportError(f"api_version='v2' requires {v2_hint}.") from exc
        if not hasattr(AsyncSandbox, "run_code"):
            raise ImportError(f"api_version='v2' requires {v2_hint}; this v2 sandbox has no run_code.")
        return AsyncDaytona, DaytonaConfig, None, "v2"

    try:  # SDK 0.x: the root client is the v0 client.
        from daytona import CreateSandboxFromSnapshotParams
    except ImportError:
        try:  # SDK 2.x serves v0 through `AsyncDaytona().v0` and the "v0-sdk" extra.
            from daytona.v0 import CreateSandboxFromSnapshotParams
        except ImportError as exc:
            raise ImportError(f"api_version='v0' requires {v0_hint}.") from exc
        return AsyncDaytona, DaytonaConfig, CreateSandboxFromSnapshotParams, "v0"
    return AsyncDaytona, DaytonaConfig, CreateSandboxFromSnapshotParams, None


def _check_sdk2_endpoint(api_version: str, config: dict[str, Any]) -> None:
    """Fail instead of letting SDK 2.x silently ignore a custom endpoint and connect to Daytona Cloud."""
    selected = f"DAYTONA_{api_version.upper()}_API_URL"
    if config.get("api_url"):
        raise ValueError(f"Daytona SDK 2.x ignores the api_url config; set {selected} instead.")
    if selected in os.environ and not os.environ[selected].strip().rstrip("/"):  # the SDK's test for unset
        raise ValueError(f"{selected} is set but empty, so the SDK would use Daytona Cloud.")
    for legacy in ("DAYTONA_API_URL", "DAYTONA_SERVER_URL"):
        if os.getenv(legacy, "").strip() and selected not in os.environ:
            raise ValueError(f"Daytona SDK 2.x ignores {legacy}; set {selected} to choose the endpoint.")


def _resolve_daytona_auth(config: dict[str, Any]) -> dict[str, str]:
    """Resolve Daytona auth from config or environment."""
    api_key = config.get("api_key") or os.getenv("DAYTONA_API_KEY")
    jwt_token = config.get("jwt_token") or os.getenv("DAYTONA_JWT_TOKEN")

    if not api_key and not jwt_token:
        raise ValueError("CustomDaytonaSandboxTool requires DAYTONA_API_KEY or DAYTONA_JWT_TOKEN")

    auth = {}
    if api_key:
        auth["api_key"] = api_key
    if jwt_token:
        auth["jwt_token"] = jwt_token
    return auth


def _normalize_code(code: str) -> str:
    """Mirror the existing ReTool Sandbox Fusion preprocessing."""
    matches = code_pattern.findall(code)
    if matches:
        code = matches[0].strip()

    # Some scripts omit an explicit print, so append one to the final line.
    lines = code.split("\n")
    for i, line in reversed(list(enumerate(lines))):
        if line == "":
            continue
        if not lines[i].startswith("print"):
            lines[i] = f"print({line})"
        break
    return "\n".join(lines)


class CustomDaytonaSandboxTool(BaseTool):
    """Execute Python code in a Daytona sandbox per tool instance (verl's ToolAgentLoop makes one per call).

    ``api_version`` selects the Daytona service: ``v0`` (default) or ``v2`` (Daytona RLP v2).
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None):
        tool_schema = tool_schema or _build_code_interpreter_schema()
        super().__init__(config, tool_schema)

        self._api_version = config.get("api_version", "v0")
        if self._api_version not in ("v0", "v2"):
            raise ValueError(f"api_version must be 'v0' or 'v2', got {self._api_version!r}")
        AsyncDaytona, DaytonaConfig, self._create_sandbox_params_cls, namespace = _load_async_daytona_sdk(
            self._api_version
        )
        if namespace is not None:
            _check_sdk2_endpoint(namespace, config)
        auth_config = _resolve_daytona_auth(config)

        resolved_config = {**config, **auth_config}
        client_config = {}
        for key in ("api_key", "api_url", "target", "jwt_token", "organization_id", "project_id"):
            value = resolved_config.get(key)
            if value is not None:
                client_config[key] = value

        self._root = AsyncDaytona(DaytonaConfig(**client_config)) if client_config else AsyncDaytona()
        self._daytona = getattr(self._root, namespace) if namespace else self._root
        self._sandboxes: dict[str, Any] = {}
        self._instance_dict: dict[str, dict] = {}

        self.rate_limit = config.get("rate_limit", 32)
        self.default_timeout = config.get("default_timeout", 30)
        self._create_timeout = config.get("create_timeout", 60)
        self._delete_timeout = config.get("delete_timeout", 60)
        self._auto_stop_interval = config.get("auto_stop_interval", 15)
        self._auto_delete_interval = config.get("auto_delete_interval", 30)
        self._name_prefix = config.get("name_prefix", "verl-daytona")
        self._base_labels = dict(config.get("labels") or {})
        self._snapshot = config.get("snapshot")
        self._image = config.get("image")
        if self._api_version == "v2" and self._snapshot:
            raise ValueError("api_version='v2' takes an `image`, not a `snapshot`")
        if self._api_version == "v0" and self._image:
            raise ValueError("api_version='v0' takes a `snapshot`, not an `image`")
        if self._api_version == "v2" and int(self._auto_delete_interval * 60) < 1:
            raise ValueError("api_version='v2' needs a positive auto_delete_interval, the sandbox lifetime in minutes")
        self._language = config.get("language", "python")
        self._env_vars = dict(config.get("env_vars") or {})
        self._semaphore = asyncio.Semaphore(self.rate_limit) if config.get("enable_global_rate_limit", True) else None

        if self._language != "python":
            raise ValueError("CustomDaytonaSandboxTool currently supports only language='python'")

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        """Return the OpenAI tool schema."""
        return self.tool_schema

    async def _rate_limited(self, coro):
        """Await a coroutine under the optional rate limiter."""
        if self._semaphore is None:
            return await coro
        async with self._semaphore:
            return await coro

    async def create(self, instance_id: str | None = None, **kwargs) -> tuple[str, ToolResponse]:
        """Create a Daytona sandbox for one tool instance."""
        if instance_id is None:
            instance_id = str(uuid4())

        labels = {
            **self._base_labels,
            "framework": "verl",
            "backend": "daytona",
            "tool": self.name,
            "instance_id": instance_id,
        }
        name = f"{self._name_prefix}-{instance_id[:8]}"
        if self._api_version == "v2":
            sandbox = await self._rate_limited(self._create_v2(instance_id, name, labels))
        else:
            params = self._create_sandbox_params_cls(
                name=name,
                language=self._language,
                snapshot=self._snapshot,
                env_vars=self._env_vars or None,
                labels=labels,
                auto_stop_interval=self._auto_stop_interval,
                auto_delete_interval=self._auto_delete_interval,
            )
            sandbox = await self._rate_limited(self._daytona.create(params, timeout=self._create_timeout))
        self._sandboxes[instance_id] = sandbox
        self._instance_dict[instance_id] = {"reward": []}
        return instance_id, ToolResponse()

    async def _create_v2(self, instance_id: str, name: str, labels: dict[str, str]):
        """Create a started v2 sandbox, deleting whatever a failed or unfinished create left behind."""
        from daytona.v2 import SandboxCreateConnectionError, SandboxCreateRequestTimeoutError

        # Left out, timeout_seconds falls back to the project's default or the platform's 300 s.
        lifecycle = {"timeout_seconds": int(self._auto_delete_interval * 60), "on_timeout": "delete"}
        if idle_seconds := int(self._auto_stop_interval * 60):
            lifecycle |= {"idle_expiry_seconds": idle_seconds, "on_idle_timeout": "delete"}
        create_args = {
            "name": name,
            "env": self._env_vars or None,
            "labels": labels,
            "lifecycle_policy": lifecycle,
            # The full instance id, not the name-derived key, so short-name collisions never share a sandbox.
            "idempotency_key": instance_id,
            "wait_seconds": int(self._create_timeout),
        }
        try:
            sandbox = await self._daytona.create(self._image, **create_args)
        except (SandboxCreateRequestTimeoutError, SandboxCreateConnectionError, asyncio.CancelledError):
            # These can end after the API committed the sandbox; any other error is a definite refusal,
            # and replaying it could create a sandbox that was never there.
            await asyncio.shield(self._delete_v2_committed(create_args))
            raise
        # v2 create returns instead of raising when its wait ends early or the sandbox errors.
        if sandbox.state != "started":
            failure = f"Daytona v2 sandbox {sandbox.id} is {sandbox.state!r}, not started: {sandbox.error}"
            await self._delete_quietly(sandbox)
            raise RuntimeError(failure)
        return sandbox

    async def _delete_v2_committed(self, create_args: dict[str, Any]) -> None:
        """Best-effort delete of a sandbox a failed create may have committed; the lifecycle policy is the backstop.

        Replaying the create with the same idempotency key and arguments returns that sandbox, as the SDK's
        SandboxCreateRequestTimeoutError prescribes; label search is eventually consistent and can miss it.
        """
        try:
            sandbox = await self._daytona.create(self._image, **create_args)
            await sandbox.delete(timeout=self._delete_timeout)
        except Exception as exc:
            logger.warning("Could not clean up Daytona v2 sandbox %s: %s", create_args["idempotency_key"], exc)

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Execute normalized Python code in the existing Daytona sandbox."""
        code = parameters.get("code", "")
        timeout = parameters.get("timeout", self.default_timeout)
        envs = parameters.get("envs")
        language = parameters.get("language")

        if language is not None and language != "python":
            raise ValueError("CustomDaytonaSandboxTool only supports Python code execution")

        if not isinstance(code, str):
            code = str(code)
        code = _normalize_code(code)

        if envs is not None and not isinstance(envs, dict):
            raise ValueError("envs must be a dictionary of string environment variables")

        sandbox = self._sandboxes[instance_id]
        if self._api_version == "v2":
            # The shared kernel's env is fixed when it starts, so a run with envs needs a throwaway kernel.
            env_args = {"env": envs, "isolated": True} if envs else {}
            result = await self._rate_limited(sandbox.run_code(code, language="python", timeout=timeout, **env_args))
            stdout, stderr = result.logs.stdout, result.logs.stderr
            ended_early = result.process.reason != "exited"
        else:
            result = await self._rate_limited(sandbox.code_interpreter.run_code(code, timeout=timeout, envs=envs))
            stdout, stderr = result.stdout, result.stderr
            ended_early = False

        output = stdout + stderr
        if ended_early:  # The output may be partial even without a Python error.
            output = f"{output.rstrip()}\nExecution ended early: {result.process.reason}".lstrip()
        if result.error is not None:
            error_text = f"{result.error.name}: {result.error.value}"
            traceback = result.error.traceback
            if not isinstance(traceback, str | None):  # v2 returns a tuple of frames
                traceback = "\n".join(traceback)
            if traceback:
                error_text = f"{error_text}\n{traceback}"
            output = f"{output.rstrip()}\n{error_text}".strip()

        self._instance_dict[instance_id]["reward"].append(output)
        metrics = {
            "sandbox_id": sandbox.id,
            "daytona_api_version": self._api_version,
            "stdout_chars": len(stdout),
            "stderr_chars": len(stderr),
            "had_error": result.error is not None or ended_early,
            "error_name": None if result.error is None else result.error.name,
        }
        return ToolResponse(text=output), 0.0, metrics

    async def calc_reward(self, instance_id: str, **kwargs) -> list[str]:
        """Return the collected tool outputs for the trajectory."""
        return self._instance_dict[instance_id]["reward"]

    async def release(self, instance_id: str, **kwargs) -> None:
        """Delete the Daytona sandbox and clean up local state."""
        sandbox = self._sandboxes.pop(instance_id)
        self._instance_dict.pop(instance_id, None)
        await self._delete_quietly(sandbox, rate_limited=True)

    async def _delete_quietly(self, sandbox, rate_limited: bool = False) -> None:
        """Delete a sandbox even if the caller is cancelled. A failure is logged, not raised: verl awaits
        ``release`` outside its tool-error handling, and the sandbox's auto-delete is the backstop."""
        delete = sandbox.delete(timeout=self._delete_timeout)
        try:
            await asyncio.shield(self._rate_limited(delete) if rate_limited else delete)
        except Exception as exc:
            logger.warning("Could not delete Daytona sandbox %s: %s", sandbox.id, exc)

    async def close(self) -> None:
        """Close the underlying Daytona client."""
        await self._root.close()
