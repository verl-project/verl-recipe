"""Policy-free adapter for v0.8.0 hybrid rollout replicas."""

import asyncio
import inspect
from typing import Any


async def _resolve(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    future_method = getattr(result, "future", None)
    if future_method is not None:
        return await asyncio.wrap_future(future_method())
    return result


async def _invoke(target: Any, method_name: str, *args) -> Any:
    method = getattr(target, method_name)
    remote = getattr(method, "remote", None)
    result = remote(*args) if remote is not None else method(*args)
    return await _resolve(result)


class HybridReplicaAdapter:
    """Delegate mechanics to veRL while leaving admission to BiDiRL."""

    def __init__(self, rollouter: Any):
        self._rollouter = rollouter

    async def activate(self, resource_ids: list[str]) -> int:
        return int(await _invoke(self._rollouter, "add_replicas", resource_ids))

    async def deactivate(self, resource_ids: list[str]) -> int:
        return int(await _invoke(self._rollouter, "remove_replicas", resource_ids))

    async def registered(self) -> dict[str, Any]:
        return dict(await _invoke(self._rollouter, "get_all_hybrid_replicas"))

    async def statistics(self) -> dict[str, Any]:
        return dict(await _invoke(self._rollouter, "get_hybrid_statistics"))
