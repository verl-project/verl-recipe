"""BiDiRL-specific rollout replica construction over veRL v0.8.0."""

import asyncio
import inspect
import logging
from collections import Counter, defaultdict, deque
from dataclasses import replace
from functools import partial

import ray

from verl.experimental.fully_async_policy.fully_async_rollouter import FullyAsyncLLMServerManager
from verl.workers.rollout.llm_server import GlobalRequestLoadBalancer
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica

logger = logging.getLogger(__name__)


def _validate_hybrid_quotas(
    hybrid_max_inflight_per_replica: int | None, hybrid_window_max_requests: int | None
) -> None:
    for name, limit in (
        ("hybrid_max_inflight_per_replica", hybrid_max_inflight_per_replica),
        ("hybrid_window_max_requests", hybrid_window_max_requests),
    ):
        if limit is not None and limit <= 0:
            raise ValueError(f"{name} must be positive or null")


@ray.remote
class BiDiRLLoadBalancer(GlobalRequestLoadBalancer.__ray_actor_class__):
    """Track backend attempts alongside veRL's sticky session bindings."""

    def __init__(
        self,
        servers,
        *,
        hybrid_max_inflight_per_replica: int | None = 16,
        hybrid_window_max_requests: int | None = 128,
    ):
        super().__init__(servers)
        _validate_hybrid_quotas(hybrid_max_inflight_per_replica, hybrid_window_max_requests)
        self._hybrid_inflight_limit = hybrid_max_inflight_per_replica
        self._hybrid_window_limit = hybrid_window_max_requests
        self._standalone = set(servers)
        self._attempts: dict[str, tuple[str, str]] = {}
        self._redirects: dict[str, tuple[str, str, str]] = {}
        self._reserved_by_replica: Counter[str] = Counter()
        self._window_counts: Counter[str] | None = None
        self._closed_window_counts: Counter[str] | None = None
        self._handoff_attempts: set[str] = set()
        self._handoff_returned_requests = 0

    def _window_capacity(self) -> int | None:
        if self._window_counts is None:
            return 0
        if self._hybrid_window_limit is None:
            return None
        return self._hybrid_window_limit - self._window_counts["hybrid/assigned_requests"] - len(self._redirects)

    def _has_hybrid_capacity(self, load: int) -> bool:
        return self._hybrid_inflight_limit is None or load < self._hybrid_inflight_limit

    def _effective_load(self, server_id: str) -> int:
        return self._inflight_requests[server_id] + self._reserved_by_replica[server_id]

    def _select_server(self, session_id: str, *, handoff_return: bool) -> None:
        if not handoff_return and self._window_counts is None and self._closed_window_counts is None:
            return
        sticky = self._request_id_to_server.get(session_id)
        if sticky in self._standalone and sticky in self._servers:
            return
        if not self._inflight_requests:
            raise RuntimeError("No available servers in load balancer")

        preferred = sticky if sticky in self._servers else min(self._inflight_requests, key=self._inflight_requests.get)
        window_capacity = self._window_capacity()
        hybrid_eligible = not handoff_return and (window_capacity is None or window_capacity > 0)

        def eligible(server_id):
            return server_id in self._standalone or (
                hybrid_eligible and self._has_hybrid_capacity(self._effective_load(server_id))
            )

        # Count one throttle when capacity blocks the route veRL would have chosen.
        if self._window_counts is not None and not handoff_return and not eligible(preferred):
            self._window_counts["hybrid_quota_throttled_requests"] += 1
        if sticky in self._servers and eligible(sticky):
            return
        candidates = (server_id for server_id in self._inflight_requests if eligible(server_id))
        selected = min(candidates, key=self._effective_load, default=None)
        if selected is None:
            raise RuntimeError("No available servers in load balancer")
        self._request_id_to_server[session_id] = selected

    def acquire_tracked(self, session_id: str, backend_id: str, *, retry_from: str | None = None):
        retry_ready = retry_from is not None and retry_from not in self._attempts
        handoff_return = retry_ready and retry_from in self._handoff_attempts
        redirect = self._redirects.get(session_id)
        if retry_ready and not handoff_return and redirect is not None and retry_from == redirect[0]:
            _, _, target = self._pop_redirect(session_id)
            self._request_id_to_server[session_id] = target
            self._window_counts["rebalanced_requests"] += 1
        else:
            self._select_server(session_id, handoff_return=handoff_return)
        server_id, server = self.acquire_server(session_id)
        self._attempts[backend_id] = session_id, server_id
        if handoff_return:
            self._handoff_returned_requests += 1
            self._handoff_attempts.remove(retry_from)
        else:
            self._record_request(server_id, "assigned_requests")
        return server_id, server

    def release_tracked(self, backend_id: str, *, completed: bool, retrying: bool) -> bool:
        session_id, server_id = self._attempts.pop(backend_id)
        handoff = backend_id in self._handoff_attempts
        if handoff:
            # The same hybrid address may already have a fresh inflight counter.
            if not retrying:
                self._handoff_attempts.remove(backend_id)
        else:
            self.release_server(server_id)
            if completed:
                self._record_request(server_id, "completed_requests")
        redirect = self._redirects.get(session_id)
        selected = redirect is not None and redirect[0] == backend_id
        if selected and not retrying:
            self._cancel_redirect(session_id)
        return retrying and (selected or handoff)

    def abandon_retry(self, session_id: str, backend_id: str) -> None:
        if backend_id not in self._attempts:
            self._handoff_attempts.discard(backend_id)
            redirect = self._redirects.get(session_id)
            if redirect is not None and redirect[0] == backend_id:
                self._cancel_redirect(session_id)

    def _pop_redirect(self, session_id: str) -> tuple[str, str, str]:
        redirect = self._redirects.pop(session_id)
        target = redirect[2]
        self._reserved_by_replica[target] -= 1
        if not self._reserved_by_replica[target]:
            del self._reserved_by_replica[target]
        return redirect

    def _cancel_redirect(self, session_id: str) -> None:
        _, source, _ = self._pop_redirect(session_id)
        if source in self._servers and session_id not in self._request_id_to_server:
            self._request_id_to_server[session_id] = source

    def _record_request(self, server_id: str, event: str) -> None:
        if self._window_counts is not None:
            role = "standalone" if server_id in self._standalone else "hybrid"
            self._window_counts[f"{role}/{event}"] += 1

    def add_servers(self, servers) -> None:
        super().add_servers(servers)
        if self._window_counts is None and any(server not in self._standalone for server in servers):
            self._window_counts = Counter(
                {
                    f"{role}/{event}": 0
                    for role in ("standalone", "hybrid")
                    for event in ("assigned_requests", "completed_requests")
                }
            )
            self._window_counts.update({"rebalanced_requests": 0, "hybrid_quota_throttled_requests": 0})

    def remove_servers(self, server_ids: list[str]) -> None:
        if self._window_counts is not None and any(
            server_id in self._servers and server_id not in self._standalone for server_id in server_ids
        ):
            # Freeze service counts in the same actor call that withdraws routing.
            self._closed_window_counts = self._window_counts
            self._window_counts = None
            self._handoff_attempts.update(
                backend_id for backend_id, (_, server_id) in self._attempts.items() if server_id not in self._standalone
            )
            for session_id in list(self._redirects):
                self._cancel_redirect(session_id)
        super().remove_servers(server_ids)

    def finish_window(self) -> dict[str, int]:
        # Outstanding attempts can settle after the replicas have released memory.
        counts = dict(self._closed_window_counts or {})
        counts["handoff_returned_requests"] = self._handoff_returned_requests
        counts["handoff_pending_requests"] = len(self._handoff_attempts)
        self._closed_window_counts = None
        self._handoff_returned_requests = 0
        return counts

    def select_rebalance(self, max_requests: int) -> dict[str, list[str]]:
        capacity = self._window_capacity()
        if capacity is not None:
            max_requests = min(max_requests, capacity)
        standalone = {server: load for server, load in self._inflight_requests.items() if server in self._standalone}
        hybrid = {
            server: self._effective_load(server) for server in self._inflight_requests if server not in self._standalone
        }
        if not standalone or not hybrid or max_requests <= 0:
            return {}
        for backend_id, source, _ in self._redirects.values():
            if backend_id in self._attempts and source in standalone:
                standalone[source] -= 1
        hybrid_load = sum(hybrid.values())
        total = sum(standalone.values()) + hybrid_load
        budget = min(max_requests, total * len(hybrid) // (len(standalone) + len(hybrid)) - hybrid_load)
        active_sessions = Counter(session_id for session_id, _ in self._attempts.values())
        candidates = defaultdict(deque)
        for backend_id, (session_id, server_id) in self._attempts.items():
            if server_id in standalone and active_sessions[session_id] == 1 and session_id not in self._redirects:
                candidates[server_id].append((backend_id, session_id))

        selected = defaultdict(list)
        for _ in range(budget):
            if not candidates:
                break
            source = max(candidates, key=standalone.__getitem__)
            target = min(hybrid, key=hybrid.__getitem__)
            if standalone[source] <= hybrid[target] or not self._has_hybrid_capacity(hybrid[target]):
                break
            backend_id, session_id = candidates[source].popleft()
            if not candidates[source]:
                del candidates[source]
            if self._request_id_to_server.get(session_id) == source:
                del self._request_id_to_server[session_id]
            self._redirects[session_id] = backend_id, source, target
            self._reserved_by_replica[target] += 1
            selected[source].append(backend_id)
            standalone[source] -= 1
            hybrid[target] += 1
        return dict(selected)

    def cancel_rebalance(self, backend_ids: list[str]) -> None:
        missed = set(backend_ids)
        for session_id, (backend_id, _, _) in list(self._redirects.items()):
            if backend_id in missed:
                self._cancel_redirect(session_id)


async def wait_for_replicas(*operations):
    """Settle every replica RPC before the caller starts a rollback."""
    pending = asyncio.gather(*operations, return_exceptions=True)
    try:
        results = await asyncio.shield(pending)
    except asyncio.CancelledError:
        await pending
        raise
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


class BiDiRLVLLMHttpServer(vLLMHttpServer):
    """Release standalone vLLM memory during a Trainer-on-RollPool lease."""

    async def generate(self, *args, **kwargs):
        if getattr(self, "_bidirl_generation_fenced", False):
            # A client may have acquired this route just before it was removed.
            return TokenOutput(token_ids=[], stop_reason="aborted", extra_fields={"global_steps": self.global_steps})
        if not hasattr(self, "_bidirl_generation_drained"):
            self._bidirl_generation_drained = asyncio.Event()
            self._bidirl_generation_count = 0
        self._bidirl_generation_count += 1
        self._bidirl_generation_drained.clear()
        try:
            return await super().generate(*args, **kwargs)
        finally:
            self._bidirl_generation_count -= 1
            if self._bidirl_generation_count == 0:
                self._bidirl_generation_drained.set()

    async def bidirl_abort_for_handoff(self):
        self._bidirl_generation_fenced = True
        return await self.abort_all_requests()

    async def bidirl_abort_for_rebalance(self, request_ids: list[str]) -> list[str]:
        processor = self.engine.output_processor
        external_ids = getattr(processor, "external_req_ids", None)
        if external_ids is not None:
            # vLLM versions with remapped IDs emit a cumulative abort output
            # from AsyncLLM.abort itself, keyed by our external request ID.
            active = [request_id for request_id in request_ids if request_id in external_ids]
            if active:
                await self.engine.abort(active)
            return active
        # Older vLLM uses the submitted ID verbatim and needs veRL's
        # synthetic abort output. Keep the replica's shared prefix cache.
        results = await asyncio.gather(
            *(self.abort_request(request_id, reset_prefix_cache=False) for request_id in request_ids)
        )
        return [request_id for request_id, result in zip(request_ids, results, strict=True) if result["aborted"]]

    async def resume_generation(self):
        await super().resume_generation()
        self._bidirl_generation_fenced = False

    async def bidirl_drain_for_handoff(self):
        # A generation RPC already inside the server may still be on its
        # way to the engine when the backend abort takes its snapshot.
        if hasattr(self, "_bidirl_generation_drained"):
            await self._bidirl_generation_drained.wait()
        await self.wait_for_requests_to_drain()

    async def bidirl_sleep_for_auxiliary(self):
        if self.node_rank != 0:
            return
        if not self.config.free_cache_engine:
            raise RuntimeError("trainer-on-rollout requires rollout.free_cache_engine=true")
        # Standalone wakes without a checkpoint update, so preserve host weights.
        await self.engine.sleep(level=1)
        reset_encoder_cache = getattr(self.engine, "reset_encoder_cache", None)
        if reset_encoder_cache is not None:
            await reset_encoder_cache()

    async def bidirl_wake_after_auxiliary(self):
        if self.node_rank != 0:
            return
        wake_up = self.engine.wake_up
        parameters = inspect.signature(wake_up).parameters
        if "tags" in parameters or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
            await wake_up(tags=self._get_wake_up_tags())
        else:
            await wake_up()
        await self.clear_kv_cache()


class BiDiRLVLLMReplica(vLLMReplica):
    """Use a lower memory target only when vLLM shares a Trainer device."""

    def __init__(self, *args, hybrid_gpu_memory_utilization: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.hybrid_gpu_memory_utilization = float(hybrid_gpu_memory_utilization)
        self.server_class = ray.remote(BiDiRLVLLMHttpServer)

    async def init_hybrid(self, worker_group):
        self.config = replace(
            self.config,
            gpu_memory_utilization=min(
                self.config.gpu_memory_utilization,
                self.hybrid_gpu_memory_utilization,
            ),
        )
        return await super().init_hybrid(worker_group)

    async def abort_for_handoff(self) -> int:
        results = await wait_for_replicas(*(server.bidirl_abort_for_handoff.remote() for server in self.servers))
        errors = [result["error"] for result in results if result.get("error")]
        if errors:
            raise RuntimeError(f"failed to abort rollout requests: {', '.join(errors)}")
        return sum(result["aborted_count"] for result in results)

    async def drain_for_auxiliary(self):
        await self.servers[0].bidirl_drain_for_handoff.remote()

    async def sleep_for_auxiliary(self):
        await wait_for_replicas(*(server.bidirl_sleep_for_auxiliary.remote() for server in self.servers))

    async def wake_after_auxiliary(self):
        await wait_for_replicas(*(server.bidirl_wake_after_auxiliary.remote() for server in self.servers))

    async def resume_generation(self):
        await wait_for_replicas(*(server.resume_generation.remote() for server in self.servers))


class BiDiRLLLMServerManager(FullyAsyncLLMServerManager):
    """Keep standalone rollout at its requested memory ratio and cap hybrid vLLM."""

    def __init__(self, config, worker_group=None, rollout_resource_pool=None):
        super().__init__(config, worker_group, rollout_resource_pool)
        if self.rollout_config.name == "vllm":
            hybrid_utilization = float(config.bidirl.rollout.hybrid_gpu_memory_utilization)
            self.rollout_replica_class = partial(
                BiDiRLVLLMReplica,
                hybrid_gpu_memory_utilization=hybrid_utilization,
            )

    @property
    def track_requests(self) -> bool:
        return self.rollout_config.name == "vllm" and bool(self.config.bidirl.directions.rollout_on_trainer)

    async def _init_global_load_balancer(self) -> None:
        rollout = self.config.bidirl.rollout
        _validate_hybrid_quotas(rollout.hybrid_max_inflight_per_replica, rollout.hybrid_window_max_requests)
        if not self.track_requests:
            await super()._init_global_load_balancer()
            return
        self.global_load_balancer = BiDiRLLoadBalancer.remote(
            servers=dict(zip(self.server_addresses, self.server_handles, strict=True)),
            hybrid_max_inflight_per_replica=rollout.hybrid_max_inflight_per_replica,
            hybrid_window_max_requests=rollout.hybrid_window_max_requests,
        )

    async def rebalance_active_sessions(self) -> int:
        rollout = self.config.bidirl.rollout
        if not (self.track_requests and self.config.async_training.partial_rollout and rollout.rebalance_enabled):
            return 0
        budget = int(rollout.rebalance_max_requests)
        if budget <= 0:
            return 0
        balancer = self.global_load_balancer
        selected = await balancer.select_rebalance.remote(budget)
        servers = dict(zip(self.server_addresses, self.server_handles, strict=True))
        results = await asyncio.gather(
            *(servers[source].bidirl_abort_for_rebalance.remote(ids) for source, ids in selected.items()),
            return_exceptions=True,
        )
        aborted = 0
        missed = []
        for ids, result in zip(selected.values(), results, strict=True):
            if isinstance(result, BaseException):
                logger.warning("BiDiRL targeted rebalance failed for %s requests: %s", len(ids), result)
                missed.extend(ids)
            else:
                aborted += len(result)
                missed.extend(set(ids).difference(result))
        if missed:
            await balancer.cancel_rebalance.remote(missed)
        return aborted
