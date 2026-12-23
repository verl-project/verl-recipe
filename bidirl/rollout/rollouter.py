"""Narrow scheduler hooks over veRL v0.8.0 FullyAsyncRollouter."""

import asyncio
import time
from uuid import uuid4

import ray
import torch

from bidirl.models.rate import StandaloneRolloutRate
from bidirl.runtime import LeaseToken
from verl.experimental.fully_async_policy.fully_async_rollouter import (
    FullyAsyncAgentLoopManager,
    FullyAsyncLLMServerClient,
)
from verl.experimental.fully_async_policy.fully_async_rollouter import (
    FullyAsyncRollouter as _RemoteRollouter,
)
from verl.utils import normalize_token_ids
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

from .server_manager import BiDiRLLLMServerManager, wait_for_replicas

_FullyAsyncRollouterBase = _RemoteRollouter.__ray_actor_class__


async def _await_ref(ref):
    future = getattr(ref, "future", None)
    if future is not None:
        return await asyncio.wrap_future(future())
    return await ref if hasattr(ref, "__await__") else ref


async def _retry_cleanup(operation):
    try:
        return await operation()
    except Exception:
        return await operation()


class BiDiRLLLMServerClient(FullyAsyncLLMServerClient):
    def __init__(self, config, load_balancer_handle=None, *, track_requests=False):
        super().__init__(config, load_balancer_handle)
        self._bidirl_track_requests = track_requests

    async def _acquire_server(self, request_id, backend_id=None, *, retry_from=None):
        # Retry inside acquisition so veRL's generate loop retains the prefix,
        # logprobs and remaining token budget it has already accumulated.
        while True:
            try:
                if backend_id is not None:
                    ref = self._load_balancer.acquire_tracked.remote(request_id, backend_id, retry_from=retry_from)
                    acquisition = asyncio.ensure_future(ref)
                    try:
                        return await asyncio.shield(acquisition)
                    except asyncio.CancelledError:
                        try:
                            await acquisition
                        except Exception:
                            pass
                        else:
                            await self._load_balancer.release_tracked.remote(
                                backend_id, completed=False, retrying=False
                            )
                        raise
                return await super()._acquire_server(request_id)
            except RuntimeError as exc:
                if not (
                    self.config.async_training.partial_rollout
                    and self.config.bidirl.directions.trainer_on_rollout
                    and "No available servers in load balancer" in str(exc)
                ):
                    raise
                await asyncio.sleep(0.1)

    async def generate(self, request_id, **kwargs):
        if not self._bidirl_track_requests:
            return await super().generate(request_id, **kwargs)
        return await self._generate_tracked(request_id, **kwargs)

    @rollout_trace_op
    async def _generate_tracked(
        self,
        request_id,
        *,
        prompt_ids,
        sampling_params,
        image_data=None,
        video_data=None,
        audio_data=None,
        mm_processor_kwargs=None,
    ) -> TokenOutput:
        """Resume partial v0.8.0 outputs immediately after a migration or handoff."""
        prompt_ids = normalize_token_ids(prompt_ids)
        limit_key = next((key for key in ("max_tokens", "max_new_tokens") if key in sampling_params), None)
        original_limit = sampling_params.get(limit_key)
        final = TokenOutput(token_ids=[], log_probs=[], num_preempted=0)
        min_step = None
        multimodal = {}
        if audio_data is not None:
            multimodal["audio_data"] = audio_data
        if mm_processor_kwargs:
            multimodal["mm_processor_kwargs"] = mm_processor_kwargs

        retry_from = None
        while True:
            backend_id = uuid4().hex
            try:
                _, server = await self._acquire_server(request_id, backend_id, retry_from=retry_from)
            except BaseException:
                if retry_from is not None:
                    await self._load_balancer.abandon_retry.remote(request_id, retry_from)
                raise
            completed = False
            retrying = False
            try:
                output = await server.generate.remote(
                    request_id=backend_id,
                    prompt_ids=prompt_ids + final.token_ids,
                    sampling_params=sampling_params,
                    image_data=image_data,
                    video_data=video_data,
                    **multimodal,
                )
                aborted = output.stop_reason in ("aborted", "abort")
                completed = not aborted

                final.token_ids.extend(output.token_ids)
                if output.log_probs is not None:
                    final.log_probs.extend(output.log_probs)
                if output.routed_experts is not None and output.token_ids:
                    if final.routed_experts is None:
                        final.routed_experts = output.routed_experts
                    else:
                        final.routed_experts = torch.cat(
                            [final.routed_experts, output.routed_experts[-len(output.token_ids) :]], dim=0
                        )
                final.num_preempted += output.num_preempted or 0
                final.stop_reason = output.stop_reason
                step = output.extra_fields.get("global_steps")
                if min_step is None:
                    min_step = step
                if original_limit is not None:
                    sampling_params[limit_key] = original_limit - len(final.token_ids)
                    if sampling_params[limit_key] <= 0:
                        final.stop_reason = "length"
                retrying = (
                    aborted
                    and self.config.async_training.partial_rollout
                    and (original_limit is None or len(final.token_ids) < original_limit)
                )
            finally:
                release = asyncio.ensure_future(
                    self._load_balancer.release_tracked.remote(backend_id, completed=completed, retrying=retrying)
                )
                try:
                    immediate_retry = await asyncio.shield(release)
                except asyncio.CancelledError:
                    await release
                    if retrying:
                        await self._load_balancer.abandon_retry.remote(request_id, backend_id)
                    raise
            if not retrying:
                break
            retry_from = backend_id
            if not immediate_retry:
                await asyncio.sleep(1)

        final.extra_fields.update(global_steps=step, min_global_steps=min_step, max_global_steps=step)
        return final


@ray.remote(num_cpus=10, max_concurrency=100)
class BiDiRLRollouter(_FullyAsyncRollouterBase):
    """Add fenced dynamic-replica control without replacing the base data plane."""

    async def _init_async_rollout_manager(self):
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None
        if self.config.actor_rollout_ref.rollout.mode != "async":
            raise ValueError("BiDiRL requires actor_rollout_ref.rollout.mode=async")

        self.async_rollout_mode = True
        self.llm_server_manager = await BiDiRLLLMServerManager.create(
            config=self.config,
            worker_group=self.get_hybrid_worker_group(),
        )
        self.async_rollout_manager = await FullyAsyncAgentLoopManager.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(
                client_cls=BiDiRLLLMServerClient, track_requests=self.llm_server_manager.track_requests
            ),
            reward_loop_worker_handles=reward_loop_worker_handles,
            teacher_client=self.teacher_model_manager.get_client() if self.teacher_model_manager else None,
        )

    def set_bidirl_runtime(self, coordinator) -> None:
        self._bidirl_coordinator = coordinator
        self._bidirl_activation_count = 0
        self._bidirl_revocation_count = 0
        self._bidirl_trainer_borrow_count = 0
        self._bidirl_trainer_borrow_seconds = 0.0
        self._bidirl_borrowed_standalone_replicas = None
        self._bidirl_trainer_borrow_pending = False
        self._bidirl_stream_started = False
        self._bidirl_stream_finished = False
        self._bidirl_dispatch_allowed = asyncio.Event()
        self._bidirl_dispatch_allowed.set()
        config = self.config.bidirl
        self._bidirl_production_rate = (
            StandaloneRolloutRate(self.required_samples, float(config.scheduler.ema_alpha))
            if config.directions.trainer_on_rollout and config.scheduler.require_rollout_headroom
            else None
        )
        self._bidirl_counted_groups = self.total_generated_samples

    async def _streaming_generation_main(self):
        self._bidirl_stream_started = True
        try:
            await super()._streaming_generation_main()
        finally:
            self._bidirl_stream_finished = True

    async def get_bidirl_rollout_status(self) -> dict[str, bool | float | None]:
        processor = getattr(self, "processor_task", None)
        finished = self._bidirl_stream_finished or (
            self._bidirl_stream_started and (processor is None or processor.done())
        )
        idle = finished or (self.paused and not any(not task.done() for task in self.active_tasks))
        production = self._bidirl_production_rate
        return {
            "finished": finished,
            "idle": idle,
            "standalone_groups_per_s": production.rate.value if production is not None else None,
        }

    async def _assert_current(self, lease: LeaseToken) -> None:
        if not hasattr(self, "_bidirl_coordinator"):
            raise RuntimeError("BiDiRL coordinator has not been attached")
        method = self._bidirl_coordinator.assert_current
        remote = getattr(method, "remote", None)
        result = remote(lease) if remote is not None else method(lease)
        await _await_ref(result)

    async def activate_borrowed_replicas(self, lease: LeaseToken, resource_ids: list[str]) -> int:
        await self._assert_current(lease)
        if (await self.get_bidirl_rollout_status())["finished"]:
            return 0
        manager = self.llm_server_manager
        replicas = [manager.hybrid_replicas[resource_id] for resource_id in resource_ids]
        await wait_for_replicas(*(replica.wake_up() for replica in replicas))
        await wait_for_replicas(*(replica.resume_generation() for replica in replicas))
        if (await self.get_bidirl_rollout_status())["finished"]:
            return 0
        if self._bidirl_production_rate is not None:
            self._bidirl_production_rate.pause()
        activated = await self.add_replicas(resource_ids)
        if activated != len(replicas):
            raise RuntimeError("failed to activate every borrowed rollout replica")
        self._bidirl_activation_count += activated
        await manager.rebalance_active_sessions()
        return activated

    async def revoke_borrowed_replicas(self, lease: LeaseToken, resource_ids: list[str]) -> dict[str, int]:
        await self._assert_current(lease)
        manager = self.llm_server_manager
        replicas = [manager.hybrid_replicas[resource_id] for resource_id in resource_ids]
        active = [resource_id for resource_id in resource_ids if resource_id in manager.alive_replicas]
        untracked = [
            replica.server_address
            for resource_id, replica in zip(resource_ids, replicas, strict=True)
            if resource_id not in manager.alive_replicas
        ]

        async def withdraw_active():
            if await self.remove_replicas(active) != len(active):
                raise RuntimeError("failed to withdraw every borrowed rollout route")

        if active:
            await _retry_cleanup(withdraw_active)
        if untracked:
            # An activation RPC may have published routes before failing to
            # update the manager's local bookkeeping.
            await _retry_cleanup(
                lambda: _await_ref(manager.global_load_balancer.remove_servers.remote(server_ids=untracked))
            )
        aborted = 0
        try:
            if self.config.async_training.partial_rollout:
                aborted = sum(await wait_for_replicas(*(replica.abort_for_handoff() for replica in replicas)))
        finally:
            await wait_for_replicas(*(_retry_cleanup(replica.sleep) for replica in replicas))
        if self._bidirl_production_rate is not None:
            self._bidirl_production_rate.resume()
        self._bidirl_revocation_count += len(active)
        stats = {
            "revoked_replicas": len(active),
            "aborted_requests": aborted,
            "rebalanced_requests": 0,
            "hybrid_quota_throttled_requests": 0,
            "handoff_returned_requests": 0,
            "handoff_pending_requests": 0,
        }
        if manager.track_requests:
            # Replica sleep confirms resource release. Client retries may still be pending.
            stats.update(await manager.global_load_balancer.finish_window.remote())
        return stats

    async def _should_pause_generation(self) -> bool:
        if getattr(self, "_bidirl_trainer_borrow_pending", False):
            return True
        paused = await super()._should_pause_generation()
        return paused or getattr(self, "_bidirl_trainer_borrow_pending", False)

    async def _process_single_sample_streaming(self, rollout_sample):
        # The base processor can be inside a concurrency wait when we pause.
        # Hold any sample it subsequently submits before it reaches a backend.
        if getattr(self, "_bidirl_trainer_borrow_pending", False):
            await self._bidirl_dispatch_allowed.wait()
        production = self._bidirl_production_rate
        if production is None:
            return await super()._process_single_sample_streaming(rollout_sample)
        started = production.start(time.perf_counter())
        result = await super()._process_single_sample_streaming(rollout_sample)
        # The v0.8.0 coroutine increments this only on a successful queue
        # publish, then returns without yielding to another sample task.
        if self.total_generated_samples > self._bidirl_counted_groups:
            self._bidirl_counted_groups = self.total_generated_samples
            production.complete(started, time.perf_counter())
        return result

    async def _resume_after_trainer_borrow(self):
        try:
            self.paused = await super()._should_pause_generation()
        finally:
            if self._bidirl_production_rate is not None:
                self._bidirl_production_rate.resume()
            self._bidirl_dispatch_allowed.set()
            if not self.paused:
                self._resume_event.set()
            self._bidirl_trainer_borrow_pending = False

    async def _restore_standalone(self, replicas, *, wake: bool):
        if wake:
            await wait_for_replicas(*(_retry_cleanup(replica.wake_after_auxiliary) for replica in replicas))
        if self.config.async_training.partial_rollout:
            await wait_for_replicas(*(_retry_cleanup(replica.resume_generation) for replica in replicas))
        servers = {replica.server_address: replica.server_handle for replica in replicas}
        await _retry_cleanup(
            lambda: _await_ref(self.llm_server_manager.global_load_balancer.add_servers.remote(servers=servers))
        )
        self._bidirl_borrowed_standalone_replicas = None
        await self._resume_after_trainer_borrow()

    async def begin_trainer_borrow(self, lease: LeaseToken) -> dict[str, int | float]:
        """Transfer rollout devices once their backends have stopped generating."""

        await self._assert_current(lease)
        if self._bidirl_trainer_borrow_pending:
            raise RuntimeError("a trainer-on-rollout borrow window is already active")
        if self.llm_server_manager.alive_replicas:
            raise RuntimeError("cannot borrow standalone rollout while hybrid replicas are active")
        replicas = list(self.llm_server_manager.get_replicas())
        if not replicas:
            raise RuntimeError("trainer-on-rollout requires standalone rollout replicas")
        partial_rollout = self.config.async_training.partial_rollout
        timeout = float(self.config.bidirl.rollout.trainer_borrow_drain_timeout_s)
        if timeout <= 0:
            raise ValueError("trainer_borrow_drain_timeout_s must be positive")

        started = time.perf_counter()
        # These state changes have no await. In v0.8.0 the processor can
        # hold self.lock while waiting for the oldest active generation.
        self._bidirl_trainer_borrow_pending = True
        self._bidirl_dispatch_allowed.clear()
        self.paused = True
        self._resume_event.clear()
        active = set(self.active_tasks) if not partial_rollout else set()
        withdrawing = False
        sleeping = False
        borrowed = False
        aborted = 0
        try:
            if active:
                _, unfinished = await asyncio.wait(active, timeout=timeout)
                if unfinished:
                    return {"replicas": 0, "drain_s": time.perf_counter() - started}
            withdrawing = True
            if self._bidirl_production_rate is not None:
                self._bidirl_production_rate.pause()
            await wait_for_replicas(
                _await_ref(
                    self.llm_server_manager.global_load_balancer.remove_servers.remote(
                        server_ids=[replica.server_address for replica in replicas]
                    )
                )
            )
            if partial_rollout:
                aborted = sum(await wait_for_replicas(*(replica.abort_for_handoff() for replica in replicas)))
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(replica.drain_for_auxiliary() for replica in replicas)), timeout=timeout
                )
            except TimeoutError:
                return {"replicas": 0, "drain_s": time.perf_counter() - started, "aborted_requests": aborted}
            drain_finished = time.perf_counter()
            sleeping = True
            await wait_for_replicas(*(replica.sleep_for_auxiliary() for replica in replicas))
            sleep_finished = time.perf_counter()
            self._bidirl_borrowed_standalone_replicas = replicas
            self._bidirl_trainer_borrow_started = started
            self._bidirl_trainer_borrow_count += 1
            borrowed = True
            return {
                "replicas": len(replicas),
                "aborted_requests": aborted,
                "drain_s": drain_finished - started,
                "sleep_s": sleep_finished - drain_finished,
            }
        finally:
            if not borrowed:
                if withdrawing:
                    await self._restore_standalone(replicas, wake=sleeping)
                else:
                    await self._resume_after_trainer_borrow()

    async def end_trainer_borrow(self, lease: LeaseToken) -> dict[str, int | float]:
        """Wake rollout replicas before restoring their routes and dispatch."""

        await self._assert_current(lease)
        replicas = self._bidirl_borrowed_standalone_replicas
        if replicas is None:
            raise RuntimeError("no trainer-on-rollout borrow window is active")
        started = time.perf_counter()
        await self._restore_standalone(replicas, wake=True)
        finished = time.perf_counter()
        self._bidirl_trainer_borrow_seconds += finished - self._bidirl_trainer_borrow_started
        return {"replicas": len(replicas), "wake_s": finished - started}

    async def get_bidirl_statistics(self) -> dict[str, int | float]:
        return {
            "bidirl/rollout/activated_replicas": self._bidirl_activation_count,
            "bidirl/rollout/revoked_replicas": self._bidirl_revocation_count,
            "bidirl/trainer/borrow_windows": self._bidirl_trainer_borrow_count,
            "bidirl/trainer/borrow_seconds": self._bidirl_trainer_borrow_seconds,
        }
