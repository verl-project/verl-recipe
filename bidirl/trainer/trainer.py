"""Narrow Primary Trainer extension over veRL v0.8.0."""

import asyncio
import logging
import math
import time
from dataclasses import dataclass

import ray

from bidirl.compat.v080 import prime_worker_mesh
from bidirl.models.rate import MIN_RATE_OBSERVATION_S, OnlineBorrowProfile, OnlineRate
from bidirl.runtime.telemetry import record_duration
from bidirl.scheduler import BorrowDirection, BorrowingCost, SchedulerObservation
from bidirl.scheduler.admission import evaluate_rollout_headroom
from bidirl.scheduler.partition import TrainerChunkQueue, find_divisible_tail, trainer_chunk_cap
from bidirl.trainer.gradient_sync import partition_gradient_weights
from bidirl.trainer.param_sync import ParameterVersionGate
from verl import DataProto
from verl.experimental.fully_async_policy.fully_async_trainer import FullyAsyncTrainer as _RemoteTrainer
from verl.trainer.distillation.losses import is_distillation_enabled
from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import left_right_2_no_padding

_FullyAsyncTrainerBase = _RemoteTrainer.__ray_actor_class__
_PARTITION_TIMINGS = ("compute_s", "grad_merge_s")
_REFUSAL_METRICS = {
    BorrowDirection.TRAIN_TO_ROLLOUT: "bidirl/rollout/refused_count",
    BorrowDirection.ROLLOUT_TO_TRAINER: "bidirl/trainer/refused_count",
}
_DIRECTION_METRICS = {
    BorrowDirection.TRAIN_TO_ROLLOUT: "bidirl/rollout",
    BorrowDirection.ROLLOUT_TO_TRAINER: "bidirl/trainer",
}
logger = logging.getLogger(__name__)


@dataclass
class _InFlightChunk:
    samples: int
    started: float
    pending_ranks: int
    compute_s: float = 0.0


async def _finish_lifecycle_call(awaitable):
    task = asyncio.ensure_future(awaitable)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


@ray.remote(num_cpus=10)
class BiDiRLTrainer(_FullyAsyncTrainerBase):
    """Own optimizer publication while attaching optional rollout-pool workers."""

    def set_bidirl_runtime(
        self,
        coordinator,
        auxiliary_actor_wg=None,
        trainer_lease=None,
        rollout_lease=None,
        hybrid_resource_ids=(),
        standalone_replica_count: int = 0,
    ) -> None:
        self._bidirl_coordinator = coordinator
        self._bidirl_auxiliary_actor_wg = auxiliary_actor_wg
        self._bidirl_trainer_lease = trainer_lease
        self._bidirl_rollout_lease = rollout_lease
        self._bidirl_hybrid_resource_ids = tuple(hybrid_resource_ids)
        self._bidirl_standalone_replica_count = standalone_replica_count
        self._bidirl_versions = ParameterVersionGate(self.current_param_version)
        scheduler = self.config.bidirl.scheduler
        self._bidirl_profiles = {}
        if auxiliary_actor_wg is not None:
            self._bidirl_chunk_rates = (OnlineRate(float(scheduler.ema_alpha)), OnlineRate(float(scheduler.ema_alpha)))
            self._chunk_abort_timeout()
        if scheduler.online_profiling:
            if int(scheduler.probe_interval) < 1:
                raise ValueError("probe_interval must be positive")
            if int(scheduler.profiler_warmup_steps) < 0:
                raise ValueError("profiler_warmup_steps must be non-negative")
            if int(scheduler.zero_gain_probe_interval) < 1:
                raise ValueError("zero_gain_probe_interval must be positive")
            self._bidirl_profiles = {
                direction: OnlineBorrowProfile(float(scheduler.ema_alpha)) for direction in BorrowDirection
            }
        self.metrics_aggregator.aggregation_rules.setdefault("sum", []).extend(
            [
                "bidirl/rollout/borrow_windows",
                "bidirl/rollout/borrow_cancellations",
                "bidirl/rollout/revoked_replicas",
                "bidirl/rollout/aborted_requests",
                "bidirl/rollout/rebalanced_requests",
                "bidirl/rollout/hybrid_quota_throttled_requests",
                "bidirl/rollout/handoff_returned_requests",
                "bidirl/rollout/standalone/assigned_requests",
                "bidirl/rollout/standalone/completed_requests",
                "bidirl/rollout/hybrid/assigned_requests",
                "bidirl/rollout/hybrid/completed_requests",
                "bidirl/trainer/borrow_windows",
                "bidirl/trainer/borrow_cancellations",
                "bidirl/trainer/aborted_requests",
                "bidirl/trainer/primary_samples",
                "bidirl/trainer/auxiliary_samples",
                *_REFUSAL_METRICS.values(),
                *(f"{prefix}/profiler/warmup_skipped_windows" for prefix in _DIRECTION_METRICS.values()),
            ]
        )
        self.metrics_aggregator.aggregation_rules.setdefault("last", []).extend(
            f"{prefix}/admission/{key}"
            for prefix in _DIRECTION_METRICS.values()
            for key in (
                "primary_rate",
                "combined_rate",
                "aux_rate",
                "auxiliary_rate",
                "primary_rate_measured",
                "combined_rate_measured",
                "profiler_warmup",
                "unprofitable_observations",
            )
        )
        self.metrics_aggregator.aggregation_rules["last"].extend(
            f"bidirl/trainer/admission/{key}" for key in ("estimated_rollout_stall_s", "headroom_bypassed")
        )
        # Pending requests can appear in more than one snapshot.
        self.metrics_aggregator.aggregation_rules["last"].append("bidirl/rollout/handoff_pending_requests")
        if auxiliary_actor_wg is not None:
            for worker_group in (self.actor_rollout_wg, auxiliary_actor_wg):
                prime_worker_mesh(worker_group, "actor")

    def get_bidirl_parameter_version(self) -> int:
        return self._bidirl_versions.current_version

    def mark_bidirl_auxiliary_version(self, version: int) -> None:
        self._bidirl_versions.mark_auxiliary(version)

    def commit_bidirl_primary_update(self) -> int:
        """Advance only after Primary Trainer has completed its optimizer step."""

        version = self._bidirl_versions.publish_primary()
        self.current_param_version = version
        return version

    def _fit_update_local_step(self) -> None:
        """Keep the recipe gate aligned with v0.8.0's publication counter."""

        previous_version = self.current_param_version
        super()._fit_update_local_step()
        if self.current_param_version != previous_version:
            gate_version = self._bidirl_versions.publish_primary()
            if gate_version != self.current_param_version:
                raise RuntimeError("BiDiRL parameter gate diverged from the v0.8.0 Primary Trainer")

    def _prepare_actor_batch(self, batch: DataProto):
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch.meta_info["temperature"] = rollout_config.temperature
        batch_td = left_right_2_no_padding(batch.to_tensordict())
        actor_config = self.config.actor_rollout_ref.actor
        calculate_entropy = actor_config.calculate_entropy or actor_config.entropy_coeff != 0.0
        distillation_use_topk = (
            self.distillation_config.distillation_loss.loss_settings.use_topk
            if is_distillation_enabled(self.config.get("distillation"))
            else False
        )
        mini_batch_size = actor_config.ppo_mini_batch_size * rollout_config.n
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=calculate_entropy,
            distillation_use_topk=distillation_use_topk,
            global_batch_size=mini_batch_size,
            mini_batch_size=mini_batch_size,
            epochs=actor_config.ppo_epochs,
            seed=actor_config.data_loader_seed,
            dataloader_kwargs={"shuffle": actor_config.shuffle},
            compute_loss=True,
        )
        return batch_td, mini_batch_size

    def _assert_current_lease(self, lease) -> None:
        method = self._bidirl_coordinator.assert_current
        remote = getattr(method, "remote", None)
        result = remote(lease) if remote is not None else method(lease)
        if remote is not None:
            ray.get(result)

    def _coordinator_decide(self, observation: SchedulerObservation):
        method = self._bidirl_coordinator.evaluate
        remote = getattr(method, "remote", None)
        return ray.get(remote(observation)) if remote is not None else method(observation)

    def _profile(self, direction: BorrowDirection) -> OnlineBorrowProfile | None:
        return getattr(self, "_bidirl_profiles", {}).get(direction)

    def _profiler_warmup(self) -> bool:
        return self.global_steps <= int(self.config.bidirl.scheduler.profiler_warmup_steps)

    def _observe_profile_window(
        self,
        direction: BorrowDirection,
        work: int,
        seconds: float,
        *,
        borrowed: bool,
        succeeded: bool = True,
        costs: tuple[float, float, float] | None = None,
    ) -> None:
        profile = self._profile(direction)
        if profile is None:
            return
        skipped = profile.observe_window(
            work, seconds, borrowed=borrowed, succeeded=succeeded, costs=costs, warmup=self._profiler_warmup()
        )
        if skipped:
            key = f"{_DIRECTION_METRICS[direction]}/profiler/warmup_skipped_windows"
            self.metrics[key] = self.metrics.get(key, 0) + 1

    def _rates(self, direction: BorrowDirection) -> tuple[float, float]:
        scheduler = self.config.bidirl.scheduler
        if direction is BorrowDirection.TRAIN_TO_ROLLOUT:
            priors = (
                float(scheduler.rollout_primary_samples_per_second),
                float(scheduler.rollout_auxiliary_samples_per_second),
            )
        else:
            primary_prior = float(scheduler.primary_samples_per_second)
            auxiliary_prior = scheduler.auxiliary_samples_per_second
            if auxiliary_prior is None:
                capacity_ratio = self._bidirl_auxiliary_actor_wg.world_size / self.actor_rollout_wg.world_size
                auxiliary_prior = primary_prior * capacity_ratio
            priors = primary_prior, float(auxiliary_prior)
        profile = self._profile(direction)
        if profile is None:
            return priors
        primary_rate, auxiliary_rate = profile.rates(*priors)
        if profile.primary.value is not None and profile.combined.value is None:
            if direction is BorrowDirection.TRAIN_TO_ROLLOUT:
                capacity_ratio = len(self._bidirl_hybrid_resource_ids) / self._bidirl_standalone_replica_count
            else:
                capacity_ratio = self._bidirl_auxiliary_actor_wg.world_size / self.actor_rollout_wg.world_size
            auxiliary_rate = primary_rate * capacity_ratio
        return primary_rate, auxiliary_rate

    def _borrowing_cost(self, direction: BorrowDirection) -> BorrowingCost:
        profile = self._profile(direction)
        if profile is not None and profile.costs is not None:
            return BorrowingCost(*profile.costs)
        prior = self.config.bidirl.scheduler.switch_cost
        return BorrowingCost(float(prior.switch_in), float(prior.synchronize), float(prior.switch_out))

    def _admit(
        self,
        direction: BorrowDirection,
        resources: tuple[str, ...],
        *,
        work: int,
        queue_size: int,
        primary_idle: bool,
        block_reason: str | None = None,
        rollout_stall_s: float = 0.0,
    ) -> bool:
        scheduler = self.config.bidirl.scheduler
        profile = self._profile(direction)
        primary_measured = profile is not None and profile.primary.value is not None
        combined_rate = profile.combined.value if profile is not None else None
        unprofitable_observations = profile.unprofitable_observations if profile is not None else 0
        warmup = profile is not None and self._profiler_warmup()
        primary_rate, auxiliary_rate = self._rates(direction)
        primary_seconds = work / primary_rate
        joint_seconds = work / (primary_rate + auxiliary_rate) + rollout_stall_s
        cost = self._borrowing_cost(direction)
        observation = SchedulerObservation(
            direction=direction,
            resources=resources,
            primary_seconds=primary_seconds,
            joint_seconds=joint_seconds,
            cost=cost,
            primary_idle=primary_idle,
            memory_required_gib=float(scheduler.memory_required_gib),
            memory_free_gib=float(scheduler.memory_free_gib),
            model_confidence=float(scheduler.model_confidence),
            rate_primary_seconds=primary_seconds,
            rate_joint_seconds=joint_seconds,
            block_reason=block_reason,
            measured_rates=None if profile is None else (primary_measured, combined_rate is not None),
            probe_interval=int(scheduler.probe_interval),
            profiler_warmup=warmup,
            zero_gain_probe_interval=int(scheduler.zero_gain_probe_interval),
            unprofitable_observations=unprofitable_observations,
        )
        result = self._coordinator_decide(observation)
        admitted = result.decision is not None
        prefix = _DIRECTION_METRICS[direction]
        diagnostics = {
            "t_no_s": result.primary_seconds,
            "t_joint_s": result.joint_seconds,
            "switch_cost_s": result.switch_cost,
            "queue_size": queue_size,
            "deficit": max(self.required_samples - queue_size, 0),
            "work": work,
            "primary_rate": primary_rate,
            "combined_rate": combined_rate if combined_rate is not None else primary_rate + auxiliary_rate,
            "aux_rate": auxiliary_rate,
            "auxiliary_rate": auxiliary_rate,
            "primary_rate_measured": int(primary_measured),
            "combined_rate_measured": int(combined_rate is not None),
            "profiler_warmup": int(warmup),
            "unprofitable_observations": unprofitable_observations,
        }
        self.metrics.update({f"{prefix}/admission/{key}": value for key, value in diagnostics.items()})
        count = f"{prefix}/admission/{result.reason}_total"
        self.metrics[count] = self.metrics.get(count, 0) + 1
        if not admitted:
            key = _REFUSAL_METRICS[direction]
            self.metrics[key] = self.metrics.get(key, 0) + 1
        return admitted

    async def _collect_rollout(self, *, measure: bool):
        if measure:
            queue_before = await self.message_queue_client.get_queue_size()
        started = time.perf_counter()
        result = await super()._get_samples_from_queue()
        collect_wall_s = time.perf_counter() - started
        produced_groups = 0
        if measure and result[1] is not None:
            queue_after = await self.message_queue_client.get_queue_size()
            produced_groups = max(self.required_samples - queue_before + queue_after, 0)
        return result, produced_groups, collect_wall_s

    async def _get_samples_from_queue(self):
        self._assert_trainer_pools_available()
        lease = getattr(self, "_bidirl_rollout_lease", None)
        resource_ids = getattr(self, "_bidirl_hybrid_resource_ids", ())
        if lease is None or not resource_ids:
            return await super()._get_samples_from_queue()
        queue_size = await self.message_queue_client.get_queue_size()
        if queue_size >= self.required_samples:
            return await super()._get_samples_from_queue()
        deficit = self.required_samples - queue_size
        direction = BorrowDirection.TRAIN_TO_ROLLOUT
        measure = self._profile(direction) is not None
        status = await self.rollouter.get_bidirl_rollout_status.remote()
        if not self._admit(
            direction,
            tuple(resource_ids),
            work=deficit,
            queue_size=queue_size,
            primary_idle=True,
            block_reason="rollout_eof" if status["finished"] else None,
        ):
            result, produced_groups, collect_wall_s = await self._collect_rollout(measure=measure)
            if result[1] is not None:
                self._observe_profile_window(direction, produced_groups, collect_wall_s, borrowed=False)
            return result

        self._assert_current_lease(lease)
        if self.hybrid_checkpoint_manager is None:
            raise RuntimeError("rollout-on-trainer requires v0.8.0 hybrid checkpoint manager")
        metrics = dict.fromkeys(
            ("update_weights_s", "actor_offload_s", "activate_s", "collect_s", "revoke_sleep_s", "actor_reload_s"),
            0.0,
        )
        stats = dict.fromkeys(("borrow_windows", "borrow_cancellations", "revoked_replicas", "aborted_requests"), 0)
        resources = list(resource_ids)
        completed = False
        produced_groups = 0
        collect_wall_s = 0.0
        try:
            with record_duration(metrics, "update_weights_s"):
                await _finish_lifecycle_call(
                    self.hybrid_checkpoint_manager.update_weights(global_steps=self.current_param_version)
                )
            with record_duration(metrics, "actor_offload_s"):
                self.actor_rollout_wg.to("cpu", model=True, optimizer=True, grad=True)
            with record_duration(metrics, "activate_s"):
                activated = await _finish_lifecycle_call(
                    self.rollouter.activate_borrowed_replicas.remote(lease, resources)
                )
            stats["borrow_windows"] = int(activated > 0)
            with record_duration(metrics, "collect_s"):
                result, produced_groups, collect_wall_s = await self._collect_rollout(measure=measure)
            metrics["collect_s"] = collect_wall_s
            if not activated and result[1] is not None:
                self._observe_profile_window(direction, produced_groups, collect_wall_s, borrowed=False)
            completed = activated > 0 and result[1] is not None
            return result
        finally:
            try:
                try:
                    with record_duration(metrics, "revoke_sleep_s"):
                        revoke = self.rollouter.revoke_borrowed_replicas.remote(lease, resources)
                        stats.update(await _finish_lifecycle_call(revoke))
                except BaseException:
                    logger.exception("R-on-T hybrid rollout release unconfirmed. Primary actor reload blocked.")
                    raise
                with record_duration(metrics, "actor_reload_s"):
                    # "device" resolves to CUDA or NPU inside the worker.
                    self.actor_rollout_wg.to("device", model=True, optimizer=True, grad=True)
            except BaseException:
                completed = False
                raise
            finally:
                if measure:
                    self._observe_profile_window(
                        direction,
                        produced_groups,
                        collect_wall_s,
                        borrowed=True,
                        succeeded=completed,
                        costs=(
                            metrics["update_weights_s"] + metrics["actor_offload_s"] + metrics["activate_s"],
                            0.0,
                            metrics["revoke_sleep_s"] + metrics["actor_reload_s"],
                        ),
                    )
                stats["borrow_cancellations"] = int(not completed)
                self.metrics.update({f"bidirl/rollout/{key}": value for key, value in (metrics | stats).items()})

    def _update_primary_actor(self, batch: DataProto, work: int) -> DataProto:
        started = time.perf_counter()
        output = super()._update_actor(batch)
        seconds = time.perf_counter() - started
        if work > 0 and seconds >= MIN_RATE_OBSERVATION_S:
            self._bidirl_last_primary_rate = work / seconds
        self._observe_profile_window(BorrowDirection.ROLLOUT_TO_TRAINER, work, seconds, borrowed=False)
        return output

    def _trainer_headroom(self, *, queue_size, queue_floor, work, primary_rate, auxiliary_rate):
        direction = BorrowDirection.ROLLOUT_TO_TRAINER
        status = ray.get(self.rollouter.get_bidirl_rollout_status.remote()) if queue_size < queue_floor else {}
        idle = status.get("idle", False)
        profile = self._profile(direction)
        baseline = profile.primary.value if profile is not None else None
        baseline = baseline or getattr(self, "_bidirl_last_primary_rate", None)
        primary_seconds = work / baseline if baseline else None
        gain = 0.0
        if status and not idle and primary_seconds is not None:
            combined = profile.combined.value if profile is not None else None
            # Bootstrap from the observed primary and configured capacity ratio.
            combined = combined or baseline * (1 + auxiliary_rate / primary_rate)
            gain = primary_seconds - work / combined - self._borrowing_cost(direction).total
        return evaluate_rollout_headroom(
            queue_size=queue_size,
            queue_floor=queue_floor,
            rollout_idle=idle,
            required_samples=self.required_samples,
            rollout_rate=status.get("standalone_groups_per_s"),
            primary_seconds=primary_seconds,
            training_gain_s=gain,
        )

    def _assert_trainer_pools_available(self) -> None:
        if getattr(self, "_bidirl_trainer_pools_isolated", False):
            raise RuntimeError("T-on-R worker release unconfirmed. Standalone rollout remains isolated.")

    def _chunk_abort_timeout(self) -> float:
        trainer_config = getattr(self.config.bidirl, "trainer", None)
        timeout = float(getattr(trainer_config, "abort_timeout_s", 30.0))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("bidirl.trainer.abort_timeout_s must be positive and finite")
        return timeout

    def _confirm_chunk_abort(self, groups) -> None:
        timeout = self._chunk_abort_timeout()
        refs = []
        dispatch_errors = []
        for group in groups:
            try:
                side_refs = group.bidirl_abort_chunks()
                if len(side_refs) != group.world_size:
                    raise RuntimeError("missing BiDiRL abort acknowledgements")
                refs.extend(side_refs)
            except BaseException as exc:
                dispatch_errors.append(exc)
        if dispatch_errors:
            raise RuntimeError("could not send abort to every training rank") from dispatch_errors[0]
        # Unmatched collectives can prevent an actor from ever executing its
        # queued abort. Wait only for confirmations, without reusing the pool.
        ready, pending = ray.wait(refs, num_returns=len(refs), timeout=timeout)
        if pending:
            raise TimeoutError(f"{len(pending)} rank(s) did not acknowledge abort within {timeout:g}s")
        ray.get(ready)

    def _sync_actor_pools(self, groups, metrics) -> None:
        with record_duration(metrics, "param_sync_s"):
            refs = [ref for group in groups for ref in group.bidirl_sync_parameters()]
            ray.get(refs)

    def _train_chunked_mini_batch(
        self, mini_batch, *, chunk_caps, divisors, logical_tokens, initial_rates, last_mini_batch, metrics, stats
    ) -> tuple[int, int]:
        groups = (self.actor_rollout_wg, self._bidirl_auxiliary_actor_wg)
        queue = TrainerChunkQueue(int(mini_batch.shape[0]), divisors, chunk_caps)
        rates = self._bidirl_chunk_rates
        pending_refs = {}
        inflight = {}
        samples = [0, 0]
        compute_s = [0.0, 0.0]
        finished_s = [0.0, 0.0]

        def pull(side: int) -> None:
            now = time.perf_counter()
            # Bootstrap a missing rate from the other pool's measured speed
            # while preserving the initial capacity ratio.
            primary_rate = rates[0].value
            auxiliary_rate = rates[1].value
            if primary_rate is None:
                primary_rate = (auxiliary_rate or initial_rates[1]) * initial_rates[0] / initial_rates[1]
            if auxiliary_rate is None:
                auxiliary_rate = primary_rate * initial_rates[1] / initial_rates[0]
            backlog = [0.0, 0.0]
            for busy_side, running in inflight.items():
                rate = (primary_rate, auxiliary_rate)[busy_side]
                backlog[busy_side] = max(0.0, running.samples / rate - (now - running.started))
            chunk = queue.pull(side, rates=(primary_rate, auxiliary_rate), backlog_s=(backlog[0], backlog[1]))
            if chunk is None:
                return
            chunk_data = tu.index_select_tensor_dict(mini_batch, list(chunk))
            tu.assign_non_tensor(chunk_data, bidirl_logical_tokens=logical_tokens)
            refs = groups[side].bidirl_accumulate_chunk(chunk_data)
            pending_refs.update((ref, side) for ref in refs)
            inflight[side] = _InFlightChunk(len(chunk), now, len(refs))

        pull(0)
        pull(1)
        while pending_refs:
            (ready,), _ = ray.wait(list(pending_refs), num_returns=1)
            side = pending_refs.pop(ready)
            running = inflight[side]
            running.compute_s = max(running.compute_s, ray.get(ready))
            running.pending_ranks -= 1
            if running.pending_ranks:
                continue
            del inflight[side]
            if running.compute_s > 0:
                rates[side].observe(running.samples, running.compute_s)
            samples[side] += running.samples
            compute_s[side] += running.compute_s
            finished_s[side] = time.perf_counter()
            stats["primary_chunks" if side == 0 else "auxiliary_chunks"] += 1
            pull(side)

        finish_refs = [
            ref for group in groups for ref in group.bidirl_finish_chunks(update_lr_scheduler=last_mini_batch)
        ]
        timings = ray.get(finish_refs)
        if not last_mini_batch:
            self._sync_actor_pools(groups, metrics)
        metrics["compute_s"] += max(compute_s)
        metrics["chunk_finish_skew_s"] += abs(finished_s[0] - finished_s[1])
        for phase in _PARTITION_TIMINGS:
            metrics[phase] += max(timing[phase] for timing in timings)
        if queue.tail_counts is not None:
            stats["tail_splits"] += 1
            stats["tail_primary_samples"] += queue.tail_counts[0]
            stats["tail_auxiliary_samples"] += queue.tail_counts[1]
        return samples[0], samples[1]

    def _update_actor(self, batch: DataProto) -> DataProto:
        self._assert_trainer_pools_available()
        auxiliary = getattr(self, "_bidirl_auxiliary_actor_wg", None)
        if auxiliary is None:
            return super()._update_actor(batch)
        actor_config = self.config.actor_rollout_ref.actor
        if is_distillation_enabled(self.config.get("distillation")) or not self._uses_partitionable_loss(actor_config):
            return super()._update_actor(batch)

        lease = self._bidirl_trainer_lease
        self._assert_current_lease(lease)
        scheduler = self.config.bidirl.scheduler
        work = len(batch) * int(actor_config.ppo_epochs)
        direction = BorrowDirection.ROLLOUT_TO_TRAINER
        primary_rate, auxiliary_rate = self._rates(direction)
        queue_size = ray.get(self.message_queue_client.queue_actor.get_queue_size.remote())
        queue_floor = 0
        if scheduler.require_rollout_headroom:
            queue_floor = math.ceil(self.required_samples * float(scheduler.trainer_min_headroom_ratio))
            staleness = float(self.config.async_training.staleness_threshold)
            if staleness < 1.0:
                # Only the staleness budget can remain queued after training consumes a batch.
                max_headroom = min(self.required_samples, max(1, int(self.required_samples * staleness)))
                queue_floor = min(queue_floor, max_headroom)
        headroom = self._trainer_headroom(
            queue_size=queue_size,
            queue_floor=queue_floor,
            work=work,
            primary_rate=primary_rate,
            auxiliary_rate=auxiliary_rate,
        )
        self.metrics["bidirl/trainer/admission/estimated_rollout_stall_s"] = headroom.estimated_stall_s or 0.0
        self.metrics["bidirl/trainer/admission/headroom_bypassed"] = int(headroom.bypassed)

        rollout_config = self.config.actor_rollout_ref.rollout
        mini_batch_size = actor_config.ppo_mini_batch_size * rollout_config.n
        primary_world_size = int(self.actor_rollout_wg.world_size)
        auxiliary_world_size = int(auxiliary.world_size)
        micro_batch_size = int(getattr(actor_config, "ppo_micro_batch_size_per_gpu", None) or 1)
        primary_divisor, auxiliary_divisor = primary_world_size, auxiliary_world_size
        if not getattr(actor_config, "use_dynamic_bsz", True):
            sp_size = int(getattr(actor_config, "ulysses_sequence_parallel_size", 1))
            if sp_size == 1:
                sp_size = int(actor_config.fsdp_config.get("ulysses_sequence_parallel_size", 1))
            primary_divisor = math.lcm(primary_world_size, primary_world_size // sp_size * micro_batch_size)
            auxiliary_divisor = math.lcm(auxiliary_world_size, auxiliary_world_size // sp_size * micro_batch_size)
        if auxiliary_rate <= 0:
            # A re-probe needs a viable split even when admission sees no measured gain.
            auxiliary_rate = primary_rate * (auxiliary_world_size / primary_world_size)
        trainer_config = getattr(self.config.bidirl, "trainer", None)
        divisors = primary_divisor, auxiliary_divisor
        chunk_caps = None
        if getattr(trainer_config, "dynamic_chunking", False):
            caps = tuple(
                trainer_chunk_cap(
                    mini_batch_size,
                    divisor=divisor,
                    world_size=world_size,
                    total_world_size=primary_world_size + auxiliary_world_size,
                    micro_batch_size=micro_batch_size,
                    configured_size=getattr(trainer_config, "chunk_size", None),
                )
                for divisor, world_size in zip(divisors, (primary_world_size, auxiliary_world_size), strict=True)
            )
            if mini_batch_size > max(32, sum(caps)):
                chunk_caps = caps
        split = find_divisible_tail(
            mini_batch_size,
            primary_rate,
            auxiliary_rate,
            primary_divisor=primary_divisor,
            auxiliary_divisor=auxiliary_divisor,
        )
        block_reason = None
        if split is None:
            block_reason = "no_divisible_partition"
        elif not headroom.allowed:
            block_reason = "rollout_queue_headroom"
        if (
            not self._admit(
                direction,
                tuple(auxiliary.worker_names),
                work=work,
                queue_size=queue_size,
                primary_idle=headroom.allowed,
                block_reason=block_reason,
                rollout_stall_s=headroom.estimated_stall_s if headroom.bypassed else 0.0,
            )
            or split is None
        ):
            return self._update_primary_actor(batch, work)

        started = time.perf_counter()
        begin = ray.get(self.rollouter.begin_trainer_borrow.remote(lease))
        metrics = dict.fromkeys(
            (
                "drain_s",
                "sleep_s",
                "aux_load_s",
                *_PARTITION_TIMINGS,
                "param_sync_s",
                "chunk_finish_skew_s",
                "aux_offload_s",
                "wake_s",
            ),
            0.0,
        )
        metrics["drain_s"] = begin["drain_s"]
        metrics["sleep_s"] = begin.get("sleep_s", 0.0)
        stats = {
            "borrow_windows": int(bool(begin["replicas"])),
            "borrow_cancellations": int(not begin["replicas"]),
            "aborted_requests": begin.get("aborted_requests", 0),
        }
        stats.update(
            dict.fromkeys(
                ("primary_chunks", "auxiliary_chunks", "tail_splits", "tail_primary_samples", "tail_auxiliary_samples"),
                0,
            )
        )
        if not begin["replicas"]:
            actor_output = self._update_primary_actor(batch, work)
            actor_output.meta_info["metrics"].update(
                {f"bidirl/trainer/{key}": [value] for key, value in (metrics | stats).items()}
            )
            return actor_output

        groups = (self.actor_rollout_wg, auxiliary)
        collective_dispatched = False
        try:
            with record_duration(metrics, "aux_load_s"):
                auxiliary.bidirl_load()
            collective_dispatched = True
            self._sync_actor_pools(groups, metrics)
            self._bidirl_versions.mark_auxiliary(self.current_param_version)

            compute_started = time.perf_counter()
            batch_td, prepared_mini_batch_size = self._prepare_actor_batch(batch)
            if prepared_mini_batch_size != mini_batch_size:
                raise RuntimeError("actor mini-batch size changed while entering the BiDiRL borrow window")
            primary_samples = 0
            auxiliary_samples = 0
            iterator = tu.make_iterator(
                batch_td,
                mini_batch_size=mini_batch_size,
                epochs=self.config.actor_rollout_ref.actor.ppo_epochs,
                seed=self.config.actor_rollout_ref.actor.data_loader_seed,
                dataloader_kwargs={"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            )
            total_iterations = batch_td.shape[0] // mini_batch_size * self.config.actor_rollout_ref.actor.ppo_epochs
            for batch_index, mini_batch in enumerate(iterator):
                if mini_batch.shape[0] != mini_batch_size:
                    raise RuntimeError("BiDiRL requires full divisor-safe actor mini-batches")
                last_mini_batch = batch_index == total_iterations - 1
                if chunk_caps is not None:
                    logical_tokens = (
                        int(mini_batch["loss_mask"].sum().item())
                        if actor_config.loss_agg_mode == "token-mean"
                        else None
                    )
                    if logical_tokens != 0:
                        primary_count, auxiliary_count = self._train_chunked_mini_batch(
                            mini_batch,
                            chunk_caps=chunk_caps,
                            divisors=divisors,
                            logical_tokens=logical_tokens,
                            initial_rates=(primary_rate, auxiliary_rate),
                            last_mini_batch=last_mini_batch,
                            metrics=metrics,
                            stats=stats,
                        )
                        primary_samples += primary_count
                        auxiliary_samples += auxiliary_count
                        continue
                primary_data = tu.index_select_tensor_dict(mini_batch, list(range(split.primary_samples)))
                auxiliary_data = tu.index_select_tensor_dict(
                    mini_batch,
                    list(range(split.primary_samples, split.primary_samples + split.auxiliary_samples)),
                )
                primary_weight, auxiliary_weight = partition_gradient_weights(
                    actor_config.loss_agg_mode, primary_data["loss_mask"], auxiliary_data["loss_mask"]
                )
                for partition in (primary_data, auxiliary_data):
                    tu.assign_non_tensor(
                        partition,
                        bidirl_primary_weight=primary_weight,
                        bidirl_auxiliary_weight=auxiliary_weight,
                        bidirl_update_lr_scheduler=last_mini_batch,
                    )
                primary_refs = self.actor_rollout_wg.bidirl_train_partition(primary_data)
                auxiliary_refs = auxiliary.bidirl_train_partition(auxiliary_data)
                timings = ray.get(primary_refs + auxiliary_refs)
                if not last_mini_batch:
                    self._sync_actor_pools(groups, metrics)
                for phase in _PARTITION_TIMINGS:
                    metrics[phase] += max(timing[phase] for timing in timings)
                primary_samples += split.primary_samples
                auxiliary_samples += split.auxiliary_samples
                stats["primary_chunks"] += 1
                stats["auxiliary_chunks"] += 1
        except BaseException:
            if collective_dispatched:
                try:
                    self._confirm_chunk_abort(groups)
                except BaseException as cleanup_error:
                    self._bidirl_trainer_pools_isolated = True
                    message = "T-on-R gradient cleanup unconfirmed. Standalone rollout remains isolated."
                    logger.exception(message)
                    raise RuntimeError(message) from cleanup_error
            raise
        finally:
            switch_out_started = time.perf_counter()
            if not getattr(self, "_bidirl_trainer_pools_isolated", False):
                try:
                    with record_duration(metrics, "aux_offload_s"):
                        auxiliary.bidirl_offload()
                except BaseException:
                    self._bidirl_trainer_pools_isolated = True
                    logger.exception("T-on-R auxiliary actor release unconfirmed. Standalone rollout remains isolated.")
                    raise
                end = ray.get(self.rollouter.end_trainer_borrow.remote(lease))
                metrics["wake_s"] = end["wake_s"]
                finished = time.perf_counter()

        metrics["switch_in_wall_s"] = compute_started - started
        metrics["compute_wall_s"] = switch_out_started - compute_started
        metrics["switch_out_wall_s"] = finished - switch_out_started
        # The compute interval already includes any in-loop merge and parameter sync.
        self._observe_profile_window(
            direction,
            primary_samples + auxiliary_samples,
            metrics["compute_wall_s"],
            borrowed=True,
            costs=(metrics["switch_in_wall_s"], 0.0, metrics["switch_out_wall_s"]),
        )
        step_metrics = {
            "bidirl/trainer/primary_samples": [primary_samples],
            "bidirl/trainer/auxiliary_samples": [auxiliary_samples],
            "actor/bidirl_borrow_window_s": [finished - started],
        }
        if chunk_caps is not None:
            for side, rate in zip(("primary", "auxiliary"), self._bidirl_chunk_rates, strict=True):
                if rate.value is not None:
                    step_metrics[f"bidirl/trainer/{side}_chunk_rate"] = [rate.value]
        step_metrics.update({f"bidirl/trainer/{key}": [value] for key, value in (metrics | stats).items()})
        return DataProto.from_single_dict(data={}, meta_info={"metrics": step_metrics})

    @staticmethod
    def _uses_partitionable_loss(actor_config) -> bool:
        policy = actor_config.policy_loss
        mode = policy.get("loss_mode", "vanilla")
        # These v0.8.0 objectives use micro-batch statistics or their own denominator.
        if mode in {"clip_cov", "kl_cov", "geo_mean"}:
            return False
        if mode in {"gspo", "sapo"} and actor_config.loss_agg_mode == "token-mean":
            return False
        correction = policy.get("rollout_correction") or {}
        if mode == "bypass_mode" and correction.get("rollout_is_batch_normalize", False):
            return False
        # FP16 FSDP has independent dynamic loss scales on the two pools.
        precision = actor_config.fsdp_config.get("mixed_precision") or {}
        return precision.get("param_dtype") not in (16, "16", "fp16", "float16")
