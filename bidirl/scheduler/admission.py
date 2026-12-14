"""Cost-, rate-, and model-based borrowing admission."""

from dataclasses import dataclass
from math import isfinite

from .types import AdmissionResult, BorrowDecision, BorrowingCost, SchedulerMode, SchedulerObservation

_CONFIRMED_LOSS_OBSERVATIONS = 3


@dataclass(frozen=True)
class RolloutHeadroom:
    allowed: bool
    estimated_stall_s: float | None = None
    bypassed: bool = False


def evaluate_rollout_headroom(
    *,
    queue_size: int,
    queue_floor: int,
    rollout_idle: bool,
    required_samples: int,
    rollout_rate: float | None,
    primary_seconds: float | None,
    training_gain_s: float,
) -> RolloutHeadroom:
    if queue_size >= queue_floor or rollout_idle:
        return RolloutHeadroom(allowed=True)
    if rollout_rate is None or not isfinite(rollout_rate) or rollout_rate <= 0:
        return RolloutHeadroom(allowed=False)

    # Use the next full batch's deficit, even when the configured floor is smaller.
    stall_s = max(required_samples - queue_size, 0) / rollout_rate
    batch_generation_s = required_samples / rollout_rate
    bypassed = primary_seconds is not None and batch_generation_s < primary_seconds and stall_s < training_gain_s
    return RolloutHeadroom(allowed=bypassed, estimated_stall_s=stall_s, bypassed=bypassed)


def should_borrow(primary_seconds: float, joint_seconds: float, cost: BorrowingCost) -> bool:
    if primary_seconds < 0 or joint_seconds < 0:
        raise ValueError("predicted times must be non-negative")
    return primary_seconds - joint_seconds > cost.total


@dataclass(frozen=True)
class AdmissionPolicy:
    mode: SchedulerMode
    minimum_model_confidence: float = 0.5

    def decide(self, observation: SchedulerObservation) -> BorrowDecision | None:
        return self.evaluate(observation).decision

    def evaluate(
        self, observation: SchedulerObservation, *, windows_since_borrow: int | None = None
    ) -> AdmissionResult:
        primary = observation.primary_seconds
        joint = observation.joint_seconds
        cost = observation.cost
        used_fallback = False

        def result(reason: str, admit: bool = False, *, gain: float = 0.0) -> AdmissionResult:
            decision = None
            if admit:
                decision = BorrowDecision(observation.direction, observation.resources, gain, reason, used_fallback)
            return AdmissionResult(decision, reason, primary, joint, cost.total)

        if self.mode is SchedulerMode.RAW:
            return result("raw_baseline")
        if not observation.resources:
            return result("no_resources")
        if observation.memory_required_gib > observation.memory_free_gib:
            return result("memory_headroom")
        if observation.block_reason is not None:
            return result(observation.block_reason)

        if self.mode is SchedulerMode.GREEDY:
            if not observation.primary_idle:
                return result("primary_busy")
            return result("primary_idle", True)

        reason = "model_gain"
        if self.mode is SchedulerMode.MODEL_BASED and observation.model_confidence < self.minimum_model_confidence:
            if observation.rate_primary_seconds is None or observation.rate_joint_seconds is None:
                return result("missing_rate_fallback")
            primary = observation.rate_primary_seconds
            joint = observation.rate_joint_seconds
            used_fallback = True
            reason = "rate_fallback_gain"
        elif self.mode is SchedulerMode.RATE_BASED:
            if observation.rate_primary_seconds is not None:
                primary = observation.rate_primary_seconds
            if observation.rate_joint_seconds is not None:
                joint = observation.rate_joint_seconds
            reason = "rate_gain"

        gain = primary - joint - cost.total
        if observation.measured_rates is not None:
            primary_measured, combined_measured = observation.measured_rates
            warmup = observation.profiler_warmup
            if not warmup and not primary_measured:
                return result("collect_primary_baseline")
            interval = observation.probe_interval
            if not warmup and observation.unprofitable_observations < _CONFIRMED_LOSS_OBSERVATIONS:
                interval = min(interval, observation.zero_gain_probe_interval)
            probe_due = windows_since_borrow is None or windows_since_borrow >= interval
            if warmup or not combined_measured:
                if windows_since_borrow is None:
                    reason = "warmup_auxiliary_probe" if warmup else "initial_auxiliary_probe"
                    return result(reason, True, gain=gain)
                if not probe_due:
                    return result("auxiliary_probe_cooldown")
                return result("periodic_auxiliary_probe", True, gain=gain)
            if gain <= 0 and probe_due:
                return result("periodic_auxiliary_probe", True, gain=gain)

        if should_borrow(primary, joint, cost):
            return result(reason, True, gain=gain)
        return result("no_auxiliary_gain" if joint >= primary else "switching_cost_exceeds_gain")
