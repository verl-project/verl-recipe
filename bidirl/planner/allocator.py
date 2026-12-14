"""Enumerate and rank legal trainer/rollout resource partitions."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .contracts import Candidate, is_legal


@dataclass(frozen=True)
class PlannerInput:
    total_devices: int
    rollout_tp_options: tuple[int, ...]
    trainer_fsdp_options: tuple[int, ...]
    rollout_base_seconds: float
    trainer_base_seconds: float
    synchronization_seconds: float = 0.0


@dataclass(frozen=True)
class RankedCandidate:
    candidate: Candidate
    rollout_seconds: float
    trainer_seconds: float
    pipeline_seconds: float
    pipeline_rate: float
    imbalance_seconds: float


def enumerate_candidates(
    total_devices: int,
    rollout_tp_options: Iterable[int],
    trainer_fsdp_options: Iterable[int],
) -> tuple[Candidate, ...]:
    if total_devices < 2:
        raise ValueError("at least two devices are required")
    candidates = []
    for rollout_devices in range(1, total_devices):
        trainer_devices = total_devices - rollout_devices
        for rollout_tp in rollout_tp_options:
            for trainer_fsdp in trainer_fsdp_options:
                candidate = Candidate(rollout_devices, trainer_devices, rollout_tp, trainer_fsdp)
                if is_legal(candidate):
                    candidates.append(candidate)
    return tuple(candidates)


def rank_partitions(
    candidates: Iterable[Candidate],
    rollout_seconds: Callable[[Candidate], float],
    trainer_seconds: Callable[[Candidate], float],
    *,
    synchronization_seconds: float = 0.0,
) -> tuple[RankedCandidate, ...]:
    if synchronization_seconds < 0:
        raise ValueError("synchronization time must be non-negative")
    ranked = []
    for candidate in candidates:
        if not is_legal(candidate):
            continue
        rollout_time = rollout_seconds(candidate)
        trainer_time = trainer_seconds(candidate)
        if rollout_time <= 0 or trainer_time <= 0:
            raise ValueError("predicted stage times must be positive")
        pipeline_time = max(rollout_time, trainer_time) + synchronization_seconds
        ranked.append(
            RankedCandidate(
                candidate=candidate,
                rollout_seconds=rollout_time,
                trainer_seconds=trainer_time,
                pipeline_seconds=pipeline_time,
                pipeline_rate=1 / pipeline_time,
                imbalance_seconds=abs(rollout_time - trainer_time),
            )
        )
    if not ranked:
        raise ValueError("no legal resource partition")
    return tuple(
        sorted(
            ranked,
            key=lambda row: (
                row.pipeline_seconds,
                row.imbalance_seconds,
                -row.candidate.rollout_devices,
                row.candidate.rollout_tp,
                row.candidate.trainer_fsdp,
            ),
        )
    )


def solve(planner_input: PlannerInput) -> tuple[RankedCandidate, ...]:
    candidates = enumerate_candidates(
        planner_input.total_devices,
        planner_input.rollout_tp_options,
        planner_input.trainer_fsdp_options,
    )
    return rank_partitions(
        candidates,
        rollout_seconds=lambda candidate: planner_input.rollout_base_seconds / candidate.rollout_devices,
        trainer_seconds=lambda candidate: planner_input.trainer_base_seconds / candidate.trainer_devices,
        synchronization_seconds=planner_input.synchronization_seconds,
    )
