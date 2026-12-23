"""Stable, dependency-light resource-planning contracts."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    rollout_devices: int
    trainer_devices: int
    rollout_tp: int
    trainer_fsdp: int


def is_legal(candidate: Candidate) -> bool:
    return (
        candidate.rollout_devices > 0
        and candidate.trainer_devices > 0
        and candidate.rollout_tp > 0
        and candidate.trainer_fsdp > 0
        and candidate.rollout_devices % candidate.rollout_tp == 0
        and candidate.trainer_devices % candidate.trainer_fsdp == 0
    )


def choose_partition(
    candidates: Iterable[Candidate],
    rollout_seconds: Callable[[Candidate], float],
    trainer_seconds: Callable[[Candidate], float],
) -> Candidate:
    ranked = []
    for candidate in candidates:
        if not is_legal(candidate):
            continue
        rollout_time = rollout_seconds(candidate)
        trainer_time = trainer_seconds(candidate)
        if rollout_time <= 0 or trainer_time <= 0:
            raise ValueError("predicted stage times must be positive")
        bottleneck_rate = min(1 / rollout_time, 1 / trainer_time)
        imbalance = abs(rollout_time - trainer_time)
        ranked.append((bottleneck_rate, -imbalance, candidate))
    if not ranked:
        raise ValueError("no legal resource partition")
    return max(ranked, key=lambda item: (item[0], item[1]))[2]
