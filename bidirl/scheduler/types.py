"""Immutable scheduling observations and decisions."""

from dataclasses import dataclass
from enum import Enum


class BorrowDirection(str, Enum):
    TRAIN_TO_ROLLOUT = "train_to_rollout"
    ROLLOUT_TO_TRAINER = "rollout_to_trainer"


class SchedulerMode(str, Enum):
    RAW = "raw"
    GREEDY = "greedy"
    RATE_BASED = "rate_based"
    MODEL_BASED = "model_based"


@dataclass(frozen=True)
class BorrowingCost:
    switch_in: float = 0.0
    synchronize: float = 0.0
    switch_out: float = 0.0

    def __post_init__(self) -> None:
        if min(self.switch_in, self.synchronize, self.switch_out) < 0:
            raise ValueError("borrowing costs must be non-negative")

    @property
    def total(self) -> float:
        return self.switch_in + self.synchronize + self.switch_out


@dataclass(frozen=True)
class SchedulerObservation:
    direction: BorrowDirection
    resources: tuple[str, ...]
    primary_seconds: float
    joint_seconds: float
    cost: BorrowingCost = BorrowingCost()
    primary_idle: bool = False
    memory_required_gib: float = 0.0
    memory_free_gib: float = float("inf")
    model_confidence: float = 1.0
    rate_primary_seconds: float | None = None
    rate_joint_seconds: float | None = None
    block_reason: str | None = None
    measured_rates: tuple[bool, bool] | None = None
    probe_interval: int = 20
    profiler_warmup: bool = False
    zero_gain_probe_interval: int = 4
    unprofitable_observations: int = 0


@dataclass(frozen=True)
class BorrowDecision:
    direction: BorrowDirection
    resources: tuple[str, ...]
    predicted_gain_s: float
    reason: str
    used_fallback: bool = False


@dataclass(frozen=True)
class AdmissionResult:
    decision: BorrowDecision | None
    reason: str
    primary_seconds: float
    joint_seconds: float
    switch_cost: float
