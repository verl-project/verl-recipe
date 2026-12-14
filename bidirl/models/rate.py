"""Exponentially weighted online throughput estimate."""

from dataclasses import dataclass, field
from math import isfinite

MIN_RATE_OBSERVATION_S = 0.05


@dataclass
class OnlineRate:
    alpha: float = 0.25
    value: float | None = None
    observations: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")

    def observe(self, items: int, seconds: float) -> float | None:
        if items < 0 or not isfinite(seconds) or seconds <= 0:
            raise ValueError("items must be non-negative and seconds positive")
        if seconds < MIN_RATE_OBSERVATION_S:
            return self.value
        observed = items / seconds
        self.value = _ema(self.value, observed, self.alpha)
        self.observations += 1
        return self.value

    def predict_seconds(self, items: int) -> float | None:
        if items < 0:
            raise ValueError("items must be non-negative")
        if self.value is None or self.value <= 0:
            return None
        return items / self.value


def _ema(previous: float | None, value: float, alpha: float) -> float:
    return value if previous is None else (1 - alpha) * previous + alpha * value


class StandaloneRolloutRate:
    """Observe a full cohort from its earliest dispatch to its last successful publish."""

    def __init__(self, groups_per_batch: int, alpha: float):
        self.rate = OnlineRate(alpha)
        self._groups_per_batch = groups_per_batch
        self._epoch = 0
        self._paused = False
        self._completed = 0
        self._earliest_start = float("inf")

    def start(self, now: float) -> tuple[int, float] | None:
        return None if self._paused else (self._epoch, now)

    def complete(self, started: tuple[int, float] | None, now: float) -> None:
        if started is None or started[0] != self._epoch or self._paused:
            return
        self._completed += 1
        self._earliest_start = min(self._earliest_start, started[1])
        if self._completed == self._groups_per_batch:
            seconds = now - self._earliest_start
            if seconds >= MIN_RATE_OBSERVATION_S:
                self.rate.observe(self._completed, seconds)
            self._completed = 0
            self._earliest_start = float("inf")

    def pause(self) -> None:
        # Windows crossing a pool handoff may contain interrupted or hybrid work.
        self._paused = True
        self._epoch += 1
        self._completed = 0
        self._earliest_start = float("inf")

    def resume(self) -> None:
        self._paused = False


@dataclass
class OnlineBorrowProfile:
    """Throughput and amortized costs of one borrowing direction."""

    alpha: float = 0.25
    primary: OnlineRate = field(init=False)
    combined: OnlineRate = field(init=False)
    costs: tuple[float, float, float] | None = field(default=None, init=False)
    unprofitable_observations: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.primary = OnlineRate(self.alpha)
        self.combined = OnlineRate(self.alpha)

    def rates(self, primary_prior: float, auxiliary_prior: float) -> tuple[float, float]:
        primary = self.primary.value if self.primary.value is not None else primary_prior
        combined = self.combined.value
        return primary, auxiliary_prior if combined is None else max(combined - primary, 0.0)

    def observe_window(
        self,
        work: int,
        seconds: float,
        *,
        borrowed: bool,
        succeeded: bool,
        costs: tuple[float, float, float] | None = None,
        warmup: bool = False,
    ) -> bool:
        """Return whether warmup excluded a completed window from the profile."""
        if not succeeded:
            return False
        if warmup:
            return True
        if costs is not None and not all(isfinite(cost) and cost >= 0 for cost in costs):
            costs = None
        if work > 0 and isfinite(seconds) and seconds >= MIN_RATE_OBSERVATION_S:
            (self.combined if borrowed else self.primary).observe(work, seconds)
            primary_rate = self.primary.value
            if borrowed and primary_rate is not None:
                # Confirm losses with actual windows. An early outlier can keep the EMA
                # unprofitable even after a later probe measures a net gain.
                net_gain = work / primary_rate - seconds - sum(costs or ())
                self.unprofitable_observations = 0 if net_gain > 0 else self.unprofitable_observations + 1
        # A successful switch also provides a cost observation when the
        # remaining queue wait was too short to estimate generation throughput.
        if borrowed and costs is not None:
            if self.costs is None:
                self.costs = costs
            else:
                switch_in, sync, switch_out = (
                    _ema(previous, current, self.alpha) for previous, current in zip(self.costs, costs, strict=True)
                )
                self.costs = switch_in, sync, switch_out
        return False
