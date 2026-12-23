"""Policy ownership and fenced leases for both borrowing directions."""

from dataclasses import dataclass

from bidirl.runtime import ChunkState, LeaseRegistry, LeaseToken, Revocation, TraceCollector

from .admission import AdmissionPolicy
from .types import AdmissionResult, BorrowDecision, BorrowDirection, SchedulerObservation


@dataclass(frozen=True)
class DirectionConfig:
    allow_rollout_on_trainer: bool = False
    allow_trainer_on_rollout: bool = False

    def allows(self, direction: BorrowDirection) -> bool:
        if direction is BorrowDirection.TRAIN_TO_ROLLOUT:
            return self.allow_rollout_on_trainer
        return self.allow_trainer_on_rollout


class BidirectionalCoordinator:
    def __init__(
        self,
        config: DirectionConfig,
        admission: AdmissionPolicy,
        *,
        traces: TraceCollector | None = None,
    ):
        self.config = config
        self.admission = admission
        self.leases = LeaseRegistry()
        self.traces = traces
        self._windows_since_borrow: dict[tuple[BorrowDirection, bool], int] = {}

    def decide(self, observation: SchedulerObservation) -> BorrowDecision | None:
        return self.evaluate(observation).decision

    def evaluate(self, observation: SchedulerObservation) -> AdmissionResult:
        if not self.config.allows(observation.direction):
            return AdmissionResult(
                None, "disabled", observation.primary_seconds, observation.joint_seconds, observation.cost.total
            )
        # A cold-start borrow must not delay the first measured probe.
        window_key = (observation.direction, observation.profiler_warmup)
        elapsed = self._windows_since_borrow.get(window_key)
        if elapsed is not None:
            elapsed += 1
            self._windows_since_borrow[window_key] = elapsed
        result = self.admission.evaluate(observation, windows_since_borrow=elapsed)
        if result.decision is not None and observation.measured_rates is not None:
            self._windows_since_borrow[window_key] = 0
        return result

    def acquire(self, decision: BorrowDecision) -> LeaseToken:
        if not self.config.allows(decision.direction):
            raise RuntimeError("borrowing direction is disabled")
        pool, role = self._ownership(decision.direction)
        return self.leases.acquire(pool, role)

    def activate(self, lease: LeaseToken) -> None:
        self.leases.activate(lease)

    def register_chunk(self, lease: LeaseToken) -> int:
        return self.leases.register_chunk(lease)

    def start(self, lease: LeaseToken, chunk_id: int) -> None:
        self.leases.start(lease, chunk_id)

    def complete(self, lease: LeaseToken, chunk_id: int) -> bool:
        return self.leases.finish(lease, chunk_id)

    def revoke(self, lease: LeaseToken) -> Revocation:
        return self.leases.revoke(lease)

    def release(self, lease: LeaseToken) -> bool:
        return self.leases.release(lease)

    def state_of(self, chunk_id: int) -> ChunkState:
        return self.leases.state_of(chunk_id)

    def assert_current(self, lease: LeaseToken) -> None:
        if not self.leases.is_current(lease):
            raise RuntimeError("lease epoch is not current")

    @staticmethod
    def _ownership(direction: BorrowDirection) -> tuple[str, str]:
        if direction is BorrowDirection.TRAIN_TO_ROLLOUT:
            return "trainer", "rollout"
        return "rollout", "trainer"
