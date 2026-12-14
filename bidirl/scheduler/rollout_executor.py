"""Execute an admitted TrainPool-to-Rollout decision."""

from typing import Protocol

from bidirl.runtime import LeaseToken

from .coordinator import BidirectionalCoordinator
from .types import BorrowDecision, BorrowDirection


class RolloutReplicaControl(Protocol):
    async def prepare(self, lease: LeaseToken, resources: tuple[str, ...]) -> None: ...

    async def activate(self, resources: list[str]) -> int: ...

    async def deactivate(self, resources: list[str]) -> int: ...

    async def restore(self, lease: LeaseToken, resources: tuple[str, ...]) -> None: ...


class RolloutBorrowExecutor:
    def __init__(self, coordinator: BidirectionalCoordinator, control: RolloutReplicaControl):
        self.coordinator = coordinator
        self.control = control

    async def activate(self, decision: BorrowDecision) -> LeaseToken:
        if decision.direction is not BorrowDirection.TRAIN_TO_ROLLOUT:
            raise ValueError("rollout executor requires train_to_rollout decision")
        lease = self.coordinator.acquire(decision)
        await self.control.prepare(lease, decision.resources)
        self.coordinator.activate(lease)
        await self.control.activate(list(decision.resources))
        return lease

    async def revoke(self, lease: LeaseToken, resources: tuple[str, ...]) -> None:
        self.coordinator.revoke(lease)
        await self.control.deactivate(list(resources))
        await self.control.restore(lease, resources)
        self.coordinator.release(lease)
