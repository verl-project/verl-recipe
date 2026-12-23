"""Execute an admitted RolloutPool-to-Trainer decision."""

from typing import Any, Protocol

from bidirl.runtime import LeaseToken

from .coordinator import BidirectionalCoordinator
from .types import BorrowDecision, BorrowDirection


class AuxiliaryTrainerControl(Protocol):
    async def prepare(self, lease: LeaseToken, resources: tuple[str, ...]) -> None: ...

    async def submit(self, lease: LeaseToken, chunk_id: int, payload: Any) -> Any: ...

    async def restore(self, lease: LeaseToken, resources: tuple[str, ...]) -> None: ...


class TrainerBorrowExecutor:
    def __init__(self, coordinator: BidirectionalCoordinator, control: AuxiliaryTrainerControl):
        self.coordinator = coordinator
        self.control = control

    async def activate(self, decision: BorrowDecision) -> LeaseToken:
        if decision.direction is not BorrowDirection.ROLLOUT_TO_TRAINER:
            raise ValueError("trainer executor requires rollout_to_trainer decision")
        lease = self.coordinator.acquire(decision)
        await self.control.prepare(lease, decision.resources)
        self.coordinator.activate(lease)
        return lease

    async def submit(self, lease: LeaseToken, payload: Any) -> tuple[int, Any]:
        chunk_id = self.coordinator.register_chunk(lease)
        self.coordinator.start(lease, chunk_id)
        result = await self.control.submit(lease, chunk_id, payload)
        if not self.coordinator.complete(lease, chunk_id):
            raise RuntimeError("auxiliary result arrived after lease revocation")
        return chunk_id, result

    async def revoke(self, lease: LeaseToken, resources: tuple[str, ...]) -> None:
        self.coordinator.revoke(lease)
        await self.control.restore(lease, resources)
        self.coordinator.release(lease)
