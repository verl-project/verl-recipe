"""Fenced pool leases and recoverable chunk-state transitions."""

from dataclasses import dataclass
from enum import Enum


class LeaseState(str, Enum):
    PREPARING = "preparing"
    ACTIVE = "active"
    REVOKING = "revoking"
    RELEASED = "released"


class ChunkState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass(frozen=True)
class LeaseToken:
    pool: str
    auxiliary_role: str
    epoch: int


@dataclass(frozen=True)
class Revocation:
    cancelled: tuple[int, ...]
    must_finish: tuple[int, ...]


class LeaseRegistry:
    def __init__(self):
        self._epoch_by_pool: dict[str, int] = {}
        self._active: dict[str, LeaseToken] = {}
        self._lease_state: dict[LeaseToken, LeaseState] = {}
        self._next_chunk = 0
        self._chunk_lease: dict[int, LeaseToken] = {}
        self._chunk_state: dict[int, ChunkState] = {}

    def acquire(self, pool: str, auxiliary_role: str) -> LeaseToken:
        if pool in self._active:
            raise RuntimeError(f"pool {pool!r} already has an active lease")
        epoch = self._epoch_by_pool.get(pool, 0) + 1
        self._epoch_by_pool[pool] = epoch
        lease = LeaseToken(pool, auxiliary_role, epoch)
        self._active[pool] = lease
        self._lease_state[lease] = LeaseState.PREPARING
        return lease

    def activate(self, lease: LeaseToken) -> None:
        self._require_current(lease, LeaseState.PREPARING)
        self._lease_state[lease] = LeaseState.ACTIVE

    def is_current(self, lease: LeaseToken) -> bool:
        return self._active.get(lease.pool) == lease and self._lease_state.get(lease) in {
            LeaseState.PREPARING,
            LeaseState.ACTIVE,
        }

    def register_chunk(self, lease: LeaseToken) -> int:
        self._require_current(lease, LeaseState.ACTIVE)
        chunk_id = self._next_chunk
        self._next_chunk += 1
        self._chunk_lease[chunk_id] = lease
        self._chunk_state[chunk_id] = ChunkState.QUEUED
        return chunk_id

    def start(self, lease: LeaseToken, chunk_id: int) -> None:
        self._require_chunk(lease, chunk_id, ChunkState.QUEUED)
        self._require_current(lease, LeaseState.ACTIVE)
        self._chunk_state[chunk_id] = ChunkState.RUNNING

    def finish(self, lease: LeaseToken, chunk_id: int) -> bool:
        self._require_chunk(lease, chunk_id, ChunkState.RUNNING)
        if not self.is_current(lease):
            self._chunk_state[chunk_id] = ChunkState.REJECTED
            return False
        self._chunk_state[chunk_id] = ChunkState.FINISHED
        return True

    def revoke(self, lease: LeaseToken) -> Revocation:
        self._require_current(lease)
        self._lease_state[lease] = LeaseState.REVOKING
        cancelled = []
        must_finish = []
        for chunk_id, chunk_lease in self._chunk_lease.items():
            if chunk_lease != lease:
                continue
            state = self._chunk_state[chunk_id]
            if state is ChunkState.QUEUED:
                self._chunk_state[chunk_id] = ChunkState.CANCELLED
                cancelled.append(chunk_id)
            elif state is ChunkState.RUNNING:
                must_finish.append(chunk_id)
        return Revocation(tuple(cancelled), tuple(must_finish))

    def release(self, lease: LeaseToken) -> bool:
        if self._lease_state.get(lease) is LeaseState.RELEASED:
            return False
        if self._active.get(lease.pool) != lease:
            return False
        self._active.pop(lease.pool)
        self._lease_state[lease] = LeaseState.RELEASED
        return True

    def state_of(self, chunk_id: int) -> ChunkState:
        return self._chunk_state[chunk_id]

    def lease_state(self, lease: LeaseToken) -> LeaseState:
        return self._lease_state[lease]

    def _require_current(self, lease: LeaseToken, state: LeaseState | None = None) -> None:
        if self._active.get(lease.pool) != lease:
            raise RuntimeError("lease epoch is not current")
        if state is not None and self._lease_state.get(lease) is not state:
            raise RuntimeError(f"lease must be {state.value}")

    def _require_chunk(self, lease: LeaseToken, chunk_id: int, state: ChunkState) -> None:
        if self._chunk_lease.get(chunk_id) != lease:
            raise RuntimeError("chunk does not belong to lease")
        if self._chunk_state.get(chunk_id) is not state:
            raise RuntimeError(f"chunk must be {state.value}")
