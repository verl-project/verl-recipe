"""Deterministic prompt-group visibility and reservation state."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .staleness import StalenessPolicy


@dataclass(frozen=True)
class Reservation:
    token: int
    items: tuple[Any, ...]

    @property
    def reservation_id(self) -> int:
        return self.token

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


class PromptGroupStore:
    """Expose complete groups exactly once unless a reservation is released."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._available: deque[Any] = deque()
        self._reserved: dict[int, tuple[Any, ...]] = {}
        self._next_token = 0
        self.dropped_count = 0
        self.stale_count = 0

    @property
    def available_count(self) -> int:
        return len(self._available)

    @property
    def reserved_count(self) -> int:
        return sum(len(items) for items in self._reserved.values())

    def publish(self, group: Any) -> bool:
        if not getattr(group, "complete", True):
            return False
        while self.available_count + self.reserved_count >= self._capacity:
            if not self._available:
                self.dropped_count += 1
                return False
            self._available.popleft()
            self.dropped_count += 1
        self._available.append(group)
        return True

    put = publish

    def reserve(self, count: int, training_version: int, staleness: float) -> Reservation:
        if count <= 0:
            raise ValueError("reservation count must be positive")
        policy = StalenessPolicy(staleness)
        eligible: list[Any] = []
        retained: deque[Any] = deque()

        while self._available:
            group = self._available.popleft()
            version = int(group.model_version)
            if version < training_version - policy.maximum_version_distance:
                self.stale_count += 1
                continue
            if policy.accepts_sample(version, training_version):
                eligible.append(group)
            else:
                retained.append(group)

        selected: list[Any] = []
        stale_slots = policy.maximum_stale_samples(count)
        for group in eligible:
            is_stale = int(group.model_version) != training_version
            if len(selected) < count and (not is_stale or stale_slots > 0):
                selected.append(group)
                if is_stale:
                    stale_slots -= 1
            else:
                retained.append(group)
        self._available = retained

        reservation = Reservation(self._next_token, tuple(selected))
        self._next_token += 1
        if selected:
            self._reserved[reservation.token] = reservation.items
        return reservation

    def ack(self, token: int) -> int:
        return len(self._reserved.pop(token, ()))

    def commit(self, reservation: Reservation) -> tuple[Any, ...]:
        return self._reserved.pop(reservation.token, ())

    def release(self, reservation: Reservation) -> int:
        items = self._reserved.pop(reservation.token, ())
        self._available.extendleft(reversed(items))
        return len(items)

    def extend(self, groups: Iterable[Any]) -> int:
        return sum(self.publish(group) for group in groups)
