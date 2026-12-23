"""Bounded operation events used by schedulers and experiment reports."""

import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@contextmanager
def record_duration(timings: dict[str, float], phase: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[phase] = timings.get(phase, 0.0) + (time.perf_counter() - started)


@dataclass(frozen=True)
class OperationEvent:
    operation: str
    phase: str
    duration_s: float
    lease_epoch: int | None = None
    chunk_id: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


class TraceCollector:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._events: deque[OperationEvent] = deque(maxlen=capacity)
        self.dropped = 0

    def record(self, event: OperationEvent) -> None:
        if event.duration_s < 0:
            raise ValueError("operation duration must be non-negative")
        if len(self._events) == self._events.maxlen:
            self.dropped += 1
        self._events.append(event)

    def snapshot(self) -> tuple[OperationEvent, ...]:
        return tuple(self._events)
