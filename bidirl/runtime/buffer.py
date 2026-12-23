"""Bounded task submission state for asynchronous worker RPCs."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any


class TaskState(str, Enum):
    QUEUED = "queued"
    SUBMITTED = "submitted"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class BufferedTask:
    task_id: int
    payload: Any


class BoundedTaskBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._next_id = 0
        self._tasks: dict[int, BufferedTask] = {}
        self._states: dict[int, TaskState] = {}
        self._queue: deque[int] = deque()

    def put(self, payload: Any) -> BufferedTask | None:
        active = sum(state not in {TaskState.FINISHED, TaskState.CANCELLED} for state in self._states.values())
        if active >= self.capacity:
            return None
        task = BufferedTask(self._next_id, payload)
        self._next_id += 1
        self._tasks[task.task_id] = task
        self._states[task.task_id] = TaskState.QUEUED
        self._queue.append(task.task_id)
        return task

    def submit_next(self) -> BufferedTask | None:
        while self._queue:
            task_id = self._queue.popleft()
            if self._states[task_id] is TaskState.QUEUED:
                self._states[task_id] = TaskState.SUBMITTED
                return self._tasks[task_id]
        return None

    def start(self, task_id: int) -> None:
        self._transition(task_id, TaskState.SUBMITTED, TaskState.RUNNING)

    def finish(self, task_id: int) -> None:
        self._transition(task_id, TaskState.RUNNING, TaskState.FINISHED)

    def requeue_not_running(self) -> tuple[int, ...]:
        requeued = []
        for task_id, state in self._states.items():
            if state is TaskState.SUBMITTED:
                self._states[task_id] = TaskState.QUEUED
                self._queue.appendleft(task_id)
                requeued.append(task_id)
        return tuple(requeued)

    def cancel_queued(self) -> tuple[int, ...]:
        cancelled = []
        for task_id, state in self._states.items():
            if state in {TaskState.QUEUED, TaskState.SUBMITTED}:
                self._states[task_id] = TaskState.CANCELLED
                cancelled.append(task_id)
        return tuple(cancelled)

    def state_of(self, task_id: int) -> TaskState:
        return self._states[task_id]

    def _transition(self, task_id: int, before: TaskState, after: TaskState) -> None:
        if self._states.get(task_id) is not before:
            raise RuntimeError(f"task must be {before.value}")
        self._states[task_id] = after
