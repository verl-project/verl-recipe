# SPDX-License-Identifier: Apache-2.0
"""Bounded replay of verified student trajectories, independent of TransferQueue lifetimes."""

import heapq
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Trajectory:
    prompt: tuple[int, ...]
    response: tuple[int, ...]
    reward: float
    data_source: str
    ground_truth: str


class OffPolicyReplayBuffer:
    """Retain the highest rewards, breaking ties in favor of newer rollouts."""

    def __init__(self, capacity: int, min_reward: float, seed: int):
        if capacity < 1 or not math.isfinite(min_reward):
            raise ValueError("Replay needs positive capacity and a finite reward threshold")
        self.capacity = capacity
        self.min_reward = min_reward
        self._rng = random.Random(seed)
        self._heap: list[tuple[float, int, Trajectory]] = []
        self._sequence = 0

    def __len__(self):
        return len(self._heap)

    def add(self, row: Trajectory) -> None:
        # Keep room for a nonempty prefix and at least one continuation token.
        if len(row.response) < 2 or not math.isfinite(row.reward) or row.reward < self.min_reward:
            return
        self._sequence += 1
        item = (row.reward, self._sequence, row)
        if len(self) < self.capacity:
            heapq.heappush(self._heap, item)
        else:
            heapq.heappushpop(self._heap, item)

    def sample(self, count: int) -> list[Trajectory]:
        """Sample without replacement from the retained set, even during warmup."""
        return [row for _, _, row in self._rng.sample(self._heap, min(count, len(self)))]
