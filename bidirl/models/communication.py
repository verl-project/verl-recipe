"""Communication and role-switch cost estimates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CommunicationModel:
    latency_s: float
    bandwidth_gib_per_s: float
    switch_in_s: float = 0.0
    switch_out_s: float = 0.0

    def __post_init__(self) -> None:
        if self.latency_s < 0 or self.switch_in_s < 0 or self.switch_out_s < 0:
            raise ValueError("latencies must be non-negative")
        if self.bandwidth_gib_per_s <= 0:
            raise ValueError("bandwidth must be positive")

    def transfer_seconds(self, size_gib: float) -> float:
        if size_gib < 0:
            raise ValueError("transfer size must be non-negative")
        return self.latency_s + size_gib / self.bandwidth_gib_per_s

    def borrow_overhead_seconds(self, synchronized_gib: float) -> float:
        return self.switch_in_s + self.transfer_seconds(synchronized_gib) + self.switch_out_s
