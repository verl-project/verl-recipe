"""Conservative linear memory model for admission and micro-batch sizing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryFeatures:
    samples: int
    token_sum: float
    token_square_sum: float


@dataclass(frozen=True)
class LinearMemoryModel:
    intercept_gib: float
    per_sample_gib: float
    per_token_gib: float
    per_token_square_gib: float
    guard_ratio: float = 0.1
    minimum_guard_gib: float = 2.0

    def predict_delta_gib(self, features: MemoryFeatures) -> float:
        value = (
            self.intercept_gib
            + self.per_sample_gib * features.samples
            + self.per_token_gib * features.token_sum
            + self.per_token_square_gib * features.token_square_sum
        )
        return max(0.0, value)

    def required_gib(self, features: MemoryFeatures) -> float:
        predicted = self.predict_delta_gib(features)
        return predicted + max(self.minimum_guard_gib, self.guard_ratio * predicted)

    def fits(self, features: MemoryFeatures, free_gib: float) -> bool:
        return free_gib >= self.required_gib(features)
