"""Pure actor-version eligibility rules."""

from dataclasses import dataclass
from math import floor


@dataclass(frozen=True)
class StalenessPolicy:
    """Bound version distance and optionally the stale share of a batch."""

    limit: float

    def __post_init__(self) -> None:
        if self.limit < 0:
            raise ValueError("staleness limit must be non-negative")

    @property
    def is_fractional(self) -> bool:
        return 0 < self.limit < 1

    @property
    def maximum_version_distance(self) -> int:
        if self.limit == 0:
            return 0
        if self.is_fractional:
            return 1
        return int(self.limit)

    def maximum_stale_samples(self, batch_size: int) -> int:
        if batch_size < 0:
            raise ValueError("batch size must be non-negative")
        if not self.is_fractional:
            return batch_size
        return floor(batch_size * self.limit)

    def accepts_sample(self, generated_version: int, training_version: int) -> bool:
        return is_sample_valid(generated_version, training_version, self.limit)

    def accepts_batch(self, generated_versions: list[int], training_version: int) -> bool:
        if not generated_versions:
            return False
        if not all(self.accepts_sample(version, training_version) for version in generated_versions):
            return False
        stale = sum(version != training_version for version in generated_versions)
        return stale <= self.maximum_stale_samples(len(generated_versions))


def is_sample_valid(generated_version: int, training_version: int, limit: float) -> bool:
    """Return whether a sample belongs to the configured actor-version window."""

    policy = StalenessPolicy(limit)
    distance = training_version - generated_version
    if distance < 0:
        raise ValueError("sample version cannot be newer than training version")
    return distance <= policy.maximum_version_distance
