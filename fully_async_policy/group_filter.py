"""Group admission rules for binary and continuous rollout rewards."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


def accepts_pass_rate(accuracy, group_size, low, high):
    values = np.asarray(accuracy)
    if values.shape != (group_size,) or not np.isin(values, [0, 1]).all():
        raise ValueError("Pass-rate filtering requires one binary acc value per rollout response")
    return low <= values.mean() <= high


@dataclass(frozen=True)
class NormalizedRewardRangeConfig:
    lower_bound: float
    upper_bound: float
    min_range: float = 0.2

    def __post_init__(self):
        values = (self.lower_bound, self.upper_bound, self.min_range)
        if any(isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) for value in values):
            raise ValueError("Normalized reward-range configuration must contain finite real numbers")
        if self.upper_bound <= self.lower_bound or not np.isfinite(self.upper_bound - self.lower_bound):
            raise ValueError("Reward upper_bound must exceed lower_bound with a finite span")
        if not 0 <= self.min_range <= 1:
            raise ValueError("min_range must be within [0, 1]")


def _normalize_rewards(rewards, group_size, config):
    values = np.asarray(rewards)
    if values.shape != (group_size,) or group_size == 0 or values.dtype.kind not in "iuf":
        raise ValueError("Range filtering requires one finite scalar reward per response")
    values = values.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Range filtering requires finite rewards")
    normalized = (values - config.lower_bound) / (config.upper_bound - config.lower_bound)
    # Allow float32 rounding at the normalized boundary.
    tolerance = 1e-7
    if not np.isfinite(normalized).all() or (normalized < -tolerance).any() or (normalized > 1 + tolerance).any():
        raise ValueError("Reward lies outside configured normalization bounds")
    return normalized


def accepts_normalized_range(rewards, group_size, config):
    normalized = _normalize_rewards(rewards, group_size, config)
    tolerance = 1e-7
    spread = normalized.max() - normalized.min()
    return bool(spread + tolerance >= config.min_range)


@dataclass(frozen=True)
class NormalizedRewardThresholdConfig:
    lower_bound: float
    upper_bound: float
    threshold: float

    def __post_init__(self):
        NormalizedRewardRangeConfig(self.lower_bound, self.upper_bound, self.threshold)


def normalized_success_labels(rewards, group_size, config):
    normalized = _normalize_rewards(rewards, group_size, config)
    return (normalized + 1e-7 >= config.threshold).astype(np.int8)
