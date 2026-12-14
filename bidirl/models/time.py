"""Small side-aware online phase-time model."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PhaseFeatures:
    items: float
    tokens: float
    devices: float

    def __post_init__(self) -> None:
        if self.items < 0 or self.tokens < 0:
            raise ValueError("workload features must be non-negative")
        if self.devices <= 0:
            raise ValueError("devices must be positive")


class PhaseTimeModel:
    """Predict phase time and calibrate a multiplicative side-specific scale."""

    def __init__(self, coefficients: dict[str, tuple[float, float, float]], *, alpha: float = 0.2):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.coefficients = dict(coefficients)
        self.alpha = alpha
        self._scale: dict[tuple[str, str], float] = {}
        self._observations: dict[tuple[str, str], int] = {}

    def predict_seconds(self, phase: str, features: PhaseFeatures, *, side: str = "primary") -> float:
        if phase not in self.coefficients:
            raise KeyError(f"unknown phase {phase!r}")
        intercept, per_item, per_token = self.coefficients[phase]
        base = intercept + (per_item * features.items + per_token * features.tokens) / features.devices
        return max(0.0, base * self._scale.get((phase, side), 1.0))

    def observe(self, phase: str, features: PhaseFeatures, seconds: float, *, side: str = "primary") -> None:
        if seconds <= 0:
            raise ValueError("observed seconds must be positive")
        predicted = self.predict_seconds(phase, features, side=side)
        if predicted <= 0:
            return
        key = (phase, side)
        ratio = seconds / predicted
        current = self._scale.get(key, 1.0)
        self._scale[key] = (1 - self.alpha) * current + self.alpha * ratio
        self._observations[key] = self._observations.get(key, 0) + 1

    def confidence(self, phase: str, *, side: str = "primary", full_at: int = 5) -> float:
        return min(1.0, self._observations.get((phase, side), 0) / max(1, full_at))

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "coefficients": {key: list(self.coefficients[key]) for key in sorted(self.coefficients)},
            "scale": {f"{phase}:{side}": value for (phase, side), value in sorted(self._scale.items())},
            "observations": {f"{phase}:{side}": value for (phase, side), value in sorted(self._observations.items())},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PhaseTimeModel":
        model = cls(
            {key: tuple(float(value) for value in values) for key, values in payload["coefficients"].items()},
            alpha=float(payload["alpha"]),
        )
        for key, value in payload.get("scale", {}).items():
            phase, side = key.split(":", 1)
            model._scale[(phase, side)] = float(value)
        for key, value in payload.get("observations", {}).items():
            phase, side = key.split(":", 1)
            model._observations[(phase, side)] = int(value)
        return model
