"""BiDiRL trainer extensions over veRL v0.8.0."""

from .gradient_sync import GradientEnvelope, GradientLedger, ParameterSpec

__all__ = ["BiDiRLTrainer", "GradientEnvelope", "GradientLedger", "ParameterSpec"]


def __getattr__(name: str):
    if name == "BiDiRLTrainer":
        from .trainer import BiDiRLTrainer

        return BiDiRLTrainer
    raise AttributeError(name)
