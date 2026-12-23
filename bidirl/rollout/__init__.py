"""BiDiRL extensions over veRL v0.8.0 asynchronous rollout."""

from .agent_loop import RolloutCompletion, apply_completion

__all__ = ["BiDiRLRollouter", "RolloutCompletion", "apply_completion"]


def __getattr__(name: str):
    if name == "BiDiRLRollouter":
        from .rollouter import BiDiRLRollouter

        return BiDiRLRollouter
    raise AttributeError(name)
