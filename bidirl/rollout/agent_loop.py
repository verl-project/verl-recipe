"""Translate v0.8.0 rollout completion into BiDiRL recovery metadata."""

from dataclasses import dataclass

from bidirl.runtime import PartialTrajectory, RecoveryStore


@dataclass(frozen=True)
class RolloutCompletion:
    sample_id: str
    emitted_prefix: tuple[int, ...]
    new_tokens: tuple[int, ...]
    min_model_version: int
    max_model_version: int
    stop_reason: str

    @property
    def complete(self) -> bool:
        return self.stop_reason not in {"abort", "aborted"}


def apply_completion(store: RecoveryStore, completion: RolloutCompletion) -> PartialTrajectory:
    """Record only the new suffix; v0.8.0 retains ownership of generation."""

    trajectory = store.get(completion.sample_id)
    if trajectory.token_ids != completion.emitted_prefix:
        raise ValueError("rollout completion prefix does not match recovery state")
    updated = store.resume(
        completion.sample_id,
        emitted_prefix=completion.emitted_prefix,
        new_tokens=completion.new_tokens,
        model_version=completion.max_model_version,
        complete=completion.complete,
    )
    if completion.min_model_version < (updated.min_model_version or completion.min_model_version):
        raise ValueError("completion model-version range is inconsistent")
    return updated
