"""Partial-trajectory recovery independent of rollout engines."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class PartialTrajectory:
    sample_id: str
    token_ids: tuple[int, ...] = ()
    complete: bool = False
    min_model_version: int | None = None
    max_model_version: int | None = None


class RecoveryStore:
    def __init__(self):
        self._trajectories: dict[str, PartialTrajectory] = {}

    def start(self, sample_id: str) -> PartialTrajectory:
        if sample_id in self._trajectories:
            raise ValueError(f"trajectory {sample_id!r} already exists")
        trajectory = PartialTrajectory(sample_id=sample_id)
        self._trajectories[sample_id] = trajectory
        return trajectory

    def get(self, sample_id: str) -> PartialTrajectory:
        return self._trajectories[sample_id]

    def resume(
        self,
        sample_id: str,
        *,
        emitted_prefix: tuple[int, ...],
        new_tokens: tuple[int, ...],
        model_version: int,
        complete: bool = False,
    ) -> PartialTrajectory:
        current = self.get(sample_id)
        if current.complete:
            raise RuntimeError("completed trajectory cannot resume")
        if emitted_prefix != current.token_ids:
            raise ValueError("resume prefix does not match emitted trajectory")
        minimum = model_version if current.min_model_version is None else min(current.min_model_version, model_version)
        maximum = model_version if current.max_model_version is None else max(current.max_model_version, model_version)
        updated = replace(
            current,
            token_ids=current.token_ids + new_tokens,
            complete=complete,
            min_model_version=minimum,
            max_model_version=maximum,
        )
        self._trajectories[sample_id] = updated
        return updated


def group_is_complete(trajectories: list[PartialTrajectory]) -> bool:
    return bool(trajectories) and all(trajectory.complete for trajectory in trajectories)
