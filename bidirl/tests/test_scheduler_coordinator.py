import pytest

from bidirl.runtime import ChunkState
from bidirl.scheduler import (
    AdmissionPolicy,
    BidirectionalCoordinator,
    BorrowDirection,
    DirectionConfig,
    SchedulerMode,
    SchedulerObservation,
)


def make_observation(direction):
    return SchedulerObservation(
        direction=direction,
        resources=("device_0",),
        primary_seconds=10.0,
        joint_seconds=5.0,
        primary_idle=True,
    )


def test_direction_flags_are_independent():
    coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_rollout_on_trainer=True, allow_trainer_on_rollout=False),
        AdmissionPolicy(SchedulerMode.GREEDY),
    )
    assert coordinator.decide(make_observation(BorrowDirection.TRAIN_TO_ROLLOUT)) is not None
    assert coordinator.decide(make_observation(BorrowDirection.ROLLOUT_TO_TRAINER)) is None


def test_revocation_fences_late_completion_and_next_epoch():
    coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_trainer_on_rollout=True),
        AdmissionPolicy(SchedulerMode.GREEDY),
    )
    decision = coordinator.decide(make_observation(BorrowDirection.ROLLOUT_TO_TRAINER))
    assert decision is not None
    first = coordinator.acquire(decision)
    coordinator.activate(first)
    chunk = coordinator.register_chunk(first)
    coordinator.start(first, chunk)
    coordinator.revoke(first)
    assert not coordinator.complete(first, chunk)
    assert coordinator.state_of(chunk) is ChunkState.REJECTED
    assert coordinator.release(first)
    second = coordinator.acquire(decision)
    assert second.epoch == first.epoch + 1


def test_one_pool_cannot_have_two_auxiliary_owners():
    coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_rollout_on_trainer=True),
        AdmissionPolicy(SchedulerMode.GREEDY),
    )
    decision = coordinator.decide(make_observation(BorrowDirection.TRAIN_TO_ROLLOUT))
    assert decision is not None
    coordinator.acquire(decision)
    with pytest.raises(RuntimeError, match="active lease"):
        coordinator.acquire(decision)
