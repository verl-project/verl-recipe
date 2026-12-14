import pytest

from bidirl.scheduler import (
    AdmissionPolicy,
    BorrowDirection,
    BorrowingCost,
    SchedulerMode,
    SchedulerObservation,
    should_borrow,
)


def observation(**overrides):
    values = {
        "direction": BorrowDirection.TRAIN_TO_ROLLOUT,
        "resources": ("trainer_0",),
        "primary_seconds": 10.0,
        "joint_seconds": 6.0,
        "cost": BorrowingCost(switch_in=1.0, synchronize=1.0, switch_out=1.0),
    }
    values.update(overrides)
    return SchedulerObservation(**values)


def test_admission_requires_benefit_strictly_above_total_cost():
    cost = BorrowingCost(switch_in=2.0, switch_out=1.0)
    assert not should_borrow(primary_seconds=10.0, joint_seconds=7.0, cost=cost)
    assert should_borrow(primary_seconds=10.1, joint_seconds=7.0, cost=cost)


def test_memory_gate_precedes_model_benefit():
    decision = AdmissionPolicy(SchedulerMode.MODEL_BASED).decide(
        observation(memory_required_gib=20.0, memory_free_gib=19.9)
    )
    assert decision is None


def test_model_policy_falls_back_to_rates_when_confidence_is_low():
    decision = AdmissionPolicy(SchedulerMode.MODEL_BASED).decide(
        observation(
            model_confidence=0.1,
            rate_primary_seconds=12.0,
            rate_joint_seconds=6.0,
        )
    )
    assert decision is not None
    assert decision.used_fallback
    assert decision.predicted_gain_s == 3.0


def test_greedy_requires_primary_role_to_be_idle():
    policy = AdmissionPolicy(SchedulerMode.GREEDY)
    assert policy.decide(observation(primary_idle=False)) is None
    assert policy.decide(observation(primary_idle=True)) is not None


@pytest.mark.parametrize(
    ("gen_s", "actor_s", "gain_s", "expected"),
    [(3, 79, 30, True), (50, 23, 9, False), (50, 5, 2, False)],
)
def test_busy_rollout_headroom_requires_a_profitable_training_bound_window(gen_s, actor_s, gain_s, expected):
    from bidirl.scheduler.admission import evaluate_rollout_headroom

    for _ in range(3):
        decision = evaluate_rollout_headroom(
            queue_size=0,
            queue_floor=32,
            rollout_idle=False,
            required_samples=32,
            rollout_rate=32 / gen_s,
            primary_seconds=actor_s,
            training_gain_s=gain_s,
        )
        assert decision.estimated_stall_s == pytest.approx(gen_s)
        assert decision.allowed is expected
        assert decision.bypassed is expected
