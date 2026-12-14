from dataclasses import replace

import pytest

from bidirl.models.rate import OnlineBorrowProfile
from bidirl.scheduler import (
    AdmissionPolicy,
    BidirectionalCoordinator,
    BorrowDirection,
    BorrowingCost,
    DirectionConfig,
    SchedulerMode,
    SchedulerObservation,
)


def test_online_rates_ignore_short_waits_and_costs_ignore_failed_switches():
    profile = OnlineBorrowProfile()
    profile.observe_window(100, 0.049, borrowed=False, succeeded=True)
    assert profile.primary.value is None
    assert profile.rates(6, 3) == (6, 3)
    profile.observe_window(1, 0.05, borrowed=False, succeeded=True)
    profile.observe_window(10, 1, borrowed=False, succeeded=True)
    assert profile.primary.value == 17.5
    profile.observe_window(100, 1, borrowed=True, succeeded=False, costs=(100, 100, 100))
    assert profile.combined.value is None
    assert profile.costs is None
    profile.observe_window(30, 1, borrowed=True, succeeded=True, costs=(1, 2, 3))
    profile.observe_window(10, 1, borrowed=True, succeeded=True, costs=(5, 6, 7))
    assert profile.rates(6, 3) == (17.5, 7.5)
    assert profile.costs == (2, 3, 4)
    profile.observe_window(1, 1, borrowed=True, succeeded=True)
    profile.observe_window(1, 1, borrowed=True, succeeded=True)
    assert profile.rates(6, 3) == (17.5, 0.0)


@pytest.mark.parametrize("borrowed", [False, True])
def test_unproductive_windows_do_not_change_calibrated_rates(borrowed):
    profile = OnlineBorrowProfile()
    profile.observe_window(2, 8.0, borrowed=False, succeeded=True)
    profile.observe_window(2, 4.0, borrowed=True, succeeded=True)
    profile.observe_window(0, 1.0, borrowed=borrowed, succeeded=True)
    profile.observe_window(1, 0.049, borrowed=borrowed, succeeded=True)

    assert profile.rates(1.0, 1.0) == (0.25, 0.25)
    assert profile.primary.observations == profile.combined.observations == 1


@pytest.mark.parametrize("borrowed", [False, True])
def test_warmup_windows_leave_rates_and_switching_costs_unmeasured(borrowed):
    profile = OnlineBorrowProfile()
    skipped = profile.observe_window(100, 95, borrowed=borrowed, succeeded=True, costs=(20, 30, 40), warmup=True)
    assert skipped
    assert profile.primary.observations == profile.combined.observations == 0
    assert profile.rates(6, 3) == (6, 3)
    assert profile.costs is None

    profile.observe_window(100, 50, borrowed=False, succeeded=True)
    profile.observe_window(100, 25, borrowed=True, succeeded=True, costs=(1, 2, 3))
    assert profile.rates(6, 3) == (2, 2)
    assert profile.costs == (1, 2, 3)


@pytest.mark.parametrize("direction", list(BorrowDirection))
def test_online_admission_starts_steady_state_with_primary_then_combined(direction):
    coordinator = BidirectionalCoordinator(DirectionConfig(True, True), AdmissionPolicy(SchedulerMode.RATE_BASED))
    cold = SchedulerObservation(
        direction=direction,
        resources=("replica",),
        primary_seconds=5,
        joint_seconds=5,
        cost=BorrowingCost(switch_in=2),
        measured_rates=(False, False),
        probe_interval=4,
    )
    warmup = replace(cold, profiler_warmup=True)
    assert coordinator.evaluate(warmup).reason == "warmup_auxiliary_probe"
    assert coordinator.evaluate(warmup).reason == "auxiliary_probe_cooldown"
    assert coordinator.evaluate(cold).reason == "collect_primary_baseline"
    primary_only = replace(cold, measured_rates=(True, False))
    assert coordinator.evaluate(primary_only).reason == "initial_auxiliary_probe"
    assert coordinator.evaluate(primary_only).reason == "auxiliary_probe_cooldown"
    measured = replace(cold, measured_rates=(True, True), primary_seconds=12)
    assert coordinator.evaluate(measured).reason == "rate_gain"


@pytest.mark.parametrize(
    ("bad_seconds", "bad_cost", "rejection", "probes_to_recover"),
    [(95, 1, "no_auxiliary_gain", 2), (25, 50, "switching_cost_exceeds_gain", 3)],
)
@pytest.mark.parametrize("recover", [True, False])
def test_early_reprobes_continue_until_measured_losses_are_confirmed(
    bad_seconds, bad_cost, rejection, probes_to_recover, recover
):
    coordinator = BidirectionalCoordinator(DirectionConfig(True, True), AdmissionPolicy(SchedulerMode.RATE_BASED))
    profile = OnlineBorrowProfile()
    profile.observe_window(100, 50, borrowed=False, succeeded=True)

    def evaluate():
        primary, auxiliary = profile.rates(1, 1)
        return coordinator.evaluate(
            SchedulerObservation(
                direction=BorrowDirection.TRAIN_TO_ROLLOUT,
                resources=("replica",),
                primary_seconds=100 / primary,
                joint_seconds=100 / (primary + auxiliary),
                cost=BorrowingCost(*(profile.costs or (1, 0, 0))),
                measured_rates=(True, profile.combined.value is not None),
                unprofitable_observations=profile.unprofitable_observations,
                zero_gain_probe_interval=4,
                probe_interval=20,
            )
        )

    assert evaluate().reason == "initial_auxiliary_probe"
    profile.observe_window(100, bad_seconds, borrowed=True, succeeded=True, costs=(bad_cost, 0, 0))
    for _ in range(probes_to_recover if recover else 2):
        for _ in range(3):
            assert evaluate().reason == rejection
        assert evaluate().reason == "periodic_auxiliary_probe"
        seconds, cost = (25, 1) if recover else (bad_seconds, bad_cost)
        profile.observe_window(100, seconds, borrowed=True, succeeded=True, costs=(cost, 0, 0))

    if recover:
        assert evaluate().reason == "rate_gain"
    else:
        for _ in range(19):
            assert evaluate().reason == rejection
        assert evaluate().reason == "periodic_auxiliary_probe"


def test_online_probe_respects_hard_gates_and_static_mode_uses_priors():
    coordinator = BidirectionalCoordinator(DirectionConfig(True, True), AdmissionPolicy(SchedulerMode.RATE_BASED))
    observation = SchedulerObservation(
        direction=BorrowDirection.ROLLOUT_TO_TRAINER,
        resources=("replica",),
        primary_seconds=8,
        joint_seconds=4,
        cost=BorrowingCost(switch_in=7),
    )
    assert coordinator.evaluate(observation).reason == "switching_cost_exceeds_gain"
    online = replace(observation, measured_rates=(False, False))
    blocked = coordinator.evaluate(replace(online, block_reason="rollout_queue_headroom"))
    assert blocked.decision is None
    assert blocked.reason == "rollout_queue_headroom"
    assert coordinator.evaluate(online).reason == "collect_primary_baseline"
    assert coordinator.evaluate(replace(online, measured_rates=(True, False))).reason == "initial_auxiliary_probe"
    assert coordinator.evaluate(replace(observation, primary_seconds=15)).reason == "rate_gain"
