import pytest

from fully_async_policy.group_filter import accepts_pass_rate


@pytest.mark.parametrize("correct", range(9))
def test_eight_responses(correct):
    scores = [1] * correct + [0] * (8 - correct)
    assert accepts_pass_rate(scores, 8, 0.2, 0.8) == (2 <= correct <= 6)


@pytest.mark.parametrize("scores", [None, [1], [0, 0.5], [1, float("nan")], [[0], [1]]])
def test_invalid_group(scores):
    with pytest.raises(ValueError, match="binary acc"):
        accepts_pass_rate(scores, 2, 0.2, 0.8)


def test_inclusive_bounds():
    assert accepts_pass_rate([1, 0, 0, 0, 0], 5, 0.2, 0.8)
    assert accepts_pass_rate([1, 1, 1, 1, 0], 5, 0.2, 0.8)


@pytest.mark.parametrize(
    "values,expected",
    [
        ([0.49] * 4 + [0.51] * 4, False),
        ([0.1] * 4 + [0.4] * 4, True),
        ([0.1, 0.3], True),
        ([0.1, 0.29999], False),
        ([0.8] * 4, False),
    ],
)
def test_normalized_range_decision(values, expected):
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range

    config = NormalizedRewardRangeConfig(lower_bound=0, upper_bound=1)
    assert accepts_normalized_range(values, len(values), config) == expected


@pytest.mark.parametrize("bounds", [(1, 1), (2, 1), (0, float("inf")), (float("nan"), 1), (True, 1)])
def test_invalid_normalization_bounds(bounds):
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig

    with pytest.raises(ValueError):
        NormalizedRewardRangeConfig(lower_bound=bounds[0], upper_bound=bounds[1])


@pytest.mark.parametrize("values", [[-0.1, 0.5], [0, 1.1], [float("nan"), 0.2], [0, float("inf")], [[0], [1]], []])
def test_invalid_continuous_rewards(values):
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range

    with pytest.raises(ValueError):
        accepts_normalized_range(values, len(values), NormalizedRewardRangeConfig(0, 1))


def test_known_reward_bounds_and_float32_boundary():
    import numpy as np

    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range

    assert accepts_normalized_range([-2, -1], 2, NormalizedRewardRangeConfig(-2, 3))
    assert accepts_normalized_range(np.array([0.1, 0.3], dtype=np.float32), 2, NormalizedRewardRangeConfig(0, 1))


@pytest.mark.parametrize("threshold", [-0.1, 1.1, True, float("nan"), float("inf")])
def test_invalid_range_threshold(threshold):
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig

    with pytest.raises(ValueError):
        NormalizedRewardRangeConfig(0, 1, min_range=threshold)


@pytest.mark.parametrize(
    "values,threshold,expected",
    [
        ([0.5, 0.5], 0, True),
        ([0, 1], 1, True),
        ([0, 0.99], 1, False),
        ([0, 0.2 - 0.5e-7], 0.2, True),
        ([0, 0.2 - 2e-7], 0.2, False),
    ],
)
def test_range_tolerance_and_threshold_endpoints(values, threshold, expected):
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range

    assert accepts_normalized_range(values, 2, NormalizedRewardRangeConfig(0, 1, threshold)) == expected


@pytest.mark.parametrize("rewards,expected", [([0.84, 0.85], [0, 1]), ([0.85, 0.86], [1, 1]), ([0, 1], [0, 1])])
def test_normalized_threshold_is_inclusive(rewards, expected):
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig, normalized_success_labels

    config = NormalizedRewardThresholdConfig(0, 1, 0.85)
    assert normalized_success_labels(rewards, len(rewards), config).tolist() == expected


@pytest.mark.parametrize("threshold", [-0.1, 1.1, True, float("nan")])
def test_invalid_normalized_success_threshold(threshold):
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig

    with pytest.raises(ValueError):
        NormalizedRewardThresholdConfig(0, 1, threshold)


@pytest.mark.parametrize(
    "lower,upper,threshold,values,expected",
    [
        (-2, 3, 0.85, [2.25, 2.24], [1, 0]),
        (0, 1, 0, [0, 0.1], [1, 1]),
        (0, 1, 1, [0.99, 1], [0, 1]),
        (0, 1, 0.85, [0.85 - 0.5e-7, 0.85 - 2e-7], [1, 0]),
    ],
)
def test_success_labels_bounds_and_tolerance(lower, upper, threshold, values, expected):
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig, normalized_success_labels

    config = NormalizedRewardThresholdConfig(lower, upper, threshold)
    assert normalized_success_labels(values, len(values), config).tolist() == expected


@pytest.mark.parametrize("values", [[float("nan")], [float("inf")], [1.1], [-0.1]])
def test_success_labels_reject_invalid_rewards(values):
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig, normalized_success_labels

    with pytest.raises(ValueError):
        normalized_success_labels(values, 1, NormalizedRewardThresholdConfig(0, 1, 0.85))


@pytest.mark.parametrize("bounds,expected", [([False, True], "inclusive bounds"), ([0, 1], "dynamic resource")])
def test_rollouter_pass_rate_bound_types(bounds, expected):
    from types import SimpleNamespace

    from fully_async_policy.unittest.test_window_accounting import load_class

    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"__init__"})
    options = {"pass_rate_range": bounds, "use_dynamic_resource_scheduling": True}
    with pytest.raises(ValueError, match=expected):
        cls(config=SimpleNamespace(async_training=options), tokenizer=None)
