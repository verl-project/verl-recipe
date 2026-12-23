import json

import pytest

from bidirl.experiments.scaling import percentile, summarize_scaling_arms, summarize_scaling_pair


def _write_console_log(path, step_seconds):
    records = [
        {
            "step": step,
            "data": {
                "timing_s/step": seconds,
                "response_length/mean": 20.0,
            },
        }
        for step, seconds in enumerate(step_seconds)
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_percentile_interpolates_deterministically():
    assert percentile([90.0, 100.0, 110.0], 0.95) == 109.0


def test_summarize_scaling_pair_reports_distribution_and_gain(tmp_path):
    _write_console_log(tmp_path / "fully_async_default_rep1.log", [100.0, 90.0, 110.0, 100.0])
    _write_console_log(tmp_path / "bidirl_full_rep1.log", [100.0, 75.0, 75.0, 75.0])

    summary = summarize_scaling_pair(
        tmp_path,
        topology="single_node",
        repetitions=1,
        required_samples=16,
        responses_per_prompt=2,
        warmup_steps=1,
        measured_steps=3,
    )

    assert summary["topology"] == "single_node"
    baseline = summary["arms"]["fully_async_default"]
    assert baseline["mean_step_seconds"] == 100.0
    assert baseline["p95_step_seconds"] == 109.0
    assert baseline["runs"][0]["step_seconds_cv"] == pytest.approx(0.081649658)
    assert summary["full_vs_default"]["rollout_samples_per_second_gain_percent"] == pytest.approx(33.333333)
    assert summary["full_vs_default"]["effective_output_tokens_per_second_gain_percent"] == pytest.approx(33.333333)


def test_summarize_scaling_pair_rejects_incomplete_measured_window(tmp_path):
    _write_console_log(tmp_path / "fully_async_default_rep1.log", [100.0, 90.0])
    _write_console_log(tmp_path / "bidirl_full_rep1.log", [100.0, 75.0])

    with pytest.raises(ValueError, match="expected at least 4"):
        summarize_scaling_pair(
            tmp_path,
            topology="two_node",
            repetitions=1,
            required_samples=16,
            responses_per_prompt=2,
            warmup_steps=1,
            measured_steps=3,
        )


def test_summarize_scaling_pair_rejects_non_positive_step_time(tmp_path):
    _write_console_log(tmp_path / "fully_async_default_rep1.log", [100.0, 0.0])
    _write_console_log(tmp_path / "bidirl_full_rep1.log", [100.0, 75.0])

    with pytest.raises(ValueError, match="non-positive"):
        summarize_scaling_pair(
            tmp_path,
            topology="two_node",
            repetitions=1,
            required_samples=16,
            responses_per_prompt=2,
            warmup_steps=1,
            measured_steps=1,
        )


def test_summarize_scaling_arms_reports_failed_and_complete_arm_statuses(tmp_path):
    _write_console_log(tmp_path / "native_v080_cache_reclaim_rep1.log", [100.0, 90.0, 110.0, 100.0])
    _write_console_log(tmp_path / "bidirl_wrapper_off_rep1.log", [100.0, 80.0, 80.0, 80.0])
    (tmp_path / "native_v080_cache_reclaim_rep1.exit").write_text("0\n")
    (tmp_path / "bidirl_wrapper_off_rep1.exit").write_text("0\n")
    (tmp_path / "trainer_on_rollout_rep1.exit").write_text("1\n")

    summary = summarize_scaling_arms(
        tmp_path,
        arms=("native_v080_cache_reclaim", "bidirl_wrapper_off", "trainer_on_rollout"),
        baseline="native_v080_cache_reclaim",
        topology="two_node",
        repetitions=1,
        required_samples=30,
        responses_per_prompt=8,
        warmup_steps=1,
        measured_steps=3,
    )

    assert summary["arms"]["trainer_on_rollout"]["status"] == "failed"
    assert summary["arms"]["bidirl_wrapper_off"]["status"] == "complete"
    assert "bidirl_wrapper_off" in summary["relative_to_baseline"]
