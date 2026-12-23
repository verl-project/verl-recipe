import json
from pathlib import Path

from bidirl.experiments.ablation import ABLATION_ARMS, summarize_run, summarize_runs

ROOT = Path(__file__).resolve().parents[1]


def test_ablation_uses_unmodified_v080_module_as_default_baseline():
    baseline = ABLATION_ARMS[0]
    assert baseline.name == "fully_async_default"
    assert baseline.module == "verl.experimental.fully_async_policy.fully_async_main"
    assert {arm.name for arm in ABLATION_ARMS} == {
        "fully_async_default",
        "rollout_on_trainer",
        "trainer_on_rollout",
        "bidirl_full",
    }


def test_summary_computes_full_bidirl_gain_after_warmup(tmp_path):
    rates = {
        "fully_async_default": 2.0,
        "rollout_on_trainer": 1.8,
        "trainer_on_rollout": 1.6,
        "bidirl_full": 1.0,
    }
    for arm, step_seconds in rates.items():
        path = tmp_path / f"{arm}_rep1.log"
        records = [
            {"step": step, "data": {"timing_s/step": step_seconds, "response_length/mean": 10.0}} for step in range(3)
        ]
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
    summary = summarize_runs(
        tmp_path,
        repetitions=1,
        required_samples=4,
        responses_per_prompt=2,
        warmup_steps=1,
        measured_steps=2,
    )
    gain = summary["bidirl_full_vs_fully_async_default"]
    assert gain["samples_per_second_gain_percent"] == 100.0
    assert gain["effective_output_tokens_per_second_gain_percent"] == 100.0
    assert summary["arms"]["fully_async_default"]["median_rollout_samples_per_second"] == 4.0


def test_summary_parses_console_metrics_with_ray_and_ansi_prefixes(tmp_path):
    path = tmp_path / "fully_async_default_rep1.log"
    path.write_text(
        "\x1b[36m(FullyAsyncTrainer pid=123)\x1b[0m step:1 - timing_s/step:12.5 - "
        "response_length/mean:20.0 - ignored_text:'value'\n"
        "(FullyAsyncTrainer pid=123) step:2 - timing_s/step:10 - response_length/mean:30\n"
    )

    summary = summarize_run(path, required_samples=4, warmup_steps=1, measured_steps=1)

    assert summary["elapsed_s"] == 10.0
    assert summary["samples_per_second"] == 0.4
    assert summary["effective_output_tokens_per_second"] == 12.0


def test_ablation_script_uses_console_metrics_without_shared_file_logger():
    script = (ROOT / "scripts" / "run_ablation.sh").read_text()
    assert '"trainer.logger=[console]"' in script
    assert "VERL_FILE_LOGGER_PATH" not in script
    assert "${arm}_rep${repetition}.log" in script


def test_ablation_script_can_rerun_selected_arms_without_changing_default_matrix():
    script = (ROOT / "scripts" / "run_ablation.sh").read_text()
    assert "ARMS=${ARMS:-fully_async_default,rollout_on_trainer,trainer_on_rollout,bidirl_full}" in script
    assert 'IFS="," read -r -a selected_arms <<< "${ARMS}"' in script


def test_ablation_runs_one_drain_step_for_v080_lagged_metric_flush():
    script = (ROOT / "scripts" / "run_ablation.sh").read_text()
    assert "TOTAL_STEPS=$((WARMUP_STEPS + MEASURED_STEPS + 1))" in script


def test_ablation_script_uses_only_v080_sleep_lifecycle_configuration():
    script = (ROOT / "scripts" / "run_ablation.sh").read_text()
    assert "actor_rollout_ref.rollout.free_cache_engine=true" in script
    assert "actor_rollout_ref.rollout.enable_sleep_mode" not in script


def test_ablation_uses_v080_checkpoint_registry_name_on_npu():
    script = (ROOT / "scripts" / "run_ablation.sh").read_text()
    assert "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl" in script
    assert "actor_rollout_ref.rollout.checkpoint_engine.backend=hccl" not in script


def test_ablation_bounds_vllm_context_for_ascend_memory():
    script = (ROOT / "scripts" / "run_ablation.sh").read_text()
    assert "ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-32768}" in script
    assert '"actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}"' in script


def test_ablation_exposes_reproducible_smoke_safe_runtime_controls():
    script = (ROOT / "scripts" / "run_ablation.sh").read_text()
    assert "FILTER_OVERLONG_PROMPTS=${FILTER_OVERLONG_PROMPTS:-false}" in script
    assert "PROMPT_TRUNCATION=${PROMPT_TRUNCATION:-right}" in script
    assert "ENFORCE_EAGER=${ENFORCE_EAGER:-true}" in script
    assert '"data.filter_overlong_prompts=${FILTER_OVERLONG_PROMPTS}"' in script
    assert '"data.truncation=${PROMPT_TRUNCATION}"' in script
    assert '"actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}"' in script
