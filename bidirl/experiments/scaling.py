"""Selected-arm statistics for one- and two-node BiDiRL scaling runs."""

import argparse
import json
import math
import statistics
from pathlib import Path

from .ablation import _step_records

SCALING_ARMS = {
    "fully_async_default": "verl.experimental.fully_async_policy.fully_async_main",
    "native_reference_cache_resident": "verl.experimental.fully_async_policy.fully_async_main",
    "native_v080_cache_reclaim": "verl.experimental.fully_async_policy.fully_async_main",
    "bidirl_wrapper_off": "bidirl.main",
    "bidirl_full": "bidirl.main",
    "rollout_on_trainer": "bidirl.main",
    "trainer_on_rollout": "bidirl.main",
}


def percentile(values: list[float], quantile: float) -> float:
    """Return a linearly interpolated quantile for a non-empty sample."""

    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _summarize_run(
    path: Path,
    *,
    required_samples: int,
    responses_per_prompt: int,
    warmup_steps: int,
    measured_steps: int,
) -> dict:
    records = _step_records(path)
    measured = records[warmup_steps : warmup_steps + measured_steps]
    if len(measured) != measured_steps:
        expected = warmup_steps + measured_steps
        raise ValueError(f"{path} contains {len(records)} complete steps, expected at least {expected}")

    step_seconds = [float(record["timing_s/step"]) for record in measured]
    if any(value <= 0 for value in step_seconds):
        raise ValueError(f"{path} contains a non-positive step time")

    elapsed = sum(step_seconds)
    prompt_groups = required_samples * measured_steps
    trajectories = prompt_groups * responses_per_prompt
    output_tokens = sum(
        required_samples * responses_per_prompt * float(record["response_length/mean"]) for record in measured
    )
    mean_step = statistics.mean(step_seconds)
    deviation = statistics.pstdev(step_seconds)
    return {
        "path": str(path),
        "measured_steps": measured_steps,
        "elapsed_s": elapsed,
        "mean_step_seconds": mean_step,
        "median_step_seconds": statistics.median(step_seconds),
        "p95_step_seconds": percentile(step_seconds, 0.95),
        "step_seconds_stddev": deviation,
        "step_seconds_cv": deviation / mean_step,
        "prompt_groups_per_second": prompt_groups / elapsed,
        "rollout_samples_per_second": trajectories / elapsed,
        "effective_output_tokens_per_second": output_tokens / elapsed,
    }


def _summarize_arm(runs: list[dict]) -> dict:
    return {
        "runs": runs,
        "mean_step_seconds": statistics.mean(run["mean_step_seconds"] for run in runs),
        "median_step_seconds": statistics.median(run["median_step_seconds"] for run in runs),
        "p95_step_seconds": statistics.mean(run["p95_step_seconds"] for run in runs),
        "median_step_seconds_cv": statistics.median(run["step_seconds_cv"] for run in runs),
        "median_prompt_groups_per_second": statistics.median(run["prompt_groups_per_second"] for run in runs),
        "median_rollout_samples_per_second": statistics.median(run["rollout_samples_per_second"] for run in runs),
        "median_effective_output_tokens_per_second": statistics.median(
            run["effective_output_tokens_per_second"] for run in runs
        ),
    }


def _gain_percent(candidate: float, baseline: float) -> float:
    if baseline <= 0:
        raise ValueError("baseline throughput must be positive")
    return (candidate / baseline - 1.0) * 100.0


def _arm_exit_status(root: Path, arm: str, repetitions: int) -> tuple[str, str | None]:
    skip_path = root / f"{arm}.skip"
    if skip_path.exists():
        return "skipped", skip_path.read_text().strip() or "arm was skipped"

    exit_paths = [root / f"{arm}_rep{repetition}.exit" for repetition in range(1, repetitions + 1)]
    present = [path.exists() for path in exit_paths]
    if any(present) and not all(present):
        return "incomplete", "some repetitions have no exit marker"
    if not any(present):
        return "pending", None

    exit_codes = []
    for path in exit_paths:
        try:
            exit_codes.append(int(path.read_text().strip()))
        except ValueError:
            return "incomplete", f"{path.name} is not an integer exit code"
    if any(code != 0 for code in exit_codes):
        return "failed", f"worker exits: {exit_codes}"
    return "pending", None


def _summarize_arm_status(
    root: Path,
    *,
    arm: str,
    repetitions: int,
    required_samples: int,
    responses_per_prompt: int,
    warmup_steps: int,
    measured_steps: int,
) -> dict:
    status, reason = _arm_exit_status(root, arm, repetitions)
    if status != "pending":
        return {"status": status, "reason": reason}
    try:
        runs = [
            _summarize_run(
                root / f"{arm}_rep{repetition}.log",
                required_samples=required_samples,
                responses_per_prompt=responses_per_prompt,
                warmup_steps=warmup_steps,
                measured_steps=measured_steps,
            )
            for repetition in range(1, repetitions + 1)
        ]
    except (OSError, ValueError) as error:
        return {"status": "incomplete", "reason": str(error)}
    return {"status": "complete", **_summarize_arm(runs)}


def summarize_scaling_arms(
    root: Path,
    *,
    arms: tuple[str, ...],
    baseline: str | None,
    topology: str,
    repetitions: int,
    required_samples: int,
    responses_per_prompt: int,
    warmup_steps: int,
    measured_steps: int,
) -> dict:
    """Summarize selected arms and explicitly report incomplete or failed ones."""

    if topology not in {"single_node", "two_node"}:
        raise ValueError(f"unsupported topology: {topology}")
    if not arms:
        raise ValueError("at least one arm is required")
    if len(set(arms)) != len(arms):
        raise ValueError("arms must not contain duplicates")
    if baseline is not None and baseline not in arms:
        raise ValueError("baseline must be one of the selected arms")
    if repetitions <= 0 or required_samples <= 0 or responses_per_prompt <= 0 or measured_steps <= 0:
        raise ValueError("repetitions, samples, responses, and measured steps must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup steps must be non-negative")

    summaries = {
        arm: _summarize_arm_status(
            root,
            arm=arm,
            repetitions=repetitions,
            required_samples=required_samples,
            responses_per_prompt=responses_per_prompt,
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
        )
        for arm in arms
    }
    relative_to_baseline = {}
    if baseline is not None and summaries[baseline]["status"] == "complete":
        baseline_summary = summaries[baseline]
        for arm, summary in summaries.items():
            if arm == baseline or summary["status"] != "complete":
                continue
            relative_to_baseline[arm] = {
                "prompt_groups_per_second_gain_percent": _gain_percent(
                    summary["median_prompt_groups_per_second"],
                    baseline_summary["median_prompt_groups_per_second"],
                ),
                "rollout_samples_per_second_gain_percent": _gain_percent(
                    summary["median_rollout_samples_per_second"],
                    baseline_summary["median_rollout_samples_per_second"],
                ),
                "effective_output_tokens_per_second_gain_percent": _gain_percent(
                    summary["median_effective_output_tokens_per_second"],
                    baseline_summary["median_effective_output_tokens_per_second"],
                ),
            }
    return {
        "topology": topology,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "required_samples_per_step": required_samples,
        "responses_per_prompt": responses_per_prompt,
        "repetitions": repetitions,
        "baseline": baseline,
        "arms": summaries,
        "relative_to_baseline": relative_to_baseline,
    }


def summarize_scaling_pair(
    root: Path,
    *,
    topology: str,
    repetitions: int,
    required_samples: int,
    responses_per_prompt: int,
    warmup_steps: int,
    measured_steps: int,
) -> dict:
    """Summarize an existing Fully Async versus full BiDiRL pair."""

    summary = summarize_scaling_arms(
        root,
        arms=("fully_async_default", "bidirl_full"),
        baseline="fully_async_default",
        topology=topology,
        repetitions=repetitions,
        required_samples=required_samples,
        responses_per_prompt=responses_per_prompt,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
    )
    for arm in ("fully_async_default", "bidirl_full"):
        arm_summary = summary["arms"][arm]
        if arm_summary["status"] != "complete":
            raise ValueError(arm_summary["reason"])
    summary["full_vs_default"] = summary["relative_to_baseline"]["bidirl_full"]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--topology", choices=("single_node", "two_node"), required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--required-samples", type=int, default=16)
    parser.add_argument("--responses-per-prompt", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measured-steps", type=int, default=12)
    parser.add_argument("--arms", required=True, help="comma-separated selected arm names")
    parser.add_argument("--baseline", help="selected complete arm used for relative throughput")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arms = tuple(arm for arm in args.arms.split(",") if arm)
    summary = summarize_scaling_arms(
        args.root,
        arms=arms,
        baseline=args.baseline,
        topology=args.topology,
        repetitions=args.repetitions,
        required_samples=args.required_samples,
        responses_per_prompt=args.responses_per_prompt,
        warmup_steps=args.warmup_steps,
        measured_steps=args.measured_steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
