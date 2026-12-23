"""Four-arm throughput ablation definitions and file-logger summarization."""

import argparse
import json
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class AblationArm:
    name: str
    module: str
    overrides: tuple[str, ...]


ABLATION_ARMS = (
    AblationArm(
        "fully_async_default",
        "verl.experimental.fully_async_policy.fully_async_main",
        ("async_training.use_trainer_do_validate=false",),
    ),
    AblationArm(
        "rollout_on_trainer",
        "bidirl.main",
        (
            "bidirl.directions.rollout_on_trainer=true",
            "bidirl.directions.trainer_on_rollout=false",
            "async_training.use_trainer_do_validate=true",
        ),
    ),
    AblationArm(
        "trainer_on_rollout",
        "bidirl.main",
        (
            "bidirl.directions.rollout_on_trainer=false",
            "bidirl.directions.trainer_on_rollout=true",
            "async_training.use_trainer_do_validate=false",
        ),
    ),
    AblationArm(
        "bidirl_full",
        "bidirl.main",
        (
            "bidirl.directions.rollout_on_trainer=true",
            "bidirl.directions.trainer_on_rollout=true",
            "async_training.use_trainer_do_validate=true",
        ),
    ),
)


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_NUMBER = re.compile(r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")


def _console_record(line: str) -> dict:
    """Extract numeric LocalLogger fields from one Ray-prefixed console line."""
    clean_line = _ANSI_ESCAPE.sub("", line)
    if "step:" not in clean_line:
        return {}
    record = {}
    for field in clean_line.split(" - ")[1:]:
        key, separator, value = field.partition(":")
        if not separator:
            continue
        match = _NUMBER.match(value)
        if match:
            record[key.strip()] = float(match.group(1))
    return record


def _step_records(path: Path) -> list[dict]:
    records = []
    for line in path.read_text().splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            data = _console_record(line)
        else:
            data = payload.get("data", {})
        if "timing_s/step" in data and "response_length/mean" in data:
            records.append(data)
    return records


def summarize_run(path: Path, *, required_samples: int, warmup_steps: int, measured_steps: int) -> dict:
    records = _step_records(path)
    measured = records[warmup_steps : warmup_steps + measured_steps]
    if len(measured) != measured_steps:
        expected = warmup_steps + measured_steps
        raise ValueError(f"{path} contains {len(records)} complete steps, expected at least {expected}")
    elapsed = sum(float(record["timing_s/step"]) for record in measured)
    output_tokens = sum(required_samples * float(record["response_length/mean"]) for record in measured)
    samples = required_samples * measured_steps
    return {
        "path": str(path),
        "steps": measured_steps,
        "elapsed_s": elapsed,
        "samples_per_second": samples / elapsed,
        "effective_output_tokens_per_second": output_tokens / elapsed,
        "mean_step_seconds": elapsed / measured_steps,
    }


def summarize_runs(
    root: Path,
    *,
    repetitions: int,
    required_samples: int,
    responses_per_prompt: int,
    warmup_steps: int,
    measured_steps: int,
) -> dict:
    arms = {}
    for arm in ABLATION_ARMS:
        raw_runs = [
            summarize_run(
                root / f"{arm.name}_rep{repetition}.log",
                required_samples=required_samples,
                warmup_steps=warmup_steps,
                measured_steps=measured_steps,
            )
            for repetition in range(1, repetitions + 1)
        ]
        runs = []
        for run in raw_runs:
            run["prompt_groups_per_second"] = run.pop("samples_per_second")
            run["rollout_samples_per_second"] = run["prompt_groups_per_second"] * responses_per_prompt
            run["effective_output_tokens_per_second"] *= responses_per_prompt
            runs.append(run)
        arms[arm.name] = {
            "runs": runs,
            "median_prompt_groups_per_second": statistics.median(run["prompt_groups_per_second"] for run in runs),
            "median_rollout_samples_per_second": statistics.median(run["rollout_samples_per_second"] for run in runs),
            "median_effective_output_tokens_per_second": statistics.median(
                run["effective_output_tokens_per_second"] for run in runs
            ),
            "median_step_seconds": statistics.median(run["mean_step_seconds"] for run in runs),
        }
    baseline = arms["fully_async_default"]
    full = arms["bidirl_full"]
    samples_gain = full["median_rollout_samples_per_second"] / baseline["median_rollout_samples_per_second"] - 1.0
    tokens_gain = (
        full["median_effective_output_tokens_per_second"] / baseline["median_effective_output_tokens_per_second"] - 1.0
    )
    return {
        "method": "median of equal-resource repetitions after warmup",
        "required_samples_per_step": required_samples,
        "responses_per_prompt": responses_per_prompt,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "repetitions": repetitions,
        "arms": arms,
        "bidirl_full_vs_fully_async_default": {
            "samples_per_second_gain_percent": samples_gain * 100.0,
            "effective_output_tokens_per_second_gain_percent": tokens_gain * 100.0,
        },
        "commands": [asdict(arm) for arm in ABLATION_ARMS],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--required-samples", type=int, default=64)
    parser.add_argument("--responses-per-prompt", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measured-steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize_runs(
        args.root,
        repetitions=args.repetitions,
        required_samples=args.required_samples,
        responses_per_prompt=args.responses_per_prompt,
        warmup_steps=args.warmup_steps,
        measured_steps=args.measured_steps,
    )
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
