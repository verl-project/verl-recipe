#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare Dynamo vs Native verl CI logs for correctness and <=10% step-time overhead."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_STEP_RE = re.compile(r"(?:^|\)\s+)step:(\d+)\s+-\s+(.*)$")
_KV_RE = re.compile(
    r"([A-Za-z0-9_./-]+):(?:np\.(?:float|int)\d*\()?([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf)\)?",
    re.I,
)


@dataclass
class RunMetrics:
    label: str
    log_path: str
    steps: dict[int, dict[str, float]] = field(default_factory=dict)
    val_metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class PairComparison:
    engine: str
    mode: str
    passed: bool
    native_steady_step_s: float
    dynamo_steady_step_s: float
    rel_overhead: float
    native_update_weights_s: float | None
    dynamo_update_weights_s: float | None
    native_val_score: float | None
    dynamo_val_score: float | None
    native_pearson_last: float | None
    dynamo_pearson_last: float | None
    errors: list[str] = field(default_factory=list)


def parse_log(label: str, path: Path) -> RunMetrics:
    run = RunMetrics(label=label, log_path=str(path))
    if not path.exists():
        return run
    for raw_line in path.read_text(errors="replace").splitlines():
        line = _ANSI_RE.sub("", raw_line).strip()
        m = _STEP_RE.search(line)
        if not m:
            continue
        step = int(m.group(1))
        kvs: dict[str, float] = {}
        for k, v in _KV_RE.findall(m.group(2)):
            try:
                kvs[k] = float(v)
            except ValueError:
                continue
        if step == 0 or any(k.startswith("val-core/") for k in kvs) and "timing_s/step" not in kvs:
            for k, v in kvs.items():
                if k.startswith(("val-core/", "val-aux/")):
                    run.val_metrics[k] = v
        if "timing_s/step" in kvs:
            run.steps[step] = kvs
        else:
            for k, v in kvs.items():
                if k.startswith(("val-core/", "val-aux/")):
                    run.val_metrics[k] = v
    # Fallback: parse 'Initial validation metrics: {...}' dict if printed by trainer
    for raw_line in path.read_text(errors="replace").splitlines():
        clean = _ANSI_RE.sub("", raw_line)
        if "Initial validation metrics:" in clean and not run.val_metrics:
            for k, v in _KV_RE.findall(clean):
                if k.startswith(("val-core/", "val-aux/")):
                    try:
                        run.val_metrics[k] = float(v)
                    except ValueError:
                        pass
    return run


def _extract_val_score(val_metrics: dict[str, float]) -> float | None:
    for k, v in sorted(val_metrics.items()):
        if k.startswith("val-core/") and k.endswith(("/acc/mean@1", "/reward/mean@1")):
            return v
    for k, v in sorted(val_metrics.items()):
        if k.startswith("val-core/"):
            return v
    return None


def _validate_run(
    run: RunMetrics,
    *,
    expected_steps: int,
    min_pearson: float,
) -> list[str]:
    errs: list[str] = []
    if not run.steps:
        return [f"{run.label}: no training step lines found in {run.log_path}"]
    if len(run.steps) < expected_steps:
        errs.append(f"{run.label}: completed {len(run.steps)}/{expected_steps} steps")

    critical_prefixes = ("actor/pg_loss", "actor/grad_norm", "critic/score/mean", "timing_s/step")
    for step_idx, metrics in sorted(run.steps.items()):
        for key in critical_prefixes:
            if key in metrics and not math.isfinite(metrics[key]):
                errs.append(f"{run.label}: non-finite {key}={metrics[key]} at step {step_idx}")
        if metrics.get("timing_s/step", 0.0) <= 0.0:
            errs.append(f"{run.label}: invalid timing_s/step at step {step_idx}")

    pearsons = [
        m["training/rollout_actor_probs_pearson_corr"]
        for _, m in sorted(run.steps.items())
        if "training/rollout_actor_probs_pearson_corr" in m
    ]
    if pearsons:
        last_p = pearsons[-1]
        if not math.isfinite(last_p) or last_p < min_pearson:
            errs.append(f"{run.label}: rollout/actor logprob pearson {last_p:.4f} < {min_pearson:.4f}")
    return errs


def compare_pair(
    engine: str,
    mode: str,
    native_log: Path,
    dynamo_log: Path,
    *,
    expected_steps: int = 6,
    warmup_steps: int = 2,
    max_overhead: float = 0.10,
    val_tol: float = 0.10,
) -> PairComparison:
    native = parse_log(f"{engine}-native-{mode}", native_log)
    dynamo = parse_log(f"{engine}-dynamo-{mode}", dynamo_log)

    min_pearson = 0.98 if mode == "colocate_sync" else 0.85
    errors = _validate_run(native, expected_steps=expected_steps, min_pearson=min_pearson)
    errors += _validate_run(dynamo, expected_steps=expected_steps, min_pearson=min_pearson)

    def steady_values(run: RunMetrics, key: str) -> list[float]:
        ordered = [m[key] for s, m in sorted(run.steps.items()) if s > warmup_steps and key in m]
        if not ordered:
            ordered = [m[key] for _, m in sorted(run.steps.items()) if key in m]
        return ordered

    nat_steps = steady_values(native, "timing_s/step")
    dyn_steps = steady_values(dynamo, "timing_s/step")
    nat_mean = statistics.median(nat_steps) if nat_steps else float("nan")
    dyn_mean = statistics.median(dyn_steps) if dyn_steps else float("nan")

    if math.isfinite(nat_mean) and nat_mean > 0 and math.isfinite(dyn_mean):
        rel_overhead = (dyn_mean - nat_mean) / nat_mean
        if rel_overhead > max_overhead:
            errors.append(
                f"{engine}/{mode}: steady-state step overhead {rel_overhead * 100:+.2f}% "
                f"exceeds +{max_overhead * 100:.1f}% limit "
                f"(dynamo={dyn_mean:.3f}s vs native={nat_mean:.3f}s)"
            )
    else:
        rel_overhead = float("nan")
        errors.append(f"{engine}/{mode}: missing steady-state timing_s/step")

    nat_uw = steady_values(native, "timing_s/update_weights")
    dyn_uw = steady_values(dynamo, "timing_s/update_weights")
    nat_val = _extract_val_score(native.val_metrics)
    dyn_val = _extract_val_score(dynamo.val_metrics)
    if nat_val is not None and dyn_val is not None and abs(dyn_val - nat_val) > val_tol:
        errors.append(
            f"{engine}/{mode}: initial greedy val score mismatch "
            f"(dynamo={dyn_val:.4f} vs native={nat_val:.4f}, tol={val_tol:.4f})"
        )

    def last_metric(run: RunMetrics, key: str) -> float | None:
        vals = [m[key] for _, m in sorted(run.steps.items()) if key in m]
        return vals[-1] if vals else None

    return PairComparison(
        engine=engine,
        mode=mode,
        passed=len(errors) == 0,
        native_steady_step_s=nat_mean,
        dynamo_steady_step_s=dyn_mean,
        rel_overhead=rel_overhead,
        native_update_weights_s=statistics.mean(nat_uw) if nat_uw else None,
        dynamo_update_weights_s=statistics.mean(dyn_uw) if dyn_uw else None,
        native_val_score=nat_val,
        dynamo_val_score=dyn_val,
        native_pearson_last=last_metric(native, "training/rollout_actor_probs_pearson_corr"),
        dynamo_pearson_last=last_metric(dynamo, "training/rollout_actor_probs_pearson_corr"),
        errors=errors,
    )


def format_markdown(results: list[PairComparison], max_overhead: float) -> str:
    lines = [
        (
            "| Engine | Mode | Native Step (s) | Dynamo Step (s) | Overhead | "
            "Native Refit (s) | Dynamo Refit (s) | Val (Nat/Dyn) | Pearson (Nat/Dyn) | Status |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for r in results:
        ov = f"{r.rel_overhead * 100:+.2f}%" if math.isfinite(r.rel_overhead) else "N/A"
        nuw = f"{r.native_update_weights_s:.3f}" if r.native_update_weights_s is not None else "-"
        duw = f"{r.dynamo_update_weights_s:.3f}" if r.dynamo_update_weights_s is not None else "-"
        val_s = (
            f"{r.native_val_score:.3f} / {r.dynamo_val_score:.3f}"
            if r.native_val_score is not None and r.dynamo_val_score is not None
            else "-"
        )
        p_s = (
            f"{r.native_pearson_last:.4f} / {r.dynamo_pearson_last:.4f}"
            if r.native_pearson_last is not None and r.dynamo_pearson_last is not None
            else "-"
        )
        st = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{r.engine}` | `{r.mode}` | {r.native_steady_step_s:.3f} | {r.dynamo_steady_step_s:.3f} "
            f"| {ov} (<=+{max_overhead * 100:.0f}%) | {nuw} | {duw} | {val_s} | {p_s} | **{st}** |"
        )
    all_err = [e for r in results for e in r.errors]
    if all_err:
        lines.append("")
        lines.append("### Failures")
        for e in all_err:
            lines.append(f"- {e}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--engines", nargs="+", default=["vllm"])
    parser.add_argument("--modes", nargs="+", default=["colocate_sync", "colocate_async", "fully_async"])
    parser.add_argument("--expected-steps", type=int, default=6)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--max-overhead", type=float, default=0.10)
    parser.add_argument("--val-tol", type=float, default=0.10)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    results: list[PairComparison] = []
    for engine in args.engines:
        for mode in args.modes:
            nat_log = args.log_dir / f"{engine}_native_{mode}.log"
            dyn_log = args.log_dir / f"{engine}_dynamo_{mode}.log"
            results.append(
                compare_pair(
                    engine,
                    mode,
                    nat_log,
                    dyn_log,
                    expected_steps=args.expected_steps,
                    warmup_steps=args.warmup_steps,
                    max_overhead=args.max_overhead,
                    val_tol=args.val_tol,
                )
            )

    md = format_markdown(results, args.max_overhead)
    print(md)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps([asdict(r) for r in results], indent=2))
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md)

    if not all(r.passed for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
