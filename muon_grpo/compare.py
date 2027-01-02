"""Summarise finished runs: one table row per (optimizer, learning rate), over seeds.

    python recipe/muon_grpo/compare.py runs/muon_grpo [--plot curves.png]

A run is a directory with ``meta.json`` and ``metrics.jsonl`` (verl's ``file`` logger), optionally ``gpu.csv``.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

VAL_KEY = "val-core/openai/gsm8k/acc/mean@1"
TRAIN_KEY = "critic/rewards/mean"
TIME_KEY = "timing_s/update_actor"


def load_run(run_dir):
    """Read one run. ``curves`` maps a metric name to ``{step: value}``; a repeated step keeps the last value."""
    meta = json.loads((run_dir / "meta.json").read_text())
    curves = defaultdict(dict)
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a run that was stopped mid-write
        for key, value in record["data"].items():
            if value is not None:  # verl's file logger writes NaN as null
                curves[key][record["step"]] = value
    peak = None
    gpu = run_dir / "gpu.csv"
    if gpu.exists():
        used = [int(parts[1]) for parts in (row.split(",") for row in gpu.read_text().splitlines()) if len(parts) > 2]
        peak = max(used, default=None)
    return {"meta": meta, "curves": curves, "peak_mib": peak, "dir": run_dir}


def summarise(run, window=20):
    """Numbers for one run. Missing metrics give ``None``, and ``complete`` says whether it reached its steps."""
    curves = run["curves"]
    train = [v for _, v in sorted(curves.get(TRAIN_KEY, {}).items())]
    val = curves.get(VAL_KEY, {})
    timing = list(curves.get(TIME_KEY, {}).values())
    last_step = max((step for series in curves.values() for step in series), default=0)
    return {
        "complete": last_step >= run["meta"]["steps"],
        "last_step": last_step,
        "final_val": val[max(val)] if val else None,
        "best_val": max((v for step, v in val.items() if step > 0), default=None),  # step 0 is untrained
        "train_reward": statistics.fmean(train[-window:]) if train else None,
        "update_seconds": statistics.median(timing) if timing else None,
        "peak_mib": run["peak_mib"],
    }


def aggregate(runs):
    """Group complete runs by (optimizer, lr). Returns ``(rows, incomplete_runs)``."""
    groups, incomplete = defaultdict(list), []
    for run in runs:
        summary = summarise(run)
        if not summary["complete"]:
            incomplete.append((run["dir"].name, summary["last_step"], run["meta"]["steps"]))
            continue
        groups[(run["meta"]["optimizer"], run["meta"]["lr"])].append(summary)
    rows = []
    for (optimizer, lr), members in sorted(groups.items()):
        row = {"optimizer": optimizer, "lr": lr, "seeds": len(members)}
        for key in ("final_val", "best_val", "train_reward", "update_seconds", "peak_mib"):
            values = [m[key] for m in members if m[key] is not None]
            row[key] = (
                (statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else None) if values else None
            )
        rows.append(row)
    return rows, incomplete


def cell(value, digits):
    if value is None:
        return "-"
    mean, spread = value
    return f"{mean:.{digits}f}" + (f" ± {spread:.{digits}f}" if spread is not None else "")


def table(rows):
    lines = [
        "| optimizer | lr | seeds | final val acc | best val acc "
        "| train reward (last 20) | actor update s | peak GPU MiB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['optimizer']} | {r['lr']:g} | {r['seeds']} | {cell(r['final_val'], 3)} | {cell(r['best_val'], 3)} "
            f"| {cell(r['train_reward'], 3)} | {cell(r['update_seconds'], 2)} | {cell(r['peak_mib'], 0)} |"
        )
    return "\n".join(lines)


def plot(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    colours = {"adamw": "tab:blue", "muon": "tab:orange"}
    for run in runs:
        meta = run["meta"]
        for axis, key in zip(axes, (TRAIN_KEY, VAL_KEY), strict=True):
            points = sorted(run["curves"].get(key, {}).items())
            if points:
                axis.plot(
                    *zip(*points, strict=True),
                    color=colours[meta["optimizer"]],
                    alpha=0.7,
                    label=f"{meta['optimizer']} lr={meta['lr']:g} seed={meta['seed']}",
                )
    axes[0].set_title("train reward")
    axes[1].set_title("GSM8K validation accuracy")
    for axis in axes:
        axis.set_xlabel("step")
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    runs = [load_run(m.parent) for m in sorted(args.root.glob("*/meta.json")) if (m.parent / "metrics.jsonl").exists()]
    rows, incomplete = aggregate(runs)
    print(table(rows))
    for name, reached, wanted in incomplete:
        print(f"left out: {name} stopped at step {reached} of {wanted}")
    if args.plot:
        plot(runs, args.plot)
        print(f"curves written to {args.plot}")


if __name__ == "__main__":
    main()
