"""JSON command-line interface for the static resource planner."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .allocator import PlannerInput, solve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text())
    planner_input = PlannerInput(
        total_devices=int(payload["total_devices"]),
        rollout_tp_options=tuple(int(value) for value in payload["rollout_tp_options"]),
        trainer_fsdp_options=tuple(int(value) for value in payload["trainer_fsdp_options"]),
        rollout_base_seconds=float(payload["rollout_base_seconds"]),
        trainer_base_seconds=float(payload["trainer_base_seconds"]),
        synchronization_seconds=float(payload.get("synchronization_seconds", 0.0)),
    )
    rows = [asdict(row) for row in solve(planner_input)]
    args.output.write_text(json.dumps({"selected": rows[0], "candidates": rows}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
