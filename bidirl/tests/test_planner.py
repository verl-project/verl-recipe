import json
import subprocess
import sys
from pathlib import Path

import pytest

from bidirl.planner import Candidate, PlannerInput, choose_partition, is_legal, solve

FIXTURES = Path(__file__).parent / "fixtures"


def test_parallelism_incompatible_partition_is_rejected():
    assert not is_legal(Candidate(rollout_devices=6, trainer_devices=10, rollout_tp=4, trainer_fsdp=8))


def test_planner_ranks_by_pipeline_bottleneck():
    candidates = [Candidate(4, 12, 4, 4), Candidate(8, 8, 4, 4)]
    selected = choose_partition(
        candidates,
        rollout_seconds=lambda candidate: {4: 12.0, 8: 8.0}[candidate.rollout_devices],
        trainer_seconds=lambda candidate: {12: 7.0, 8: 8.5}[candidate.trainer_devices],
    )
    assert selected == candidates[1]


def test_solve_is_deterministic_and_preserves_total_devices():
    planner_input = PlannerInput(8, (1, 2, 4), (1, 2, 4), 64.0, 48.0, 0.5)
    first = solve(planner_input)
    second = solve(planner_input)
    assert first == second
    assert all(row.candidate.rollout_devices + row.candidate.trainer_devices == 8 for row in first)


def test_planner_fails_when_no_legal_partition_exists():
    with pytest.raises(ValueError, match="no legal"):
        choose_partition([Candidate(3, 5, 2, 4)], lambda _: 1.0, lambda _: 1.0)


def test_cli_writes_ranked_json(tmp_path):
    output = tmp_path / "plan.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bidirl.planner.cli",
            "--input",
            str(FIXTURES / "planner_input.json"),
            "--output",
            str(output),
        ],
        check=True,
    )
    payload = json.loads(output.read_text())
    assert payload["selected"] == payload["candidates"][0]
