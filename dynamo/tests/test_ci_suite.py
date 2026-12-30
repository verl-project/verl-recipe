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

"""CPU unit tests for the 0.5B Dynamo vs Native CI launcher and log comparator."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hydra._internal.utils import get_args_parser

RECIPE_ROOT = Path(__file__).resolve().parents[1]
CI_DIR = RECIPE_ROOT / "tests" / "ci"


def _load_comparator():
    spec = importlib.util.spec_from_file_location("ci_compare_results", CI_DIR / "ci_compare_results.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ci_compare_results"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("stack", ["native", "dynamo"])
@pytest.mark.parametrize("mode", ["colocate_sync", "colocate_async", "fully_async"])
def test_ci_common_launcher_generates_valid_hydra_args(engine, stack, mode, tmp_path) -> None:
    capture = tmp_path / "argv.json"
    fake_py = tmp_path / "python3"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CI_CAPTURE'], 'w') as f:\n"
        "    json.dump(sys.argv[1:], f)\n"
    )
    fake_py.chmod(0o755)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.parquet").write_bytes(b"PAR1")
    (data_dir / "val.parquet").write_bytes(b"PAR1")

    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CI_CAPTURE": str(capture),
        "ENGINE": engine,
        "STACK": stack,
        "MODE": mode,
        "DATA_DIR": str(data_dir),
        "MODEL_PATH": "/models/Qwen2.5-0.5B-Instruct",
    }
    res = subprocess.run(
        ["bash", str(CI_DIR / "ci_common.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr
    argv = json.loads(capture.read_text())
    assert argv[:2] == ["-m", "verl.trainer.main_ppo"]
    parsed = get_args_parser().parse_args(argv[2:])
    if stack == "dynamo":
        assert parsed.config_name.startswith("dynamo_trainer_v1_")
        assert "actor_rollout_ref.rollout.name=dynamo" in argv
    else:
        assert f"actor_rollout_ref.rollout.name={engine}" in argv

    expected_trainer_mode = {
        "colocate_sync": "sync",
        "colocate_async": "colocate_async",
        "fully_async": "separate_async",
    }[mode]
    assert f"trainer.v1.trainer_mode={expected_trainer_mode}" in argv

    if mode in ("colocate_sync", "colocate_async"):
        want_ce = "vllm_ipc" if engine == "vllm" else "naive"
    else:
        want_ce = "vllm_nccl" if engine == "vllm" else "nccl"
    assert f"actor_rollout_ref.rollout.checkpoint_engine.backend={want_ce}" in argv


def test_ci_comparator_enforces_correctness_and_10pct_overhead_gate(tmp_path) -> None:
    comp = _load_comparator()
    nat = tmp_path / "nat.log"
    dyn_ok = tmp_path / "dyn_ok.log"
    dyn_slow = tmp_path / "dyn_slow.log"

    def make_log(step_times: list[float], pearson: float = 0.999, val: float = 0.25) -> str:
        lines = [f"step:0 - val-core/openai/gsm8k/reward/mean@1:{val}"]
        for i, t in enumerate(step_times, 1):
            lines.append(
                f"step:{i} - actor/pg_loss:-0.01 - actor/grad_norm:0.5 - critic/score/mean:0.25 "
                f"- training/rollout_actor_probs_pearson_corr:{pearson} "
                f"- timing_s/update_weights:0.12 - timing_s/step:{t}"
            )
        return "\n".join(lines) + "\n"

    nat.write_text(make_log([12.0, 6.0, 4.0, 4.0, 4.0, 4.0]))
    dyn_ok.write_text(make_log([15.0, 6.5, 4.2, 4.3, 4.2, 4.3]))
    dyn_slow.write_text(make_log([15.0, 6.5, 4.6, 4.6, 4.6, 4.6]))

    ok_res = comp.compare_pair(
        "vllm", "colocate_sync", nat, dyn_ok, expected_steps=6, warmup_steps=2, max_overhead=0.10
    )
    assert ok_res.passed, ok_res.errors
    assert 0.05 < ok_res.rel_overhead < 0.07

    slow_res = comp.compare_pair(
        "vllm", "colocate_sync", nat, dyn_slow, expected_steps=6, warmup_steps=2, max_overhead=0.10
    )
    assert not slow_res.passed
    assert any("exceeds +10.0%" in e for e in slow_res.errors)
