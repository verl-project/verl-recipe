"""Behavioral checks for portable, non-destructive launcher previews."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def preview(script, tmp_path, *args, **overrides):
    env = {
        "PATH": os.defpath,
        "DRY_RUN": "1",
        "OUTPUT_DIR": str(tmp_path),
        "BIDIRL_SOURCE_COMMIT": "preview-only",
        "REPETITIONS": "1",
        **overrides,
    }
    return subprocess.run(
        ["bash", str(SCRIPTS / script), *args],
        cwd=ROOT.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


@pytest.mark.parametrize("script", ["run_ablation.sh", "run_scaling_ablation.sh"])
def test_launchers_use_public_inputs_without_a_forced_network_interface(script, tmp_path):
    result = preview(script, tmp_path, ARMS="fully_async_default")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.split(": ", 1)[1])
    assert "actor_rollout_ref.model.path=/models/Qwen3-VL-4B-Instruct" in command
    assert "data.train_files=/data/geo3k/train.parquet" in command
    assert "data.val_files=/data/geo3k/test.parquet" in command
    assert not any("GLOO_SOCKET_IFNAME" in arg for arg in command)


@pytest.mark.parametrize("script", ["run_ablation.sh", "run_scaling_ablation.sh"])
def test_launchers_keep_overridden_paths_with_spaces_as_single_arguments(script, tmp_path):
    result = preview(
        script,
        tmp_path,
        ARMS="fully_async_default",
        MODEL_PATH="/models/example model",
        TRAIN_DATA="/data/example data/train.parquet",
        VAL_DATA="/data/example data/validation.parquet",
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.split(": ", 1)[1])
    assert "actor_rollout_ref.model.path=/models/example model" in command
    assert "data.train_files=/data/example data/train.parquet" in command
    assert "data.val_files=/data/example data/validation.parquet" in command


def test_scaling_forwards_an_explicit_network_interface(tmp_path):
    result = preview("run_scaling_ablation.sh", tmp_path, ARMS="fully_async_default", GLOO_SOCKET_IFNAME="eth0")
    assert result.returncode == 0, result.stderr
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.GLOO_SOCKET_IFNAME=eth0" in result.stdout


def test_cluster_launcher_requires_addresses_before_running_commands(tmp_path):
    result = preview("manage_ray_cluster.sh", tmp_path, "head-start")
    assert result.returncode != 0
    assert "HEAD_IP" in result.stderr
    assert "docker run" not in result.stdout


def test_cluster_preview_quotes_public_workspace_paths(tmp_path):
    result = preview(
        "manage_ray_cluster.sh",
        tmp_path,
        "head-start",
        HEAD_IP="192.0.2.10",
        EXPERIMENT_ROOT="/workspace/experiment files",
        RECIPE_ROOT="/workspace/experiment files/recipe",
        VERL_ROOT="/workspace/experiment files/verl",
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[0:2] == ["docker", "run"]
    assert command[command.index("--workdir") + 1] == "/workspace/experiment files/recipe"
    assert "/workspace/experiment files:/workspace/experiment files" in command
    container_command = shlex.split(command[-1])
    assert container_command[0] == "export"
    assert container_command[1].startswith(
        "PYTHONPATH=/workspace/experiment files/verl:/workspace/experiment files/recipe:"
    )


def test_cluster_stop_preview_only_prints_named_targets(tmp_path):
    result = preview(
        "manage_ray_cluster.sh",
        tmp_path,
        "stop",
        WORKER_HOST="compute-worker",
        HEAD_CONTAINER="test-bidirl-head",
        WORKER_CONTAINER="test-bidirl-worker",
    )
    assert result.returncode == 0, result.stderr
    assert "test-bidirl-head" in result.stdout
    assert "test-bidirl-worker" in result.stdout
    assert "compute-worker" in result.stdout


def test_public_scripts_do_not_contain_personal_paths_or_private_ip_defaults():
    for path in SCRIPTS.glob("*.sh"):
        source = path.read_text()
        assert "/home/" not in source, path.name
        assert "/root/" not in source, path.name
        assert "192.168." not in source, path.name
