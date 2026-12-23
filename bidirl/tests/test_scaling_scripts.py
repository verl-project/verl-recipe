import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_scaling_ablation.sh"
MANAGER = ROOT / "scripts" / "manage_ray_cluster.sh"


def test_scaling_script_uses_approved_common_hyperparameters():
    script = RUNNER.read_text()
    assert "REQUIRED_SAMPLES=${REQUIRED_SAMPLES:-16}" in script
    assert "RESPONSES_PER_PROMPT=${RESPONSES_PER_PROMPT:-2}" in script
    assert "WARMUP_STEPS=${WARMUP_STEPS:-2}" in script
    assert "MEASURED_STEPS=${MEASURED_STEPS:-12}" in script
    assert "MICRO_BATCH=${MICRO_BATCH:-2}" in script
    assert "GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}" in script
    assert "HYBRID_GPU_MEMORY_UTILIZATION=${HYBRID_GPU_MEMORY_UTILIZATION:-0.70}" in script
    assert "ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-8192}" in script
    assert "STALENESS=${STALENESS:-2}" in script
    assert "WEIGHT_TRANSFER_BUCKET_MB=${WEIGHT_TRANSFER_BUCKET_MB:-1024}" in script
    assert "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-}" in script
    assert 'if [[ -n "${GLOO_SOCKET_IFNAME}" ]]' in script
    assert "BIDIRL_AUXILIARY_SAMPLES_PER_SECOND=${BIDIRL_AUXILIARY_SAMPLES_PER_SECOND:-null}" in script
    assert '"actor_rollout_ref.actor.ppo_mini_batch_size=${REQUIRED_SAMPLES}"' in script
    assert '"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH}"' in script
    assert '"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH}"' in script
    assert '"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH}"' in script
    assert '"actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"' in script
    assert '"actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_MODEL_LEN}"' in script
    assert '"actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}"' in script
    assert '"+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0"' in script
    assert (
        '"actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${WEIGHT_TRANSFER_BUCKET_MB}"'
        in script
    )
    assert '"async_training.staleness_threshold=${STALENESS}"' in script
    assert '"+ray_kwargs.ray_init.runtime_env.env_vars.GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME}"' in script
    assert "bidirl.rollout.hybrid_gpu_memory_utilization=${HYBRID_GPU_MEMORY_UTILIZATION}" in script
    assert '"bidirl.scheduler.auxiliary_samples_per_second=${BIDIRL_AUXILIARY_SAMPLES_PER_SECOND}"' in script
    assert '"bidirl.scheduler.switch_cost.switch_in=${BIDIRL_SWITCH_IN_SECONDS}"' in script


@pytest.mark.parametrize("script", [RUNNER, ROOT / "scripts" / "run_ablation.sh"])
def test_borrowing_cost_defaults_are_nonzero_and_launchers_allow_cli_override(tmp_path, script):
    config = yaml.safe_load((ROOT / "config" / "bidirl_ppo_trainer.yaml").read_text())
    costs = config["bidirl"]["scheduler"]["switch_cost"]
    assert all(seconds > 0 for seconds in costs.values())
    override = "bidirl.scheduler.switch_cost.switch_in=0.0"
    completed = subprocess.run(
        ["bash", str(script), override],
        cwd=ROOT.parent,
        check=True,
        capture_output=True,
        text=True,
        env={
            "ARMS": "fully_async_default,bidirl_full",
            "BIDIRL_SOURCE_COMMIT": "test-sha",
            "DRY_RUN": "1",
            "REPETITIONS": "1",
            "OUTPUT_DIR": str(tmp_path),
            "PATH": "/usr/local/bin:/usr/bin:/bin",
        },
    )
    baseline, borrowed = [line for line in completed.stdout.splitlines() if line.startswith("DRY-RUN ")]
    assert override not in baseline
    assert borrowed.rstrip().endswith(override)
    if script == RUNNER:
        for phase, seconds in costs.items():
            assert f"bidirl.scheduler.switch_cost.{phase}={seconds}" in borrowed


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ([], (False, 16, 128)),
        (
            ["rebalance_enabled=true", "hybrid_max_inflight_per_replica=12", "hybrid_window_max_requests=96"],
            (True, 12, 96),
        ),
        (["hybrid_max_inflight_per_replica=null", "hybrid_window_max_requests=null"], (False, None, None)),
    ],
)
def test_hydra_cli_resolves_hybrid_quotas(overrides, expected):
    source = os.environ.get("BIDIRL_VERL_SOURCE")
    if not source:
        pytest.skip("requires the v0.8.0 source checkout")
    pytest.importorskip("hydra")
    cli = "import hydra\nhydra.main(version_base=None)(lambda config: None)()"
    config_path = (Path(source) / "verl" / "trainer" / "config").resolve()
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            cli,
            "--config-dir",
            str(ROOT / "config"),
            "--config-name",
            "bidirl_ppo_trainer",
            "--cfg",
            "job",
            f"hydra.searchpath=[{config_path.as_uri()}]",
            *(f"bidirl.rollout.{override}" for override in overrides),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rollout = yaml.safe_load(completed.stdout)["bidirl"]["rollout"]
    assert (
        rollout["rebalance_enabled"],
        rollout["hybrid_max_inflight_per_replica"],
        rollout["hybrid_window_max_requests"],
    ) == expected


def test_scaling_script_has_omni_short_alignment_profile():
    script = RUNNER.read_text()

    assert "PROFILE=${PROFILE:-current}" in script
    assert "omni_short)" in script
    assert "REQUIRED_SAMPLES=${REQUIRED_SAMPLES:-30}" in script
    assert "RESPONSES_PER_PROMPT=${RESPONSES_PER_PROMPT:-8}" in script
    assert "MICRO_BATCH=${MICRO_BATCH:-5}" in script
    assert "REQUIRE_BATCHES=${REQUIRE_BATCHES:-2}" in script
    assert "WARMUP_STEPS=${WARMUP_STEPS:-1}" in script
    assert "MEASURED_STEPS=${MEASURED_STEPS:-3}" in script
    assert "RESPONSE_LENGTH=${RESPONSE_LENGTH:-1024}" in script
    assert "ENFORCE_EAGER=${ENFORCE_EAGER:-false}" in script
    assert "FSDP_FORWARD_PREFETCH=${FSDP_FORWARD_PREFETCH:-true}" in script
    assert "TOTAL_ROLLOUT_STEPS=$((REQUIRED_SAMPLES * REQUIRE_BATCHES * TOTAL_STEPS))" in script


def test_scaling_script_has_isolated_attribution_arms_and_cache_policy():
    script = RUNNER.read_text()

    for arm in (
        "native_reference_cache_resident",
        "native_v080_cache_reclaim",
        "bidirl_wrapper_off",
        "rollout_on_trainer",
        "trainer_on_rollout",
        "bidirl_full",
    ):
        assert arm in script
    assert "FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-true}" in script
    assert '"actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE}"' in script
    assert "actor_rollout_ref.rollout.free_cache_engine=false" in script
    assert "bidirl.directions.rollout_on_trainer=false" in script
    assert "bidirl.directions.trainer_on_rollout=false" in script


@pytest.mark.parametrize(
    ("topology", "pool_env", "trainer", "rollout", "fsdp_size"),
    [
        ("single_node", {}, (1, 4), (1, 4), -1),
        ("single_node", {"TRAINER_GPUS": "2"}, (1, 2), (1, 6), 2),
        ("two_node", {}, (1, 8), (1, 8), -1),
        ("two_node", {"FSDP_SIZE": "8"}, (1, 8), (1, 8), 8),
        ("two_node", {"ROLLOUT_GPUS": "12"}, (1, 4), (3, 4), 4),
        ("two_node", {"TRAINER_GPUS": "12", "ROLLOUT_GPUS": "4"}, (3, 4), (1, 4), 4),
        (
            "two_node",
            {"TRAINER_NNODES": "3", "TRAINER_GPUS_PER_NODE": "4", "ROLLOUT_NNODES": "1", "ROLLOUT_GPUS_PER_NODE": "4"},
            (3, 4),
            (1, 4),
            4,
        ),
    ],
)
def test_scaling_script_dry_run_resolves_placement_and_batch(tmp_path, topology, pool_env, trainer, rollout, fsdp_size):
    completed = subprocess.run(
        ["bash", str(RUNNER)],
        cwd=ROOT.parent,
        check=True,
        capture_output=True,
        text=True,
        env={
            "TOPOLOGY": topology,
            "PPO_EPOCHS": "3",
            "BIDIRL_SOURCE_COMMIT": "test-sha",
            "DRY_RUN": "1",
            "OUTPUT_DIR": str(tmp_path),
            "PATH": "/usr/local/bin:/usr/bin:/bin",
        }
        | pool_env,
    )
    primary_size, auxiliary_size = trainer[0] * trainer[1], rollout[0] * rollout[1]
    manifest = json.loads((tmp_path / topology / "manifest.json").read_text())
    assert manifest["trainer_world_size"] == primary_size
    assert manifest["rollout_world_size"] == auxiliary_size
    assert manifest["fsdp_size"] == fsdp_size
    assert manifest["ppo_epochs"] == 3
    trajectories = manifest["prompt_groups_per_step"] * manifest["responses_per_prompt"]
    assert trajectories % primary_size == 0
    for command in completed.stdout.splitlines():
        if command.startswith("DRY-RUN"):
            for role, (groups, width) in (("trainer", trainer), ("rollout", rollout)):
                assert f"{role}.nnodes={groups} " in command
                assert f"{role}.n_gpus_per_node={width} " in command
            assert f"actor_rollout_ref.actor.fsdp_config.fsdp_size={fsdp_size} " in command
            assert "actor_rollout_ref.actor.ppo_epochs=3 " in command


def test_scaling_script_preserves_unmodified_default_baseline():
    script = RUNNER.read_text()
    common_overrides = script.split("COMMON_OVERRIDES=(", 1)[1].split("BIDIRL_SCHEDULER_OVERRIDES=(", 1)[0]
    assert "verl.experimental.fully_async_policy.fully_async_main" in script
    assert "bidirl.main" in script
    assert "ARMS=${ARMS:-fully_async_default,bidirl_full}" in script
    assert "TOTAL_STEPS=$((WARMUP_STEPS + MEASURED_STEPS + 1))" in script
    assert "bidirl.scheduler." not in common_overrides


def test_scaling_script_records_exit_and_selected_topology_summary():
    script = RUNNER.read_text()
    assert "umask 0022" in script
    assert 'CONTROLLER_EXIT="${TOPOLOGY_DIR}/controller.exit"' in script
    assert "python3 -m bidirl.experiments.scaling" in script
    assert '"${TOPOLOGY_DIR}"' in script
    assert '"${TOPOLOGY_DIR}/summary.json"' in script


@pytest.mark.parametrize("script", [RUNNER, ROOT / "scripts" / "run_ablation.sh"])
def test_controller_exit_preserves_arm_failure(tmp_path, script):
    fake_python = tmp_path / "python3"
    fake_python.write_text(
        '#!/usr/bin/env bash\nif [[ "$*" == *trainer.experiment_name=*rollout_on_trainer* ]]; then exit 37; fi\n'
    )
    fake_python.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(script)],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        env={
            "ARMS": "rollout_on_trainer,fully_async_default",
            "BIDIRL_SOURCE_COMMIT": "test-sha",
            "REPETITIONS": "1",
            "OUTPUT_DIR": str(tmp_path),
            "PATH": f"{tmp_path}:/usr/local/bin:/usr/bin:/bin",
        },
    )
    output = tmp_path / "single_node" if script == RUNNER else tmp_path
    assert completed.returncode == 37
    assert (output / "controller.exit").read_text() == "37\n"
    if script == RUNNER:
        assert (output / "rollout_on_trainer_rep1.exit").read_text() == "37\n"
        assert (output / "fully_async_default_rep1.exit").read_text() == "0\n"


@pytest.mark.parametrize(
    ("env_staleness", "cli_staleness", "expected"),
    [(None, None, "1.0"), ("0.2", None, "0.2"), ("0.2", "0.4", "0.4")],
)
def test_ablation_staleness_is_shared_by_all_arms(tmp_path, env_staleness, cli_staleness, expected):
    env = {
        "ARMS": "fully_async_default,trainer_on_rollout",
        "DRY_RUN": "1",
        "REPETITIONS": "1",
        "OUTPUT_DIR": str(tmp_path),
        "PATH": "/usr/local/bin:/usr/bin:/bin",
    }
    if env_staleness is not None:
        env["STALENESS"] = env_staleness
    command = ["bash", str(ROOT / "scripts" / "run_ablation.sh")]
    if cli_staleness is not None:
        command.append(f"async_training.staleness_threshold={cli_staleness}")
    result = subprocess.run(command, cwd=ROOT.parent, check=True, capture_output=True, text=True, env=env)
    arms = [line for line in result.stdout.splitlines() if line.startswith("DRY-RUN ")]
    assert len(arms) == 2
    for arm in arms:
        assert [arg for arg in arm.split() if arg.startswith("async_training.staleness_threshold=")] == [
            f"async_training.staleness_threshold={expected}"
        ]


def test_omni_short_dry_run_writes_two_node_resolved_manifest(tmp_path):
    completed = subprocess.run(
        ["bash", str(RUNNER)],
        cwd=ROOT.parent,
        check=True,
        capture_output=True,
        text=True,
        env={
            "PROFILE": "omni_short",
            "TOPOLOGY": "two_node",
            "ARMS": "native_v080_cache_reclaim,bidirl_wrapper_off",
            "DRY_RUN": "1",
            "BIDIRL_SOURCE_COMMIT": "alignment-test-sha",
            "OUTPUT_DIR": str(tmp_path),
            "PATH": "/usr/local/bin:/usr/bin:/bin",
        },
    )

    manifest = json.loads((tmp_path / "two_node" / "manifest.json").read_text())
    assert "DRY-RUN native_v080_cache_reclaim:" in completed.stdout
    assert manifest["prompt_groups_per_step"] == 30
    assert manifest["responses_per_prompt"] == 8
    assert manifest["enforce_eager"] is False
    assert manifest["forward_prefetch"] is True
    assert manifest["free_cache_engine"] is True
    assert manifest["source_commit"] == "alignment-test-sha"


def test_cluster_manager_uses_isolated_exact_targets():
    script = MANAGER.read_text()
    assert "bidirl-ray-head" in script
    assert "bidirl-ray-worker" in script
    assert "EXPERIMENT_ROOT=${EXPERIMENT_ROOT:-/workspace/bidirl}" in script
    assert "HEAD_IP=${HEAD_IP:-}" in script
    assert "WORKER_IP=${WORKER_IP:-}" in script
    assert "ray start --head" in script
    assert "ray start --address=%q" in script
    assert '--workdir "${RECIPE_ROOT}"' in script
    assert "docker rm -f $(" not in script
    assert "pkill" not in script


def test_cluster_manager_exposes_only_bounded_lifecycle_commands():
    script = MANAGER.read_text()
    assert "head-start|worker-start|status|stop" in script
    assert "DRY_RUN=${DRY_RUN:-0}" in script
    assert 'docker stop --time 30 "${HEAD_CONTAINER}"' in script
    assert 'docker rm "${HEAD_CONTAINER}"' in script
