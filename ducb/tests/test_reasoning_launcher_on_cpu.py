# Copyright 2026 Individual Contributor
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

"""Launcher/config/reward contracts; no Ray, GPU, or model downloads."""

import ast
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from recipe.ducb import run_reasoning
from recipe.ducb.core.reward_reasoning import compute_score


def arguments(tmp_path, *extra):
    args = run_reasoning.parser().parse_args(["--data-dir", str(tmp_path / "prepared"), *extra])
    run_reasoning.validate(args)
    return args


def test_plan_is_default_and_does_not_execute_or_write(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("plan must never start a subprocess")

    monkeypatch.setattr(run_reasoning.subprocess, "run", forbidden)
    run_reasoning.main(["--data-dir", str(tmp_path / "prepared"), "--input-dir", str(tmp_path / "source")])
    output = capsys.readouterr().out
    assert "uniform_seed42" in output and "ducb_seed42" in output
    assert "Prepare" in output
    assert not list(tmp_path.iterdir())


def test_both_commands_compose_with_upstream_without_gpu_imports(tmp_path):
    args = arguments(tmp_path)
    root = run_reasoning.ROOT
    path = root / "recipe/ducb/core/trainer.py"
    tree = ast.parse(path.read_text())
    validator = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    namespace = {}
    exec(compile(ast.Module(body=[validator], type_ignores=[]), str(path), "exec"), namespace)
    configs = []
    with initialize_config_dir(config_dir=str(root / "recipe/ducb/config"), version_base=None):
        for run in run_reasoning.training_runs(args):
            config = compose(
                config_name=run["command"][4],
                overrides=run["command"][5:] + [f"hydra.searchpath=[file://{root}/verl/trainer/config]"],
            )
            namespace["validate_recipe_config"](config)
            assert config.trainer.nnodes == 1
            assert config.trainer.n_gpus_per_node == 2
            assert config.trainer.total_training_steps is None
            assert config.trainer.total_epochs == 1
            assert config.actor_rollout_ref.model.path == "Qwen/Qwen2.5-1.5B-Instruct"
            assert config.data.train_batch_size == 64
            assert config.actor_rollout_ref.actor.ppo_mini_batch_size == 16
            if config.data.custom_dataloader.sampler == "ducb":
                assert config.data.custom_dataloader.beta == 0.975
                assert config.data.custom_dataloader.eps == 0.075
            assert config.data.seed == config.actor_rollout_ref.rollout.seed == 42
            assert config.actor_rollout_ref.actor.data_loader_seed == 42
            assert config.actor_rollout_ref.actor.fsdp_config.seed == 42
            assert config.actor_rollout_ref.ref.fsdp_config.seed == 42
            assert config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 4
            assert config.actor_rollout_ref.model.lora_rank == 8
            assert config.actor_rollout_ref.rollout.load_format == "safetensors"
            assert config.actor_rollout_ref.model.lora.resync_base is False
            assert config.actor_rollout_ref.rollout.tensor_model_parallel_size == 2
            assert config.actor_rollout_ref.rollout.n == 5
            assert config.data.custom_dataloader.prompt_budget == 10_000
            assert config.data.custom_dataloader.prompt_budget // config.data.train_batch_size == 156
            assert Path(config.reward.custom_reward_function.path).is_file()
            configs.append(config)
    assert [c.data.custom_dataloader.sampler for c in configs] == ["uniform", "ducb"]
    assert configs[0].data.train_files == configs[1].data.train_files
    assert configs[0].trainer.default_local_dir != configs[1].trainer.default_local_dir


def test_node_count_is_independent_of_gpus_per_node(tmp_path):
    args = arguments(tmp_path, "--nnodes", "2", "--ngpus", "2")
    for run in run_reasoning.training_runs(args):
        assert "trainer.nnodes=2" in run["command"]
        assert "trainer.n_gpus_per_node=2" in run["command"]


def test_multi_model_gpu_and_sampler_options(tmp_path):
    args = arguments(tmp_path, "--models", "model/a", "model/b", "--samplers", "ducb", "--ngpus", "2", "--tp-size", "2")
    runs = run_reasoning.training_runs(args)
    assert len(runs) == 2 and len({r["directory"] for r in runs}) == 2
    assert all("trainer.n_gpus_per_node=2" in run["command"] for run in runs)
    assert all("actor_rollout_ref.rollout.tensor_model_parallel_size=2" in run["command"] for run in runs)


@pytest.mark.parametrize(
    "extra",
    [
        ("--train-size", "-1"),
        ("--prompt-budget", "63"),
        ("--samplers", "ducb", "ducb"),
        ("--nnodes", "3"),
        ("--ngpus", "3"),
        ("--ngpus", "2", "--tp-size", "3"),
        ("--batch-size", "17"),
        ("--rollouts", "1"),
    ],
)
def test_invalid_plans_fail_before_execution(tmp_path, extra):
    with pytest.raises(ValueError):
        arguments(tmp_path, *extra)


def test_prepare_downloads_by_default(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_reasoning.subprocess, "run", lambda command, **kwargs: calls.append(command))
    run_reasoning.main(["--mode", "prepare", "--data-dir", str(tmp_path / "prepared")])
    assert len(calls) == 1
    assert calls[0][2] == "recipe.ducb.data.prepare_reasoning"
    assert "--input-dir" not in calls[0]


def test_prepare_mode_only_invokes_the_processor(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_reasoning.subprocess, "run", lambda command, **kwargs: calls.append(command))
    run_reasoning.main(
        [
            "--mode",
            "prepare",
            "--input-dir",
            str(tmp_path / "raw"),
            "--data-dir",
            str(tmp_path / "prepared"),
        ]
    )
    assert len(calls) == 1
    assert calls[0][2] == "recipe.ducb.data.prepare_reasoning"
    assert calls[0][calls[0].index("--input-dir") + 1] == str(tmp_path / "raw")


def test_train_modes_are_sequential_and_preserve_sampler_identity(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for split in ("train", "test"):
        (prepared / f"{split}.parquet").touch()
    calls = []
    monkeypatch.setattr(run_reasoning.subprocess, "run", lambda command, **kwargs: calls.append(command))
    run_reasoning.main(["--mode", "train", "--data-dir", str(prepared), "--output-dir", str(tmp_path / "runs")])
    assert len(calls) == 2
    assert 'data.custom_dataloader.sampler="uniform"' in calls[0]
    assert 'data.custom_dataloader.sampler="ducb"' in calls[1]


@pytest.mark.parametrize(
    ("source", "answer", "truth", "expected"),
    [
        ("arc", r"\boxed{1 2}", {"target": "1 2"}, 1.0),
        ("arc", r"\boxed{3}", {"target": "1 2"}, 0.1),
        ("zebra", r"\boxed{ALICE}", {"target": "Alice"}, 1.0),
        ("countdown", r"\boxed{(2+3)*4}", {"target": "20", "numbers": [2, 3, 4]}, 1.0),
        ("countdown", r"\boxed{20}", {"target": "20", "numbers": [2, 3, 4]}, 0.1),
        ("countdown", r"\boxed{2/0}", {"target": "0", "numbers": [2, 0]}, 0.1),
        ("countdown", "", {"target": "5", "numbers": [2, 3]}, 0.0),
    ],
)
def test_experiment_scorer(source, answer, truth, expected):
    assert compute_score(f"StructuredReasoning/{source}", answer, truth, {}) == expected


def test_existing_output_or_missing_data_blocks_all_training(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid preflight must not start training")

    monkeypatch.setattr(run_reasoning.subprocess, "run", forbidden)
    with pytest.raises(FileNotFoundError):
        run_reasoning.main(
            ["--mode", "train", "--data-dir", str(tmp_path / "missing"), "--output-dir", str(tmp_path / "empty-runs")]
        )
    options = ["--mode", "train", "--data-dir", str(tmp_path / "prepared"), "--output-dir", str(tmp_path / "runs")]
    args = run_reasoning.parser().parse_args(options)
    run_reasoning.validate(args)
    directory = run_reasoning.training_runs(args)[1]["directory"]
    directory.mkdir(parents=True)
    (directory / "console.log").write_text("existing run")
    with pytest.raises(FileExistsError):
        run_reasoning.main(options)


def test_retry_can_skip_only_initial_validation(tmp_path):
    args = arguments(tmp_path, "--skip-initial-validation")
    runs = run_reasoning.training_runs(args)
    assert all("trainer.val_before_train=false" in run["command"] for run in runs)
    assert all(not any(arg.startswith("trainer.total_training_steps=") for arg in run["command"]) for run in runs)


def test_prompt_budget_override_applies_to_both_samplers(tmp_path):
    args = arguments(tmp_path, "--prompt-budget", "1024", "--rollouts", "4")
    for run in run_reasoning.training_runs(args):
        assert "data.custom_dataloader.prompt_budget=1024" in run["command"]
        assert "actor_rollout_ref.rollout.n=4" in run["command"]


def test_parameter_overrides_apply_only_to_ducb(tmp_path):
    args = arguments(tmp_path, "--beta", "0.99", "--eps", "0.1")
    uniform, ducb = run_reasoning.training_runs(args)
    for flag in ("data.custom_dataloader.beta=0.99", "data.custom_dataloader.eps=0.1"):
        assert flag in ducb["command"]
        assert flag not in uniform["command"]
