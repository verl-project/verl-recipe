"""CPU checks for the recipe: the two arms differ only in the optimizer, and the table is computed correctly.

Run from the root of a verl checkout: ``pytest recipe/muon_grpo/test_muon_grpo_on_cpu.py``. The optimizer checks
need VeOmni and are skipped without it.
"""

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

import verl

HERE = Path(__file__).resolve().parent
CONFIG_DIR = Path(verl.__file__).resolve().parent / "trainer/config"


def _load_compare():
    spec = importlib.util.spec_from_file_location("muon_grpo_compare", HERE / "compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _overrides(optimizer):
    env = {**os.environ, "OPTIMIZER": optimizer, "DRY_RUN": "1", "LR": "1e-6", "SEED": "7"}
    result = subprocess.run(
        ["bash", str(HERE / "run_muon_grpo.sh")], env=env, capture_output=True, text=True, check=True
    )
    return result.stdout.splitlines()


def _compose(optimizer):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="ppo_trainer", overrides=_overrides(optimizer))


def test_arms_differ_only_in_the_optimizer():
    adamw, muon = set(_overrides("adamw")), set(_overrides("muon"))
    differing = {item.split("=")[0].split(".")[-1] for item in adamw ^ muon}
    # everything else that differs is a name or an output path
    assert differing == {"optimizer", "weight_decay", "experiment_name", "default_local_dir", "validation_data_dir"}
    assert "actor_rollout_ref.actor.optim.weight_decay=0.01" in adamw & muon


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("so there are \\(\\boxed{30}\\) students.", 1.0),
        ("the total is **30**.", 1.0),
        ("#### 30", 1.0),
        ("30.00 dollars", 1.0),
        ("30 minus 1 leaves 29", 0.0),
        ("no number here", 0.0),
    ],
)
def test_reward_takes_the_last_number(answer, expected):
    spec = importlib.util.spec_from_file_location("muon_grpo_reward", HERE / "reward.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.compute_score("openai/gsm8k", answer, "30") == expected
    assert module.compute_score("openai/gsm8k", "it costs 1,030", "1030") == 1.0


@pytest.mark.parametrize("name", ["veomni_single_gpu.patch", "wsl2_expandable_segments.patch"])
def test_verl_patches_fit_this_verl(name):
    root = Path(verl.__file__).resolve().parents[1]
    patch = str(HERE / name)
    # either it still applies, or it is already applied
    commands = [["git", "apply", "--check", patch], ["git", "apply", "--check", "--reverse", patch]]
    assert any(subprocess.run(c, cwd=root, capture_output=True).returncode == 0 for c in commands)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_launch_overrides_pass_verl_validation(optimizer):
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.trainer.utils.config import validate_config

    config = _compose(optimizer)
    assert config.actor_rollout_ref.actor.optim.optimizer == optimizer
    validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_every_parameter_gets_the_same_weight_decay(optimizer):
    """Without ``muon_kwargs.weight_decay`` VeOmni would give the Muon-routed weights 0.0."""
    pytest.importorskip("veomni.optim")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl.workers.engine.veomni.transformer_impl import VeOmniEngine

    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
    )
    engine = VeOmniEngine.__new__(VeOmniEngine)
    optim_config = _compose(optimizer).actor_rollout_ref.actor.optim
    engine.optimizer_config = omega_conf_to_dataclass(optim_config)
    engine.engine_config = SimpleNamespace(optimizer_offload=False, enable_fsdp_offload=False)
    engine.data_parallel_mode = "fsdp2"
    built = engine._build_optimizer(model)

    parts = getattr(built, "optimizers_dict", {optimizer: built}).values()
    groups = [group for part in parts for group in part.param_groups]
    assert {group["weight_decay"] for group in groups} == {0.01}
    assert sum(len(group["params"]) for group in groups) == len(list(model.parameters()))
    kinds = {type(part).__name__ for part in parts}
    assert kinds == ({"AdamW"} if optimizer == "adamw" else {"AdamW", "DistributedMuon"})


def _write_run(root, name, optimizer, lr, steps, reached, val):
    run = root / name
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"optimizer": optimizer, "lr": lr, "seed": 1, "steps": steps}))
    lines = [
        json.dumps({"step": step, "data": {"critic/rewards/mean": step / 100, "timing_s/update_actor": 2.0}})
        for step in range(1, reached + 1)
    ]
    lines.append(json.dumps({"step": reached, "data": {"val-core/openai/gsm8k/acc/mean@1": val}}))
    lines.append('{"step": ')  # a truncated last line must not break the reader
    (run / "metrics.jsonl").write_text("\n".join(lines))
    (run / "gpu.csv").write_text("t, 1000, 10\nt, 3000, 90\n")
    return run


def test_table_averages_seeds_and_leaves_out_unfinished_runs(tmp_path):
    compare = _load_compare()
    dirs = [
        _write_run(tmp_path, "a", "muon", 1e-6, 30, 30, 0.4),
        _write_run(tmp_path, "b", "muon", 1e-6, 30, 30, 0.6),
        _write_run(tmp_path, "c", "adamw", 1e-6, 30, 12, 0.9),
    ]
    rows, incomplete = compare.aggregate([compare.load_run(d) for d in dirs])

    assert incomplete == [("c", 12, 30)]
    assert [r["optimizer"] for r in rows] == ["muon"]
    assert rows[0]["seeds"] == 2
    assert rows[0]["final_val"][0] == pytest.approx(0.5)
    assert rows[0]["train_reward"][0] == pytest.approx(sum(range(11, 31)) / 20 / 100)
    assert rows[0]["peak_mib"][0] == 3000
    assert "| muon | 1e-06 | 2 | 0.500 ± 0.141 |" in compare.table(rows)


def test_comparer_reads_the_names_verl_logs(tmp_path, monkeypatch):
    """Write one run with verl's own metric and logger code, so a renamed metric fails here and not after training."""
    import numpy as np
    from tensordict import TensorDict

    from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_timing_metrics
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.utils.logger.tracking import FileLogger

    mask = torch.ones(2, 3)
    batch = SimpleNamespace(
        batch=TensorDict(
            {
                "token_level_scores": torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
                "token_level_rewards": torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
                "advantages": mask,
                "returns": mask,
                "prompts": mask,
                "responses": mask,
                "response_mask": mask,
                "prompt_length": mask.sum(-1),
                "response_length": mask.sum(-1),
            },
            batch_size=2,
        ),
        non_tensor_batch={},
    )
    metrics = compute_data_metrics(batch, use_critic=False)
    metrics.update(compute_timing_metrics(batch, {"update_actor": 2.5}))
    metrics.update(
        PPOTrainer._val_metrics_update(
            None,
            data_sources=["openai/gsm8k"] * 2,
            sample_uids=["a", "b"],
            reward_extra_infos_dict={"reward": [1.0, 0.0], "acc": [1.0, 0.0]},
            sample_turns=np.array([]),
        )
    )

    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(tmp_path / "metrics.jsonl"))
    logger = FileLogger("muon_grpo", "run")
    logger.log(metrics, step=1)
    logger.log({"critic/rewards/mean": float("nan")}, step=2)  # logged as null, must not break the table
    logger.finish()
    (tmp_path / "meta.json").write_text(json.dumps({"optimizer": "muon", "lr": 1e-6, "seed": 1, "steps": 2}))

    compare = _load_compare()
    summary = compare.summarise(compare.load_run(tmp_path))
    assert summary["final_val"] == pytest.approx(0.5)
    assert summary["train_reward"] == pytest.approx(0.5)
    assert summary["update_seconds"] == pytest.approx(2.5)
