# Copyright 2026 Individual Contributor: LoGRA contributors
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

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from torch import nn

from logra.optimizer import LoGRALinear, LoGRARowAdam
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.engine import EngineRegistry
from verl.workers.engine.veomni import transformer_impl


def _actor(optimizer):
    config_dir = Path(__file__).resolve().parents[1] / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(
            config_name="logra_trainer",
            overrides=[
                f"actor_rollout_ref.actor.optim.optimizer={optimizer}",
                "actor_rollout_ref.actor.optim.logra.rank=2",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                "actor_rollout_ref.rollout.name=vllm",
            ],
        )
    return omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)


def test_recipe_dispatch(monkeypatch):
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    actor = _actor("logra")
    assert actor.strategy == "veomni"
    cls = EngineRegistry.get_engine_cls("language_model", actor.engine.strategy)
    assert cls is not transformer_impl.VeOmniEngineWithLMHead
    assert issubclass(cls, transformer_impl.VeOmniEngineWithLMHead)
    baseline = _actor("adamw")
    baseline_cls = EngineRegistry.get_engine_cls("language_model", baseline.engine.strategy)
    assert baseline_cls is transformer_impl.VeOmniEngineWithLMHead


def test_engine_installs_before_sharding_and_skips_nonfinite(monkeypatch):
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    actor = _actor("logra")
    cls = EngineRegistry.get_engine_cls("language_model", actor.engine.strategy)
    engine = cls.__new__(cls)
    engine.engine_config, engine.optimizer_config = actor.engine, actor.optim
    engine.rank = 0
    engine.data_parallel_mode = "fsdp2"
    engine.model_config = SimpleNamespace(
        model_type="language_model",
        lora_rank=0,
        local_path="unused",
        fused_kernel_options=None,
        use_fused_kernels=False,
        enable_gradient_checkpointing=True,
    )
    model = nn.Sequential(nn.Linear(8, 6))
    model.config = SimpleNamespace()

    def parallelize(module, **kwargs):
        assert isinstance(module[0], LoGRALinear)
        assert module[0].sketch_state is None
        return module

    with (
        patch.object(engine, "_get_model_config_path", return_value="unused"),
        patch.object(engine, "get_data_parallel_group", return_value=None),
        patch.object(engine, "_build_lr_scheduler"),
        patch.object(transformer_impl, "log_gpu_memory_usage"),
        patch.object(transformer_impl, "build_foundation_model", return_value=model),
        patch.object(transformer_impl, "patch_veomni_forward_with_backends"),
        patch.object(transformer_impl, "build_parallelize_model", side_effect=parallelize) as shard,
        patch.object(transformer_impl, "load_safetensors_index", return_value={}),
    ):
        engine._build_model_optimizer()
    shard.assert_called_once()
    assert isinstance(engine.optimizer, LoGRARowAdam)
    weight = model[0].weight
    before = weight.detach().clone()
    model(torch.eye(8)).square().sum().backward()
    assert weight.grad is None
    assert engine.optimizer_step() > 0
    assert not torch.equal(weight, before)
    engine.optimizer_zero_grad()
    before = [p.detach().clone() for p in model.parameters()]
    model(torch.full((2, 8), float("inf"))).sum().backward()
    assert not math.isfinite(engine.optimizer_step())
    for p, previous in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(p, previous, rtol=0, atol=0)
