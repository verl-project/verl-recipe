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
"""VeOmni actor integration for the LoGRA recipe."""

import logging
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn

from verl.base_config import BaseConfig
from verl.workers.config import VeOmniActorConfig, VeOmniOptimizerConfig
from verl.workers.engine import EngineRegistry
from verl.workers.engine.veomni import VeOmniEngineWithLMHead

from .optimizer import LoGRARowAdam, install_logra, parameter_coverage

logger = logging.getLogger(__name__)


@dataclass
class LoGRAConfig(BaseConfig):
    rank: int = 128
    target_modules: list[str] | None = None

    def __post_init__(self):
        if self.rank < 1:
            raise ValueError("LoGRA rank must be positive")
        if self.target_modules is not None and not self.target_modules:
            raise ValueError("LoGRA target_modules must be a non-empty list or null")


@dataclass
class LoGRAOptimizerConfig(VeOmniOptimizerConfig):
    logra: LoGRAConfig = field(default_factory=LoGRAConfig)


@dataclass
class LoGRAActorConfig(VeOmniActorConfig):
    def __post_init__(self):
        super().__post_init__()
        # Keep the trainer's VeOmni strategy. Only the training worker selects our engine.
        if self.optim.optimizer == "logra" and not self.engine.forward_only:
            object.__setattr__(self.engine, "strategy", "veomni_logra")


@EngineRegistry.register(model_type="language_model", backend="veomni_logra", device=["cuda", "npu"])
class LoGRAEngine(VeOmniEngineWithLMHead):
    """Run the standard VeOmni model build, with direct sketches on selected linear layers."""

    def __init__(self, model_config, engine_config, optimizer_config, checkpoint_config, **kwargs):
        dp_size = dist.get_world_size() // engine_config.ulysses_parallel_size
        if 1 < engine_config.fsdp_size < dp_size:
            raise ValueError("LoGRA does not support HSDP. Set fsdp_size=-1 to use a single FSDP2 group.")
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config, **kwargs)

    def _maybe_apply_async_activation_offload(self, module: nn.Module) -> None:
        # The pinned VeOmni engine calls this on the unsharded model immediately
        # before build_parallelize_model. Offloading is unsupported for this recipe.
        engine = self.engine_config
        optim = self.optimizer_config
        if self.model_config.model_type != "language_model" or self.model_config.lora_rank > 0:
            raise ValueError("LoGRA requires a language model actor without LoRA adapters")
        if engine.ulysses_parallel_size != 1 or engine.expert_parallel_size != 1 or engine.ple_parallel_size != 1:
            raise ValueError("LoGRA only supports a single FSDP2 sharding dimension")
        if (
            engine.param_offload
            or engine.optimizer_offload
            or engine.enable_fsdp_offload
            or engine.enable_async_activation_offload
        ):
            raise ValueError("LoGRA does not support offloading")
        if not engine.mixed_precision or engine.low_precision_reduce_scatter_comm:
            raise ValueError("LoGRA requires FP32 parameter storage and reduction with BF16 compute")
        if optim.state_offload != "none":
            raise ValueError("LoGRA does not support optimizer state offload")
        overrides = optim.override_optimizer_config or {}
        if any(key != "fused" or not isinstance(value, bool) for key, value in overrides.items()):
            raise ValueError("LoGRA only supports a boolean 'fused' in override_optimizer_config")
        if engine.gated_mlp_implementation != "eager":
            raise ValueError("LoGRA requires gated_mlp_implementation=eager to call the projection modules")
        text_config = getattr(module.config, "text_config", module.config)
        if getattr(text_config, "num_experts", None) or getattr(text_config, "num_local_experts", None):
            raise ValueError("LoGRA only supports dense actors")

        install_logra(module, optim.logra.rank, optim.logra.target_modules)
        if self.rank == 0:
            logger.info("LoGRA parameter coverage: %s", parameter_coverage(module))

    def _build_optimizer(self, module):
        config = self.optimizer_config
        optimizer = LoGRARowAdam(
            module,
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
            seed=self.engine_config.seed,
            process_group=self.get_data_parallel_group(),
            fused=(config.override_optimizer_config or {}).get("fused", True),
        )
        get_optimizer_pre_hook = getattr(module, "get_optimizer_pre_hook", None)
        if get_optimizer_pre_hook is not None:
            optimizer.register_step_pre_hook(get_optimizer_pre_hook(module, module.config, self.data_parallel_mode))
        return optimizer

    def optimizer_step(self):
        # Sketch weights have no .grad, so clip both sets of gradients together.
        norm = self.optimizer.clip_grad_norm_(self.optimizer_config.clip_grad)
        if torch.isfinite(norm):
            self.optimizer.step()
        else:
            logger.warning("Non-finite gradient norm %s, skipping optimizer step", norm)
            self.optimizer.zero_grad()
        return norm.item()
