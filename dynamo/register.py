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

"""Minimal zero-monkeypatch Dynamo rollout plugin registration."""

from __future__ import annotations

from typing import Any, Generator

from verl.workers.rollout.base import _ROLLOUT_REGISTRY, BaseRollout
from verl.workers.rollout.replica import RolloutReplicaRegistry


class _NoopVllmRolloutAdapter(BaseRollout):
    """No-op BaseRollout for vLLM 0.34+ 1-hop WeightTransferEngine (driven via DynamoShardActor)."""

    async def resume(self, tags: list[str]) -> None:
        return None

    async def release(self) -> None:
        return None

    async def update_weights(self, weights: Generator[tuple[str, Any], None, None], **kwargs: Any) -> None:
        for _ in weights:
            pass

    def generate_sequences(self, prompts: Any) -> Any:
        raise NotImplementedError("Use DynamoFrontendServer HTTP generation")


class DynamoServerAdapter(BaseRollout):
    """Lazy adapter dispatcher so vLLM containers never import sglang and vice versa."""

    def __new__(cls, config: Any, model_config: Any, device_mesh: Any, *args: Any, **kwargs: Any):
        dyn_cfg = (getattr(config, "engine_kwargs", None) or {}).get("dynamo") or {}
        engine = str(dyn_cfg.get("engine", "vllm")).strip().lower()
        if engine == "sglang":
            from recipe.dynamo.sglang_engine import DynamoSGLangServerAdapter

            return DynamoSGLangServerAdapter(config, model_config, device_mesh, *args, **kwargs)
        return _NoopVllmRolloutAdapter(config, model_config, device_mesh)


class DynamoReplicaFactory:
    """Dispatch ``rollout.name=dynamo`` to ``DynamoVLLMReplica`` or ``DynamoSGLangReplica``."""

    def __new__(cls, replica_rank: int, config: Any, model_config: Any, *args: Any, **kwargs: Any):
        dyn_cfg = (getattr(config, "engine_kwargs", None) or {}).get("dynamo") or {}
        engine = str(dyn_cfg.get("engine", "vllm")).strip().lower()
        if engine == "sglang":
            from recipe.dynamo.sglang_engine import DynamoSGLangReplica

            return DynamoSGLangReplica(replica_rank, config, model_config, *args, **kwargs)
        if engine == "vllm":
            from recipe.dynamo.vllm_engine import DynamoVLLMReplica

            return DynamoVLLMReplica(replica_rank, config, model_config, *args, **kwargs)
        raise ValueError(f"Unsupported engine_kwargs.dynamo.engine={engine!r}; expected 'vllm' or 'sglang'.")


RolloutReplicaRegistry.register("dynamo", lambda: DynamoReplicaFactory)
_ROLLOUT_REGISTRY[("dynamo", "async")] = "recipe.dynamo.register.DynamoServerAdapter"
