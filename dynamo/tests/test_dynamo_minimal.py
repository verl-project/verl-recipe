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

"""Unit tests for the 5-file Slime-style minimal Dynamo rollout integration."""

from __future__ import annotations

import asyncio
import base64
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from recipe.dynamo import register  # noqa: F401
from recipe.dynamo.dynamo_frontend import DynamoFrontendServer, build_thunderagent_policy
from recipe.dynamo.vllm_engine import (
    DynamoShardActor,
    DynamoVllmControlClient,
    DynamoVLLMReplica,
    build_vllm_shard_cmd,
    json_safe_update_payload,
    resolve_vllm_weight_backend,
    uses_layerwise_vllm_reload,
)

from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.replica import RolloutReplicaRegistry

RECIPE_ROOT = Path(__file__).resolve().parents[1]


def _make_frontend(dynamo_cfg: dict | None = None, *, api: str = "completions") -> DynamoFrontendServer:
    fe = object.__new__(DynamoFrontendServer)
    fe.config = SimpleNamespace(
        max_model_len=1024,
        prompt_length=512,
        response_length=512,
        enable_rollout_routing_replay=False,
        engine_kwargs={"dynamo": dict(dynamo_cfg or {})},
    )
    fe.model_config = SimpleNamespace(local_path="/models/test-model", hf_config=SimpleNamespace())
    fe.replica_rank = 0
    fe._default_generate_api = api
    fe._host = "127.0.0.1"
    fe._etcd_port = 12379
    fe._nats_port = 14222
    fe._frontend_port = 18000
    fe._namespace = "verl_dynamo_test"
    fe._served_model_name = "test-model"
    fe._generation_resumed = asyncio.Event()
    fe._generation_resumed.set()
    fe._inflight_tasks = set()
    fe.global_steps = 3
    fe._http_session = None
    fe._http_lock = asyncio.Lock()
    return fe


def test_zero_monkeypatching_and_minimal_file_footprint() -> None:
    assert llm_server.LLMServerManager is LLMServerManager
    assert llm_server.LLMServerManager.__module__ == "verl.workers.rollout.llm_server"
    assert RolloutReplicaRegistry.get("dynamo") is register.DynamoReplicaFactory

    py_files = sorted(p.name for p in RECIPE_ROOT.glob("*.py"))
    assert py_files == [
        "__init__.py",
        "_verl_compat.py",
        "dynamo_frontend.py",
        "register.py",
        "sglang_engine.py",
        "vllm_engine.py",
    ]


def test_thunderagent_policy_and_frontend_cmd(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VERL_DYNAMO_LOG_DIR", str(tmp_path))
    fe = _make_frontend(
        {
            "router_mode": "kv",
            "router_session_affinity_ttl_secs": 600,
            "thunderagent": {
                "enabled": True,
                "router_block_size": 32,
                "parameters": {"pause_threshold": 0.9, "session_retention_seconds": 600},
            },
        }
    )
    cmd = fe._build_frontend_cmd()
    assert "--router-session-affinity-mode" in cmd
    assert cmd[cmd.index("--router-session-affinity-mode") + 1] == "soft"
    policy_path = Path(cmd[cmd.index("--router-policy-config") + 1])
    policy = yaml.safe_load(policy_path.read_text())
    assert policy["request_classifier"]["type"] == "thunderagent"
    assert policy["request_classifier"]["parameters"]["pause_threshold"] == 0.9

    # Deprecated scheduler_interval_seconds removed in ai-dynamo#18443 fails fast
    with pytest.raises(ValueError, match="ai-dynamo#18443"):
        build_thunderagent_policy(
            {"thunderagent": {"enabled": True, "parameters": {"scheduler_interval_seconds": 5}}},
            router_mode="kv",
        )

    # Non-kv router_mode rejected with ThunderAgent
    with pytest.raises(ValueError, match="router_mode='kv'"):
        build_thunderagent_policy({"thunderagent": {"enabled": True}}, router_mode="round-robin")


def test_vllm_cmd_reload_gating_and_ipc_pickling() -> None:
    cfg = SimpleNamespace(
        gpu_memory_utilization=0.5,
        max_model_len=1024,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        dtype="bfloat16",
        enforce_eager=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        engine_kwargs={"dynamo": {"thunderagent": {"enabled": True, "router_block_size": 32}}},
    )
    mcfg = SimpleNamespace(local_path="/models/qwen", trust_remote_code=True, lora=None)
    cmd = build_vllm_shard_cmd(cfg, mcfg, served_model_name="qwen", tp=2, wt_backend="ipc")
    assert cmd[:3] == [sys.executable, "-m", "dynamo.vllm"]
    assert "--enable-rl" in cmd
    assert "--weight-transfer-config" in cmd
    assert cmd[-2:] == ["--block-size", "32"]

    assert resolve_vllm_weight_backend("vllm_ipc") == "ipc"
    assert resolve_vllm_weight_backend("vllm_nccl") == "nccl"
    assert uses_layerwise_vllm_reload(cfg, mcfg, "ipc") is False
    assert uses_layerwise_vllm_reload(cfg, mcfg, "sharded_rdt") is True
    lora_mcfg = SimpleNamespace(local_path="/models/qwen", lora={"rank": 8, "merge": False})
    assert uses_layerwise_vllm_reload(cfg, lora_mcfg, "ipc") is True

    raw_handles = {"gpu-uuid-0": ("cuda_ipc", b"bytes")}
    encoded = json_safe_update_payload({"names": ["w"], "ipc_handles": raw_handles})
    assert "ipc_handles" not in encoded
    assert pickle.loads(base64.b64decode(encoded["ipc_handles_pickled"])) == raw_handles


@pytest.mark.asyncio
async def test_vllm_control_client_wake_up_coalescing(monkeypatch) -> None:
    calls = []
    client = DynamoVllmControlClient("http://127.0.0.1:11000")

    async def fake_post(route: str, body=None, timeout_s=None):
        calls.append((route, body))
        return {"status": "ok"}

    monkeypatch.setattr(client, "post", fake_post)
    await client.sleep(level=2)
    await client.wake_up(tags=["weights"])
    await client.wake_up(tags=["kv_cache"])
    assert calls == [
        ("control/sleep", {"level": 2}),
        ("control/wake_up", {"tags": ["weights", "kv_cache"]}),
    ]


@pytest.mark.asyncio
async def test_frontend_pause_gate_and_response_parsers() -> None:
    fe = _make_frontend({"router_session_affinity_ttl_secs": 600})
    assert fe._headers("traj-7", "req-1") == {"X-Request-Id": "req-1", "x-dynamo-session-id": "traj-7"}

    await fe.pause_gate()
    aborted = await fe.generate([1, 2], {"logprobs": True}, "req-1")
    assert aborted.stop_reason == "aborted"
    assert aborted.token_ids == []

    await fe.resume_gate()
    comp_out = fe._parse_completions_response(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "nvext": {"engine_data": {"completion_token_ids": [11, 12], "completion_logprobs": [-0.1, -0.2]}},
                }
            ]
        },
        include_log_probs=True,
    )
    assert comp_out.token_ids == [11, 12]
    assert comp_out.log_probs == [-0.1, -0.2]
    assert comp_out.extra_fields["global_steps"] == 3


@pytest.mark.asyncio
async def test_stock_llm_server_manager_drives_multi_replica_vllm_pool(monkeypatch) -> None:
    shards = [DynamoShardActor(f"http://127.0.0.1:{11000 + i}") for i in range(4)]

    async def fake_launch_pool(self: DynamoVLLMReplica, ordered: list[DynamoVLLMReplica], *, worker_group) -> None:
        for idx, rep in enumerate(ordered):
            rep._is_pool_leader = idx == 0
            rep._server_address = "10.0.0.1:8000"
            rep._server_handle = "fe_handle"
            rep.workers = worker_group.workers[idx * 2 : (idx + 1) * 2]
            rep._shard_actor = shards[idx]

    monkeypatch.setattr(DynamoVLLMReplica, "_launch_pool", fake_launch_pool)

    rollout_cfg = SimpleNamespace(
        name="dynamo",
        tensor_model_parallel_size=2,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_parallel_size=1,
        prefix_cache_namespace=None,
        n_gpus_per_node=8,
        nnodes=1,
        disaggregation=SimpleNamespace(enabled=False),
        trace=SimpleNamespace(enable_otel=False),
        prometheus=SimpleNamespace(enable=False),
        disable_log_stats=True,
        checkpoint_engine=SimpleNamespace(backend="vllm_ipc"),
        engine_kwargs={"dynamo": {"engine": "vllm"}},
    )
    cfg = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout_cfg, model=SimpleNamespace()))
    wg = SimpleNamespace(world_size=8, workers=[f"w{i}" for i in range(8)])

    mgr = LLMServerManager(config=cfg, worker_group=wg)
    await mgr._initialize_llm_servers()

    assert len(mgr.rollout_replicas) == 4
    assert mgr.server_addresses == ["10.0.0.1:8000"]
    assert [r.get_weight_transfer_targets() for r in mgr.rollout_replicas] == [[(s, 2)] for s in shards]


def test_replica_rejects_sharded_nixl_and_non_native_backend_on_vllm(monkeypatch) -> None:
    monkeypatch.setattr(
        "recipe.dynamo.vllm_engine.RolloutReplica.__init__",
        lambda self, r, cfg, mcfg, gpus=8, *a, **kw: setattr(self, "config", cfg),
    )
    with pytest.raises(ValueError, match="vllm_nccl_m2n"):
        DynamoVLLMReplica(
            0,
            SimpleNamespace(
                checkpoint_engine=SimpleNamespace(backend="sharded_nixl"),
                engine_kwargs={"dynamo": {"engine": "vllm"}},
            ),
            SimpleNamespace(),
        )
    with pytest.raises(ValueError, match="native checkpoint_engine.backend"):
        DynamoVLLMReplica(
            0,
            SimpleNamespace(
                checkpoint_engine=SimpleNamespace(backend="naive"),
                engine_kwargs={"dynamo": {"engine": "vllm"}},
            ),
            SimpleNamespace(),
        )


def test_vllm_native_inference_v1_generate_response_parser() -> None:
    fe = _make_frontend(api="vllm_generate")
    assert fe._generate_api() == "vllm_generate"
    out = fe._parse_vllm_generate_response(
        {
            "output_mode": "tokens",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "token_ids": [101, 102],
                    "logprobs": {
                        "content": [
                            {"token_id": 101, "logprob": -0.25, "rank": 1, "top_logprobs": []},
                            {"token_id": 102, "logprob": -0.5, "rank": 1, "top_logprobs": []},
                        ]
                    },
                }
            ],
        },
        include_log_probs=True,
    )
    assert out.token_ids == [101, 102]
    assert out.log_probs == [-0.25, -0.5]
    assert out.stop_reason == "stop"
    assert out.extra_fields["global_steps"] == 3


def test_resolve_disagg_roles_and_vllm_pd_cmd() -> None:
    from recipe.dynamo.dynamo_frontend import resolve_disagg_roles

    assert resolve_disagg_roles({}, 4) == (["agg", "agg", "agg", "agg"], 4, 0, "nixl")
    roles, n_gen, n_pre, backend = resolve_disagg_roles(
        {"disaggregation": {"enabled": True, "prefill_replicas": 1, "transfer_backend": "nixl"}},
        3,
    )
    assert (roles, n_gen, n_pre, backend) == (["prefill", "decode", "decode"], 2, 1, "nixl")
    with pytest.raises(ValueError, match="prefill_replicas"):
        resolve_disagg_roles({"disaggregation": {"enabled": True, "prefill_replicas": 2}}, 2)

    cfg = SimpleNamespace(
        gpu_memory_utilization=0.5,
        max_model_len=2048,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        dtype="bfloat16",
        enforce_eager=True,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        engine_kwargs={"dynamo": {}},
    )
    mcfg = SimpleNamespace(local_path="/m", trust_remote_code=False)
    pre_cmd = build_vllm_shard_cmd(cfg, mcfg, served_model_name="m", tp=1, wt_backend="ipc", disagg_role="prefill")
    dec_cmd = build_vllm_shard_cmd(cfg, mcfg, served_model_name="m", tp=1, wt_backend="ipc", disagg_role="decode")
    assert pre_cmd[pre_cmd.index("--disaggregation-mode") + 1] == "prefill"
    assert '"kv_role": "kv_producer"' in pre_cmd[pre_cmd.index("--kv-transfer-config") + 1]
    assert dec_cmd[dec_cmd.index("--disaggregation-mode") + 1] == "decode"
    assert '"kv_role": "kv_consumer"' in dec_cmd[dec_cmd.index("--kv-transfer-config") + 1]
