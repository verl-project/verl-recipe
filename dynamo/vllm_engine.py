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

"""Dynamo x vLLM rollout: stock dynamo.vllm + /engine/* HTTP control + 1-hop WeightTransferEngine."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import pickle
import subprocess
import sys
from typing import Any, Optional

import aiohttp
import ray
from omegaconf import DictConfig
from ray.actor import ActorHandle

from verl.single_controller.ray import RayResourcePool, ResourcePoolManager
from verl.workers.rollout.replica import RolloutMode, RolloutReplica

from ._verl_compat import get_device_name, is_npu_available, is_valid_ipv6_address, omega_conf_to_dataclass
from .dynamo_frontend import DynamoFrontendServer, allocate_free_port, resolve_disagg_roles

logger = logging.getLogger(__name__)

VLLM_NATIVE_WEIGHT_BACKENDS = {
    "vllm_ipc": "ipc",
    "vllm_nccl": "nccl",
    "vllm_sharded_rdt": "sharded_rdt",
    "vllm_nccl_m2n": "nccl_m2n",
    "vllm_sparse_nccl": "sparse_nccl",
}


def resolve_vllm_weight_backend(ce_backend: Optional[str], dynamo_cfg: Optional[dict] = None) -> Optional[str]:
    explicit = (dynamo_cfg or {}).get("weight_transfer_backend")
    if explicit:
        return str(explicit)
    return VLLM_NATIVE_WEIGHT_BACKENDS.get(str(ce_backend or ""))


def json_safe_update_payload(update_info: Any) -> Any:
    def _one(info: dict[str, Any]) -> dict[str, Any]:
        ipc_handles = info.get("ipc_handles")
        if ipc_handles is None or info.get("ipc_handles_pickled"):
            return info
        encoded = {k: v for k, v in info.items() if k != "ipc_handles"}
        encoded["ipc_handles_pickled"] = base64.b64encode(pickle.dumps(ipc_handles)).decode("ascii")
        return encoded

    if isinstance(update_info, list):
        return [_one(x) if isinstance(x, dict) else x for x in update_info]
    return _one(update_info) if isinstance(update_info, dict) else update_info


class DynamoVllmControlClient:
    """Async HTTP client for one ``dynamo.vllm`` shard's ``$DYN_SYSTEM_PORT/engine/*`` routes."""

    def __init__(self, base_url: str, timeout_s: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._session: Optional[aiohttp.ClientSession] = None
        self._awake_kv: bool = True

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=16))
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def post(self, route: str, body: Optional[dict] = None, timeout_s: Optional[float] = None) -> dict:
        url = f"{self.base_url}/engine/{route.lstrip('/')}"
        session = await self._get_session()
        timeout = aiohttp.ClientTimeout(total=timeout_s or self.timeout_s)
        async with session.post(url, json=body if body is not None else {}, timeout=timeout) as resp:
            raw = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"dynamo.vllm {url} returned HTTP {resp.status}: {raw[:500]}")
        data = json.loads(raw) if raw.strip() else {}
        if isinstance(data, dict) and data.get("status") == "error":
            raise RuntimeError(f"dynamo.vllm {url} returned error: {data}")
        return data if isinstance(data, dict) else {"result": data}

    async def wait_ready(self, timeout_s: float = 600.0) -> None:
        deadline = asyncio.get_event_loop().time() + timeout_s
        last = "no attempt"
        while asyncio.get_event_loop().time() < deadline:
            try:
                await self.post("liveness_probe", {}, timeout_s=10.0)
                return
            except Exception as exc:
                last = f"{type(exc).__name__}: {str(exc)[:200]}"
                await asyncio.sleep(1.0)
        raise RuntimeError(f"dynamo.vllm control routes at {self.base_url} not ready after {timeout_s}s ({last})")

    async def sleep(self, level: int = 2) -> dict:
        self._awake_kv = False
        return await self.post("control/sleep", {"level": int(level)})

    async def wake_up(self, tags: Optional[list[str]] = None) -> dict:
        if tags == ["kv_cache"] and self._awake_kv:
            return {"status": "ok", "coalesced": True}
        payload: dict[str, Any] = {}
        if tags == ["weights"]:
            payload["tags"] = ["weights", "kv_cache"]
            self._awake_kv = True
        elif tags is not None:
            payload["tags"] = list(tags)
            if "kv_cache" in tags:
                self._awake_kv = True
        else:
            self._awake_kv = True
        return await self.post("control/wake_up", payload)

    async def pause_generation(self, mode: str = "abort", clear_cache: bool = False) -> dict:
        return await self.post("pause_generation", {"mode": mode, "clear_cache": bool(clear_cache)})

    async def resume_generation(self) -> dict:
        return await self.post("resume_generation", {})

    async def flush_cache(self) -> dict:
        return await self.post("flush_cache", {})

    async def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> dict:
        return await self.post(
            "init_weights_update_group", {"engine_rpc": "init_weight_transfer_engine", "init_info": init_info}
        )

    async def shutdown_weight_transfer_engine(self) -> dict:
        self._awake_kv = False
        return await self.post("destroy_weights_update_group", {"engine_rpc": "shutdown_weight_transfer_engine"})

    async def start_weight_update(self) -> dict:
        return await self.post(
            "update_weights_from_distributed",
            {"engine_rpc": "start_weight_update", "allow_unpaused": True, "reset_prefix_cache": False},
        )

    async def update_weights(self, update_info: Any) -> dict:
        return await self.post(
            "update_weights_from_distributed",
            {
                "engine_rpc": "update_weights",
                "allow_unpaused": True,
                "reset_prefix_cache": False,
                "update_info": json_safe_update_payload(update_info),
            },
        )

    async def finish_weight_update(self, weight_version: Optional[str] = None) -> dict:
        res = await self.post(
            "update_weights_from_distributed",
            {"engine_rpc": "finish_weight_update", "allow_unpaused": True, "reset_prefix_cache": False},
        )
        if weight_version is not None:
            await self.post("set_weight_version", {"weight_version": weight_version})
        return res


class _GpuReservationActor:
    def get_gpu_id(self) -> str:
        ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
        return str(ids[0]) if ids else os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]


class DynamoShardActor:
    """Per-shard Ray actor implementing ``VerlRayVLLMWeightSyncClient``'s server-handle protocol."""

    def __init__(
        self, control_url: str, frontend_actor: Optional[ActorHandle] = None, timeout_s: float = 600.0
    ) -> None:
        self._client = DynamoVllmControlClient(control_url, timeout_s=timeout_s)
        self._frontend_actor = frontend_actor

    async def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> Any:
        return await self._client.init_weight_transfer_engine(init_info)

    async def shutdown_weight_transfer_engine(self) -> Any:
        return await self._client.shutdown_weight_transfer_engine()

    async def start_weight_update(self) -> Any:
        return await self._client.start_weight_update()

    async def update_weights(self, update_info: Any) -> Any:
        return await self._client.update_weights(update_info)

    async def finish_weight_update(self, weight_version: Optional[str] = None) -> Any:
        return await self._client.finish_weight_update(weight_version)

    async def wake_up(self, tags: Optional[list[str]] = None) -> dict:
        res = await self._client.wake_up(tags=tags)
        if self._frontend_actor is not None and (tags is None or "kv_cache" in tags):
            await self._frontend_actor.resume_gate.remote()
        return res

    async def reset_wake_state(self) -> None:
        self._client._awake_kv = False

    async def clear_kv_cache(self) -> dict:
        return await self._client.flush_cache()

    async def set_global_steps(self, global_steps: int) -> None:
        if self._frontend_actor is not None:
            await self._frontend_actor.set_global_steps.remote(global_steps)


def uses_layerwise_vllm_reload(config: Any, model_config: Any, wt_backend: Optional[str]) -> bool:
    if is_npu_available or wt_backend == "sharded_rdt":
        return True
    dyn_cfg = (config.engine_kwargs or {}).get("dynamo") or {}
    extra = [str(x) for x in (dyn_cfg.get("extra_args") or [])]
    if dyn_cfg.get("quantization"):
        return True
    for i, arg in enumerate(extra):
        if arg == "--quantization" and i + 1 < len(extra) and extra[i + 1].lower() not in {"", "none", "null"}:
            return True
        if arg.startswith("--quantization=") and arg.partition("=")[2].lower() not in {"", "none", "null"}:
            return True
    lora = getattr(model_config, "lora", None) or {}
    rank = lora.get("rank", 0) if hasattr(lora, "get") else getattr(lora, "rank", 0)
    rank = rank or getattr(model_config, "lora_rank", 0) or 0
    merge = bool(lora.get("merge", False) if hasattr(lora, "get") else getattr(lora, "merge", False))
    return (int(rank) > 0 and not merge) or any(
        a == "--enable-lora" or a.lower().startswith("--enable-lora=true") for a in extra
    )


def build_vllm_shard_cmd(
    config: Any,
    model_config: Any,
    *,
    served_model_name: str,
    tp: int,
    wt_backend: str,
    kv_events_config_json: Optional[str] = None,
    disagg_role: str = "agg",
) -> list[str]:
    dyn_cfg = dict((config.engine_kwargs or {}).get("dynamo") or {})
    vllm_cfg = dict(dyn_cfg.get("vllm") or {})
    extra = [str(x) for x in (dyn_cfg.get("extra_args") or [])]

    cmd = [
        sys.executable,
        "-m",
        "dynamo.vllm",
        "--model",
        str(getattr(model_config, "local_path", None) or getattr(model_config, "path", "")),
        "--served-model-name",
        served_model_name,
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        str(config.gpu_memory_utilization),
    ]
    if config.max_model_len:
        cmd += ["--max-model-len", str(config.max_model_len)]
    if config.max_num_batched_tokens:
        cmd += ["--max-num-batched-tokens", str(config.max_num_batched_tokens)]
    if config.max_num_seqs:
        cmd += ["--max-num-seqs", str(config.max_num_seqs)]
    if config.dtype:
        cmd += ["--dtype", str(config.dtype)]
    if getattr(model_config, "trust_remote_code", False):
        cmd += ["--trust-remote-code"]
    if config.enforce_eager:
        cmd += ["--enforce-eager"]
    if config.enable_chunked_prefill:
        cmd += ["--enable-chunked-prefill"]
    if config.enable_prefix_caching:
        cmd += ["--enable-prefix-caching"]
    if config.enable_sleep_mode:
        cmd += ["--enable-sleep-mode"]

    if vllm_cfg.get("enable_rl", True) and not any(a == "--enable-rl" or a.startswith("--enable-rl=") for a in extra):
        cmd += ["--enable-rl"]
    if not any(a == "--weight-transfer-config" or a.startswith("--weight-transfer-config=") for a in extra):
        cmd += ["--weight-transfer-config", json.dumps({"backend": wt_backend})]

    exec_backend = dyn_cfg.get("distributed_executor_backend") or (
        "ray" if wt_backend == "sharded_rdt" else ("uni" if tp == 1 else "mp")
    )
    cmd += ["--distributed-executor-backend", str(exec_backend)]
    if disagg_role in ("prefill", "decode"):
        if not any(a == "--disaggregation-mode" or a.startswith("--disaggregation-mode=") for a in extra):
            cmd += ["--disaggregation-mode", disagg_role]
        if not any(a == "--kv-transfer-config" or a.startswith("--kv-transfer-config=") for a in extra):
            kv_role = "kv_producer" if disagg_role == "prefill" else "kv_consumer"
            cmd += ["--kv-transfer-config", json.dumps({"kv_connector": "NixlConnector", "kv_role": kv_role})]
    if kv_events_config_json:
        cmd += ["--kv-events-config", kv_events_config_json]
    cmd += extra

    ta_cfg = dyn_cfg.get("thunderagent") or {}
    if isinstance(ta_cfg, dict) and ta_cfg.get("enabled", False):
        blk = str(int(ta_cfg.get("router_block_size", 16)))
        if not any(a == "--block-size" or a.startswith("--block-size=") for a in cmd):
            cmd += ["--block-size", blk]
    return cmd


class DynamoVLLMNodeServer:
    """Per-node Ray actor spawning local ``dynamo.vllm`` shard subprocesses."""

    def __init__(
        self,
        config: Any,
        model_config: Any,
        *,
        discovery_env: dict[str, str],
        served_model_name: str,
        gpu_slices: list[Any],
        wt_backend: str,
    ) -> None:
        self.config = config
        self.model_config = (
            omega_conf_to_dataclass(model_config) if isinstance(model_config, DictConfig) else model_config
        )
        self._discovery_env = discovery_env
        self._served_model_name = served_model_name
        self._gpu_slices = gpu_slices
        self._wt_backend = wt_backend
        self._host = ray.util.get_node_ip_address().strip("[]")
        self._procs: list[subprocess.Popen] = []
        self._log_fps: list[Any] = []
        self._control_urls: list[str] = []
        self._clients: Optional[list[DynamoVllmControlClient]] = None

    def _dynamo_cfg(self) -> dict[str, Any]:
        return dict((self.config.engine_kwargs or {}).get("dynamo") or {})

    def _control_clients(self) -> list[DynamoVllmControlClient]:
        if self._clients is None:
            timeout_s = float(self._dynamo_cfg().get("request_timeout_s", 600))
            self._clients = [DynamoVllmControlClient(u, timeout_s=timeout_s) for u in self._control_urls]
        return self._clients

    async def launch_shards(self) -> list[str]:
        tp = int(self.config.tensor_model_parallel_size)
        dyn_cfg = self._dynamo_cfg()
        enable_kv = bool(dyn_cfg.get("enable_kv_events", True)) and dyn_cfg.get("router_mode", "kv") == "kv"
        log_root = os.environ.get("VERL_DYNAMO_LOG_DIR", "/tmp")
        os.makedirs(log_root, exist_ok=True)
        url_host = f"[{self._host}]" if is_valid_ipv6_address(self._host) else self._host

        for slice_info in self._gpu_slices:
            shard_rank, cvd = slice_info[0], slice_info[1]
            disagg_role = slice_info[2] if len(slice_info) > 2 else "agg"
            sys_port = allocate_free_port()
            while sys_port >= 32768:
                sys_port = allocate_free_port()
            kv_json = None
            if enable_kv and disagg_role != "decode":
                kv_port = allocate_free_port()
                kv_json = json.dumps(
                    {
                        "enable_kv_cache_events": True,
                        "publisher": "zmq",
                        "topic": "kv-events",
                        "endpoint": f"tcp://*:{kv_port}",
                    }
                )
            env = os.environ.copy()
            env.update(self._discovery_env)
            vllm_port = allocate_free_port()
            env.update(
                {
                    "CUDA_VISIBLE_DEVICES": cvd,
                    "DYN_SYSTEM_PORT": str(sys_port),
                    "VLLM_PORT": str(vllm_port),
                    "VLLM_HOST_IP": self._host,
                    "MASTER_ADDR": self._host,
                    "MASTER_PORT": str(vllm_port),
                    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                    "VLLM_SKIP_P2P_CHECK": "1",
                    "VLLM_NO_USAGE_STATS": "1",
                    "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
                    "NCCL_CUMEM_ENABLE": "1" if self._wt_backend == "nccl_m2n" else "0",
                }
            )
            if disagg_role in ("prefill", "decode"):
                env["VLLM_NIXL_SIDE_CHANNEL_HOST"] = self._host
                env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(allocate_free_port())
            if not uses_layerwise_vllm_reload(self.config, self.model_config, self._wt_backend):
                env["VLLM_RELOAD_MODE"] = "direct"
            else:
                env.pop("VLLM_RELOAD_MODE", None)

            cmd = build_vllm_shard_cmd(
                self.config,
                self.model_config,
                served_model_name=self._served_model_name,
                tp=tp,
                wt_backend=self._wt_backend,
                kv_events_config_json=kv_json,
                disagg_role=disagg_role,
            )
            fp = open(os.path.join(log_root, f"verl_dynamo_vllm_shard{shard_rank}.log"), "w")
            self._log_fps.append(fp)
            logger.info(
                "[DynamoVLLM] starting shard %s (GPUs=%s, DYN_SYSTEM_PORT=%s): %s",
                shard_rank,
                cvd,
                sys_port,
                " ".join(cmd),
            )
            self._procs.append(subprocess.Popen(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT))
            self._control_urls.append(f"http://{url_host}:{sys_port}")

        await asyncio.gather(*[c.wait_ready() for c in self._control_clients()])
        return list(self._control_urls)

    async def sleep(self) -> None:
        mtp = getattr(self.config, "mtp", None)
        mtp_on = bool(mtp and getattr(mtp, "enable", False) and getattr(mtp, "enable_rollout", False))
        level = 1 if (mtp_on or self._wt_backend == "sparse_nccl") else 2
        await asyncio.gather(*[c.sleep(level=level) for c in self._control_clients()])

    async def wake_up(self) -> None:
        await asyncio.gather(*[c.wake_up() for c in self._control_clients()])

    async def release_kv_cache(self) -> None:
        await asyncio.gather(*[c.flush_cache() for c in self._control_clients()])

    async def resume_kv_cache(self) -> None:
        return None

    async def clear_kv_cache(self) -> None:
        await asyncio.gather(*[c.flush_cache() for c in self._control_clients()])

    async def abort_all_requests(self, reject_request: bool = False) -> None:
        await asyncio.gather(*[c.pause_generation(mode="abort") for c in self._control_clients()])

    async def resume_generation(self) -> None:
        await asyncio.gather(*[c.resume_generation() for c in self._control_clients()])


_VLLM_POOLS: dict[tuple, list[DynamoVLLMReplica]] = {}
_VLLM_EVENTS: dict[tuple, tuple[asyncio.Event, asyncio.Event]] = {}


class DynamoVLLMReplica(RolloutReplica):
    """1-hop native vLLM 0.34 replica coordinated across stock ``LLMServerManager`` replicas."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        ce_backend = getattr(getattr(self.config, "checkpoint_engine", None), "backend", None)
        if ce_backend == "sharded_nixl":
            raise ValueError("engine=vllm does not support sharded_nixl; use 'vllm_nccl_m2n' or 'vllm_sharded_rdt'.")
        wt_backend = resolve_vllm_weight_backend(ce_backend, (self.config.engine_kwargs or {}).get("dynamo"))
        if wt_backend is None:
            raise ValueError(
                f"engine=vllm requires a vLLM 0.34+ native checkpoint_engine.backend "
                f"({sorted(VLLM_NATIVE_WEIGHT_BACKENDS)}), got {ce_backend!r}"
            )
        self._wt_backend = wt_backend
        self._is_pool_leader: bool = True
        self._frontend_actor: Optional[ActorHandle] = None
        self._shard_actor: Optional[ActorHandle] = None

    async def init_hybrid(self, worker_group: Any) -> None:
        self.rollout_mode = RolloutMode.HYBRID
        expected = max(1, worker_group.world_size // self.world_size)
        key = ("hybrid", id(worker_group), self.is_reward_model, self.is_teacher_model, self.name_suffix)
        await self._coordinate(key, expected, worker_group=worker_group)

    async def init_standalone(self, resource_pool: Any = None) -> None:
        self.rollout_mode = RolloutMode.STANDALONE
        total_gpus = max(1, int(self.config.nnodes)) * int(self.gpus_per_node)
        expected = max(1, total_gpus // self.world_size)
        key = ("standalone", id(self.config), self.is_reward_model, self.is_teacher_model, self.name_suffix)
        await self._coordinate(key, expected, worker_group=None)

    async def _coordinate(self, key: tuple, expected: int, *, worker_group: Any) -> None:
        if key not in _VLLM_POOLS:
            _VLLM_POOLS[key] = []
            _VLLM_EVENTS[key] = (asyncio.Event(), asyncio.Event())
        pool = _VLLM_POOLS[key]
        arrived_ev, done_ev = _VLLM_EVENTS[key]
        pool.append(self)
        if len(pool) == expected:
            arrived_ev.set()
        await arrived_ev.wait()

        ordered = sorted(pool, key=lambda r: r.replica_rank)
        if self is ordered[0]:
            try:
                await self._launch_pool(ordered, worker_group=worker_group)
            finally:
                _VLLM_POOLS.pop(key, None)
                _VLLM_EVENTS.pop(key, None)
                done_ev.set()
        else:
            await done_ev.wait()

    async def _launch_pool(self, ordered: list[DynamoVLLMReplica], *, worker_group: Any) -> None:
        tp = int(self.config.tensor_model_parallel_size)
        if worker_group is not None:
            all_workers = list(worker_group.workers)
            infos = await asyncio.gather(
                *[
                    w.__ray_call__.remote(
                        lambda s: (
                            ray.get_runtime_context().get_node_id(),
                            os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                        )
                    )
                    for w in all_workers
                ]
            )
            worker_nodes_gpus = [(nid, cvd.split(",")[0].strip()) for nid, cvd in infos]
        else:
            pool_name = f"dynamo_vllm_pool_{self.replica_rank}{self.name_suffix}"
            rpm = ResourcePoolManager(
                resource_pool_spec={pool_name: [int(self.gpus_per_node)] * max(1, int(self.config.nnodes))},
                mapping=None,
                max_colocate_count=2,
            )
            rpm.create_resource_pool()
            rpool: RayResourcePool = rpm.resource_pool_dict[pool_name]
            pgs = rpool.get_placement_groups(device_name=get_device_name())
            lease_cls = ray.remote(num_gpus=1, num_cpus=0)(_GpuReservationActor)
            all_workers = []
            for pg in pgs:
                for b_idx in range(pg.bundle_count):
                    all_workers.append(
                        lease_cls.options(
                            scheduling_strategy=ray.util.scheduling_strategies.PlacementGroupSchedulingStrategy(
                                placement_group=pg,
                                placement_group_bundle_index=b_idx,
                                placement_group_capture_child_tasks=False,
                            )
                        ).remote()
                    )
            gpu_ids = await asyncio.gather(*[a.get_gpu_id.remote() for a in all_workers])
            node_ids = await asyncio.gather(
                *[a.__ray_call__.remote(lambda s: ray.get_runtime_context().get_node_id()) for a in all_workers]
            )
            worker_nodes_gpus = list(zip(node_ids, gpu_ids, strict=True))

        fe_cls = ray.remote(num_cpus=1, max_concurrency=getattr(self.config, "ray_actor_max_concurrency", 1024))(
            DynamoFrontendServer
        )
        fe_actor = fe_cls.options(name=f"dynamo_frontend_vllm_{self.replica_rank}{self.name_suffix}").remote(
            self.config,
            self.model_config,
            replica_rank=self.replica_rank,
            default_generate_api="vllm_generate",
        )
        disc = await fe_actor.start.remote()
        disc_env = {
            "ETCD_ENDPOINTS": disc["ETCD_ENDPOINTS"],
            "NATS_SERVER": disc["NATS_SERVER"],
            "DYN_NAMESPACE": disc["DYN_NAMESPACE"],
            "DYN_DISCOVERY_BACKEND": "etcd",
            "DYN_ENABLE_RL": "true",
        }
        fe_host, fe_port = disc["host"], disc["frontend_port"]
        fe_addr = f"[{fe_host}]:{fe_port}" if is_valid_ipv6_address(fe_host) else f"{fe_host}:{fe_port}"

        dyn_cfg = dict((self.config.engine_kwargs or {}).get("dynamo") or {})
        roles, expected_gen, expected_pre, _ = resolve_disagg_roles(dyn_cfg, len(ordered))

        node_order: list[str] = []
        node_slices: dict[str, list[tuple[int, str, str]]] = {}
        for shard_idx, rep in enumerate(ordered):
            chunk = worker_nodes_gpus[shard_idx * tp : (shard_idx + 1) * tp]
            nid = chunk[0][0]
            if nid not in node_slices:
                node_order.append(nid)
                node_slices[nid] = []
            cvd = ",".join(g for _, g in chunk)
            node_slices[nid].append((rep.replica_rank, cvd, roles[shard_idx]))

        node_cls = ray.remote(num_cpus=1, max_concurrency=getattr(self.config, "ray_actor_max_concurrency", 1024))(
            DynamoVLLMNodeServer
        )
        node_servers: list[ActorHandle] = []
        for n_idx, nid in enumerate(node_order):
            ns = node_cls.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=nid, soft=False
                ),
                name=f"dynamo_vllm_node_{self.replica_rank}_{n_idx}{self.name_suffix}",
            ).remote(
                self.config,
                self.model_config,
                discovery_env=disc_env,
                served_model_name=disc["served_model_name"],
                gpu_slices=node_slices[nid],
                wt_backend=self._wt_backend,
            )
            node_servers.append(ns)

        per_node_urls = await asyncio.gather(*[ns.launch_shards.remote() for ns in node_servers])
        await fe_actor.wait_ready.remote(expected_workers=expected_gen, expected_prefill=expected_pre)

        timeout_s = float(((self.config.engine_kwargs or {}).get("dynamo") or {}).get("request_timeout_s", 600))
        shard_cls = ray.remote(num_cpus=0)(DynamoShardActor)
        flat_urls = [(nid, url) for nid, urls in zip(node_order, per_node_urls, strict=True) for url in urls]

        for idx, (rep, (nid, url)) in enumerate(zip(ordered, flat_urls, strict=True)):
            rep._is_pool_leader = idx == 0
            rep._frontend_actor = fe_actor
            rep._server_address = fe_addr
            rep._server_handle = fe_actor
            rep.workers = all_workers[idx * tp : (idx + 1) * tp]
            rep.servers = list(node_servers) if idx == 0 else []
            rep._shard_actor = shard_cls.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=nid, soft=True
                ),
                name=f"dynamo_vllm_shard_{rep.replica_rank}{rep.name_suffix}",
            ).remote(url, frontend_actor=fe_actor, timeout_s=timeout_s)

    def get_request_server_endpoints(self) -> list[tuple[str, ActorHandle]]:
        return [(self._server_address, self._server_handle)] if self._is_pool_leader else []

    def get_metrics_server_endpoints(self) -> list[tuple[str, dict[str, Any]]]:
        return [(self._server_address, {"replica": self.replica_rank})] if self._is_pool_leader else []

    def get_weight_transfer_targets(self) -> list[tuple[ActorHandle, int]]:
        return [(self._shard_actor, self.world_size)] if self._shard_actor is not None else []

    async def sleep(self) -> None:
        if self.servers:
            await asyncio.gather(*[s.sleep.remote() for s in self.servers])
        if self._shard_actor is not None:
            await self._shard_actor.reset_wake_state.remote()

    async def wake_up(self) -> None:
        if self.servers:
            await asyncio.gather(*[s.wake_up.remote() for s in self.servers])
        if self._is_pool_leader and self._frontend_actor is not None:
            await self._frontend_actor.resume_gate.remote()

    async def abort_all_requests(self, reject_request: bool = False) -> None:
        if self._is_pool_leader and self._frontend_actor is not None:
            await self._frontend_actor.pause_gate.remote()
        if self.servers:
            await asyncio.gather(*[s.abort_all_requests.remote(reject_request=reject_request) for s in self.servers])

    async def resume_generation(self) -> None:
        if self.servers:
            await asyncio.gather(*[s.resume_generation.remote() for s in self.servers])
        if self._is_pool_leader and self._frontend_actor is not None:
            await self._frontend_actor.resume_gate.remote()

    async def launch_servers(self) -> None:
        raise RuntimeError("Use DynamoVLLMReplica.init_hybrid() or init_standalone() via verl's LLMServerManager.")
