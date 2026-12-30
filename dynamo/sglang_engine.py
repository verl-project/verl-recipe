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

"""Dynamo x SGLang rollout: inherits stock verl SGLangReplica + attaches dynamo.sglang.sidecar."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from typing import Any, Generator, Optional

import ray
from ray.actor import ActorHandle

try:
    from verl.workers.rollout.sglang.async_sglang_server import SGLangHttpServer, SGLangReplica
    from verl.workers.rollout.sglang.sglang_rollout import ServerAdapter as _SGLangServerAdapter
except ModuleNotFoundError:
    from verl.workers.rollout.sglang_rollout.async_sglang_server import SGLangHttpServer, SGLangReplica
    from verl.workers.rollout.sglang_rollout.sglang_rollout import ServerAdapter as _SGLangServerAdapter

from ._verl_compat import is_valid_ipv6_address
from .dynamo_frontend import DynamoFrontendServer, allocate_free_port, resolve_disagg_roles

logger = logging.getLogger(__name__)


class DynamoSGLangHttpServer(SGLangHttpServer):
    """Stock verl ``SGLangHttpServer`` exposing SGLang's native gRPC port to ``dynamo.sglang.sidecar``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._sidecar_proc: Optional[subprocess.Popen] = None
        self._sidecar_log_fp: Any = None
        self._grpc_handle: Any = None

    def _dynamo_cfg(self) -> dict[str, Any]:
        return dict((self.config.engine_kwargs or {}).get("dynamo") or {})

    async def launch_server(self, master_address: str = None, master_port: int = None) -> None:
        from sglang.srt.entrypoints.engine import Engine

        dyn_cfg = self._dynamo_cfg()
        sgl_kwargs = dict((self.config.engine_kwargs or {}).get("sglang") or {})
        url_host = f"[{self._server_address}]" if is_valid_ipv6_address(self._server_address) else self._server_address
        pd_role = os.environ.get("VERL_DYNAMO_PD_ROLE") or (
            self._disaggregation_role if self._disaggregation_role in ("prefill", "decode") else "agg"
        )
        if pd_role in ("prefill", "decode"):
            if hasattr(self, "_prepend_cu12_lib_to_ld_library_path"):
                self._prepend_cu12_lib_to_ld_library_path()
            sgl_kwargs.setdefault("disaggregation_mode", pd_role)
            sgl_kwargs.setdefault("disaggregation_transfer_backend", os.environ.get("VERL_DYNAMO_PD_BACKEND", "nixl"))
            sgl_kwargs.setdefault(
                "disaggregation_bootstrap_port",
                int(os.environ.get("VERL_DYNAMO_PD_BOOTSTRAP_PORT") or allocate_free_port()),
            )

        sgl_kwargs["skip_tokenizer_init"] = False
        http_port = allocate_free_port()
        grpc_port = allocate_free_port()
        sgl_kwargs["host"] = self._server_address
        sgl_kwargs["port"] = http_port
        sgl_kwargs["incremental_streaming_output"] = True
        sgl_kwargs.setdefault("served_model_name", os.environ.get("VERL_DYNAMO_SERVED_MODEL", ""))

        ta_cfg = dyn_cfg.get("thunderagent") or {}
        if isinstance(ta_cfg, dict) and ta_cfg.get("enabled", False):
            sgl_kwargs.setdefault("page_size", int(ta_cfg.get("router_block_size", 16)))

        if dyn_cfg.get("router_mode", "kv") == "kv":
            sgl_sub = dyn_cfg.get("sglang") or {}
            sgl_kwargs.setdefault("page_size", int(sgl_sub.get("page_size") or 16))
        if (
            self.node_rank == 0
            and pd_role != "decode"
            and bool(dyn_cfg.get("enable_kv_events", True))
            and dyn_cfg.get("router_mode", "kv") == "kv"
        ):
            kv_port = allocate_free_port()
            sgl_kwargs.setdefault(
                "kv_events_config",
                json.dumps({"publisher": "zmq", "topic": "kv-events", "endpoint": f"tcp://{url_host}:{kv_port}"}),
            )

        new_ek = dict(self.config.engine_kwargs or {})
        new_ek["sglang"] = sgl_kwargs
        object.__setattr__(self.config, "engine_kwargs", new_ek)

        captured_sched_info: dict[str, Any] = {}
        orig_launch = Engine._launch_subprocesses

        def _capturing_launch(*a: Any, **kw: Any) -> Any:
            ret = orig_launch(*a, **kw)
            if len(ret) >= 4 and hasattr(ret[3], "scheduler_infos") and ret[3].scheduler_infos:
                captured_sched_info.update(ret[3].scheduler_infos[0])
            elif len(ret) >= 3 and isinstance(ret[2], dict):
                captured_sched_info.update(ret[2])
            return ret

        try:
            import verl.workers.rollout.sglang.async_sglang_server as _asgl_mod
        except ModuleNotFoundError:
            import verl.workers.rollout.sglang_rollout.async_sglang_server as _asgl_mod
        import uvicorn

        orig_run_uvicorn = _asgl_mod.run_uvicorn

        async def _run_uvicorn_fixed_port(app_obj: Any, srv_args: Any, srv_addr: str):
            app_obj.server_args = srv_args
            cfg = uvicorn.Config(app_obj, host=srv_addr, port=int(srv_args.port), log_level="warning")
            srv = uvicorn.Server(cfg)
            task = asyncio.create_task(srv.serve())
            while not srv.started and not task.done():
                await asyncio.sleep(0.05)
            if task.done():
                await task
            return int(srv_args.port), task

        Engine._launch_subprocesses = _capturing_launch
        _asgl_mod.run_uvicorn = _run_uvicorn_fixed_port
        try:
            await super().launch_server(master_address=master_address, master_port=master_port)
        finally:
            Engine._launch_subprocesses = orig_launch
            _asgl_mod.run_uvicorn = orig_run_uvicorn

        if self.node_rank == 0:
            from sglang.srt.entrypoints.http_server import _start_native_grpc_server_for_runtime, app

            for target in (app.server_args, getattr(self.tokenizer_manager, "server_args", None)):
                if target is not None:
                    try:
                        object.__setattr__(target, "port", self._server_port)
                    except Exception:
                        pass
            try:
                from sglang.srt.runtime_context import get_serving

                object.__setattr__(get_serving(), "port", self._server_port)
            except Exception:
                pass

            self._grpc_handle = _start_native_grpc_server_for_runtime(
                server_args=app.server_args,
                tokenizer_manager=self.tokenizer_manager,
                template_manager=self.template_manager,
                scheduler_info=captured_sched_info,
                grpc_port=grpc_port,
            )

            sidecar_env = os.environ.copy()
            sidecar_env["CUDA_VISIBLE_DEVICES"] = ""
            sidecar_env["DYN_SYSTEM_PORT"] = "0"
            log_root = os.environ.get("VERL_DYNAMO_LOG_DIR", "/tmp")
            os.makedirs(log_root, exist_ok=True)
            log_path = os.path.join(log_root, f"verl_dynamo_sglang_r{self.replica_rank}_sidecar.log")
            self._sidecar_log_fp = open(log_path, "w")
            cmd = [
                sys.executable,
                "-m",
                "dynamo.sglang.sidecar",
                "--discovery-backend",
                "etcd",
                "--namespace",
                os.environ["DYN_NAMESPACE"],
                "--grpc-endpoint",
                f"http://{url_host}:{grpc_port}",
                "--grpc-startup-deadline-secs",
                "600",
            ]
            if pd_role == "prefill":
                cmd += ["--bootstrap-host", self._server_address]
            logger.info(
                "[DynamoSGLang] starting sidecar for replica %s (role=%s): %s",
                self.replica_rank,
                pd_role,
                " ".join(cmd),
            )
            self._sidecar_proc = subprocess.Popen(
                cmd, env=sidecar_env, stdout=self._sidecar_log_fp, stderr=subprocess.STDOUT
            )


class DynamoSGLangServerAdapter(_SGLangServerAdapter):
    """Delegates 100% of weight sync to stock verl SGLang ServerAdapter + updates frontend global_steps."""

    async def update_weights(
        self,
        weights: Generator[tuple[str, Any], None, None],
        global_steps: int = None,
        **kwargs: Any,
    ) -> None:
        await super().update_weights(weights, global_steps=global_steps, **kwargs)
        if global_steps is not None and int(os.environ.get("RANK", "0")) == 0:
            fe_name = f"dynamo_frontend_sglang_{self.replica_rank}"
            try:
                fe = ray.get_actor(fe_name)
                await fe.set_global_steps.remote(global_steps)
            except ValueError:
                pass


_SGLANG_POOLS: dict[tuple, list[DynamoSGLangReplica]] = {}
_SGLANG_EVENTS: dict[tuple, tuple[asyncio.Event, asyncio.Event]] = {}


class DynamoSGLangReplica(SGLangReplica):
    """Stock ``SGLangReplica`` fronted by one shared ``DynamoFrontendServer``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(DynamoSGLangHttpServer)
        self._is_pool_leader: bool = True
        self._frontend_actor: Optional[ActorHandle] = None
        self._frontend_address: Optional[str] = None
        self._discovery_env: dict[str, str] = {}

    def _get_server_env_vars(self, node_ids: list[str]) -> dict[str, str]:
        base = super()._get_server_env_vars(node_ids)
        base.update(self._discovery_env)
        for key in ("PATH", "PYTHONPATH", "VERL_DYNAMO_LOG_DIR"):
            if os.environ.get(key):
                base[key] = os.environ[key]
        return base

    async def init_hybrid(self, worker_group: Any) -> None:
        expected = max(1, worker_group.world_size // self.world_size)
        key = ("hybrid", id(worker_group), self.is_reward_model, self.is_teacher_model, self.name_suffix)
        await self._coordinate_launch(key, expected, lambda r: SGLangReplica.init_hybrid(r, worker_group))

    async def init_standalone(self, resource_pool: Any = None) -> None:
        total_gpus = max(1, int(self.config.nnodes)) * int(self.gpus_per_node)
        expected = max(1, total_gpus // self.world_size)
        key = ("standalone", id(self.config), self.is_reward_model, self.is_teacher_model, self.name_suffix)
        await self._coordinate_launch(key, expected, lambda r: SGLangReplica.init_standalone(r, resource_pool))

    async def _coordinate_launch(self, key: tuple, expected: int, super_init: Any) -> None:
        if key not in _SGLANG_POOLS:
            _SGLANG_POOLS[key] = []
            _SGLANG_EVENTS[key] = (asyncio.Event(), asyncio.Event())
        pool = _SGLANG_POOLS[key]
        arrived_ev, done_ev = _SGLANG_EVENTS[key]
        pool.append(self)
        if len(pool) == expected:
            arrived_ev.set()
        await arrived_ev.wait()

        ordered = sorted(pool, key=lambda r: r.replica_rank)
        if self is ordered[0]:
            try:
                fe_cls = ray.remote(num_cpus=1, max_concurrency=self.config.ray_actor_max_concurrency)(
                    DynamoFrontendServer
                )
                fe_actor = fe_cls.options(name=f"dynamo_frontend_sglang_{self.replica_rank}{self.name_suffix}").remote(
                    self.config,
                    self.model_config,
                    replica_rank=self.replica_rank,
                    default_generate_api="generate",
                )
                disc = await fe_actor.start.remote()
                disc_env = {
                    "ETCD_ENDPOINTS": disc["ETCD_ENDPOINTS"],
                    "NATS_SERVER": disc["NATS_SERVER"],
                    "DYN_NAMESPACE": disc["DYN_NAMESPACE"],
                    "DYN_DISCOVERY_BACKEND": "etcd",
                    "DYN_ENABLE_RL": "true",
                    "VERL_DYNAMO_SERVED_MODEL": disc["served_model_name"],
                }
                dyn_cfg = dict((self.config.engine_kwargs or {}).get("dynamo") or {})
                roles, expected_gen, expected_pre, transfer_backend = resolve_disagg_roles(dyn_cfg, len(ordered))
                fe_host, fe_port = disc["host"], disc["frontend_port"]
                fe_addr = f"[{fe_host}]:{fe_port}" if is_valid_ipv6_address(fe_host) else f"{fe_host}:{fe_port}"
                for idx, rep in enumerate(ordered):
                    rep._is_pool_leader = idx == 0
                    rep._frontend_actor = fe_actor
                    rep._frontend_address = fe_addr
                    rep_env = dict(disc_env)
                    if roles[idx] in ("prefill", "decode"):
                        rep_env["VERL_DYNAMO_PD_ROLE"] = roles[idx]
                        rep_env["VERL_DYNAMO_PD_BACKEND"] = transfer_backend
                        rep_env["VERL_DYNAMO_PD_BOOTSTRAP_PORT"] = str(allocate_free_port())
                        if transfer_backend == "nixl" and "UCX_TLS" not in os.environ:
                            rep_env.setdefault("UCX_TLS", "^cuda_ipc")
                    rep._discovery_env = rep_env

                await asyncio.gather(*[super_init(rep) for rep in ordered])
                await fe_actor.wait_ready.remote(expected_workers=expected_gen, expected_prefill=expected_pre)
            finally:
                _SGLANG_POOLS.pop(key, None)
                _SGLANG_EVENTS.pop(key, None)
                done_ev.set()
        else:
            await done_ev.wait()

    def get_request_server_endpoints(self) -> list[tuple[str, ActorHandle]]:
        if not self._is_pool_leader:
            return []
        return [(self._frontend_address, self._frontend_actor)]

    def get_metrics_server_endpoints(self) -> list[tuple[str, dict[str, Any]]]:
        if not self._is_pool_leader:
            return []
        return [(self._frontend_address, {"replica": self.replica_rank})]

    async def sleep(self) -> None:
        await super().sleep()

    async def wake_up(self) -> None:
        await super().wake_up()
        if self._is_pool_leader and self._frontend_actor is not None:
            await self._frontend_actor.resume_gate.remote()

    async def abort_all_requests(self, reject_request: bool = False) -> None:
        if self._is_pool_leader and self._frontend_actor is not None:
            await self._frontend_actor.pause_gate.remote()
        await super().abort_all_requests(reject_request=reject_request)

    async def resume_generation(self) -> None:
        await super().resume_generation()
        if self._is_pool_leader and self._frontend_actor is not None:
            await self._frontend_actor.resume_gate.remote()
