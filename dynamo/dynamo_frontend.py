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

"""Shared Dynamo infrastructure (etcd, nats-server, dynamo.frontend) and generation data plane."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any, Optional

import aiohttp
import numpy as np
import ray
import requests
import yaml
from omegaconf import DictConfig

from verl.utils import normalize_token_ids
from verl.workers.rollout.replica import TokenOutput

from ._verl_compat import is_valid_ipv6_address, omega_conf_to_dataclass

logger = logging.getLogger(__name__)
_FRONTEND_READY_TIMEOUT_S = float(os.getenv("VERL_DYNAMO_FE_READY_TIMEOUT", "600"))


def allocate_free_port(bind_addr: str = "") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind_addr, 0))
        return int(sock.getsockname()[1])


def stop_process(proc: Optional[subprocess.Popen], label: str, timeout_s: float = 10.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=timeout_s)
    except Exception:
        logger.warning("[Dynamo] force-killing %s (pid=%s)", label, proc.pid)
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def build_thunderagent_policy(
    dynamo_cfg: dict[str, Any],
    *,
    router_mode: str,
    replica_rank: int = 0,
) -> Optional[list[str]]:
    """Build ``--router-policy-config`` CLI args for Dynamo's native Rust ThunderAgent (PR #18443+)."""
    ta_cfg = dynamo_cfg.get("thunderagent") or {}
    if not isinstance(ta_cfg, dict):
        raise TypeError("rollout.engine_kwargs.dynamo.thunderagent must be a mapping")
    enabled = ta_cfg.get("enabled", False)
    if not isinstance(enabled, bool):
        raise TypeError("rollout.engine_kwargs.dynamo.thunderagent.enabled must be a boolean")
    if not enabled:
        return None
    if router_mode != "kv":
        raise ValueError(
            f"engine_kwargs.dynamo.thunderagent.enabled=true requires router_mode='kv' (got {router_mode!r})"
        )
    params = dict(ta_cfg.get("parameters") or ta_cfg.get("native_parameters") or {})
    if "scheduler_interval_seconds" in params:
        raise ValueError(
            "thunderagent parameter 'scheduler_interval_seconds' was removed in ai-dynamo#18443 "
            "(DispatchGate); remove it from engine_kwargs.dynamo.thunderagent.parameters."
        )
    classifier: dict[str, Any] = {"type": "thunderagent"}
    if params:
        classifier["parameters"] = params
    disagg_cfg = dynamo_cfg.get("disaggregation") or {}
    disagg_on = isinstance(disagg_cfg, dict) and bool(disagg_cfg.get("enabled", False))
    worker_sel: dict[str, Any] = {"prefill": "thunderagent"} if disagg_on else {"aggregated": "thunderagent"}
    if not ta_cfg.get("omit_worker_selection_instances", False):
        worker_sel["instances"] = [{"name": "thunderagent", "type": "thunderagent"}]
    policy = {"request_classifier": classifier, "worker_selection": worker_sel}

    log_root = os.environ.get("VERL_DYNAMO_LOG_DIR", "/tmp")
    os.makedirs(log_root, exist_ok=True)
    path = os.path.join(log_root, f"verl_dynamo_replica{replica_rank}_thunderagent_policy.yaml")
    with open(path, "w") as fp:
        yaml.safe_dump(policy, fp, sort_keys=False)
    return ["--router-policy-config", path, "--router-session-affinity-mode", "soft"]


def resolve_disagg_roles(dynamo_cfg: dict[str, Any], num_shards: int) -> tuple[list[str], int, int, str]:
    """Return ``(roles, expected_generate_workers, expected_prefill_workers, transfer_backend)``."""
    disagg = dict(dynamo_cfg.get("disaggregation") or {})
    transfer_backend = str(disagg.get("transfer_backend") or "nixl")
    if not bool(disagg.get("enabled", False)):
        return ["agg"] * num_shards, num_shards, 0, transfer_backend
    prefill_replicas = int(disagg.get("prefill_replicas", 1))
    if num_shards < 2 or prefill_replicas < 1 or prefill_replicas >= num_shards:
        raise ValueError(
            f"engine_kwargs.dynamo.disaggregation requires 1 <= prefill_replicas < num_shards "
            f"(got prefill_replicas={prefill_replicas}, num_shards={num_shards})"
        )
    roles = ["prefill" if idx < prefill_replicas else "decode" for idx in range(num_shards)]
    return roles, num_shards - prefill_replicas, prefill_replicas, transfer_backend


class DynamoFrontendServer:
    """Per-pool Ray actor running ``etcd`` + ``nats-server`` + ``dynamo.frontend`` and serving ``generate``."""

    def __init__(
        self,
        config: Any,
        model_config: Any,
        *,
        replica_rank: int = 0,
        default_generate_api: str = "completions",
    ) -> None:
        self.config = omega_conf_to_dataclass(config) if not hasattr(config, "engine_kwargs") else config
        self.model_config = (
            omega_conf_to_dataclass(model_config) if isinstance(model_config, DictConfig) else model_config
        )
        self.replica_rank = replica_rank
        self._default_generate_api = default_generate_api

        self._host = ray.util.get_node_ip_address().strip("[]")
        self._etcd_port = allocate_free_port()
        self._nats_port = allocate_free_port()
        self._frontend_port = allocate_free_port()
        self._namespace = f"verl_dynamo_{uuid.uuid4().hex[:8]}"

        self._etcd_data_dir: Optional[str] = None
        self._nats_data_dir: Optional[str] = None
        self._etcd_proc: Optional[subprocess.Popen] = None
        self._nats_proc: Optional[subprocess.Popen] = None
        self._frontend_proc: Optional[subprocess.Popen] = None
        self._log_fps: list[Any] = []

        self._http_session: Optional[aiohttp.ClientSession] = None
        self._http_lock = asyncio.Lock()
        self._generation_resumed = asyncio.Event()
        self._generation_resumed.set()
        self._inflight_tasks: set[asyncio.Task] = set()
        self.global_steps: Optional[int] = None

        served = getattr(getattr(self.config, "prometheus", None), "served_model_name", None)
        if not served:
            served = (
                str(getattr(self.model_config, "local_path", None) or getattr(self.model_config, "path", ""))
                .rstrip("/")
                .split("/")[-1]
            )
        elif "/" in str(served):
            served = str(served).split("/")[-1]
        self._served_model_name = str(served)

    def _dynamo_cfg(self) -> dict[str, Any]:
        return dict((self.config.engine_kwargs or {}).get("dynamo") or {})

    def _router_mode(self) -> str:
        return str(self._dynamo_cfg().get("router_mode", "kv"))

    def _generate_api(self) -> str:
        api = str(self._dynamo_cfg().get("generate_api") or self._default_generate_api).strip().lower()
        if api not in ("vllm_generate", "generate", "completions"):
            raise ValueError(f"generate_api must be 'vllm_generate', 'generate', or 'completions', got {api!r}")
        return api

    def _session_affinity_ttl_secs(self) -> Optional[int]:
        val = self._dynamo_cfg().get("router_session_affinity_ttl_secs")
        if val is None or str(val).strip().lower() in {"none", "null", ""}:
            return None
        ttl = int(float(val))
        return ttl if ttl > 0 else None

    def _thunderagent_enabled(self) -> bool:
        ta = self._dynamo_cfg().get("thunderagent") or {}
        return bool(ta.get("enabled", False)) if isinstance(ta, dict) else False

    def _dynamo_env(self) -> dict[str, str]:
        url_host = f"[{self._host}]" if is_valid_ipv6_address(self._host) else self._host
        return {
            "ETCD_ENDPOINTS": f"http://{url_host}:{self._etcd_port}",
            "NATS_SERVER": f"nats://{url_host}:{self._nats_port}",
            "DYN_NAMESPACE": self._namespace,
            "DYN_DISCOVERY_BACKEND": "etcd",
            "DYN_SDK_DISABLE_ANSI_LOGGING": "1",
            "DYN_ENABLE_RL": "true",
        }

    def get_discovery_info(self) -> dict[str, Any]:
        return {
            **self._dynamo_env(),
            "host": self._host,
            "frontend_port": self._frontend_port,
            "served_model_name": self._served_model_name,
        }

    def get_server_address(self) -> tuple[str, int]:
        return self._host, self._frontend_port

    async def start(self) -> dict[str, Any]:
        for binary in ("etcd", "nats-server"):
            if shutil.which(binary) is None:
                raise RuntimeError(f"{binary!r} not found on PATH; required by Dynamo.")

        log_root = os.environ.get("VERL_DYNAMO_LOG_DIR", "/tmp")
        os.makedirs(log_root, exist_ok=True)
        url_host = f"[{self._host}]" if is_valid_ipv6_address(self._host) else self._host

        self._etcd_data_dir = tempfile.mkdtemp(prefix="verl_dynamo_etcd_")
        etcd_peer_port = allocate_free_port()
        etcd_fp = open(os.path.join(log_root, f"verl_dynamo_r{self.replica_rank}_etcd.log"), "w")
        self._log_fps.append(etcd_fp)
        self._etcd_proc = subprocess.Popen(
            [
                "etcd",
                "--name",
                "verl-dynamo",
                "--data-dir",
                self._etcd_data_dir,
                "--listen-client-urls",
                f"http://0.0.0.0:{self._etcd_port}",
                "--advertise-client-urls",
                f"http://{url_host}:{self._etcd_port}",
                "--listen-peer-urls",
                f"http://127.0.0.1:{etcd_peer_port}",
                "--initial-advertise-peer-urls",
                f"http://127.0.0.1:{etcd_peer_port}",
                "--initial-cluster",
                f"verl-dynamo=http://127.0.0.1:{etcd_peer_port}",
            ],
            stdout=etcd_fp,
            stderr=subprocess.STDOUT,
        )

        self._nats_data_dir = tempfile.mkdtemp(prefix="verl_dynamo_nats_")
        nats_fp = open(os.path.join(log_root, f"verl_dynamo_r{self.replica_rank}_nats.log"), "w")
        self._log_fps.append(nats_fp)
        self._nats_proc = subprocess.Popen(
            ["nats-server", "-js", "-p", str(self._nats_port), "-sd", self._nats_data_dir],
            stdout=nats_fp,
            stderr=subprocess.STDOUT,
        )

        await self._wait_tcp(self._etcd_port, "etcd")
        await self._wait_tcp(self._nats_port, "nats-server")

        fe_env = os.environ.copy()
        fe_env.update(self._dynamo_env())
        fe_env["CUDA_VISIBLE_DEVICES"] = ""
        fe_env["DYN_RL_PORT"] = str(allocate_free_port())
        if self._generate_api() == "generate":
            fe_env["DYN_SGLANG_ENABLE_GENERATE"] = "1"
        elif self._generate_api() == "vllm_generate":
            fe_env["DYN_VLLM_ENABLE_INFERENCE_V1_GENERATE"] = "1"
        fe_cmd = self._build_frontend_cmd()
        fe_fp = open(os.path.join(log_root, f"verl_dynamo_r{self.replica_rank}_frontend.log"), "w")
        self._log_fps.append(fe_fp)
        logger.info("[DynamoFrontend] starting on :%s: %s", self._frontend_port, " ".join(fe_cmd))
        self._frontend_proc = subprocess.Popen(fe_cmd, env=fe_env, stdout=fe_fp, stderr=subprocess.STDOUT)
        return self.get_discovery_info()

    def _build_frontend_cmd(self) -> list[str]:
        cfg = self._dynamo_cfg()
        router_mode = self._router_mode()
        cmd = [
            sys.executable,
            "-m",
            "dynamo.frontend",
            "--http-host",
            "0.0.0.0",
            "--http-port",
            str(self._frontend_port),
            "--router-mode",
            router_mode,
            "--discovery-backend",
            "etcd",
            "--namespace-prefix",
            self._namespace,
        ]
        if router_mode == "kv" and bool(cfg.get("router_predict_on_route", True)):
            ttl = cfg.get("router_predicted_ttl_secs", 120.0)
            if ttl is not None and str(ttl).lower() not in {"none", "null", ""} and float(ttl) > 0:
                cmd += ["--router-predicted-ttl-secs", str(float(ttl))]
        ta_args = build_thunderagent_policy(cfg, router_mode=router_mode, replica_rank=self.replica_rank)
        if ta_args:
            cmd += ta_args
        aff_ttl = self._session_affinity_ttl_secs()
        if aff_ttl is not None:
            cmd += ["--router-session-affinity-ttl-secs", str(aff_ttl)]
        extra = cfg.get("frontend_extra_args") or []
        if isinstance(extra, list):
            cmd += [str(x) for x in extra]
        return cmd

    async def _wait_tcp(self, port: int, name: str, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                    return
            except OSError:
                await asyncio.sleep(0.2)
        raise RuntimeError(f"Timed out waiting for {name} on port {port}")

    def _check_alive(self) -> None:
        for label, proc in (
            ("etcd", self._etcd_proc),
            ("nats", self._nats_proc),
            ("frontend", self._frontend_proc),
        ):
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"Dynamo {label} process exited unexpectedly with rc={proc.returncode}")

    async def wait_ready(self, expected_workers: int, expected_prefill: int = 0) -> None:
        health_url = f"http://127.0.0.1:{self._frontend_port}/health"
        metrics_url = f"http://127.0.0.1:{self._frontend_port}/metrics"
        deadline = time.monotonic() + _FRONTEND_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            self._check_alive()
            try:
                resp = await asyncio.to_thread(requests.get, health_url, timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    if "instances" in data:
                        insts = data["instances"] or []
                        n_gen = sum(1 for inst in insts if inst.get("endpoint") == "generate")
                        n_pre = sum(1 for inst in insts if inst.get("endpoint") == "prefill")
                    else:
                        mresp = await asyncio.to_thread(requests.get, metrics_url, timeout=5)
                        mtext = mresp.text if mresp.status_code == 200 else ""
                        n_gen = self._count_router_workers(mtext, prefill=False)
                        n_pre = self._count_router_workers(mtext, prefill=True)
                        if n_gen == 0 and self._router_mode() != "kv":
                            mod = await asyncio.to_thread(
                                requests.get, f"http://127.0.0.1:{self._frontend_port}/v1/models", timeout=5
                            )
                            if mod.status_code == 200 and (mod.json().get("data") or []):
                                n_gen = expected_workers
                                n_pre = expected_prefill
                    if n_gen >= expected_workers and n_pre >= expected_prefill:
                        logger.info(
                            "[DynamoFrontend] ready with generate=%s/%s prefill=%s/%s",
                            n_gen,
                            expected_workers,
                            n_pre,
                            expected_prefill,
                        )
                        return
            except Exception:
                pass
            await asyncio.sleep(1.0)
        raise RuntimeError(
            f"Dynamo frontend on :{self._frontend_port} did not see "
            f"generate={expected_workers} prefill={expected_prefill} workers in time"
        )

    @staticmethod
    def _count_router_workers(metrics_text: str, *, prefill: bool = False) -> int:
        workers = set()
        for line in metrics_text.splitlines():
            if not line.startswith("dynamo_frontend_router_worker_state{"):
                continue
            labels, _, value = line.rpartition("} ")
            if 'target_endpoint="generate"' not in labels or 'state="available"' not in labels:
                continue
            is_pre = 'worker_type="prefill"' in labels or 'target_component="prefill"' in labels
            if is_pre != prefill:
                continue
            try:
                if float(value) < 1:
                    continue
            except ValueError:
                continue
            marker = 'router_worker_id="'
            start = labels.find(marker)
            if start >= 0:
                start += len(marker)
                workers.add(labels[start : labels.find('"', start)])
        return len(workers)

    async def pause_gate(self) -> None:
        self._generation_resumed.clear()
        tasks = list(self._inflight_tasks)
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def resume_gate(self) -> None:
        self._generation_resumed.set()

    async def set_global_steps(self, global_steps: int) -> None:
        self.global_steps = global_steps

    async def _session(self) -> aiohttp.ClientSession:
        if self._http_session is not None and not self._http_session.closed:
            return self._http_session
        async with self._http_lock:
            if self._http_session is None or self._http_session.closed:
                conn = aiohttp.TCPConnector(limit=0, limit_per_host=0, ttl_dns_cache=300)
                self._http_session = aiohttp.ClientSession(connector=conn)
            return self._http_session

    def _headers(self, session_key: str, http_request_id: str) -> dict[str, str]:
        headers = {"X-Request-Id": http_request_id}
        if self._session_affinity_ttl_secs() is not None or self._thunderagent_enabled():
            headers["x-dynamo-session-id"] = session_key
        return headers

    def _aborted_output(self, include_log_probs: bool) -> TokenOutput:
        return TokenOutput(
            token_ids=[],
            log_probs=[] if include_log_probs else None,
            stop_reason="aborted",
            extra_fields={"global_steps": self.global_steps},
        )

    async def generate(
        self,
        prompt_ids: Any,
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: Any = None,
        video_data: Any = None,
        priority: int = 0,
        **kwargs: Any,
    ) -> TokenOutput:
        if image_data is not None or video_data is not None:
            return TokenOutput(token_ids=[], stop_reason="error: multimodal inputs not supported")

        include_log_probs = bool(sampling_params.get("logprobs", False))
        if not self._generation_resumed.is_set():
            return self._aborted_output(include_log_probs)

        session_id = kwargs.get("session_id")
        session_key = str(session_id) if session_id else (request_id or f"dynamo-{time.time_ns()}")
        http_req_id = f"{session_key}-{uuid.uuid4().hex}"
        prompt_tokens = normalize_token_ids(prompt_ids)
        timeout = aiohttp.ClientTimeout(total=float(self._dynamo_cfg().get("request_timeout_s", 600)))

        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._inflight_tasks.add(cur_task)
        try:
            api = self._generate_api()
            if api == "generate":
                return await self._generate_sglang_native(
                    prompt_tokens, sampling_params, session_key, http_req_id, include_log_probs, timeout
                )
            if api == "vllm_generate":
                return await self._generate_vllm_native(
                    prompt_tokens, sampling_params, session_key, http_req_id, include_log_probs, timeout
                )
            return await self._generate_openai_completions(
                prompt_tokens, sampling_params, session_key, http_req_id, include_log_probs, timeout
            )
        except BaseException:
            if not self._generation_resumed.is_set():
                return self._aborted_output(include_log_probs)
            raise
        finally:
            if cur_task is not None:
                self._inflight_tasks.discard(cur_task)

    def _max_new_tokens(self, prompt_len: int, sp: dict[str, Any]) -> int:
        explicit = sp.pop("max_tokens", None) or sp.pop("max_new_tokens", None)
        max_possible = max(1, int(self.config.max_model_len) - prompt_len)
        if explicit is not None:
            return max(1, min(int(explicit), max_possible))
        return max(1, min(int(self.config.response_length), max_possible))

    async def _generate_vllm_native(
        self,
        prompt_tokens: list[int],
        sampling_params: dict[str, Any],
        session_key: str,
        http_req_id: str,
        include_log_probs: bool,
        timeout: aiohttp.ClientTimeout,
    ) -> TokenOutput:
        sp = dict(sampling_params)
        max_tokens = self._max_new_tokens(len(prompt_tokens), sp)
        sp.pop("logprobs", None)
        sp.pop("prompt_logprobs", None)
        sp.pop("nvext", None)
        vllm_sp: dict[str, Any] = {"max_tokens": max_tokens}
        if include_log_probs:
            vllm_sp["logprobs"] = 0
        if bool(getattr(self.config, "enable_rollout_routing_replay", False)):
            vllm_sp["enable_return_routed_experts"] = True
        for k, v in sp.items():
            if v is not None:
                vllm_sp[k] = v

        payload: dict[str, Any] = {
            "model": self._served_model_name,
            "request_id": http_req_id,
            "token_ids": prompt_tokens,
            "output_mode": "tokens",
            "stream": False,
            "sampling_params": vllm_sp,
        }
        url_host = f"[{self._host}]" if is_valid_ipv6_address(self._host) else self._host
        url = f"http://{url_host}:{self._frontend_port}/inference/v1/generate"
        session = await self._session()
        async with session.post(
            url, json=payload, headers=self._headers(session_key, http_req_id), timeout=timeout
        ) as resp:
            status = resp.status
            body = await resp.text()
        if status != 200:
            raise RuntimeError(f"Dynamo /inference/v1/generate failed status={status}: {body[:1000]}")
        return self._parse_vllm_generate_response(json.loads(body), include_log_probs=include_log_probs)

    def _parse_vllm_generate_response(self, data: dict[str, Any], *, include_log_probs: bool) -> TokenOutput:
        choice = (data.get("choices") or [{}])[0]
        finish = str(choice.get("finish_reason") or "stop").lower()
        is_aborted = "abort" in finish
        token_ids = [int(t) for t in (choice.get("token_ids") or [])]

        log_probs: Optional[list[float]] = None
        if include_log_probs:
            lp_obj = choice.get("logprobs") or {}
            content = lp_obj.get("content") if isinstance(lp_obj, dict) else None
            if content is None or len(content) != len(token_ids):
                if is_aborted:
                    return self._aborted_output(include_log_probs)
                raise RuntimeError(
                    f"vLLM /inference/v1/generate logprobs len {None if content is None else len(content)} "
                    f"!= token_ids len {len(token_ids)}"
                )
            log_probs = []
            for pos, (entry, tid) in enumerate(zip(content, token_ids, strict=True)):
                if "token_id" in entry and int(entry["token_id"]) != tid:
                    raise RuntimeError(f"vLLM logprob token_id {entry['token_id']} != {tid} at {pos}")
                log_probs.append(float(entry["logprob"]))

        routed_experts = None
        if bool(getattr(self.config, "enable_rollout_routing_replay", False)):
            encoded = choice.get("routed_experts")
            if not encoded:
                if is_aborted:
                    return self._aborted_output(include_log_probs)
                raise RuntimeError("vLLM /inference/v1/generate missing routed_experts with R3 enabled")
            routed_experts = np.load(io.BytesIO(base64.b64decode(encoded)))

        return TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            routed_experts=routed_experts,
            stop_reason="aborted" if is_aborted else finish,
            extra_fields={"global_steps": self.global_steps},
        )

    async def _generate_openai_completions(
        self,
        prompt_tokens: list[int],
        sampling_params: dict[str, Any],
        session_key: str,
        http_req_id: str,
        include_log_probs: bool,
        timeout: aiohttp.ClientTimeout,
    ) -> TokenOutput:
        sp = dict(sampling_params)
        max_tokens = self._max_new_tokens(len(prompt_tokens), sp)
        sp.pop("logprobs", None)
        sp.pop("prompt_logprobs", None)
        nvext = sp.pop("nvext", None) or {}
        extra_fields = list(nvext.get("extra_fields") or [])
        for f in ("detailed_finish_reason", "engine_data", "completion_token_ids"):
            if f not in extra_fields:
                extra_fields.append(f)
        nvext["extra_fields"] = extra_fields

        payload: dict[str, Any] = {
            "model": self._served_model_name,
            "prompt": prompt_tokens,
            "max_tokens": max_tokens,
            "stream": False,
            "nvext": nvext,
        }
        if include_log_probs:
            payload["logprobs"] = 0
        for k, v in sp.items():
            if v is not None:
                payload[k] = v

        url_host = f"[{self._host}]" if is_valid_ipv6_address(self._host) else self._host
        url = f"http://{url_host}:{self._frontend_port}/v1/completions"
        session = await self._session()
        async with session.post(
            url, json=payload, headers=self._headers(session_key, http_req_id), timeout=timeout
        ) as resp:
            status = resp.status
            body = await resp.text()
        if status != 200:
            raise RuntimeError(f"Dynamo /v1/completions failed status={status}: {body[:1000]}")
        return self._parse_completions_response(json.loads(body), include_log_probs=include_log_probs)

    def _parse_completions_response(self, data: dict[str, Any], *, include_log_probs: bool) -> TokenOutput:
        choice = (data.get("choices") or [{}])[0]
        finish = str(choice.get("finish_reason") or "").lower()
        nvext = choice.get("nvext") or data.get("nvext") or {}
        det_finish = str(nvext.get("detailed_finish_reason") or "").lower()
        is_aborted = "abort" in finish or "abort" in det_finish

        engine_data = nvext.get("engine_data") or {}
        token_ids = engine_data.get("completion_token_ids")
        if token_ids is None:
            token_ids = nvext.get("completion_token_ids")
        if token_ids is None:
            if is_aborted:
                return self._aborted_output(include_log_probs)
            raise RuntimeError(f"Dynamo response missing completion_token_ids: {str(data)[:500]}")
        token_ids = [int(t) for t in token_ids]

        log_probs: Optional[list[float]] = None
        if include_log_probs:
            raw_lp = engine_data.get("completion_logprobs")
            if raw_lp is None:
                lp_obj = choice.get("logprobs") or {}
                raw_lp = lp_obj.get("token_logprobs")
            if raw_lp is None or len(raw_lp) != len(token_ids) or any(x is None for x in raw_lp):
                if is_aborted:
                    return self._aborted_output(include_log_probs)
                raise RuntimeError(
                    f"Logprob length mismatch or missing: got {None if raw_lp is None else len(raw_lp)} "
                    f"for {len(token_ids)} tokens"
                )
            log_probs = [float(x) for x in raw_lp]

        return TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            stop_reason="aborted" if is_aborted else (finish or "stop"),
            extra_fields={"global_steps": self.global_steps},
        )

    async def _generate_sglang_native(
        self,
        prompt_tokens: list[int],
        sampling_params: dict[str, Any],
        session_key: str,
        http_req_id: str,
        include_log_probs: bool,
        timeout: aiohttp.ClientTimeout,
    ) -> TokenOutput:
        sp = dict(sampling_params)
        max_new = self._max_new_tokens(len(prompt_tokens), sp)
        sp.pop("logprobs", None)
        sp.pop("prompt_logprobs", None)
        sgl_sp: dict[str, Any] = {"max_new_tokens": max_new}
        for k in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "ignore_eos",
            "stop",
            "stop_token_ids",
            "seed",
        ):
            if k in sp and sp[k] is not None:
                sgl_sp[k] = sp[k]

        r3 = bool(getattr(self.config, "enable_rollout_routing_replay", False))
        payload: dict[str, Any] = {
            "input_ids": prompt_tokens,
            "sampling_params": sgl_sp,
            "stream": False,
            "return_logprob": include_log_probs,
        }
        if r3:
            payload["return_routed_experts"] = True

        url_host = f"[{self._host}]" if is_valid_ipv6_address(self._host) else self._host
        url = f"http://{url_host}:{self._frontend_port}/generate"
        session = await self._session()
        async with session.post(
            url, json=payload, headers=self._headers(session_key, http_req_id), timeout=timeout
        ) as resp:
            status = resp.status
            body = await resp.text()
        if status != 200:
            raise RuntimeError(f"Dynamo SGLang /generate failed status={status}: {body[:1000]}")

        data = json.loads(body)
        meta = data.get("meta_info") or {}
        finish_info = meta.get("finish_reason")
        finish_type = finish_info.get("type") if isinstance(finish_info, dict) else str(finish_info or "")
        is_aborted = "abort" in str(finish_type).lower()

        token_ids = [int(t) for t in (data.get("output_ids") or [])]
        log_probs: Optional[list[float]] = None
        if include_log_probs:
            entries = meta.get("output_token_logprobs") or []
            if len(entries) != len(token_ids):
                if is_aborted:
                    return self._aborted_output(include_log_probs)
                raise RuntimeError(
                    f"SGLang output_token_logprobs len {len(entries)} != output_ids len {len(token_ids)}"
                )
            log_probs = []
            for pos, (entry, tid) in enumerate(zip(entries, token_ids, strict=True)):
                if entry[1] != tid or entry[0] is None:
                    raise RuntimeError(f"SGLang logprob mismatch at {pos}: {entry!r} vs token {tid}")
                log_probs.append(float(entry[0]))

        routed_experts = None
        if r3:
            encoded = meta.get("routed_experts")
            if not encoded:
                if is_aborted:
                    return self._aborted_output(include_log_probs)
                raise RuntimeError("SGLang /generate missing meta_info.routed_experts with R3 enabled")
            hf_cfg = self.model_config.hf_config
            tcfg = getattr(hf_cfg, "text_config", hf_cfg)
            flat = np.frombuffer(base64.b64decode(encoded), dtype=np.int32)
            routed_experts = flat.reshape(-1, int(tcfg.num_hidden_layers), int(tcfg.num_experts_per_tok))

        return TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            routed_experts=routed_experts,
            stop_reason="aborted" if is_aborted else (finish_type or "stop"),
            extra_fields={"global_steps": self.global_steps},
        )

    async def shutdown(self) -> None:
        if self._http_session is not None and not self._http_session.closed:
            await self._http_session.close()
        stop_process(self._frontend_proc, "frontend")
        stop_process(self._nats_proc, "nats-server")
        stop_process(self._etcd_proc, "etcd")
        for fp in self._log_fps:
            try:
                fp.close()
            except Exception:
                pass
        self._log_fps.clear()
        for d in (self._etcd_data_dir, self._nats_data_dir):
            if d:
                shutil.rmtree(d, ignore_errors=True)
