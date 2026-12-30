# Dynamo Rollout Backend for verl

**Dynamo** rollout plugin for `verl` V1 (`verl.trainer.main_ppo`), supporting both **vLLM** and **SGLang** behind Dynamo's **KV-aware router** and native Rust **ThunderAgent** scheduler across colocated (`sync` / `colocate_async`) and disaggregated (`separate_async` / `fully_async`) RL training.

[Architecture](#architecture) · [Quick Start](#quick-start) · [Configuration](#configuration) · [CI & Benchmarks](#ci--benchmarks)

## Architecture

```mermaid
flowchart LR
    subgraph VERL["verl V1 Runtime"]
        direction TB
        AL("AgentLoop / Uni-Agent<br/>Multi-turn trajectories · session_id")
        TR("Actor & Rollout Manager<br/>FSDP2 / Megatron · LLMServerManager")
    end

    subgraph DYN["Shared Dynamo Data Plane (1 per pool)"]
        direction TB
        FE("dynamo.frontend<br/>KV-Aware Router · Rust ThunderAgent Gate")
        INFRA("etcd + NATS<br/>Worker discovery · ZMQ KV-event index")
        INFRA -.->|"Live KV & worker state"| FE
    end

    subgraph POOL["Rollout Shards (Aggregated or mP:nD NIXL Disagg)"]
        direction TB
        VLLM("vLLM Shards · dynamo.vllm --enable-rl<br/>POST /inference/v1/generate · /engine/* HTTP")
        SGL("SGLang Shards · stock SGLangReplica<br/>POST /generate · dynamo.sglang.sidecar (gRPC)")
    end

    AL ==>|"Token-in / Token-out HTTP<br/>x-dynamo-session-id"| FE
    FE -->|"POST /inference/v1/generate"| VLLM
    FE -->|"POST /generate"| SGL

    VLLM -.->|"ZMQ KV events"| INFRA
    SGL -.->|"ZMQ KV events"| INFRA

    TR -.->|"1-hop vllm_ipc / vllm_nccl<br/>sleep · wake_up"| VLLM
    TR -.->|"Stock verl IPC / NCCL / sharded_nixl<br/>sleep · wake_up"| SGL

    classDef verlNode fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px
    classDef feNode fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:2px
    classDef infraNode fill:#f0fdf4,stroke:#16a34a,color:#14532d,stroke-width:1.2px,stroke-dasharray:4 3
    classDef vllmNode fill:#eef2ff,stroke:#4f46e5,color:#312e81,stroke-width:1.5px
    classDef sglNode fill:#fffbeb,stroke:#d97706,color:#78350f,stroke-width:1.5px

    class AL,TR verlNode
    class FE feNode
    class INFRA infraNode
    class VLLM vllmNode
    class SGL sglNode

    style VERL fill:#f8fafc,stroke:#93c5fd,stroke-width:1.2px,stroke-dasharray:5 4
    style DYN fill:#f8fafc,stroke:#6ee7b7,stroke-width:1.2px,stroke-dasharray:5 4
    style POOL fill:#f8fafc,stroke:#cbd5e1,stroke-width:1.2px,stroke-dasharray:5 4
```

Following the same minimal separation of concerns as Dynamo's Slime integration, the plugin registers only through `verl`'s two official extension points (`RolloutReplicaRegistry` and `_ROLLOUT_REGISTRY`) **without monkeypatching** `LLMServerManager`**,** `LLMServerClient`**, or** `AgentLoop`:

1. **Shared Data Plane (**[`dynamo_frontend.py`](dynamo_frontend.py)**)**:
   - Pool leader replica starts a single `etcd` + `nats-server` + `dynamo.frontend` per rollout pool and exposes that single endpoint via `RolloutReplica.get_request_server_endpoints()`.
   - Both engines use native token-in / token-out HTTP routes with zero text re-tokenization:
     - **vLLM**: `DYN_VLLM_ENABLE_INFERENCE_V1_GENERATE=1` → `POST /inference/v1/generate` (`output_mode="tokens"`, `detokenize=False`, native `routed_experts` support).
     - **SGLang**: `DYN_SGLANG_ENABLE_GENERATE=1` → `POST /generate` (native `output_ids`, `output_token_logprobs`, and `routed_experts`).
   - Trajectory-level `session_id` forwarded by `verl`'s stock `LLMServerClient` maps directly to `x-dynamo-session-id` for KV session affinity and native Rust ThunderAgent session lanes.
2. **Engine Lifecycle & Weight Synchronization**:
   - **vLLM (**[`vllm_engine.py`](vllm_engine.py)**)**: Launches stock `python -m dynamo.vllm --enable-rl`, drives `$DYN_SYSTEM_PORT/engine/`* HTTP control routes, and connects directly to vLLM 0.34+'s 1-hop `WeightTransferEngine` (`vllm_ipc` + `sleep(level=2)` in colocate; `vllm_nccl` / `vllm_nccl_m2n` / `vllm_sharded_rdt` in separate pools without `CheckpointEngineWorker` VRAM overhead).
   - **SGLang (**[`sglang_engine.py`](sglang_engine.py)**)**: Subclasses `verl`'s stock `SGLangReplica`, `SGLangHttpServer`, and `sglang_rollout.ServerAdapter`, attaching a zero-VRAM `python -m dynamo.sglang.sidecar` over SGLang's native Rust gRPC port while delegating 100% of `sleep`/`wake_up`, CUDA-IPC `naive`, `nccl`, `nixl`, `sharded_nixl`, PD disaggregation, LoRA, and MTP to upstream `verl`.

## Quick Start

### Required Versions

| Component | Version |
| --- | --- |
| Python | `3.12` |
| `verl` | `>= 0.10.0` (compatible with both released `v0.10.0` and `verl main`; see [`_verl_compat.py`](_verl_compat.py)) |
| Dynamo | `ai-dynamo==1.7.0` + `ai-dynamo-runtime==1.7.0` (install **without** `[vllm]`/`[sglang]` extras so engine versions are not downgraded; see [`INSTALL.md`](INSTALL.md)) |
| Inference engine | `vllm==0.34.0` or `sglang==0.5.20` (in separate virtual environments) |
| Runtime binaries | `etcd` and `nats-server` on `PATH` (for SGLang, unset `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_ALLOC_CONF`) |

### Launch Presets

Run from a `verl` checkout with this repository placed or symlinked at `recipe/`:

```bash
export VERL_USE_EXTERNAL_MODULES=recipe.dynamo.register
python3 -m verl.trainer.main_ppo \
    --config-path ../../recipe/dynamo/config \
    --config-name dynamo_trainer_v1_colocate \
    actor_rollout_ref.model.path=/path/to/model \
    data.train_files=/path/to/train.parquet \
    data.val_files=/path/to/val.parquet \
    trainer.n_gpus_per_node=8 trainer.nnodes=1
```

| Preset | Mode | Engine | Default `checkpoint_engine.backend` |
| --- | --- | --- | --- |
| [`dynamo_trainer_v1_colocate_sync`](config/dynamo_trainer_v1_colocate_sync.yaml) | V1 `sync` (shared GPUs) | vLLM | `vllm_ipc`  |
| [`dynamo_trainer_v1_colocate_sync_sglang`](config/dynamo_trainer_v1_colocate_sync_sglang.yaml) | V1 `sync` (shared GPUs) | SGLang | `naive` (CUDA IPC) |
| [`dynamo_trainer_v1_colocate`](config/dynamo_trainer_v1_colocate.yaml) | V1 `colocate_async` (shared GPUs) | vLLM | `vllm_ipc`  |
| [`dynamo_trainer_v1_colocate_sglang`](config/dynamo_trainer_v1_colocate_sglang.yaml) | V1 `colocate_async` (shared GPUs) | SGLang | `naive` (CUDA IPC) |
| [`dynamo_trainer_v1_colocate_sglang_r3`](config/dynamo_trainer_v1_colocate_sglang_r3.yaml) | V1 `colocate_async` + Megatron R3 | SGLang | `naive` (CUDA IPC) |
| [`dynamo_trainer_v1_separate`](config/dynamo_trainer_v1_separate.yaml) | V1 `separate_async` (disaggregated pools) | vLLM (override `engine=sglang` + `backend=nccl` for SGLang) | `vllm_nccl` (1-hop) |

### Ready-to-Run Launchers & Smokes

- **Qwen3-30B-A3B multi-turn ReTool GRPO**: [`train_qwen3_30b_vllm.sh`](train_qwen3_30b_vllm.sh) and [`train_qwen3_30b_sglang.sh`](train_qwen3_30b_sglang.sh)
- **Dual-engine Prefill/Decode disaggregated RL (`ENGINE=vllm|sglang` over NIXL)**: [`run_pd_disagg_rl.sh`](run_pd_disagg_rl.sh)
- **Single-command GPU smokes**:
  - Colocate: [`smoke_dynamo_v1_colocate.sh`](tests/smoke/smoke_dynamo_v1_colocate.sh) · [`smoke_dynamo_v1_colocate_sglang.sh`](tests/smoke/smoke_dynamo_v1_colocate_sglang.sh)
  - Separate: [`smoke_dynamo_v1_separate.sh`](tests/smoke/smoke_dynamo_v1_separate.sh) · [`smoke_dynamo_v1_separate_sglang.sh`](tests/smoke/smoke_dynamo_v1_separate_sglang.sh)

## Configuration

Dynamo options live under `actor_rollout_ref.rollout.engine_kwargs.dynamo` (defaults in [`config/dynamo_base.yaml`](config/dynamo_base.yaml)):

| Option | Default | Description |
| --- | --- | --- |
| `engine` | `vllm` | Backend engine (`vllm` or `sglang`) while keeping `rollout.name=dynamo` |
| `router_mode` | `kv` | Dynamo frontend router policy (`kv`, `round-robin`, `random`, `least-loaded`) |
| `enable_kv_events` | `true` | Publish per-shard ZMQ KV-cache events when `router_mode=kv` |
| `router_predicted_ttl_secs` | `120.0` | Router in-flight block prediction TTL in seconds |
| `router_session_affinity_ttl_secs` | unset | Enable sticky `x-dynamo-session-id` header TTL in seconds |
| `generate_api` | auto | `vllm_generate` (`/inference/v1/generate`, default for vLLM), `generate` (`/generate`, default for SGLang), or `completions` (`/v1/completions`) |
| `vllm.enable_rl` | `true` | Inject `--enable-rl` on `dynamo.vllm` (`processed_logprobs` + suppresses HF `generation_config.json` sampling overrides) |
| `sglang.page_size` | `16` | KV block / page size passed to SGLang when `router_mode=kv` |
| `disaggregation.enabled` | `false` | Split rollout shards into Prefill (`prefill_replicas`) and Decode (`num_shards - prefill_replicas`) tiers over NIXL |
| `disaggregation.prefill_replicas` | `1` | Number of shards assigned to the Prefill tier when `disaggregation.enabled=true` |
| `disaggregation.transfer_backend` | `nixl` | KV transfer backend between Prefill and Decode shards |
| `thunderagent.enabled` | `false` | Enable Dynamo's native Rust ThunderAgent `DispatchGate` policy inside `dynamo.frontend` |
| `thunderagent.router_block_size` | `16` | KV block size aligned between frontend ThunderAgent and backend shards |
| `thunderagent.parameters` | `{}` | Admission parameters passed to `request_classifier.parameters` (e.g. `pause_threshold`, `session_retention_seconds`, `non_tool_retention_seconds`) |
| `frontend_extra_args` | `[]` | Additional CLI flags appended to `python -m dynamo.frontend` |
| `extra_args` | `[]` | Additional CLI flags appended to `python -m dynamo.vllm` |
| `request_timeout_s` | `600` | Per-request HTTP timeout in seconds |

### Native ThunderAgent & Uni-Agent Integration (`ai-dynamo#18443`)

Enable Dynamo's built-in Rust ThunderAgent program scheduler (`DispatchGate` + per-session lanes with passive `session_retention_seconds` expiry) with a single environment variable on the multi-turn ReTool launchers—no separate router process or custom `AgentLoop` wrapper is required:

```bash
# One-key toggle on the multi-turn ReTool GRPO launchers (optional: TA_PAUSE_THRESHOLD=0.90 TA_SESSION_RETENTION_SECS=1800)
ENABLE_THUNDERAGENT=true bash recipe/dynamo/train_qwen3_30b_vllm.sh
ENABLE_THUNDERAGENT=true bash recipe/dynamo/train_qwen3_30b_sglang.sh
```

Or connect **[Uni-Agent](https://github.com/verl-project/uni-agent)** (`UniAgentLoop`, e.g. `swe_agent` or `search_agent`) directly onto `verl`'s stock `AgentLoopManagerTQ` + Dynamo ThunderAgent for either `ENGINE=vllm` or `ENGINE=sglang`:

```bash
#!/usr/bin/env bash
set -euo pipefail

ENGINE=${ENGINE:-vllm}  # vllm or sglang
PRESET=$([[ "$ENGINE" == "sglang" ]] && echo dynamo_trainer_v1_colocate_sglang || echo dynamo_trainer_v1_colocate)
export PYTHONPATH="${VERL_SRC}:${UNIAGENT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export VERL_USE_EXTERNAL_MODULES=recipe.dynamo.register

python3 -m verl.trainer.main_ppo \
    --config-path "${VERL_SRC}/recipe/dynamo/config" \
    --config-name "${PRESET}" \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE:-$TRAIN_FILE}" \
    data.return_raw_chat=True \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.agent.default_agent_loop="${AGENT_NAME:-swe_agent}" \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="${AGENT_CONFIG_PATH}" \
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.engine="${ENGINE}" \
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.router_mode=kv \
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.enabled=true \
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.router_block_size=16 \
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.parameters.pause_threshold=0.90 \
    ++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.parameters.session_retention_seconds=1800 \
    "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES='recipe.dynamo.register'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='${PYTHONPATH}'" \
    "$@"
```

> **Note:** `scheduler_interval_seconds` was removed upstream in `ai-dynamo#18443` and is rejected at config validation time.

## CI & Benchmarks

### Automated 12-Arm Parity & Latency CI (`Qwen2.5-0.5B-Instruct`, 2×H100)

[`tests/ci/`](tests/ci/) runs `{vllm, sglang} × {colocate_sync, colocate_async, fully_async} × {native, dynamo}` and enforces `<= +10%` steady-state step-time overhead plus logprob alignment:

```bash
bash recipe/dynamo/tests/ci/ci_vllm_suite.sh
bash recipe/dynamo/tests/ci/ci_sglang_suite.sh
```

### Qwen3-30B-A3B-Base · Multi-Turn ReTool GRPO · 8×H100

Single-node 8×H100 (`FSDP2` + `CPUOffloadPolicy` + 4×TP2 `dynamo.vllm --enable-rl` + 1-hop `vllm_ipc` `sleep(level=2)`):

- `rollout_actor_probs_pearson_corr`: `0.9992` (Step 1) / `0.9983` (Step 2)
- 30.5B MoE 1-hop `vllm_ipc` weight sync latency: `2.68s`
- Peak actor training allocated VRAM: `6.56 GiB`
