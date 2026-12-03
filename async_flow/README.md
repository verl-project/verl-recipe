<p align="center">
  <img src="./docs/images/asyncflow-logo.png" alt="verl AsyncFlow" width="480">
</p>

AsyncFlow 是基于 verl 实现的 **训推异步流水线** 方案。通过 `TransferQueue (TQ)` 与 `CheckpointEngine (CE)` 将推理（Rollout）与训练（Trainer）解耦，配合 Staleness 机制与权重异步同步，可显著提升 RLHF/GRPO 训练吞吐。

- [系统架构与组件说明](./docs/architecture.md)
- [性能实验配置、吞吐与精度评测](./docs/performance.md)

## 1. 整体架构

![整体架构](./docs/images/4cf702c3-aa06-4246-bacb-d99fb9d866ad.png)

- **AgentLoop Layer**：异步生成层（`AsyncFlowAgentLoopManager` + `AgentLoopWorker`），支持 `model_version` 追踪。
- **TransferQueue**：异步数据流中间件，解耦 Rollout 与下游 Workers。
- **四个独立 Workers**：`ActorForwardWorker`（old_log_probs / entropys）、`ReferenceForwardWorker`（ref_logprobs）、`RewardAdvWorker`（reward / advantage）、`ActorTrainWorker`（PPO loss + 参数更新）。
- **CheckpointEngine** 默认通过 HCCL 同步广播权重。使用 FlexFetch 时，Trainer 将权重写入主机缓存，Rollout 和 ActorForward 按需拉取对应版本。详见[权重同步设计](./docs/checkpoint_engine.md)。
- **FlowControlQueue**：Staleness 控制队列，限制 inflight 请求数。

## 2. 性能收益

两种模型均在 DAPO-Math-17k 上进行 GRPO 训练，每个 prompt 采样 16 次，prompt 和 response 的长度上限分别为 2k 和 16k token。下表按单个 NPU die 统计端到端吞吐（tokens/s/die），括号内为相对同一模型同步训练的倍数。

| 模型 | NPU die 数 | verl 同步训练 | Fully Async | AsyncFlow |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Math-7B | 64 | 59.3 | 149.66（2.52×） | **226.8（3.82×）** |
| Qwen3-30B-A3B-Base | 128 | 47.74 | 80.92（1.70×） | **155.93（3.27×）** |

在 30B 的权重同步后端对照中，保持角色配比和训练参数相同，将 HCCL 切换为 FlexFetch 后，吞吐从 155.93 提高到 163.4 tokens/s/die（+4.8%）。

精度方面，7B 的 `staleness` 取 0、1 或 2 时，GSM8K 和 MATH 500 得分均达到或超过同步基线。30B 训练 95 步后，AsyncFlow 相对同步训练的 GSM8K 得分高 0.31 个百分点，MATH 500 低 2.00 个百分点，AIME 2024 持平。

## 3. Quick Start

### 3.1 环境

- 参见 [`REQUIRED_VERL.txt`](./REQUIRED_VERL.txt) 与 [`requirements.txt`](./requirements.txt)
- 推荐 Ascend NPU 环境（HCCL CheckpointEngine）

### 3.2 单机示例（Qwen2.5-0.5B + GSM8K）

```bash
bash recipe/async_flow/run_async_grpo_qwen0.5b_gsm8k_local.sh
```

主要环境变量：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V1=1
export VERL_CLUSTER_TRACE=1
export PROMETHEUS_METRICS_ENABLE=true
export PROMETHEUS_METRICS_PORT=9400
export PROMETHEUS_MULTIPROC_DIR=/tmp/prom_metrics
```

入口模块：`recipe.async_flow.grpo_main`，复用 verl Hydra 配置体系，通过 CLI override 覆盖训练参数（`data.*`、`actor_rollout_ref.*`、`async_resources.*` 等）。

### 3.3 7B 示例

```bash
bash recipe/async_flow/run_async_grpo_qwen7b_gsm8k_local.sh
```

## 4. 目录结构

```
recipe/async_flow/
├── agent_loop/             # AsyncFlowAgentLoopManager / AgentLoopWorker
├── config/                 # Hydra 配置
├── docs/                   # 详细架构、性能文档
├── tests/                  # 单元 / 集成测试
├── utils/                  # TransferQueue、cluster_trace、metric 等工具
├── vllm_rollout/           # vLLM Rollout 接入
├── workers/                # 4 个独立 Worker 实现
├── async_flow_trainer.py   # 异步 Trainer 主控
├── config.py               # 配置 dataclass
├── grpo_main.py            # 训练入口
└── run_async_grpo_*.sh     # 启动脚本
```
