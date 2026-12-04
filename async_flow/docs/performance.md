# AsyncFlow 性能与精度数据

## 1. 吞吐实验配置

Qwen2.5-Math-7B 和 Qwen3-30B-A3B-Base 均使用 DAPO-Math-17k 进行 GRPO 训练，Rollout 使用 vLLM Ascend。每个 prompt 采样 16 次，prompt 和 response 的长度上限分别为 2k 和 16k token。两组实验均启用 `use_remove_padding`、`use_dynamic_bsz` 和 `free_cache_engine`，并设置 `enforce_eager=false`。

| AsyncFlow 配置 | Qwen2.5-Math-7B | Qwen3-30B-A3B-Base |
| --- | ---: | ---: |
| NPU 数（按 die 计） | 64 | 128 |
| 训练后端 | FSDP | FSDP2 |
| `train_batch_size` | 128 | 512 |
| `ppo_mini_batch_size` | 32 | 64 |
| 平均 response 长度（token） | 约 1000 | 约 900 |
| Rollout 张量并行度（TP） | 2 | 4 |
| `gpu_memory_utilization` | 0.85 | 0.80 |
| `num_workers` | 256 | 256 |
| `staleness` | 5 | 2 |

两组 AsyncFlow 实验的 `ref_experience_count`、`fwd_experience_count` 和 `reward_experience_count` 分别为 8、8 和 16。同步训练关闭 `partial_rollout`，Fully Async 和 AsyncFlow 均开启。7B 的 AsyncFlow 使用 `only_forward=true`。

### 数据窗口与权重同步周期

AsyncFlow 的 `staleness` 同时限制在途 prompt 数和 Rollout 可落后 Trainer 的权重版本数。Fully Async 通过 `staleness_threshold` 调节在途数据量，权重同步周期还取决于 `require_batches` 和参数同步间隔。下表列出吞吐对照中两种方案实际使用的配置。

| 模型 | 方案 | `train_batch_size` | PPO mini-batch | 在途 prompt 窗口 | 每次权重同步间的 mini-batch 数 |
| --- | --- | ---: | ---: | --- | ---: |
| 7B | Fully Async | 512 | 32 | 512 × (1 + 0.5) = 768 | 4 |
| 7B | AsyncFlow | 128 | 32 | 128 × (1 + 5) = 768 | 4 |
| 30B | Fully Async | 512 | 64 | 512 × (1 + 2) = 1536 | 8 |
| 30B | AsyncFlow | 512 | 64 | 512 × (1 + 2) = 1536 | 8 |

Fully Async 在 7B 上使用 `require_batches=4`、`param_sync_step=4`，在 30B 上使用 `require_batches=1`、`trigger_parameter_sync_step=8`。AsyncFlow 每完成一个 `train_batch_size` 的训练同步一次权重。

## 2. 端到端吞吐

`perf/throughput` 表示按 NPU die 数归一化的端到端吞吐（tokens/s/die）。吞吐倍数由表中数值除以同一模型的同步基线计算，保留两位小数。Fully Async 按 Rollout / Train 分配 NPU，AsyncFlow 按 Rollout / Ref / Fwd / Trainer 分配。30B 的三组对照均使用 `bypass_mode=false`。

| 模型 | 方案 | NPU 分配 | `num_workers` | 吞吐（tokens/s/die） | 相对同步基线 |
| --- | --- | --- | ---: | ---: | ---: |
| 7B | verl 同步训练 | 共用 64 | 8 | 59.3 | 1.00× |
| 7B | Fully Async | 48 / 16 | 8 | 149.66 | 2.52× |
| 7B | AsyncFlow | 52 / 2 / 2 / 8 | 256 | **226.8** | **3.82×** |
| 30B | verl 同步训练 | 共用 128 | 512 | 47.74 | 1.00× |
| 30B | Fully Async | 64 / 64 | 8 | 80.92 | 1.70× |
| 30B | AsyncFlow | 80 / 8 / 8 / 32 | 256 | **155.93** | **3.27×** |

下图展示 7B AsyncFlow 实验中 Rollout、Ref、Fwd 和 Trainer 在时间轴上的执行情况。

![7B AsyncFlow 各角色的执行时间线](./images/abf5edad-1951-4f88-80fc-4a7d11fc00b0.png)

30B 主实验共使用 128 个 NPU die。下图从上到下展示 Actor Fwd、Trainer、Ref 和 Rollout 等角色的执行轨迹。Trainer 每完成 8 个 mini-batch 同步一次权重。

![30B AsyncFlow 的运行时间线，Rollout、Ref、Fwd 和 Trainer 分别使用 80、8、8 和 32 个 NPU die](./images/qwen3-30b-asyncflow-trace.png)

## 3. 精度评测

### Qwen2.5-Math-7B

在同一组下游任务上，比较同步训练与 AsyncFlow 在四个 `staleness` 取值下的评测得分（%）。

| 评测集 | 同步训练 | AsyncFlow（0） | AsyncFlow（1） | AsyncFlow（2） | AsyncFlow（4） |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 90.98 | 91.89 | 90.98 | **92.42** | 91.28 |
| MATH 500 | 44.60 | 45.20 | 46.00 | **47.20** | 43.00 |

在这组测量中，`staleness=2` 时两项得分最高。将其调到 4 后，MATH 500 得分降至 43.00，比同步训练低 1.60 个百分点。下图为对应的训练 reward 曲线。

![7B 同步与异步训练的 reward 曲线](./images/13f18a70-1ed9-4a6b-9dbb-f760b57a3d99.png)

### Qwen3-30B-A3B-Base

使用 AISBench 对基模和训练 95 步后的同步、异步权重评测 pass@1（%）。

| 评测集 | 基模 | 同步训练（95 步） | AsyncFlow（95 步） |
| --- | ---: | ---: | ---: |
| GSM8K | 87.11 | 93.25 | 93.56 |
| MATH 500 | 48.60 | 53.00 | 51.00 |
| AIME 2024 | 6.67 | 6.67 | 6.67 |

与同步训练相比，AsyncFlow 的 GSM8K 得分高 0.31 个百分点，MATH 500 低 2.00 个百分点，AIME 2024 得分相同。

另一次训练 reward 对照采用 `train_batch_size=64`、`ppo_mini_batch_size=32`，每个 prompt 采样 4 次。取 `staleness=0` 时，AsyncFlow 与同步训练在 95 步内的平均 reward 曲线接近，按步计算的两条曲线差值的均方根约为 0.064。
