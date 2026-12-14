# BiDiRL

BiDiRL 是 Fully Async RL 的实验性双向资源借用 recipe：训练侧空闲设备
可以辅助 rollout，rollout 侧空闲设备可以执行辅助 actor 训练。
Primary Trainer 负责 optimizer step 和模型版本发布。

两个借用方向默认关闭；开启前请阅读 [RFC 评审门槛](docs/RFC_en.md#review-gates)。
当前实机验证覆盖 Ascend 910B1（单次重复、6 步测量口径），NVIDIA CUDA 尚未做端到端实测。

## veRL 版本要求

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 固定官方未修改的 veRL v0.8.0：
`7aed6b230776f963fa09509c10d9c3a767d1102c`。无需修改 veRL Core。
以下命令从 `verl-recipe` 根目录执行，运行环境需满足该版本的依赖要求：

```bash
./install_verl.sh --recipe bidirl --show
./install_verl.sh --recipe bidirl
```

此版本不是 V1 `separate_async` 适配版。

## 使用入口

- 训练：`python3 -m bidirl.main --config-path=config --config-name=bidirl_ppo_trainer`
- 静态规划：`python3 -m bidirl.planner.cli --help`
- 四组实验：`bash bidirl/scripts/run_ablation.sh`
- 单节点/双节点实验：`bash bidirl/scripts/run_scaling_ablation.sh`
- 可选 Ascend 集群管理：`bash bidirl/scripts/manage_ray_cluster.sh`

Shell 训练示例面向 Ascend/NPU。公共默认路径可通过环境变量覆盖，且模型和
数据文件必须预先准备：

```bash
MODEL_PATH=/models/Qwen3-VL-4B-Instruct \
TRAIN_DATA=/data/geo3k/train.parquet \
VAL_DATA=/data/geo3k/test.parquet \
OUTPUT_DIR=./outputs/bidirl/preview \
DRY_RUN=1 bash bidirl/scripts/run_ablation.sh
```

预览不会启动训练 worker；scaling 预览会写入本地 manifest。确认配置和
设备环境后才移除 `DRY_RUN=1`。实验脚本会主动开启所选实验组的借用方向，
这与训练配置的“默认关闭”不同。

FSDP2 反向借用支持不同大小的 trainer 和 rollout 池。
将 `actor_rollout_ref.actor.fsdp_config.fsdp_size` 设为两池 world size
的公约数，并使用 Ulysses SP=1。见[双机启动配置](docs/testing.md#two-eight-device-hosts)。

原生对照入口是 `verl.experimental.fully_async_policy.fully_async_main`，
不是关闭两个开关的 BiDiRL 包装器。

## 初步 Ascend 910B1 实测观察

以下为双机 16 卡（2 × 8 Ascend 910B1）上使用 Qwen3-VL-4B-Instruct 与 Geo3K 的
单次 6 步（`training/global_step=3..8`）消融结果（按总量法 `trajectories/s` 相对同配置
`native_v080_cache_reclaim` 基线，详见[完整实测记录](docs/benchmarks/ascend-16npu-c864490.md)）：

| 场景 | Native 基线 | 最优 BiDiRL 组 | `bidirl_full` |
| --- | ---: | --- | ---: |
| 4T+12R，`PPO_EPOCHS=4`，64×8（训练瓶颈） | 2.772 traj/s | `bidirl_full`：3.406 traj/s（**1.228×**） | **1.228×** |
| 12T+4R，`PPO_EPOCHS=1`，60×8（生成瓶颈） | 4.303 traj/s | `rollout_on_trainer`：4.705 traj/s（**1.093×**） | **1.062×** |
| 8T+8R，`PPO_EPOCHS=1`，64×8（均衡切分） | 6.622 traj/s | `rollout_on_trainer`：6.737 traj/s（**1.017×**） | 0.940× |

以上结果未测多次重复方差；目标负载和硬件栈的实际收益请按
[性能评估方法](docs/performance.md) 独立验证。

## 文档

- [RFC 与评审门槛](docs/RFC_en.md)
- [架构与模块边界](docs/architecture.md)
- [验证和公共集群示例](docs/testing.md)
- [性能评估方法](docs/performance.md)
- [双机 16 卡 Ascend 910B1 实测记录](docs/benchmarks/ascend-16npu-c864490.md)
