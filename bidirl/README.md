# BiDiRL

An experimental, opt-in recipe for bidirectional resource borrowing in Fully
Async reinforcement learning. It reuses idle trainer devices for rollout and
idle rollout devices for auxiliary actor training. The Primary Trainer owns
optimizer steps and model-version publication.

Both directions are disabled by default; see the
[RFC review gates](docs/RFC_en.md#review-gates) before enabling them in a
deployment. Current hardware validation covers Ascend 910B1 (single-run
6-step ablations); NVIDIA CUDA has not yet been benchmarked end-to-end.

## Required veRL version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) pins the unmodified public veRL v0.8.0
commit `7aed6b230776f963fa09509c10d9c3a767d1102c`. No core patch is required.
Run commands below from the `verl-recipe` root in a compatible veRL environment:

```bash
./install_verl.sh --recipe bidirl --show
./install_verl.sh --recipe bidirl
```

The exact pin is intentional; this is not a V1 `separate_async` implementation.

## Entry points

- Training: `python3 -m bidirl.main --config-path=config --config-name=bidirl_ppo_trainer`
- Static planning: `python3 -m bidirl.planner.cli --help`
- Four-arm experiment: `bash bidirl/scripts/run_ablation.sh`
- Single/two-node experiment: `bash bidirl/scripts/run_scaling_ablation.sh`
- Optional Ascend cluster setup: `bash bidirl/scripts/manage_ray_cluster.sh`

The shell training examples target Ascend/NPU and expect model/data files to
exist. Override their public path defaults for your deployment:

```bash
MODEL_PATH=/models/Qwen3-VL-4B-Instruct \
TRAIN_DATA=/data/geo3k/train.parquet \
VAL_DATA=/data/geo3k/test.parquet \
OUTPUT_DIR=./outputs/bidirl/preview \
DRY_RUN=1 bash bidirl/scripts/run_ablation.sh
```

`DRY_RUN=1` prints resolved training commands without starting workers; the
scaling preview also writes its local manifest. Remove it only after reviewing
the configuration and provisioning the required accelerator environment.
These experiment launchers deliberately enable selected borrowing arms; they
are distinct from the default-off training configuration.

With FSDP2, reverse borrowing supports different trainer and rollout world
sizes. Set `actor_rollout_ref.actor.fsdp_config.fsdp_size` to a common divisor
of both pools and use Ulysses SP=1. See [two-host launch configurations](docs/testing.md#two-eight-device-hosts).

The unmodified comparison entry point is
`verl.experimental.fully_async_policy.fully_async_main`, not the BiDiRL wrapper.

## Preliminary Ascend 910B1 observations

Single-run 6-step (`training/global_step=3..8`) ablations on 2 × 8 Ascend 910B1
with Qwen3-VL-4B-Instruct and Geo3K (aggregate `trajectories/s` relative to
matched `native_v080_cache_reclaim`; see
[full benchmark record](docs/benchmarks/ascend-16npu-c864490.md)):

| Scenario | Native baseline | Best BiDiRL arm | Full BiDiRL |
| --- | ---: | --- | ---: |
| 4T+12R, `PPO_EPOCHS=4`, 64×8 (training-bound) | 2.772 traj/s | `bidirl_full`: 3.406 traj/s (**1.228×**) | **1.228×** |
| 12T+4R, `PPO_EPOCHS=1`, 60×8 (rollout-bound) | 4.303 traj/s | `rollout_on_trainer`: 4.705 traj/s (**1.093×**) | **1.062×** |
| 8T+8R, `PPO_EPOCHS=1`, 64×8 (balanced split) | 6.622 traj/s | `rollout_on_trainer`: 6.737 traj/s (**1.017×**) | 0.940× |

Run-to-run variance was not measured; evaluate each target workload and
accelerator stack using the [performance evaluation protocol](docs/performance.md).

## Documentation

- [RFC and review gates](docs/RFC_en.md)
- [Architecture and module boundaries](docs/architecture.md)
- [Local checks and portable cluster setup](docs/testing.md)
- [Performance evaluation protocol](docs/performance.md)
- [Two-node Ascend 910B1 benchmark record](docs/benchmarks/ascend-16npu-c864490.md)
