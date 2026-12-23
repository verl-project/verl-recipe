# Validation and portable environment setup

Run from the `verl-recipe` root. CPU checks require Python, pytest and PyYAML;
accelerator execution separately requires the exact veRL dependency stack.

```bash
./install_verl.sh --recipe bidirl --show
python3 -m pytest -q bidirl/tests
ruff check bidirl
ruff format --check bidirl
python3 -m compileall -q bidirl
bash -n bidirl/scripts/run_ablation.sh
bash -n bidirl/scripts/run_scaling_ablation.sh
bash -n bidirl/scripts/manage_ray_cluster.sh
```

Use the Ruff version in the repository's `.pre-commit-config.yaml`. Supply an
explicit source directory to include the external-source integration checks:

```bash
BIDIRL_VERL_SOURCE=/workspace/verl python3 -m pytest -q bidirl/tests
```

That directory must be the exact official v0.8.0 checkout. An explicitly supplied
invalid directory fails the source contract. These checks verify Git identity,
required source APIs and the partial-rollout client's prefix handling with a
mock backend. Install CPU PyTorch and Hydra to include the gradient comparisons
against v0.8.0's loss function and the configuration composition checks.
Launcher tests use `DRY_RUN=1` without contacting SSH hosts, Docker or a Ray
cluster.

## Paths and launcher previews

| Parameter | Default | Meaning |
| --- | --- | --- |
| `MODEL_PATH` | `/models/Qwen3-VL-4B-Instruct` | Existing local model directory |
| `TRAIN_DATA` | `/data/geo3k/train.parquet` | Training data |
| `VAL_DATA` | `/data/geo3k/test.parquet` | Validation data |
| `OUTPUT_DIR` | `./outputs/bidirl/ablation` or `./outputs/bidirl/scaling` | Local experiment outputs |
| `GLOO_SOCKET_IFNAME` | unset | Optional interface override for scaling |
| `BIDIRL_VERL_SOURCE` | unset | Exact-source integration-test input |

```bash
DRY_RUN=1 bash bidirl/scripts/run_ablation.sh
DRY_RUN=1 TOPOLOGY=two_node bash bidirl/scripts/run_scaling_ablation.sh
```

### Two eight-device hosts

| Rollout + trainer | Environment with `TOPOLOGY=two_node` | Trainer placement groups | Rollout slots | Default FSDP size |
| --- | --- | --- | --- | --- |
| 8 + 8 | No pool overrides | `[8]` | 8 | `-1` |
| 12 + 4 | `ROLLOUT_GPUS=12 TRAINER_GPUS=4` | `[4]` | 12 | 4 |
| 4 + 12 | `ROLLOUT_GPUS=4 TRAINER_GPUS=12` | `[4, 4, 4]` | 4 | 4 |

```bash
TOPOLOGY=two_node TRAINER_GPUS=12 ROLLOUT_GPUS=4 FSDP_SIZE=4 PPO_EPOCHS=1 \
DRY_RUN=1 bash bidirl/scripts/run_scaling_ablation.sh
```

With explicit shapes, `TRAINER_NNODES=3 TRAINER_GPUS_PER_NODE=4` requests
three placement groups. Ray packs two of them onto one physical node and
places the third on the other node. Standalone rollout uses one placement
group per replica at the launcher's default TP=1. Use an accelerator backend
that matches both hosts (`BIDIRL_DEVICE=npu` by default or `cuda` for NVIDIA)
and ensure the Ray node IPs and TCPStore ports are reachable between hosts.

Keep Ulysses SP at 1 for asymmetric reverse borrowing. A manually configured
`REQUIRED_SAMPLES * RESPONSES_PER_PROMPT` must be divisible by the primary
world size for the native actor fallback and large enough for a nonempty
partition on each pool. To enable the two optional experiments, pass
`bidirl.trainer.dynamic_chunking=true` or `bidirl.rollout.rebalance_enabled=true`
to the launcher.

Dry runs print resolved commands. The scaling dry run also writes a manifest
and controller exit marker below `OUTPUT_DIR`; it is not a filesystem no-op.
Training hyperparameters remain configurable using the variables declared in
the scripts. The scripts intentionally select experimental borrowing arms.
The initial switching estimates are 2 seconds to enter, 3 to synchronize
and 2 to exit. Both launchers accept Hydra overrides for BiDiRL arms, for
example `bidirl.scheduler.switch_cost.synchronize=0.0` as a script argument.

## Optional two-node Ascend cluster

`manage_ray_cluster.sh` is an opt-in Docker/SSH helper for a trusted Ascend
environment. It requires explicit node addresses; it will not discover or
contact a preconfigured private machine.

The following TEST-NET addresses are documentation placeholders. Replace them
with your own routable addresses. Prepare the same recipe and exact veRL source
at `/workspace/bidirl/recipe` and `/workspace/bidirl/verl` on both nodes, plus
model/data directories at `/models` and `/data`.

```bash
HEAD_IP=192.0.2.10 DRY_RUN=1 bash bidirl/scripts/manage_ray_cluster.sh head-start
HEAD_IP=192.0.2.10 WORKER_IP=192.0.2.11 WORKER_HOST=compute-worker \
  DRY_RUN=1 bash bidirl/scripts/manage_ray_cluster.sh worker-start
```

`EXPERIMENT_ROOT`, `RECIPE_ROOT`, `VERL_ROOT`, `IMAGE`, `HEAD_CONTAINER` and
`WORKER_CONTAINER` can be overridden. Keep custom recipe/core directories
inside the mounted experiment root, or arrange the matching container mounts.
`WORKER_HOST` defaults only to an explicitly supplied `WORKER_IP`.

Review the printed commands before removing `DRY_RUN=1`. The helper uses
privileged containers, host networking/IPC and Ascend driver mounts; use it only
on a dedicated, trusted experiment platform. `stop` removes only the explicitly
named containers, but must not target a container owned by another workload.

## Validation boundary

CPU checks establish contracts, source shape, parser behavior and portable
command construction. Distributed loss/gradient/optimizer equivalence, worker
failure recovery and accelerator performance remain separate review gates.
See [performance.md](performance.md) for the evaluation protocol.
The [local two-node Ascend benchmark record](benchmarks/ascend-16npu-c864490.md)
documents the single-run ablations at `c864490`.
