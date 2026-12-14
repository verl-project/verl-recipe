# [RFC][Recipe Proposal] BiDiRL: Bidirectional Resource Borrowing

Status: experimental Draft for implementation review. Both directions are
opt-in and disabled by default. This document makes no quantitative speedup
or production-readiness claim.

## Summary and value

Fixed trainer/rollout allocations can leave devices idle at different phases
of an asynchronous RL pipeline. BiDiRL provides two complementary paths:

- **Rollout-on-TrainPool:** trainer devices serve hybrid rollout replicas while
  the trainer waits for complete training samples.
- **Trainer-on-RollPool:** rollout devices perform an auxiliary partition of
  actor training and return gradients to the Primary Trainer.

The distinguishing contribution is the second direction and its coordination
with the first. The intended value is configurable reuse of otherwise idle
capacity, with explicit switching costs and a baseline-comparison harness.
Net benefit depends on the workload and system; it is an evaluation question,
not an assumption of this proposal.

## Scope and dependency

The recipe pins official, unmodified veRL v0.8.0 at
`7aed6b230776f963fa09509c10d9c3a767d1102c`; see
[REQUIRED_VERL.txt](../REQUIRED_VERL.txt). It adds `bidirl/` and the recipe index,
without modifying veRL Core or other recipes.

The recipe uses the v0.8.0 Fully Async APIs. Asymmetric reverse borrowing
uses FSDP2 with a common shard size that divides both pools and Ulysses SP=1.
The shell examples default to Ascend/NPU and the scaling launcher also
accepts `BIDIRL_DEVICE=cuda`.

## Architecture and component responsibilities

| Module | Responsibility | Runtime boundary |
| --- | --- | --- |
| `main.py` | Extends `FullyAsyncTaskRunner`, creates components and per-shard communication groups | Keeps the upstream lifecycle |
| `compat/v080/` | Exact-source/runtime contracts, worker mesh and replica adapters | Version-specific boundary |
| `runtime/` | Queue, staleness, recovery, lease and telemetry contract utilities | Pure utilities; not a replacement of every upstream data path |
| `models/`, `planner/` | Rate/time/memory/communication models and legal initial split search | Utilities/offline planning; no automatic online calibration claim |
| `scheduler/` | Admission, cost/observation types, workload partition and coordination | Decisions consume configured observations |
| `rollout/` | Hybrid replica registration and standalone pause/drain/sleep/wake | Owns rollout-side transitions |
| `trainer/` | Paired actor work, parameter/gradient transport, Primary-only optimizer | Owns training-side transitions |
| `experiments/`, `scripts/` | Baselines, experiment selection, manifests and summaries | Separate from training policy |

## End-to-end execution

### Normal path

`BiDiRLTaskRunner` validates configuration and extends the upstream component
initialization. Rollout generation, queue consumption, reward/advantage work and
weight updates retain the v0.8.0 Fully Async lifecycle. With no admitted borrow
window, the trainer calls the upstream training or sample-fetch path.

### Trainer to rollout

1. The trainer observes a sample deficit and evaluates admission using configured
   primary/auxiliary rates and switching costs.
2. It checks the lease, synchronizes hybrid weights, offloads training state and
   registers/activates borrowed hybrid rollout replicas.
3. It waits for the upstream sample requirement.
4. A `finally` path removes borrowed replicas and restores the trainer device.

### Rollout to trainer

1. The trainer checks queue availability and admission, then chooses a
   divisor-safe partition before switching resources.
2. The rollouter pauses new generation, drains requests, removes serving
   endpoints and sleeps standalone replicas.
3. Auxiliary FSDP workers load and receive the Primary parameters through one
   broadcast group per shard.
4. Both sides run forward/backward on their partitions. Auxiliary workers send
   weighted gradients to the Primary; only the Primary steps the optimizer.
5. Parameters synchronize after the update. Auxiliary workers offload, and
   rollout replicas wake and rejoin serving.

See [architecture.md](architecture.md) for the exact classes and methods.

## Correctness boundary

The implementation validates replica coverage, per-shard parameter layouts
and divisor-safe splits. The Primary owns optimizer steps and publication.
Static token-mean splits use valid-token weights. Sequence-mean splits add
both pool gradients with the full logical mini-batch as the denominator.
CPU tests compare these reductions against veRL's full-batch loss with
variable response masks. Accelerator validation is a deployment review gate.

`GradientEnvelope`/`GradientLedger` and lease/recovery utilities have separate
contract tests.

## Configuration and usage

```yaml
bidirl:
  directions:
    rollout_on_trainer: false
    trainer_on_rollout: false
```

Forward borrowing also requires `async_training.use_trainer_do_validate=true`.
Set deployment-specific rates, switch costs and memory budgets under
`bidirl.scheduler` before enabling either direction. These are configured
observations, not automatically calibrated measurements.

Public launcher defaults are `/models/Qwen3-VL-4B-Instruct`, `/data/geo3k` and
`./outputs/bidirl/`. All can be overridden. Cluster addresses require explicit
input; the optional `GLOO_SOCKET_IFNAME` is never tied to a particular machine.
Start with `DRY_RUN=1`; examples are in the [README](../README.md) and
[testing guide](testing.md).

## Relationship to upstream work

[veRL #6556](https://github.com/verl-project/verl/pull/6556) and
[#7373](https://github.com/verl-project/verl/pull/7373) address trainer-to-rollout
resource reuse in upstream async training. BiDiRL does not claim exclusive
ownership of forward borrowing or switching-cost awareness.

This v0.8.0 recipe is a separate contribution boundary. A future current-main
port should reuse the upstream forward controller and introduce only the
required reverse-training/lifecycle interfaces, subject to maintainer agreement.
No V1 core integration is bundled into this PR.

## Validation and performance methodology

CPU tests cover pure contracts, source structure, planners, experiment summaries
and launcher previews. The exact-source check is enabled explicitly through
`BIDIRL_VERL_SOURCE`; it verifies source APIs, not accelerator execution.
See [testing.md](testing.md) for commands and boundaries.

The harness compares the unmodified
`verl.experimental.fully_async_policy.fully_async_main` entry point with
forward-only, reverse-only and full BiDiRL. Match device budgets, workload,
cache policy and warm-up, and retain complete raw records. See [performance.md](performance.md) for the repeated-run evaluation method
and [benchmarks/ascend-16npu-c864490.md](benchmarks/ascend-16npu-c864490.md)
for preliminary single-run Ascend 910B1 observations.

## Review gates

- Differential loss, gradient and optimizer-state checks for variable sequence
  lengths, masks, micro-batching and each supported aggregation mode.
- Runtime ownership, lease/version handling, failure cleanup and duplicate
  completion checks on actual distributed worker paths.
- Exact-version accelerator startup, updates and repeated same-budget evaluation
  before making a workload-specific performance claim.
- Explicit maintainer/owner approval before changing Draft status or defaults.

## Contribution and maintenance

This recipe PR adds `bidirl/` and the top-level recipe index without modifying
veRL Core or other recipes. Unit and contract tests accompany the modules under
`bidirl/tests/`.

The v0.8.0 pin and both opt-in flags remain unchanged. Future correctness,
performance and current-main API work should be independently reviewable.
