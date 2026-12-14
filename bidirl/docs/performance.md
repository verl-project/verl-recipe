# Performance evaluation protocol

This Draft includes experiment tools, not a quantitative speedup claim. Evaluate
each workload on its own hardware and exact dependency environment before
enabling borrowing operationally.

## Comparison arms

| Arm | Entry point | Borrowing |
| --- | --- | --- |
| Native Fully Async | `verl.experimental.fully_async_policy.fully_async_main` | Neither recipe direction |
| Forward only | `bidirl.main` | Rollout-on-TrainPool |
| Reverse only | `bidirl.main` | Trainer-on-RollPool |
| Full BiDiRL | `bidirl.main` | Both directions |

The scaling harness additionally supports a wrapper-off attribution arm and
explicit cache-policy reference arms. Compare like-for-like cache reclamation;
a cache-resident lifecycle reference is not interchangeable with a
cache-reclaiming baseline for reverse borrowing.

## Reproducible protocol

1. Record exact source revisions, dependency versions, physical topology and
   the resolved experiment manifest.
2. Match accelerator counts, model/data, batch size, response limits, precision,
   backend, cache policy, staleness and synchronization interval.
3. Profile rates, communication and switch costs; configure admission explicitly.
4. Run warm-up and steady-state steps with an extra metric-flush drain step.
   Exclude warm-up and drain from the summary.
5. Use repeated runs and retain raw records for every selected arm. Report
   dispersion and which borrowing directions actually admitted work.
6. Report samples/s, effective output tokens/s, step latency, switching and
   synchronization time, memory use and training-quality checks together.

For a matched baseline, percentage change is
`(median_full / median_default - 1) * 100%`. The harness preserves incomplete
or missing-arm status rather than treating missing observations as zero cost.

Example preview:

```bash
TOPOLOGY=two_node REPETITIONS=3 \
ARMS=fully_async_default,rollout_on_trainer,trainer_on_rollout,bidirl_full \
OUTPUT_DIR=./outputs/bidirl/comparison DRY_RUN=1 \
bash bidirl/scripts/run_scaling_ablation.sh
```

The code paths and numeric defaults are review inputs, not evidence that a
particular deployment meets a throughput or correctness acceptance threshold.
