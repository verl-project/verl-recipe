# Two-node Ascend ablations at `c864490`

Local benchmark record for December 10, 2026. Each arm ran once. The results describe this workload and topology, and run-to-run variability was not measured.

## Environment and measurement

- Hardware was 2 × 8 Ascend 910B1 across two 8-NPU hosts. The workload used veRL v0.8.0, Qwen3-VL-4B-Instruct and Geo3K.
- All arms used `RESPONSE_LENGTH=1024`, `MICRO_BATCH=2`, `STALENESS=2`, `SYNC_INTERVAL=1`, `REQUIRE_BATCHES=1`, `ENFORCE_EAGER=true` and `FREE_CACHE_ENGINE=true`. `VLLM_PLUGINS` excluded `ascend_service_profiling`.
- `WARMUP_STEPS=2`, `MEASURED_STEPS=6`. The tables use the six records with `training/global_step=3..8`. Timings are arithmetic means in seconds. Each throughput divides the six-step total by the sum of `timing_s/step`. The per-step trajectory mean averages each step's trajectory rate separately.
- Output tokens are the sum of each step's trajectory count × `response_length/mean`. Total tokens are the sum of `perf/total_num_tokens`. The end-to-end multiplier and percentage compare aggregate **trajectories/s** with the matched baseline. A multiplier next to a stage timing divides the baseline stage time by the arm's stage time.
- T and R denote trainer and rollout slots. T-on-R runs auxiliary training on rollout slots. R-on-T runs hybrid rollout replicas on trainer slots. Each case uses `native_v080_cache_reclaim` as its baseline.

## Case 1b · 4T+12R · training-bound

`FSDP_SIZE=4`, `PPO_EPOCHS=4`, 64 prompts × 8 responses = 512 trajectories per step. The baseline spent 95.2% of step time in `update_actor`.

| Arm | gen (s) | update_actor (s) | param_sync (s) | step (s) | traj/s aggregate | traj/s per-step mean | output tok/s | total tok/s | Trajectory speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_v080_cache_reclaim` | 5.59 | 175.79 | 3.26 | 184.67 | 2.772 | 2.791 | 2,241.25 | 2,811.60 | 1.000× |
| `trainer_on_rollout` | 6.63 | 144.18 (1.219×) | 4.22 | 155.07 | 3.302 | 3.639 | 2,656.53 | 3,334.03 | **1.191× (+19.1%)** |
| `bidirl_full` | 6.22 | 140.04 (1.255×) | 4.05 | 150.34 | 3.406 | 3.799 | 2,753.30 | 3,443.57 | **1.228× (+22.8%)** |

- A separate startup-only topology check observed `primary_mesh=(1, 4)`, `auxiliary_mesh=(3, 4)`, `fsdp_size=4`, `weight_groups=4 (size=4 each)` and `grad_groups=4 (size=2 each)`.
- T-on-R borrowed on steps 3, 5 and 7 in both borrowing arms. In `bidirl_full`, step 3 split the PPO sample work `512:1536` between primary and auxiliary (`128:384` per epoch). The adaptive split moved to `992:1056` on step 5 and `944:1104` on step 7.
- On steps 4, 6 and 8, `rollout_queue_headroom` blocked borrowing with `queue=0` and an estimated stall of about 91–96 s. R-on-T did not trigger in the measured window.

## Case 2b · 12T+4R · rollout-bound

`FSDP_SIZE=4`, `PPO_EPOCHS=1`, 60 prompts × 8 responses = 480 trajectories per step. The hybrid limits were `hybrid_window_max_requests=null` and `hybrid_max_inflight_per_replica=32`. The baseline spent 71.4% of step time in `gen`.

The earlier batch of 64 × 8 = 512 trajectories failed the equal-partition assertion in veRL's `seqlen_balancing.py:147` because 512 is indivisible by 12 trainer ranks. Case 2b used 480, which divides evenly across all 12 ranks.

| Arm | gen (s) | update_actor (s) | param_sync (s) | step (s) | traj/s aggregate | traj/s per-step mean | output tok/s | total tok/s | Trajectory speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_v080_cache_reclaim` | 79.67 | 20.51 | 4.43 | 111.56 | 4.303 | 4.404 | 3,347.97 | 4,220.52 | 1.000× |
| `rollout_on_trainer` | 68.64 (1.161×) | 18.96 | 4.79 | 102.02 | 4.705 | 4.792 | 3,652.89 | 4,600.57 | **1.093× (+9.34%)** |
| `bidirl_full` | 72.51 (1.099×) | 19.14 | 4.70 | 105.07 | 4.568 | 5.148 | 3,560.39 | 4,499.77 | **1.062× (+6.17%)** |

- R-on-T expanded rollout from 4 to 16 replicas by adding 12 hybrid replicas. The observed windows recorded `hybrid_quota_throttled=0` and `handoff_pending=0`. Switching took about 12–15 s per window.
- In `bidirl_full`, `rollout_queue_headroom` blocked T-on-R on all six measured steps. R-on-T alone had the highest aggregate trajectory rate in this case.

## Case 3 · 8T+8R · balanced split

`FSDP_SIZE=-1`, `PPO_EPOCHS=1`, 64 prompts × 8 responses = 512 trajectories per step. The hybrid limits were `hybrid_window_max_requests=null` and `hybrid_max_inflight_per_replica=32`.

| Arm | gen (s) | update_actor (s) | param_sync (s) | step (s) | traj/s aggregate | traj/s per-step mean | output tok/s | total tok/s | Trajectory speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_v080_cache_reclaim` | 47.744 | 24.941 | 4.034 | 77.318 | 6.622 | 8.036 | 5,028.84 | 6,369.14 | 1.000× |
| `rollout_on_trainer` | 45.160 (1.057×) | 25.971 | 4.165 | 76.003 | 6.737 | 7.604 | 5,165.66 | 6,532.37 | **1.017×** |
| `trainer_on_rollout` | 49.147 | 24.204 (1.030×) | 4.486 | 78.732 | 6.503 | 7.802 | 4,947.61 | 6,273.10 | **0.982×** |
| `bidirl_full` | 51.132 | 26.074 | 3.669 | 82.215 | 6.228 | 7.132 | 4,773.78 | 6,032.57 | **0.940×** |

- `rollout_queue_headroom` blocked T-on-R on all six measured steps in both arms with T-on-R enabled.
- Both R-on-T arms probed on step 5. The measured `combined_rate` fell below `primary_rate`, and the scheduler declined further borrowing with `no_auxiliary_gain` on steps 6–8.

See the [performance evaluation protocol](../performance.md) for the repeated-run procedure.
