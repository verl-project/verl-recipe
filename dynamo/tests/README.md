# Dynamo Tests

## CPU Unit & Contract Suite

Run from a `verl` checkout with this repository placed or symlinked at `recipe/`:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q     -p pytest_asyncio.plugin --import-mode=importlib recipe/dynamo/tests
```

- [`test_dynamo_minimal.py`](test_dynamo_minimal.py): Verifies zero monkeypatching of `LLMServerManager`, multi-replica pool coordination, `/inference/v1/generate` & `/generate` response parsing, `pause_gate` in-flight cancellation, 1-hop `vllm_ipc`/`vllm_nccl` control client, and PR #18443 ThunderAgent policy generation.
- [`test_main_ppo.py`](test_main_ppo.py): Checks that all presets and shell launchers invoke `verl.trainer.main_ppo` directly with valid Hydra searchpaths.
- [`test_smoke_launchers.py`](test_smoke_launchers.py): Dry-runs all [`smoke/`](smoke/) scripts, [`run_pd_disagg_rl.sh`](../run_pd_disagg_rl.sh), and [`train_qwen3_30b_{vllm,sglang}.sh`](../train_qwen3_30b_vllm.sh) with a mock child interpreter to validate CLI overrides.
- [`test_ci_suite.py`](test_ci_suite.py): Exercises log parsing, steady-state warmup filtering, and pass/fail gates in [`ci/ci_compare_results.py`](ci/ci_compare_results.py).
- [`check_continuations.py`](check_continuations.py): Scans all `.sh` / `.sbatch` scripts for broken line continuations:
  ```bash
  python3 recipe/dynamo/tests/check_continuations.py
  ```

## GPU Smoke & 12-Arm CI Suite

- [`ci/`](ci/): Automated `{vllm, sglang} × {colocate_sync, colocate_async, fully_async} × {native, dynamo}` parity and latency benchmark suite ([`ci_vllm_suite.sh`](ci/ci_vllm_suite.sh), [`ci_sglang_suite.sh`](ci/ci_sglang_suite.sh)).
- [`smoke/`](smoke/): Single-command V1 colocate and separate smoke launchers (`{colocate, separate} × {vllm, sglang}`).
