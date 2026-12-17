#!/usr/bin/env bash
set -euo pipefail

# Run all 3 modes (colocate_sync, colocate_async, fully_async) x (native, dynamo)
# for ENGINE=sglang on a 0.5B model and gate on correctness + <=10% step overhead.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LOG_DIR=${LOG_DIR:-"/tmp/verl_dynamo_ci_logs/sglang"}
MODES_STR=${MODES:-"colocate_sync colocate_async fully_async"}
TOTAL_STEPS=${TOTAL_STEPS:-6}
WARMUP_STEPS=${WARMUP_STEPS:-2}
MAX_OVERHEAD=${MAX_OVERHEAD:-0.10}
mkdir -p "${LOG_DIR}"

cleanup_between_runs() {
    python3 - << 'CLEAN_PY' || true
import os, signal, time
me = os.getpid()
my_job = os.environ.get("SLURM_JOB_ID", "")
targets = ("-m dynamo.frontend", "-m dynamo.vllm", "-m dynamo.sglang", "-m sglang.launch_server", "sglang::", "VLLM::EngineCore", "nats-server -p", "etcd --name", "ray::")
def matching_pids():
    out = []
    for pid_str in os.listdir("/proc"):
        if not pid_str.isdigit() or int(pid_str) == me:
            continue
        pid = int(pid_str)
        try:
            if my_job:
                env_bytes = open(f"/proc/{pid}/environ", "rb").read()
                if f"SLURM_JOB_ID={my_job}".encode() not in env_bytes:
                    continue
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "ignore")
            if any(t in cmd for t in targets) and "worker_" not in cmd and "ci_" not in cmd:
                out.append(pid)
        except OSError:
            pass
    return out

for p in matching_pids():
    try: os.kill(p, signal.SIGTERM)
    except OSError: pass
time.sleep(3)
for p in matching_pids():
    try: os.kill(p, signal.SIGKILL)
    except OSError: pass
CLEAN_PY
    sleep 2
}
read -r -a MODES_ARR <<< "${MODES_STR}"
for mode in "${MODES_ARR[@]}"; do
    for stack in native dynamo; do
        echo "============================================================"
        echo "[CI] Running ENGINE=sglang STACK=${stack} MODE=${mode}"
        echo "============================================================"
        cleanup_between_runs
        ENGINE=sglang STACK="${stack}" MODE="${mode}" TOTAL_STEPS="${TOTAL_STEPS}" \
            LOG_FILE="${LOG_DIR}/sglang_${stack}_${mode}.log" \
            bash "${SCRIPT_DIR}/ci_common.sh" "$@"
    done
done
cleanup_between_runs

python3 "${SCRIPT_DIR}/ci_compare_results.py" \
    --log-dir "${LOG_DIR}" \
    --engines sglang \
    --modes "${MODES_ARR[@]}" \
    --expected-steps "${TOTAL_STEPS}" \
    --warmup-steps "${WARMUP_STEPS}" \
    --max-overhead "${MAX_OVERHEAD}" \
    --json-out "${LOG_DIR}/summary_sglang.json" \
    --md-out "${LOG_DIR}/summary_sglang.md"
