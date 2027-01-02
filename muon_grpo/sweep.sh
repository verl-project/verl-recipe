#!/usr/bin/env bash
# Runs one after another, never in parallel: they share one GPU. A finished run is skipped, so this can be restarted.
#
#   bash recipe/muon_grpo/sweep.sh lr                       # 3 learning rates per optimizer, seed 1
#   LRS="1e-6 1e-4" bash recipe/muon_grpo/sweep.sh lr      # another grid
#   bash recipe/muon_grpo/sweep.sh seeds 3e-6 1e-6          # seeds 2 and 3 at the chosen AdamW and Muon rates
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE=${1:?usage: sweep.sh lr | seeds ADAMW_LR MUON_LR}

run() { # optimizer lr seed
    local out="${PWD}/runs/muon_grpo/$1_lr$2_seed$3"
    if [ -e "${out}/done" ]; then
        echo "== skip ${out} (already finished)"
        return
    fi
    if [ -d "${out}" ]; then
        mv "${out}" "${out}.failed.$(date +%s)"
    fi
    echo "== run optimizer=$1 lr=$2 seed=$3"
    if OPTIMIZER=$1 LR=$2 SEED=$3 OUT_DIR="${out}" bash "${HERE}/run_muon_grpo.sh"; then
        touch "${out}/done"
    else
        echo "== FAILED: ${out}; see train.log" >&2
    fi
}

case "${MODE}" in
lr)
    # the middle rate first, so a stopped sweep still has one comparable pair
    for lr in ${LRS:-1e-5 3e-6 3e-5}; do
        run adamw "${lr}" 1
        run muon "${lr}" 1
    done
    ;;
seeds)
    adamw_lr=${2:?AdamW learning rate}
    muon_lr=${3:?Muon learning rate}
    for seed in 2 3; do
        run adamw "${adamw_lr}" "${seed}"
        run muon "${muon_lr}" "${seed}"
    done
    ;;
*)
    echo "unknown mode: ${MODE}" >&2
    exit 2
    ;;
esac
