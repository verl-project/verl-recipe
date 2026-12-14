#!/usr/bin/env bash
set -euo pipefail

ACTION=${1:-}
DRY_RUN=${DRY_RUN:-0}
IMAGE=${IMAGE:-docker.m.daocloud.io/ascendai/verl:v0.8.0-cann9.0.0-torch_npu2.9.0post2-910b-ubuntu22.04-py3.11-vllm}
EXPERIMENT_ROOT=${EXPERIMENT_ROOT:-/workspace/bidirl}
RECIPE_ROOT=${RECIPE_ROOT:-${EXPERIMENT_ROOT}/recipe}
VERL_ROOT=${VERL_ROOT:-${EXPERIMENT_ROOT}/verl}
HEAD_CONTAINER=${HEAD_CONTAINER:-bidirl-ray-head}
WORKER_CONTAINER=${WORKER_CONTAINER:-bidirl-ray-worker}
HEAD_IP=${HEAD_IP:-}
WORKER_IP=${WORKER_IP:-}
WORKER_HOST=${WORKER_HOST:-${WORKER_IP}}

usage() {
  echo "usage: $0 {head-start|worker-start|status|stop}" >&2
  exit 2
}

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

run_local() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    print_command "$@"
  else
    "$@"
  fi
}

run_worker() {
  local command
  printf -v command '%q ' "$@"
  if [[ "${DRY_RUN}" == "1" ]]; then
    print_command ssh -o BatchMode=yes -o ConnectTimeout=10 "${WORKER_HOST}" "${command}"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${WORKER_HOST}" "${command}"
  fi
}

local_container_exists() {
  docker container inspect "${HEAD_CONTAINER}" >/dev/null 2>&1
}

worker_container_exists() {
  run_worker docker container inspect "${WORKER_CONTAINER}" >/dev/null 2>&1
}

COMMON_DOCKER_ARGS=(
  --network host
  --ipc host
  --privileged
  --restart no
  --workdir "${RECIPE_ROOT}"
  -v /data:/data
  -v /models:/models
  -v "${EXPERIMENT_ROOT}:${EXPERIMENT_ROOT}"
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi
  -v /usr/bin/msnpureport:/usr/bin/msnpureport
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware
  -v /usr/local/sbin:/usr/local/sbin
)

start_head() {
  : "${HEAD_IP:?Set HEAD_IP to the Ray head node address}"
  if [[ "${DRY_RUN}" != "1" ]] && local_container_exists; then
    echo "refusing to replace existing container ${HEAD_CONTAINER}" >&2
    exit 1
  fi
  local command
  printf -v command 'export PYTHONPATH=%q:%q:"${PYTHONPATH:-}"; exec ray start --head --node-ip-address=%q --port=6379 --dashboard-host=127.0.0.1 --dashboard-port=8265 --disable-usage-stats --block' \
    "${VERL_ROOT}" "${RECIPE_ROOT}" "${HEAD_IP}"
  run_local docker run -d --name "${HEAD_CONTAINER}" "${COMMON_DOCKER_ARGS[@]}" "${IMAGE}" bash -lc "${command}"
}

start_worker() {
  : "${HEAD_IP:?Set HEAD_IP to the Ray head node address}"
  : "${WORKER_IP:?Set WORKER_IP to the Ray worker node address}"
  : "${WORKER_HOST:?Set WORKER_HOST to the SSH worker host}"
  if [[ "${DRY_RUN}" != "1" ]] && worker_container_exists; then
    echo "refusing to replace existing container ${WORKER_CONTAINER} on ${WORKER_HOST}" >&2
    exit 1
  fi
  local command
  printf -v command 'export PYTHONPATH=%q:%q:"${PYTHONPATH:-}"; exec ray start --address=%q --node-ip-address=%q --disable-usage-stats --block' \
    "${VERL_ROOT}" "${RECIPE_ROOT}" "${HEAD_IP}:6379" "${WORKER_IP}"
  run_worker docker run -d --name "${WORKER_CONTAINER}" "${COMMON_DOCKER_ARGS[@]}" "${IMAGE}" bash -lc "${command}"
}

show_status() {
  : "${HEAD_IP:?Set HEAD_IP to the Ray head node address}"
  : "${WORKER_HOST:?Set WORKER_HOST to the SSH worker host}"
  run_local docker inspect "${HEAD_CONTAINER}" --format 'head={{.State.Status}} id={{.Id}}'
  run_local timeout 15 docker exec "${HEAD_CONTAINER}" ray status --address="${HEAD_IP}:6379"
  run_worker docker inspect "${WORKER_CONTAINER}" --format 'worker={{.State.Status}} id={{.Id}}'
}

stop_cluster() {
  : "${WORKER_HOST:?Set WORKER_HOST to the SSH worker host}"
  if [[ "${DRY_RUN}" == "1" ]] || worker_container_exists; then
    run_worker docker inspect "${WORKER_CONTAINER}" --format 'stopping worker id={{.Id}}'
    run_worker docker stop --time 30 "${WORKER_CONTAINER}"
    run_worker docker rm "${WORKER_CONTAINER}"
  fi
  if [[ "${DRY_RUN}" == "1" ]] || local_container_exists; then
    run_local docker inspect "${HEAD_CONTAINER}" --format 'stopping head id={{.Id}}'
    run_local docker stop --time 30 "${HEAD_CONTAINER}"
    run_local docker rm "${HEAD_CONTAINER}"
  fi
}

case "${ACTION}" in
  head-start) start_head ;;
  worker-start) start_worker ;;
  status) show_status ;;
  stop) stop_cluster ;;
  *) usage ;;
esac
