#!/usr/bin/env bash
# Install the kubernetes-sigs/agent-sandbox controller + CRDs and grant the Ray pods' ServiceAccount(s) the RBAC that
# uni-agent's GKEAgentSandbox needs (README section 4). Idempotent: re-running only re-applies what is missing.
#
# Usage (needs kubectl pointed at the cluster, with permission to create CRDs, ClusterRoles and Roles):
#   SANDBOX_NAMESPACE=default RAY_NAMESPACE=default RAY_SERVICE_ACCOUNTS=default bash deepswe_tpu/setup_agent_sandbox.sh
#
# Environment:
#   SANDBOX_NAMESPACE      namespace the sandbox pods run in (the run's SANDBOX_NAMESPACE)          [default]
#   RAY_NAMESPACE          namespace the Ray head/worker pods run in                               [SANDBOX_NAMESPACE]
#   RAY_SERVICE_ACCOUNTS   comma-separated ServiceAccounts of the Ray pods                          [default]
#   AGENT_SANDBOX_VERSION  agent-sandbox release to install if the controller is missing            [v1.0.4]
#   TUNE_CONTROLLER=1      also scale the controller for ~1,000 concurrent sandboxes (2 replicas, 8-24 CPU,
#                          16-32 GiB, more workers, unthrottled API client): the settings of our TPU v7x clusters
#   SKIP_CONTROLLER=1      only apply and check RBAC (the controller is managed by someone else)
#   DRY_RUN=1              validate against the API server without changing anything (--dry-run=server)
#
# Version: the image installs the agent-sandbox Python clients pinned in uni-agent's docs/source/concepts/sandbox.md
# (agent-sandbox 9afee70). They call extensions.agents.x-k8s.io/v1beta1 and set spec.warmPoolRef, which agent-sandbox
# serves from v0.5.0 on; older releases (for example v0.2.1) only serve v1alpha1. v1.0.4 is the version our TPU v7x
# clusters run with this client.

set -euo pipefail

SANDBOX_NAMESPACE="${SANDBOX_NAMESPACE:-default}"
RAY_NAMESPACE="${RAY_NAMESPACE:-${SANDBOX_NAMESPACE}}"
RAY_SERVICE_ACCOUNTS="${RAY_SERVICE_ACCOUNTS:-default}"
AGENT_SANDBOX_VERSION="${AGENT_SANDBOX_VERSION:-v1.0.4}"
TUNE_CONTROLLER="${TUNE_CONTROLLER:-0}"
SKIP_CONTROLLER="${SKIP_CONTROLLER:-0}"
DRY_RUN="${DRY_RUN:-0}"

CONTROLLER_NS="agent-sandbox-system"
CONTROLLER_DEPLOY="agent-sandbox-controller"
CRDS=(
  sandboxes.agents.x-k8s.io
  sandboxtemplates.extensions.agents.x-k8s.io
  sandboxwarmpools.extensions.agents.x-k8s.io
  sandboxclaims.extensions.agents.x-k8s.io
)
APPLY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  APPLY_ARGS=(--dry-run=server)
fi

log() { printf '[setup_agent_sandbox] %s\n' "$*"; }
die() { printf '[setup_agent_sandbox] ERROR: %s\n' "$*" >&2; exit 1; }

command -v kubectl >/dev/null || die "kubectl not found"

# True if every CRD exists and serves v1beta1.
crds_serve_v1beta1() {
  local crd versions
  for crd in "${CRDS[@]}"; do
    versions="$(kubectl get crd "${crd}" -o jsonpath='{.spec.versions[?(@.served==true)].name}' 2>/dev/null)" || return 1
    [[ " ${versions} " == *" v1beta1 "* ]] || return 1
  done
}

# True if the controller Deployment exists and runs with --extensions (template / warm-pool / claim controllers).
controller_has_extensions() {
  local args
  args="$(kubectl -n "${CONTROLLER_NS}" get deploy "${CONTROLLER_DEPLOY}" \
    -o jsonpath='{.spec.template.spec.containers[0].args}' 2>/dev/null)" || return 1
  [[ "${args}" == *"--extensions"* ]]
}

# ---- 1. Controller + CRDs -------------------------------------------------------------------------------------------
if [[ "${SKIP_CONTROLLER}" == "1" ]]; then
  log "SKIP_CONTROLLER=1: not installing the controller"
elif crds_serve_v1beta1 && controller_has_extensions; then
  image="$(kubectl -n "${CONTROLLER_NS}" get deploy "${CONTROLLER_DEPLOY}" \
    -o jsonpath='{.spec.template.spec.containers[0].image}')"
  log "agent-sandbox controller already installed (${image}), CRDs serve v1beta1, --extensions on"
else
  url="https://github.com/kubernetes-sigs/agent-sandbox/releases/download/${AGENT_SANDBOX_VERSION}/sandbox-with-extensions.yaml"
  log "installing agent-sandbox ${AGENT_SANDBOX_VERSION} (core + extensions): ${url}"
  if [[ "${DRY_RUN}" == "1" ]] && ! kubectl get namespace "${CONTROLLER_NS}" >/dev/null 2>&1; then
    # A server-side dry run cannot create the namespace, so its namespaced objects would fail; validate client-side.
    log "DRY_RUN=1 on a cluster without ${CONTROLLER_NS}: validating the manifest client-side only"
    kubectl apply --dry-run=client -f "${url}"
  else
    kubectl apply "${APPLY_ARGS[@]}" -f "${url}"
  fi
  if [[ "${DRY_RUN}" != "1" ]]; then
    kubectl -n "${CONTROLLER_NS}" rollout status "deploy/${CONTROLLER_DEPLOY}" --timeout=300s
  fi
fi

if [[ "${TUNE_CONTROLLER}" == "1" && "${SKIP_CONTROLLER}" != "1" ]]; then
  # One DeepSWE run keeps ~1,000 working + ~600 warm sandboxes; the release defaults (1 replica, no resource requests,
  # throttled API client) fall behind at that scale. These are the settings of our TPU v7x clusters (v1.0.4).
  log "tuning ${CONTROLLER_NS}/${CONTROLLER_DEPLOY} for large sandbox fleets${APPLY_ARGS[*]:+ (${APPLY_ARGS[*]})}"
  kubectl -n "${CONTROLLER_NS}" patch deploy "${CONTROLLER_DEPLOY}" "${APPLY_ARGS[@]}" --type=json -p '[
    {"op": "replace", "path": "/spec/replicas", "value": 2},
    {"op": "replace", "path": "/spec/template/spec/containers/0/resources",
     "value": {"requests": {"cpu": "8", "memory": "16Gi"}, "limits": {"cpu": "24", "memory": "32Gi"}}},
    {"op": "replace", "path": "/spec/template/spec/containers/0/args", "value": [
      "--extensions", "--leader-elect", "--api-connections=8", "--separate-watch-connection=true",
      "--cache-label-selectors=true", "--sandbox-concurrent-workers=1000", "--sandbox-claim-concurrent-workers=1000",
      "--sandbox-warm-pool-concurrent-workers=300", "--sandbox-template-concurrent-workers=10",
      "--sandbox-warm-pool-max-refill-rate=1500", "--sandbox-warm-pool-max-batch-size=1200",
      "--disable-claim-events=true", "--disable-sandbox-events=true", "--disable-claim-observability-annotations=true",
      "--kube-api-qps=-1", "--enable-warm-pool-eviction=false", "--sandbox-warm-pool-readiness-grace-period=15m",
      "--sandbox-warm-pool-unschedulable-recheck-interval=1m"]}]'
  if [[ "${DRY_RUN}" != "1" ]]; then
    kubectl -n "${CONTROLLER_NS}" rollout status "deploy/${CONTROLLER_DEPLOY}" --timeout=300s
  fi
fi

if [[ "${DRY_RUN}" != "1" && "${SKIP_CONTROLLER}" != "1" ]]; then
  crds_serve_v1beta1 || die "the agent-sandbox CRDs do not serve v1beta1; install agent-sandbox v0.5.0 or newer (we use v1.0.4)"
  controller_has_extensions || die "${CONTROLLER_NS}/${CONTROLLER_DEPLOY} runs without --extensions; apply sandbox-with-extensions.yaml"
fi

# ---- 2. RBAC for the Ray pods in the sandbox namespace -------------------------------------------------------------
subjects=""
IFS=',' read -r -a service_accounts <<<"${RAY_SERVICE_ACCOUNTS}"
for sa in "${service_accounts[@]}"; do
  subjects+="
  - kind: ServiceAccount
    name: ${sa}
    namespace: ${RAY_NAMESPACE}"
done

RBAC_APPLY_ARGS=("${APPLY_ARGS[@]}")
if ! kubectl get namespace "${SANDBOX_NAMESPACE}" >/dev/null 2>&1; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "DRY_RUN=1: namespace ${SANDBOX_NAMESPACE} does not exist yet; validating the RBAC client-side only"
    RBAC_APPLY_ARGS=(--dry-run=client)
  else
    log "creating namespace ${SANDBOX_NAMESPACE}"
    kubectl create namespace "${SANDBOX_NAMESPACE}"
  fi
fi
log "granting ${RAY_NAMESPACE}:{${RAY_SERVICE_ACCOUNTS}} access to sandboxes in namespace ${SANDBOX_NAMESPACE}"
cat <<EOF | kubectl apply "${RBAC_APPLY_ARGS[@]}" -f -
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: agent-sandbox-manager
  namespace: ${SANDBOX_NAMESPACE}
rules:
  - apiGroups: [""]
    resources: ["pods", "services"]
    # deletecollection: the cleanup reaper deletes a run's pods as a collection before falling back to one-by-one
    # deletes.
    verbs: ["get", "list", "watch", "create", "update", "patch", "delete", "deletecollection"]
  - apiGroups: [""]
    resources: ["pods/exec", "pods/log"]
    verbs: ["get", "create"]
  - apiGroups: ["agents.x-k8s.io"]
    resources: ["sandboxes"]
    verbs: ["get", "list", "watch", "create", "update", "patch", "delete"]
  - apiGroups: ["extensions.agents.x-k8s.io"]
    resources: ["sandboxclaims", "sandboxtemplates", "sandboxwarmpools"]
    verbs: ["get", "list", "watch", "create", "update", "patch", "delete"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: agent-sandbox-manager-binding
  namespace: ${SANDBOX_NAMESPACE}
subjects:${subjects}
roleRef:
  kind: Role
  name: agent-sandbox-manager
  apiGroup: rbac.authorization.k8s.io
EOF

# ---- 3. Check what the Ray pods can do -----------------------------------------------------------------------------
if [[ "${DRY_RUN}" == "1" ]]; then
  log "DRY_RUN=1: skipping the permission checks"
  exit 0
fi
failed=0
for sa in "${service_accounts[@]}"; do
  as="system:serviceaccount:${RAY_NAMESPACE}:${sa}"
  for check in \
    "create sandboxclaims.extensions.agents.x-k8s.io" \
    "watch sandboxclaims.extensions.agents.x-k8s.io" \
    "create sandboxwarmpools.extensions.agents.x-k8s.io" \
    "watch sandboxwarmpools.extensions.agents.x-k8s.io" \
    "create sandboxtemplates.extensions.agents.x-k8s.io" \
    "get sandboxes.agents.x-k8s.io" \
    "create pods/exec" \
    "deletecollection pods"; do
    # shellcheck disable=SC2086  # "verb resource" is split on purpose
    if kubectl auth can-i ${check} -n "${SANDBOX_NAMESPACE}" --as="${as}" >/dev/null 2>&1; then
      log "ok   ${as}: ${check}"
    else
      log "FAIL ${as}: ${check}"
      failed=1
    fi
  done
done
[[ "${failed}" == "0" ]] || die "some permission checks failed (see above)"
log "done: controller ready and RBAC in place for namespace ${SANDBOX_NAMESPACE}"
