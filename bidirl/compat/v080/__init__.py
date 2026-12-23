"""Narrow compatibility surface for official veRL v0.8.0."""

from .contracts import EXPECTED_COMMIT, VerlCompatibilityError, VerlContract, validate_runtime, verify_source_checkout
from .replicas import HybridReplicaAdapter
from .resources import ResourceSpec, build_worker_groups, normalize_resource_spec, prime_worker_mesh

__all__ = [
    "EXPECTED_COMMIT",
    "HybridReplicaAdapter",
    "ResourceSpec",
    "VerlCompatibilityError",
    "VerlContract",
    "build_worker_groups",
    "normalize_resource_spec",
    "prime_worker_mesh",
    "validate_runtime",
    "verify_source_checkout",
]
