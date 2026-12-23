"""Gradient normalization and metadata validation for auxiliary training."""

from dataclasses import dataclass


def partition_gradient_weights(loss_agg_mode: str, primary_mask, auxiliary_mask) -> tuple[float, float]:
    if loss_agg_mode != "token-mean":
        # The sequence reductions in v0.8.0 already use the full mini-batch
        # size carried by both partitions. Their gradients are additive.
        return 1.0, 1.0

    primary_tokens = primary_mask.sum().item()
    auxiliary_tokens = auxiliary_mask.sum().item()
    total_tokens = primary_tokens + auxiliary_tokens
    if total_tokens == 0:
        return 0.0, 0.0
    return primary_tokens / total_tokens, auxiliary_tokens / total_tokens


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class GradientEnvelope:
    parameter_version: int
    lease_epoch: int
    shard_id: int
    shard_count: int
    specs: tuple[ParameterSpec, ...]
    contribution_id: str


class GradientLedger:
    """Validate envelopes and make gradient application idempotent."""

    def __init__(self, parameter_version: int, lease_epoch: int, shard_specs: dict[int, tuple[ParameterSpec, ...]]):
        self.parameter_version = parameter_version
        self.lease_epoch = lease_epoch
        self.shard_specs = dict(shard_specs)
        self.shard_count = len(shard_specs)
        self._applied: set[str] = set()

    def validate(self, envelope: GradientEnvelope) -> None:
        if envelope.parameter_version != self.parameter_version:
            raise ValueError("gradient parameter version mismatch")
        if envelope.lease_epoch != self.lease_epoch:
            raise ValueError("gradient lease epoch mismatch")
        if envelope.shard_count != self.shard_count:
            raise ValueError("gradient shard count mismatch")
        if envelope.shard_id not in self.shard_specs:
            raise ValueError("gradient shard id is unknown")
        if envelope.specs != self.shard_specs[envelope.shard_id]:
            raise ValueError("gradient parameter specification mismatch")

    def begin_apply(self, envelope: GradientEnvelope) -> bool:
        self.validate(envelope)
        if envelope.contribution_id in self._applied:
            return False
        self._applied.add(envelope.contribution_id)
        return True
