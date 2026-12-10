"""Continuation tensors for a single gated delta net layer."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, slots=True)
class GDNLayerState:
    """Causal convolution history [B,C,W] and FP32 recurrent state [B,H,K,V]."""

    conv: Tensor
    recurrent: Tensor
