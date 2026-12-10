"""Single-rank stateful forward for the native Megatron GDN layer."""

from typing import Any

import torch
from megatron.core.ssm.gated_delta_net import GatedDeltaNet, l2norm
from torch import Tensor
from torch.nn import functional as F

from .context import get_tpr_attention_context
from .gdn_state import GDNLayerState


def _dispatch_to_tpr_context(layer: Any, hidden_states: Tensor) -> tuple[Tensor, Tensor | None] | None:
    """Run one segment through the active TPR context, or ``None`` for the native path.

    TPR drives unpadded single-rank segments and carries the continuation state
    explicitly, so the native full-sequence forward does not apply.  ``layer``
    only needs ``layer_number`` and ``forward_with_state``, which keeps this
    dispatch testable without Megatron weights.
    """
    context = get_tpr_attention_context()
    if context is None:
        return None
    layer_number = layer.layer_number
    (output, bias), final_state = layer.forward_with_state(
        hidden_states,
        context.get_initial_gdn_state(layer_number),
        logical_length=hidden_states.shape[0],
        output_final_state=context.capture_gdn_final_state,
    )
    if context.capture_gdn_final_state:
        if final_state is None:
            raise RuntimeError(f"layer {layer_number} requested a GDN final state but returned none")
        context.set_new_gdn_state(layer_number, final_state)
    return output, bias


class TPRGatedDeltaNet(GatedDeltaNet):
    """Expose explicit continuation state using the native GDN parameters."""

    tpr_state_type: str = "gdn"

    def forward(
        self, hidden_states: Tensor, attention_mask: Tensor | None = None, **kwargs: Any
    ) -> tuple[Tensor, Tensor | None]:
        """Dispatch to the TPR segment path while a context is active.

        Without a TPR context the native layer must run unchanged; the segment
        path ignores the full-sequence mask and returns the same
        ``(output, bias)`` pair as the base class.
        """
        dispatched = _dispatch_to_tpr_context(self, hidden_states)
        if dispatched is not None:
            return dispatched
        return super().forward(hidden_states, attention_mask, **kwargs)

    def forward_with_state(
        self,
        hidden_states: Tensor,
        initial_state: GDNLayerState | None,
        *,
        logical_length: int,
        output_final_state: bool,
    ) -> tuple[tuple[Tensor, Tensor | None], GDNLayerState | None]:
        """Process one unpadded segment and keep any returned state in the graph."""
        from mindspeed_ops.api.triton.chunk_gated_delta_rule import chunk_gated_delta_rule
        from mindspeed_ops.api.triton.convolution import causal_conv1d

        if self.tp_size != 1 or self.pg_collection.cp.size() != 1 or self.config.sequence_parallel:
            raise NotImplementedError("Stateful GDN requires TP=CP=1 with sequence parallelism disabled")
        if self.config.deterministic_mode:
            raise NotImplementedError("Stateful GDN requires MindSpeed-Ops Triton kernels")
        if (
            type(logical_length) is not int
            or logical_length <= 0
            or hidden_states.shape != (logical_length, 1, self.hidden_size)
        ):
            raise ValueError(
                f"Stateful GDN expects an unpadded [logical_length, 1, {self.hidden_size}] input "
                f"with positive logical_length, got {tuple(hidden_states.shape)} and {logical_length}"
            )

        conv_shape = (1, self.conv_dim_local_tp, self.conv_kernel_dim)
        recurrent_shape = (1, self.num_value_heads, self.key_head_dim, self.value_head_dim)
        if initial_state is not None:
            if not isinstance(initial_state, GDNLayerState):
                raise TypeError("initial_state must be a GDNLayerState")
            self._validate_state(initial_state, conv_shape, recurrent_shape, hidden_states)

        projected, _ = self.in_proj(hidden_states)
        qkv, gate, beta, alpha = projected.transpose(0, 1).split(
            (self.conv_dim_local_tp, self.v_dim, self.num_value_heads, self.num_value_heads), dim=-1
        )
        qkv, conv_state = causal_conv1d(
            qkv,
            self.conv1d.weight.squeeze(1).transpose(0, 1).contiguous(),
            bias=self.conv1d.bias,
            activation=self.activation,
            initial_state=None if initial_state is None else initial_state.conv,
            output_final_state=output_final_state,
        )
        query, key, value = qkv.split((self.qk_dim, self.qk_dim, self.v_dim), dim=-1)
        query = query.reshape(1, logical_length, self.num_key_heads, self.key_head_dim)
        key = key.reshape_as(query)
        value = value.reshape(1, logical_length, self.num_value_heads, self.value_head_dim)
        if self.use_qk_l2norm:
            query = l2norm(query.contiguous())
            key = l2norm(key.contiguous())
        heads_per_key = self.num_value_heads // self.num_key_heads
        if heads_per_key > 1:
            query = query.repeat_interleave(heads_per_key, dim=2)
            key = key.repeat_interleave(heads_per_key, dim=2)

        g = -self.A_log.exp() * F.softplus(alpha.contiguous().float() + self.dt_bias)
        core_output, recurrent_state = chunk_gated_delta_rule(
            q=query.contiguous(),
            k=key.contiguous(),
            v=value.contiguous(),
            g=g,
            beta=beta.contiguous().sigmoid(),
            initial_state=None if initial_state is None else initial_state.recurrent,
            output_final_state=output_final_state,
            chunk_size=64,
            head_first=False,
        )
        normalized = self._apply_gated_norm(core_output, gate.contiguous().reshape_as(core_output))
        output = self.out_proj(normalized.reshape(logical_length, 1, self.v_dim))
        if not output_final_state:
            return output, None
        if conv_state is None or recurrent_state is None:
            raise RuntimeError("MindSpeed-Ops did not return the requested GDN final states")
        final_state = GDNLayerState(conv=conv_state, recurrent=recurrent_state)
        self._validate_state(final_state, conv_shape, recurrent_shape, hidden_states)
        return output, final_state

    @staticmethod
    def _validate_state(
        state: GDNLayerState,
        conv_shape: tuple[int, ...],
        recurrent_shape: tuple[int, ...],
        hidden_states: Tensor,
    ) -> None:
        for name, tensor, shape, dtype in (
            ("conv", state.conv, conv_shape, hidden_states.dtype),
            ("recurrent", state.recurrent, recurrent_shape, torch.float32),
        ):
            if not isinstance(tensor, Tensor):
                raise TypeError(f"GDN {name} state must be a tensor")
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != hidden_states.device:
                raise ValueError(
                    f"GDN {name} state expects shape {shape}, dtype {dtype}, device {hidden_states.device}, "
                    f"got {tuple(tensor.shape)}, {tensor.dtype}, {tensor.device}"
                )
