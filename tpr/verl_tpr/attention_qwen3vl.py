# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3.5 full-attention TPR wrapper.  Imported only by the hybrid spec installer."""

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import apply_rotary_pos_emb_absolute
from torch import Tensor

from .attention import TPRSelfAttention
from .context import TPRAttentionContext
from .state_strategies import register_native_wrapper


class TPRQwen3VLSelfAttention(TPRSelfAttention, Qwen3VLSelfAttention):
    """TPR tree path; native path keeps Qwen3VL's absolute RoPE via the MRO.

    The base order is deliberate: TPRSelfAttention.forward calls
    super().forward when no TPR context is active, and that must resolve to
    Qwen3VLSelfAttention.forward, not SelfAttention.forward.
    """

    def _apply_tree_rotary(
        self,
        query: Tensor,
        new_key: Tensor,
        q_pos_emb: Tensor,
        k_pos_emb: Tensor,
        context: TPRAttentionContext,
    ) -> tuple[Tensor, Tensor]:
        """Rotate the segment's query and key with Qwen3VL's absolute RoPE."""

        del context  # absolute RoPE has no cp_group; slicing is the executor's job
        return (
            apply_rotary_pos_emb_absolute(query, q_pos_emb, config=self.config, cu_seqlens=None),
            apply_rotary_pos_emb_absolute(new_key, k_pos_emb, config=self.config, cu_seqlens=None),
        )


# The Qwen3.5 provider retags full attention to Qwen3VLSelfAttention.  Register
# the wrapper here so wrapper_for_module resolves it; the state type is
# inherited from TPRSelfAttention.
register_native_wrapper(Qwen3VLSelfAttention, TPRQwen3VLSelfAttention)
