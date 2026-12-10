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

"""CPU contracts for Qwen3.5's mRoPE segment replay.

Qwen3.5's text decoder lives under ``language_model`` and its rotary
embedding is Bridge's ``Qwen3VLMultimodalRotaryEmbedding``.  These tests pin
the executor's mRoPE path against the real embedding: a non-zero start, tail
padding, bit-exact equality with an unsegmented build, the fail-closed guards,
the authoritative ``mrope_section`` source, and Push idempotence.
"""

import sys
from types import SimpleNamespace

import pytest
import torch  # noqa: F401  # load torch-npu before MindSpeed's import-time patches
from gdn_test_helpers import segment
from gdn_tree_model import build_tiny_gdn_model
from torch import nn
from torch.nn import functional as F
from verl_tpr.adapter import _assert_dense_model
from verl_tpr.attention import TPRSelfAttention
from verl_tpr.context import get_tpr_attention_context
from verl_tpr.executor import (
    SegmentExecutor,
    build_mrope_suffix_rotary_pos_emb,
    prepare_replay_model,
    resolve_text_decoder_root,
)
from verl_tpr.ring import SequenceShard
from verl_tpr.tree import SegmentPlan, SegmentSpec

# Qwen3.5's partial-rotary mRoPE layout; Bridge's module default is [24, 20, 20].
QWEN35_MROPE_SECTION = (11, 11, 10)
ROTARY_DIM = 16  # kv_channels=64 with rotary_percent=0.25


def _install_bridge_import_compat() -> None:
    """Make ``megatron.bridge`` importable in this process.

    VERL's NPU engine imports MindSpeed before Megatron Bridge because the
    adapter installs the Transformer Engine compatibility modules Bridge's
    providers import at module load. MindSpeed parses ``sys.argv`` while it
    patches, and pytest's short options would become empty configuration
    names, so the argv is trimmed for that one import.
    """

    argv = sys.argv
    try:
        sys.argv = [argv[0]]
        import mindspeed.megatron_adaptor  # noqa: F401  # installs Bridge's TE stubs
    finally:
        sys.argv = argv


_install_bridge_import_compat()


def _mrope_embedding_type():
    """Resolve the real Bridge embedding class after the import compat ran."""

    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import Qwen3VLMultimodalRotaryEmbedding

    return Qwen3VLMultimodalRotaryEmbedding


class _SizeOneGroup:
    """Stand-in for a size-one process group; mRoPE then skips CP slicing."""

    @staticmethod
    def size() -> int:
        return 1


@pytest.fixture()
def mrope_embedding(monkeypatch: pytest.MonkeyPatch):
    """The real Bridge embedding, built on CPU with its bound CP group off."""

    # Bridge allocates ``inv_freq`` on the current accelerator device. On the
    # CPU test host there is no CUDA device, so pin the lookup to CPU.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    embedding = _mrope_embedding_type()(
        kv_channels=64,
        rotary_percent=0.25,
        rotary_base=10_000_000.0,
        cp_group=_SizeOneGroup(),
    )
    assert embedding.mrope_section == [24, 20, 20]
    return embedding


def _mrope_config(**overrides) -> SimpleNamespace:
    config = SimpleNamespace(
        position_embedding_type="mrope",
        apply_rope_fusion=False,
        rope_scaling=False,
        image_token_id=7,
        video_token_id=8,
        vision_start_token_id=9,
        sequence_parallel=False,
        tensor_model_parallel_size=1,
        hidden_dropout=0.0,
        embedding_dropout=0.0,
        attention_dropout=0.0,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


class _StubFullAttention(nn.Module):
    """Minimal KV-state attention that only records the TPR context's new KV."""

    def __init__(self, layer_number: int, hidden_size: int) -> None:
        super().__init__()
        self.layer_number = layer_number
        self.tpr_state_type = "kv"
        self.hidden_size = hidden_size
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        context = get_tpr_attention_context()
        if context is None:
            return hidden
        length = hidden.shape[1]
        key = hidden[0].reshape(length, 1, 1, self.hidden_size) * self.scale
        value = hidden[0].reshape(length, 1, 1, self.hidden_size)
        context.set_new_kv(self.layer_number, key, value)
        return hidden


class _StubLayer(nn.Module):
    """Expose one attention stub under Megatron's ``self_attention`` attribute."""

    def __init__(self, self_attention: nn.Module) -> None:
        super().__init__()
        self.self_attention = self_attention


class _StubLanguageModel(nn.Module):
    """Text decoder shell mirroring Bridge's ``Qwen3VLGPTModel`` layout."""

    def __init__(
        self,
        rotary_pos_emb: nn.Module,
        *,
        mrope_section,
        config: SimpleNamespace,
        hidden_size: int = 8,
        vocab_size: int = 16,
    ) -> None:
        super().__init__()
        self.config = config
        self.rotary_pos_emb = rotary_pos_emb
        self.mrope_section = None if mrope_section is None else list(mrope_section)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([_StubLayer(_StubFullAttention(1, hidden_size))])
        self.embedding = nn.Parameter(
            torch.linspace(-0.1, 0.1, vocab_size * hidden_size).reshape(vocab_size, hidden_size)
        )
        self.output_projection = nn.Parameter(
            torch.linspace(-0.1, 0.1, vocab_size * hidden_size).reshape(vocab_size, hidden_size)
        )
        self.forward_calls = 0
        self.position_ids: list[torch.Tensor] = []
        self.contexts: list[object] = []

    def forward(self, input_ids: torch.Tensor, position_ids=None, attention_mask=None) -> torch.Tensor:
        self.forward_calls += 1
        self.contexts.append(get_tpr_attention_context())
        self.position_ids.append(None if position_ids is None else position_ids.detach().clone())
        hidden = F.embedding(input_ids, self.embedding)
        for layer in self.decoder.layers:
            hidden = layer.self_attention(hidden)
        return F.linear(hidden, self.output_projection)


class _StubMultimodalModel(nn.Module):
    """Multimodal outer shell whose text decoder and RoPE live on ``language_model``."""

    def __init__(self, language_model: _StubLanguageModel, config: SimpleNamespace) -> None:
        super().__init__()
        self.config = config
        self.language_model = language_model

    def forward(self, input_ids: torch.Tensor, position_ids=None, attention_mask=None) -> torch.Tensor:
        return self.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )


def _make_model(
    mrope_embedding: nn.Module,
    *,
    mrope_section=QWEN35_MROPE_SECTION,
    **config_overrides,
) -> tuple[_StubMultimodalModel, _StubLanguageModel]:
    config = _mrope_config(**config_overrides)
    language_model = _StubLanguageModel(mrope_embedding, mrope_section=mrope_section, config=config)
    return _StubMultimodalModel(language_model, config), language_model


def _executor(model: nn.Module, length: int) -> SegmentExecutor:
    return SegmentExecutor(
        model,
        SegmentPlan(segments=[segment(0, None, 0, length)], root_id=0),
        prepared_model=prepare_replay_model(model),
        segment_loss_fn=lambda spec, logits: (logits.float().sum(), {}),
        segment_loss_term_counts={0: 0},
    )


def _suffix_spec(length: int, position_start: int, token_ids: torch.Tensor | None = None) -> SegmentSpec:
    """A non-root SegmentSpec; ``_forward`` accepts it without a plan entry."""

    tokens = torch.arange(length) if token_ids is None else token_ids
    return SegmentSpec(
        segment_id=1,
        parent_id=0,
        token_ids=tokens,
        position_start=position_start,
        prefix_length=position_start,
    )


def _full_sequence_rope(embedding: nn.Module, length: int) -> torch.Tensor:
    return embedding(torch.arange(length).unsqueeze(0), list(QWEN35_MROPE_SECTION))


def test_text_decoder_root_prefers_the_language_model(mrope_embedding: nn.Module) -> None:
    model, language_model = _make_model(mrope_embedding)
    root = resolve_text_decoder_root(model)

    assert root.module is language_model
    assert root.decoder is language_model.decoder
    assert root.rotary_pos_emb is mrope_embedding
    assert root.config is model.config


def test_text_decoder_root_falls_back_to_the_model() -> None:
    model = build_tiny_gdn_model()
    root = resolve_text_decoder_root(model)

    assert root.module is model
    assert root.decoder is model.decoder
    assert root.rotary_pos_emb is model.rotary_pos_emb


def test_single_axis_model_is_not_classified_as_mrope() -> None:
    prepared = prepare_replay_model(build_tiny_gdn_model())

    assert prepared.rotary_kind == "1d"
    assert prepared.mrope_section is None


def test_dense_assertion_follows_the_language_model_decoder() -> None:
    class _Root(nn.Module):
        def __init__(self, attention: nn.Module) -> None:
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.decoder = nn.Module()
            self.language_model.decoder.layers = nn.ModuleList([_StubLayer(attention)])

    _assert_dense_model(_Root(object.__new__(TPRSelfAttention)))
    with pytest.raises(TypeError, match="TPRSelfAttention"):
        _assert_dense_model(_Root(nn.Module()))


def test_prepared_model_reads_mrope_section_from_the_language_model(mrope_embedding: nn.Module) -> None:
    # The embedding still carries Bridge's [24, 20, 20] default; Qwen3.5's
    # language model is the authoritative source.
    model, _ = _make_model(mrope_embedding, mrope_section=QWEN35_MROPE_SECTION)
    prepared = prepare_replay_model(model)

    assert prepared.rotary_kind == "mrope"
    assert prepared.rotary_embedding is mrope_embedding
    assert prepared.mrope_section == QWEN35_MROPE_SECTION
    assert mrope_embedding.mrope_section != list(QWEN35_MROPE_SECTION)


def test_missing_mrope_section_fails_closed(mrope_embedding: nn.Module) -> None:
    model, _ = _make_model(mrope_embedding, mrope_section=None)

    with pytest.raises(ValueError, match="mrope_section"):
        prepare_replay_model(model)


def test_nonzero_start_suffix_matches_the_unsegmented_rope(mrope_embedding: nn.Module) -> None:
    prefix, suffix = 5, 4
    model, _ = _make_model(mrope_embedding)
    executor = _executor(model, suffix)

    context, _ = executor._forward(_suffix_spec(suffix, prefix), no_grad=True, inputs={})

    rope = context.suffix_rotary_pos_emb
    assert rope.shape == (suffix, 1, 1, ROTARY_DIM)
    assert rope.dtype == torch.float32
    assert torch.equal(rope, _full_sequence_rope(mrope_embedding, prefix + suffix)[prefix:])


def test_zero_based_positions_must_not_match_the_nonzero_start_reference(mrope_embedding: nn.Module) -> None:
    """The equivalence check above must fail when the absolute offset is dropped."""

    prefix, suffix = 5, 4
    full = _full_sequence_rope(mrope_embedding, prefix + suffix)

    wrong = build_mrope_suffix_rotary_pos_emb(
        mrope_embedding,
        torch.arange(suffix).unsqueeze(0),
        mrope_section=QWEN35_MROPE_SECTION,
        local_length=suffix,
    )

    assert torch.equal(wrong, full[:suffix])
    assert not torch.equal(wrong, full[prefix:])


def test_rope_rows_follow_the_position_tensor_passed_to_the_model(mrope_embedding: nn.Module) -> None:
    # TP=2 with SP pads a 5-token Segment to 6 physical tokens; the pad row
    # reuses the last real position.
    prefix, logical = 3, 5
    model, language_model = _make_model(mrope_embedding, sequence_parallel=True, tensor_model_parallel_size=2)
    executor = _executor(model, logical)

    context, _ = executor._forward(_suffix_spec(logical, prefix), no_grad=True, inputs={})

    position_ids = language_model.position_ids[-1]
    assert position_ids.shape == (1, 6)
    assert context.local_physical_suffix_length == 6
    assert position_ids.tolist() == [[3, 4, 5, 6, 7, 7]]

    rope = context.suffix_rotary_pos_emb
    assert rope.shape[0] == position_ids.shape[1]
    for index in range(position_ids.shape[1]):
        expected = mrope_embedding(position_ids[:, index : index + 1], list(QWEN35_MROPE_SECTION))[0]
        assert torch.equal(rope[index], expected)


def test_vision_token_in_the_segment_fails_before_the_model_forward(mrope_embedding: nn.Module) -> None:
    model, language_model = _make_model(mrope_embedding)
    executor = _executor(model, 3)
    tokens = torch.tensor([1, 7, 2])  # image_token_id == 7

    with pytest.raises(ValueError, match="image_token_id"):
        executor._forward(_suffix_spec(3, 0, tokens), no_grad=True, inputs={})

    assert model.language_model.forward_calls == 0
    assert language_model.position_ids == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"position_embedding_type": "rope"}, "position_embedding_type"),
        ({"rope_scaling": True}, "rope_scaling"),
        ({"apply_rope_fusion": True}, "apply_rope_fusion"),
    ],
)
def test_unsupported_mrope_configuration_fails_closed(
    mrope_embedding: nn.Module, overrides: dict, message: str
) -> None:
    model, _ = _make_model(mrope_embedding, **overrides)
    executor = _executor(model, 3)

    with pytest.raises(ValueError, match=message):
        executor._forward(_suffix_spec(3, 0), no_grad=True, inputs={})

    assert model.language_model.forward_calls == 0


def test_two_consecutive_pushes_build_bit_identical_rope(mrope_embedding: nn.Module) -> None:
    model, language_model = _make_model(mrope_embedding)
    executor = _executor(model, 4)

    executor.push(0)
    first = language_model.contexts[-1].suffix_rotary_pos_emb
    executor.kv_stack.clear()

    executor.push(0)
    second = language_model.contexts[-1].suffix_rotary_pos_emb

    assert torch.equal(first, second)


class _CountingGroup:
    """A CP group that records how often its size is consulted."""

    def __init__(self, size: int) -> None:
        self._size = size
        self.size_calls = 0

    def size(self) -> int:
        self.size_calls += 1
        return self._size


def test_cp_sentinel_spans_the_rope_build_and_the_model_forward(
    mrope_embedding: nn.Module,
) -> None:
    """Both stages must see the size-one sentinel, not the real CP group.

    Slicing an already rank-local layout twice is the failure this guards: the
    executor builds the Segment RoPE *and* calls the model, so the bound-group
    override has to cover the whole span.  A CP=2 group makes both stages slice
    unless the sentinel is active, which changes the RoPE length and fails.
    """

    real_group = _CountingGroup(2)
    mrope_embedding.cp_group = real_group
    model, language_model = _make_model(mrope_embedding)
    # The constructor validates a real CP group against torch.distributed, so
    # enable the CP path after construction; only the bound-group override is
    # under test here.
    executor = _executor(model, 4)
    executor.cp_group = real_group
    executor.ring_runtime = _PassthroughRingRuntime()
    assert executor.cp_enabled

    executor._forward(_suffix_spec(4, 0), no_grad=True, inputs={})

    # A size-two group would have sliced the embedding to half length; the
    # context RoPE must keep the full rank-local length.
    created = language_model.contexts[-1]
    assert created.suffix_rotary_pos_emb.shape[0] == 4
    # And the bound group must be restored after the span, not left overridden.
    assert mrope_embedding.cp_group is real_group


class _PassthroughRingRuntime:
    """Minimal Ring runtime that keeps the shard unsharded."""

    def make_sequence_shard(self, global_length: int):
        return SequenceShard.full(global_length)

    def make_attention_backend(self, *args, **kwargs):
        return None
