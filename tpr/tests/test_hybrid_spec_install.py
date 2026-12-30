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

"""CPU contracts for installing the TPR spec on a hybrid provider instance.

Hybrid providers build their block spec inside ``provide()`` and call a
module-level ``_patch_standard_attention_specs`` helper.  These tests define a
fake provider with ``exec`` so ``provide.__globals__`` is the fake module's
namespace, matching the Bridge layout.
"""

import copy
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch  # noqa: F401  # load torch-npu before MindSpeed's import-time patches
from megatron.core.ssm.gated_delta_net import GatedDeltaNet
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.spec_utils import ModuleSpec, get_module
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from verl_tpr import adapter
from verl_tpr.adapter import install_tpr_hybrid_spec, install_tpr_module_spec
from verl_tpr.gdn import TPRGatedDeltaNet
from verl_tpr.state_strategies import wrapper_for_module


def _install_bridge_import_compat() -> None:
    """Make ``verl_tpr.attention_qwen3vl`` importable in this process.

    VERL's NPU engine imports MindSpeed before Megatron Bridge because the
    adapter installs the Transformer Engine compatibility modules Bridge's
    providers import at module load.  MindSpeed parses ``sys.argv`` while it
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


class _ProviderFullAttention(SelfAttention):
    """Stand-in for the provider's own full-attention class, e.g. Qwen3VLSelfAttention."""


class _FakeFAWrapper(_ProviderFullAttention):
    """Stand-in for the Qwen3.5 full-attention TPR wrapper."""

    tpr_state_type = "kv"


class _UnregisteredAttention:
    """A module the provider leaves alone and no strategy knows."""


class _FakeModel:
    """Records the spec the provider built."""

    def __init__(self, language_transformer_layer_spec):
        self.language_transformer_layer_spec = language_transformer_layer_spec


_PROVIDER_SOURCE = """
class FakeProvider:
    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        spec = build_block_spec()
        _patch_standard_attention_specs(spec, ProviderFullAttention)
        return FakeModel(language_transformer_layer_spec=spec)
"""

_PROVIDER_WITHOUT_HELPER_CALL_SOURCE = """
class FakeProvider:
    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        return FakeModel(language_transformer_layer_spec=build_block_spec())
"""


def _block_spec(*attention_modules: type) -> TransformerBlockSubmodules:
    """A hybrid block spec with one layer per self-attention module class."""

    layer_specs = [
        ModuleSpec(module=object, submodules=SimpleNamespace(self_attention=ModuleSpec(module=module)))
        for module in attention_modules
    ]
    return TransformerBlockSubmodules(layer_specs=layer_specs)


def _provider_module(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    *,
    template: tuple[type, ...] = (GatedDeltaNet, SelfAttention),
    source: str = _PROVIDER_SOURCE,
    helper=None,
) -> ModuleType:
    """A fake provider module whose ``provide.__globals__`` is the module dict."""

    import verl_tpr.state_strategies as state_strategies

    module = ModuleType(name)
    module.calls = []
    module.template = _block_spec(*template)

    monkeypatch.setattr(
        state_strategies,
        "_NATIVE_WRAPPERS",
        {**state_strategies._NATIVE_WRAPPERS, _ProviderFullAttention: _FakeFAWrapper},
    )

    def build_block_spec():
        return copy.deepcopy(module.template)

    def retag_standard_attention(block_spec, attention_cls):
        module.calls.append("provider")
        for layer_spec in block_spec.layer_specs:
            attention_spec = layer_spec.submodules.self_attention
            if isinstance(attention_spec.module, type) and issubclass(attention_spec.module, SelfAttention):
                attention_spec.module = attention_cls

    module.build_block_spec = build_block_spec
    module.ProviderFullAttention = _ProviderFullAttention
    module.FakeModel = _FakeModel
    module._patch_standard_attention_specs = helper or retag_standard_attention
    exec(source, module.__dict__)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _provider(module: ModuleType):
    """A provider instance whose ``provide.__globals__`` is ``module.__dict__``."""

    return module.FakeProvider()


def _attention_module(block_spec: TransformerBlockSubmodules, index: int) -> type:
    return get_module(block_spec.layer_specs[index].submodules.self_attention)


def test_install_wraps_provide_and_leaves_the_helper_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(monkeypatch, "fake_hybrid_install")
    provider = _provider(module)
    original = module._patch_standard_attention_specs
    sentinel = _block_spec(GatedDeltaNet)
    provider.transformer_layer_spec = sentinel

    assert install_tpr_hybrid_spec(provider) is True

    assert provider.provide._tpr_hybrid_provide is True
    assert provider.transformer_layer_spec is sentinel
    assert module._patch_standard_attention_specs is original


def test_provide_applies_tpr_after_the_provider_retag(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(monkeypatch, "fake_hybrid_provide")
    provider = _provider(module)
    original = module._patch_standard_attention_specs
    install_tpr_hybrid_spec(provider)

    model = provider.provide()

    spec = model.language_transformer_layer_spec
    assert module.calls == ["provider"]
    assert _attention_module(spec, 0) is TPRGatedDeltaNet
    assert _attention_module(spec, 1) is _FakeFAWrapper
    assert module._patch_standard_attention_specs is original


def test_provide_replaces_every_layer_of_a_qwen35_shaped_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Qwen3.5 layout: 18 GDN layers and 6 full-attention layers every 4th."""

    fa_layers = [4, 8, 12, 16, 20, 24]
    template = tuple(SelfAttention if index + 1 in fa_layers else GatedDeltaNet for index in range(24))
    module = _provider_module(monkeypatch, "fake_qwen35_shaped_provide", template=template)
    provider = _provider(module)
    install_tpr_hybrid_spec(provider)

    spec = provider.provide().language_transformer_layer_spec
    modules = [get_module(layer.submodules.self_attention) for layer in spec.layer_specs]

    assert sum(item is TPRGatedDeltaNet for item in modules) == 18
    assert [index + 1 for index, item in enumerate(modules) if item is _FakeFAWrapper] == fa_layers


def test_provide_restores_the_helper_after_an_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(
        monkeypatch,
        "fake_hybrid_exception",
        template=(GatedDeltaNet, _UnregisteredAttention),
    )
    provider = _provider(module)
    original = module._patch_standard_attention_specs
    install_tpr_hybrid_spec(provider)

    with pytest.raises(TypeError) as excinfo:
        provider.provide()

    assert "_UnregisteredAttention" in str(excinfo.value)
    assert module._patch_standard_attention_specs is original


def test_provide_without_calling_the_helper_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(
        monkeypatch,
        "fake_hybrid_no_call",
        source=_PROVIDER_WITHOUT_HELPER_CALL_SOURCE,
    )
    provider = _provider(module)
    original = module._patch_standard_attention_specs
    install_tpr_hybrid_spec(provider)

    with pytest.raises(RuntimeError, match="did not call"):
        provider.provide()

    assert module._patch_standard_attention_specs is original


def test_a_second_instance_is_not_affected(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(monkeypatch, "fake_hybrid_isolation")
    first = _provider(module)
    install_tpr_hybrid_spec(first)
    first.provide()

    second = _provider(module)
    model = second.provide()

    assert _attention_module(model.language_transformer_layer_spec, 0) is GatedDeltaNet
    assert _attention_module(model.language_transformer_layer_spec, 1) is _ProviderFullAttention


def test_provide_can_be_called_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(monkeypatch, "fake_hybrid_twice")
    provider = _provider(module)
    original = module._patch_standard_attention_specs
    install_tpr_hybrid_spec(provider)

    first = provider.provide()
    second = provider.provide()

    for model in (first, second):
        assert _attention_module(model.language_transformer_layer_spec, 0) is TPRGatedDeltaNet
        assert _attention_module(model.language_transformer_layer_spec, 1) is _FakeFAWrapper
    assert module._patch_standard_attention_specs is original


def test_install_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(monkeypatch, "fake_hybrid_idempotent")
    provider = _provider(module)

    assert install_tpr_hybrid_spec(provider) is True
    wrapped = provider.provide.__func__
    assert install_tpr_hybrid_spec(provider) is True

    assert provider.provide.__func__ is wrapped


def test_dense_provider_falls_back_to_transformer_layer_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(
        monkeypatch,
        "fake_dense_provider",
        source=_PROVIDER_WITHOUT_HELPER_CALL_SOURCE,
    )
    del module._patch_standard_attention_specs
    provider = _provider(module)
    provider.transformer_layer_spec = _block_spec(GatedDeltaNet)

    install_tpr_module_spec(provider)

    assert getattr(provider.provide, "_tpr_hybrid_provide", False) is False
    assert _attention_module(provider.transformer_layer_spec, 0) is TPRGatedDeltaNet


def test_incompatible_provider_signature_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(
        monkeypatch,
        "fake_single_argument_provider",
        helper=lambda block_spec: None,
    )
    provider = _provider(module)

    with pytest.raises(TypeError) as excinfo:
        install_tpr_hybrid_spec(provider)

    assert "(block_spec)" in str(excinfo.value)


def test_install_tpr_module_spec_prefers_the_hybrid_provide_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _provider_module(monkeypatch, "fake_hybrid_module_spec")
    provider = _provider(module)
    sentinel = _block_spec(GatedDeltaNet)
    provider.transformer_layer_spec = sentinel

    install_tpr_module_spec(provider)

    assert provider.provide._tpr_hybrid_provide is True
    assert provider.transformer_layer_spec is sentinel


def test_vanilla_branch_skips_the_hybrid_install(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = []
    monkeypatch.setattr(adapter, "install_tpr_hybrid_spec", installed.append)
    monkeypatch.setattr(adapter, "install_tpr_vanilla_mbridge_spec", lambda bridge: None)

    install_tpr_module_spec(None, bridge=object())

    assert installed == []


def test_deepcopy_rebinds_provide_to_the_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _provider_module(monkeypatch, "fake_hybrid_copy")
    provider = _provider(module)
    install_tpr_hybrid_spec(provider)

    clone = copy.deepcopy(provider)

    assert clone.provide.__self__ is clone
    model = clone.provide()
    assert _attention_module(model.language_transformer_layer_spec, 0) is TPRGatedDeltaNet


def test_qwen3vl_full_attention_resolves_to_its_wrapper() -> None:
    """The real Qwen3.5 full-attention class must resolve to its TPR wrapper."""

    pytest.importorskip("megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
    from verl_tpr.attention_qwen3vl import TPRQwen3VLSelfAttention
    from verl_tpr.state_strategies import register_native_wrapper

    # Ensure registration is live even if previous tests replaced _NATIVE_WRAPPERS
    register_native_wrapper(Qwen3VLSelfAttention, TPRQwen3VLSelfAttention)

    assert wrapper_for_module(Qwen3VLSelfAttention) is TPRQwen3VLSelfAttention
    assert issubclass(TPRQwen3VLSelfAttention, Qwen3VLSelfAttention)
