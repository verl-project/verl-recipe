# Copyright 2026 Individual Contributor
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

"""CPU loader/lifecycle contracts; these do not simulate a full GPU/Ray run."""

import ast
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from recipe.ducb.core.loader import AdaptivePromptLoader


class Frame(dict):
    _fingerprint = "synthetic-v1"


class Dataset:
    def __init__(self):
        self.dataframe = Frame(data_source=list("aaabbbbb"))

    def __len__(self):
        return len(self.dataframe["data_source"])

    def __getitem__(self, i):
        return dict(data_source=self.dataframe["data_source"][i], raw_prompt=f"prompt {i}")


def collate(rows):
    return {key: np.array([row[key] for row in rows], dtype=object) for key in rows[0]}


def loader(split="train", sampler="ducb"):
    return AdaptivePromptLoader(
        _data_config={},
        _split=split,
        _batch_size=4,
        _tokenizer=None,
        _processor=None,
        _collate_fn=collate,
        prompt_budget=400,
        sampler=sampler,
        seed=42,
        dataset=Dataset(),
    )


def trainer_definitions():
    """Load the real adapter definitions without importing GPU backend modules."""
    path = Path(__file__).absolute().parents[3] / "recipe/ducb/core/trainer.py"
    module = ast.parse(path.read_text())
    definitions = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    return path, definitions


def validate_recipe_config(config):
    """Exercise the production validator with its actual implementation."""
    path, definitions = trainer_definitions()
    validator = next(node for node in definitions if isinstance(node, ast.FunctionDef))
    namespace = {}
    exec(compile(ast.Module(body=[validator], type_ignores=[]), str(path), "exec"), namespace)
    namespace["validate_recipe_config"](config)


def recipe_config():
    return OmegaConf.create(
        dict(
            data=dict(
                train_batch_size=4,
                dataloader_num_workers=0,
                gen_batch_size=None,
                custom_dataloader=dict(_target_="recipe.ducb.core.loader.AdaptivePromptLoader", prompt_budget=400),
            ),
            algorithm=dict(filter_groups=dict(enable=False)),
            trainer=dict(
                total_training_steps=None,
                total_epochs=1,
                critic_warmup=0,
                v1=dict(trainer_mode="sync", sync=dict(parameter_sync_step=1), sampler={}),
            ),
        )
    )


@pytest.mark.parametrize("kind", ["ducb", "uniform"])
def test_loader_validation_is_independent_and_finite(kind):
    train, validation = loader(sampler=kind), loader("val", kind)
    assert len(train) == 100
    assert len(validation) == 2
    first = [batch["raw_prompt"].tolist() for batch in validation]
    assert first == [batch["raw_prompt"].tolist() for batch in validation]
    before = train.state_dict()
    list(validation)
    assert train.state_dict() == before
    next(iter(train))
    with pytest.raises(RuntimeError, match="prefetch"):
        next(iter(train))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("trainer.v1.trainer_mode", "colocate_async"),
        ("trainer.v1.sync.parameter_sync_step", 2),
        ("data.dataloader_num_workers", 1),
        ("data.gen_batch_size", 2),
        ("trainer.critic_warmup", 1),
        ("algorithm.filter_groups.enable", True),
        ("trainer.v1.sampler.sync_refill_failed_groups", True),
        ("trainer.v1.sampler.custom_sampler.path", "custom.py"),
        ("data.custom_dataloader.prompt_budget", 3),
        ("data.custom_dataloader.prompt_budget", 40.5),
        ("trainer.total_training_steps", 99),
        ("trainer.total_epochs", 2),
    ],
)
def test_unsupported_prefetch_refill_and_clock_semantics_fail_early(key, value):
    config = recipe_config()
    validate_recipe_config(config)
    OmegaConf.update(config, key, value)
    with pytest.raises(ValueError):
        validate_recipe_config(config)


class Backend:
    """Minimal stand-in for the V1 optimizer/checkpoint boundary, not its algorithms."""

    def step(self, metrics, timing_raw):
        self.events.append("actor_update")
        batch = next(self.train_dataloader)
        self.transfer_data = {}
        for draw_id, source in zip(batch["ducb_draw_id"], batch["data_source"], strict=True):
            for session in (0, 1):
                self.transfer_data[f"ducb-{draw_id}_{session}_0"] = dict(
                    ducb_draw_id=draw_id,
                    data_source=source,
                    rm_scores=np.array([0.0, 0.2 + session / 10]),
                    response_mask=np.array([1, 1]),
                )
        # Balancing can reorder the full batch, including non-tensor metadata.
        keys = list(reversed(self.transfer_data)) + ["padding_0_0"]
        return SimpleNamespace(keys=keys, tags=[{}] * (len(keys) - 1) + [dict(is_padding=True)], partition_id="train")

    def _save_checkpoint(self):
        self.events.append("save")
        return copy.deepcopy(self.train_dataloader.state_dict())

    def _load_checkpoint(self):
        self.train_dataloader.load_state_dict(self.saved)

    def _fetch_one_gen_batch(self):
        return {"ducb_draw_id": np.array(["4", "5"]), "uid": np.array(["random-a", "random-b"])}


def isolated_adapter():
    """Execute the real adapter class with mocked external services only.

    Importing the full v0.10 GPU trainer requires its own ABI stack. AST isolation
    permits CPU contract tests without importing Ray/TransferQueue or installing a
    conflicting GPU backend; this is not an end-to-end backend test.
    """
    path, definitions = trainer_definitions()
    namespace = dict(
        PPOTrainerSync=Backend,
        validate_recipe_config=validate_recipe_config,
        OmegaConf=OmegaConf,
    )
    # The stub applies the same batched non-tensor assignment contract.
    namespace["assign_non_tensor_stack"] = lambda batch, key, values: batch.__setitem__(key, np.array(values))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    cls = namespace["DucbSyncTrainer"]
    obj = cls.__new__(cls)
    obj.train_dataloader, obj.global_steps, obj.events = loader(), 1, []

    def get(**kwargs):
        assert "padding_0_0" not in kwargs["keys"]
        assert kwargs["partition_id"] == "train"
        return {
            field: np.array([obj.transfer_data[key][field] for key in kwargs["keys"]])
            for field in kwargs["select_fields"]
        }

    namespace["tq"] = SimpleNamespace(kv_batch_get=get)
    return obj


def test_feedback_before_checkpoint_and_real_adapter_grouping():
    obj = isolated_adapter()
    metrics = {}
    obj.step(metrics, {})
    saved = obj._save_checkpoint()
    assert obj.events == ["actor_update", "save"]
    assert saved["policy"]["step"] == 1
    assert sum(saved["policy"]["counts"].values()) == 4  # Not 8 generated trajectories.
    assert metrics["sampler/valid_prompts"] == 4
    assert metrics["sampler/skipped_prompts"] == 0
    for tracker in saved["policy"]["trackers"]["losses"].values():
        if tracker["step"]:
            assert tracker["val"] == pytest.approx(0.75)
    assert obj._fetch_one_gen_batch()["uid"].tolist() == ["ducb-4", "ducb-5"]


def test_step_and_checkpoint_resume_are_consistent():
    obj = isolated_adapter()
    obj.step({}, {})
    saved = obj._save_checkpoint()
    restored = isolated_adapter()
    restored.saved = saved
    restored._load_checkpoint()
    for step in range(2, 12):
        obj.global_steps = restored.global_steps = step
        obj.step({}, {})
        restored.step({}, {})
        assert obj.train_dataloader.state_dict() == restored.train_dataloader.state_dict()
    restored.global_steps = 12
    with pytest.raises(RuntimeError, match="before checkpoint"):
        restored._save_checkpoint()
    restored.global_steps = 99
    with pytest.raises(RuntimeError, match="different steps"):
        restored._load_checkpoint()


def test_upstream_custom_loader_factory_and_batch_contract():
    """Exercise the actual upstream Hydra factory without importing GPU workers."""
    root = Path(__file__).absolute().parents[3]
    path = root / "verl/utils/dataset/dataloader.py"
    spec = importlib.util.spec_from_file_location("upstream_dataloader_contract", path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    config = OmegaConf.create(OmegaConf.to_container(recipe_config()), flags={"allow_objects": True})
    config.data.custom_dataloader.dataset = Dataset()
    config.trainer.val_before_train = True
    config.data.val_batch_size = 3
    train, val, epoch_steps, val_size = upstream.create_custom_dataloaders(
        config, trainer_mode="sync", tokenizer=None, processor=None, collate_fn=collate
    )
    assert epoch_steps == len(train) == train.controller.config["horizon"] == 100
    assert val_size == 3
    assert train is not val
    upstream.validate_custom_batch(next(iter(train)), split="train", batch_size=4)
    assert [len(batch["raw_prompt"]) for batch in val] == [3, 3, 2]


@pytest.mark.parametrize("kind", ["uniform", "ducb"])
@pytest.mark.parametrize(("batch_size", "expected"), [(64, 156), (32, 312), (128, 78)])
def test_prompt_budget_sets_sampler_horizon(kind, batch_size, expected):
    train = AdaptivePromptLoader(
        _data_config={},
        _split="train",
        _batch_size=batch_size,
        _tokenizer=None,
        _processor=None,
        _collate_fn=collate,
        prompt_budget=10_000,
        sampler=kind,
        dataset=Dataset(),
    )
    assert len(train) == train.controller.config["horizon"] == expected


def test_recipe_composes_with_the_latest_upstream_config():
    """Resolve defaults using a file search path; no model/runtime initialization."""
    from hydra import compose, initialize_config_dir

    root = Path(__file__).absolute().parents[3]
    with initialize_config_dir(config_dir=str(root / "recipe/ducb/config"), version_base=None):
        config = compose(config_name="ducb", overrides=[f"hydra.searchpath=[file://{root}/verl/trainer/config]"])
    validate_recipe_config(config)
    assert config.trainer.total_training_steps is None
    assert config.trainer.total_epochs == 1
    assert config.data.custom_dataloader.prompt_budget // config.data.train_batch_size == 1000
    assert config.actor_rollout_ref.rollout.n == 4


def test_real_tensordict_metadata_for_draws_and_feedback(monkeypatch):
    """Catch LinkedList metadata failures using the actual TensorDict contract."""
    pytest.importorskip("tensordict")
    from verl.utils.tensordict_utils import assign_non_tensor_stack, get_tensordict

    obj = isolated_adapter()
    namespace = type(obj)._fetch_one_gen_batch.__globals__
    namespace["assign_non_tensor_stack"] = assign_non_tensor_stack
    monkeypatch.setattr(
        Backend,
        "_fetch_one_gen_batch",
        lambda self: get_tensordict({"ducb_draw_id": ["4", "5"], "uid": ["random-a", "random-b"]}),
    )
    fetched = obj._fetch_one_gen_batch()
    assert list(fetched["uid"]) == ["ducb-4", "ducb-5"]

    original = namespace["tq"].kv_batch_get

    def real_metadata(**kwargs):
        data = original(**kwargs)
        metadata = get_tensordict({key: list(data[key]) for key in ("ducb_draw_id", "data_source")})
        data.update({key: metadata[key] for key in ("ducb_draw_id", "data_source")})
        return data

    namespace["tq"] = SimpleNamespace(kv_batch_get=real_metadata)
    obj.step({}, {})
    assert obj.train_dataloader.controller.policy.step == 1
    assert sum(obj.train_dataloader.controller.policy.counts.values()) == 4


@pytest.mark.parametrize("kind", ["uniform", "ducb"])
def test_resume_after_independent_filtering(kind):
    from datasets import Dataset as HFDataset

    def build(cache_key, indices):
        frame = HFDataset.from_dict({"data_source": list("aaabbbbb"), "prompt": list("abcdefgh")})
        filtered = frame.select(indices, new_fingerprint=cache_key)
        dataset = Dataset()
        dataset.dataframe = filtered
        return AdaptivePromptLoader(
            _data_config={},
            _split="train",
            _batch_size=4,
            _tokenizer=None,
            _processor=None,
            _collate_fn=list,
            prompt_budget=400,
            sampler=kind,
            dataset=dataset,
        )

    original = build("first", [0, 1, 3, 4])
    batch = original.controller.draw_batch()
    original.controller.finish(
        1,
        [
            dict(draw_id=draw, source=source, session=0, output_index=0, score=0.5, valid=True)
            for draw, source, _ in batch
        ],
    )
    state = original.state_dict()
    rebuilt = build("second", [0, 1, 3, 4])
    rebuilt.load_state_dict(state)
    assert rebuilt.state_dict() == state
    assert rebuilt.controller.draw_batch() == original.controller.draw_batch()
    for indices in ([1, 0, 3, 4], [0, 2, 3, 4]):
        changed = build("first", indices)
        with pytest.raises(ValueError, match="incompatible sampler checkpoint"):
            changed.load_state_dict(state)
