import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bidirl.compat.v080.resources import normalize_resource_spec
from bidirl.trainer.param_sync import validate_partition_config, validate_peer_topology

ROOT = Path(__file__).resolve().parents[1]


def test_task_runner_extends_v080_lifecycle_instead_of_copying_run_loop():
    tree = ast.parse((ROOT / "main.py").read_text())
    target = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLTaskRunner")
    methods = {node.name for node in target.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
    assert "run" not in methods
    assert "_run_training_loop" not in methods
    assert {"_initialize_components", "_create_trainer", "_create_rollouter", "_initialize_bidirl"} <= methods


def test_default_recipe_requires_explicit_bidirectional_opt_in():
    config = yaml.safe_load((ROOT / "config" / "bidirl_ppo_trainer.yaml").read_text())
    assert config["bidirl"]["directions"] == {
        "rollout_on_trainer": False,
        "trainer_on_rollout": False,
    }
    assert config["async_training"]["use_trainer_do_validate"] is False
    assert config["bidirl"]["rollout"]["rebalance_enabled"] is False
    assert config["bidirl"]["trainer"]["dynamic_chunking"] is False
    rollout = config["actor_rollout_ref"]["rollout"]
    assert rollout["free_cache_engine"] is True
    assert "enable_sleep_mode" not in rollout


def load_main_function(name, **globals_):
    tree = ast.parse((ROOT / "main.py").read_text())
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(ROOT / "main.py"), "exec"), globals_)
    return globals_[name]


def test_entrypoint_checks_fsdp_config_for_asymmetric_pools():
    OmegaConf = pytest.importorskip("omegaconf").OmegaConf
    validate = load_main_function(
        "_validate_config",
        normalize_resource_spec=normalize_resource_spec,
        validate_partition_config=validate_partition_config,
    )
    config = OmegaConf.create(
        {
            "bidirl": {"directions": {"trainer_on_rollout": True, "rollout_on_trainer": True}},
            "async_training": {"use_trainer_do_validate": True},
            "trainer": {"nnodes": 3, "n_gpus_per_node": 4},
            "rollout": {"nnodes": 1, "n_gpus_per_node": 4},
            "actor_rollout_ref": {"actor": {"strategy": "fsdp2", "fsdp_config": {"fsdp_size": 4}}},
        }
    )
    validate(config)
    config.actor_rollout_ref.actor.fsdp_config.fsdp_size = -1
    with pytest.raises(ValueError, match="explicit positive"):
        validate(config)
    config.actor_rollout_ref.actor.fsdp_config.fsdp_size = 4
    config.actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size = 2
    with pytest.raises(ValueError, match="ulysses_sequence_parallel_size"):
        validate(config)


@pytest.mark.parametrize(("primary_size", "auxiliary_size"), [(4, 12), (12, 4)])
def test_entrypoint_submits_both_pools_and_logs_peer_topology(primary_size, auxiliary_size, caplog):
    from bidirl.tests.test_primary_authority import mesh_metadata

    calls = []

    def group(primary, size):
        def initialize(weights, gradients, is_primary):
            assert is_primary == primary
            assert len(weights) == (4 if primary else size)
            assert len(gradients) == (size if primary else 4)
            calls.append(("init", primary))
            return "init", primary

        def sync():
            calls.append(("sync", primary))
            return "sync", primary

        return SimpleNamespace(
            bidirl_mesh_metadata=lambda: mesh_metadata(size, 4, 20000 if primary else 30000),
            bidirl_init_peer_groups=initialize,
            bidirl_sync_parameters=sync,
        )

    initialize = load_main_function(
        "_initialize_peer_groups",
        validate_peer_topology=validate_peer_topology,
        _wait_worker_group=lambda result: calls.append(("wait", *result)),
        logger=logging.getLogger("bidirl.main"),
    )
    with caplog.at_level(logging.INFO, logger="bidirl.main"):
        initialize(None, group(True, primary_size), group(False, auxiliary_size))
    assert calls == [
        ("init", True),
        ("init", False),
        ("wait", "init", True),
        ("wait", "init", False),
        ("sync", True),
        ("sync", False),
        ("wait", "sync", True),
        ("wait", "sync", False),
    ]
    assert caplog.record_tuples == [
        (
            "bidirl.main",
            logging.INFO,
            "T-on-R HSDP peer groups initialized. "
            f"primary_mesh=({primary_size // 4}, 4) primary_world_size={primary_size} "
            f"auxiliary_mesh=({auxiliary_size // 4}, 4) auxiliary_world_size={auxiliary_size} "
            f"fsdp_size=4 weight_groups=4 (size={1 + auxiliary_size // 4} each) "
            f"grad_groups=4 (size={1 + primary_size // 4} each)",
        ),
    ]


def test_auxiliary_actor_inherits_fsdp_size():
    OmegaConf = pytest.importorskip("omegaconf").OmegaConf
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"strategy": "fsdp2", "fsdp_config": {"fsdp_size": 4}}},
            "trainer": {"device": "cuda", "nnodes": 1, "n_gpus_per_node": 4},
            "rollout": {"nnodes": 3, "n_gpus_per_node": 4},
        }
    )
    rollout = SimpleNamespace(get_replicas=SimpleNamespace(remote=lambda: ["rollout-replica"]))
    runner = SimpleNamespace(
        components={"rollouter": rollout, "ray_worker_group_cls": lambda **kwargs: SimpleNamespace(**kwargs)}
    )
    create = load_main_function(
        "_create_auxiliary_actor_group",
        OmegaConf=OmegaConf,
        RayClassWithInitArgs=lambda **kwargs: SimpleNamespace(**kwargs),
        BiDiRLAuxiliaryActorWorker=object,
        Role=SimpleNamespace(Actor="actor"),
        ray=SimpleNamespace(get=lambda value: value, remote=lambda cls: cls),
        _merge_rollout_pools=lambda replicas: SimpleNamespace(world_size=12),
        normalize_resource_spec=normalize_resource_spec,
    )
    auxiliary = create(runner, config)
    assert auxiliary.resource_pool.world_size == 12
    actor = auxiliary.ray_cls_with_init.config.actor
    assert (actor.strategy, actor.fsdp_config.fsdp_size) == ("fsdp2", 4)
    config.rollout.n_gpus_per_node = 5
    with pytest.raises(ValueError, match="expose 12 slots, expected 15"):
        create(runner, config)


@pytest.mark.parametrize("forbidden", ["recipe.fully_async_policy", "recipe.RL_model_tool", "elastic_forward_buffer"])
def test_v080_entrypoint_has_no_private_fork_dependency(forbidden):
    assert forbidden not in (ROOT / "main.py").read_text()
