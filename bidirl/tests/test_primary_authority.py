import ast
from dataclasses import replace
from pathlib import Path

import pytest

from bidirl.trainer.gradient_sync import ParameterSpec
from bidirl.trainer.param_sync import (
    ParameterVersionGate,
    WorkerMesh,
    validate_partition_config,
    validate_peer_topology,
)

WORKER_SOURCE = Path(__file__).resolve().parents[1] / "trainer" / "worker.py"


def test_auxiliary_worker_has_no_optimizer_step_api():
    tree = ast.parse(WORKER_SOURCE.read_text())
    auxiliary = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLAuxiliaryActorWorker"
    )
    methods = {node.name for node in auxiliary.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
    assert not any("optimizer_step" in method for method in methods)
    assert "bidirl_train_partition" in methods


def mesh_metadata(world_size, shard_size, port_base):
    return [
        WorkerMesh(
            rank,
            world_size,
            rank // shard_size,
            rank % shard_size,
            world_size // shard_size,
            shard_size,
            "127.0.0.1",
            port_base + rank,
            (ParameterSpec("weight", (4 + rank % shard_size, 8), "torch.bfloat16"),),
        )
        for rank in range(world_size)
    ]


def test_only_primary_publication_advances_version():
    gate = ParameterVersionGate(current_version=4)
    gate.mark_auxiliary(4)
    gate.assert_auxiliary_current()
    assert gate.publish_primary() == 5
    with pytest.raises(RuntimeError, match="stale"):
        gate.assert_auxiliary_current()


def test_auxiliary_can_join_again_after_next_primary_publication():
    gate = ParameterVersionGate(current_version=0)
    gate.mark_auxiliary(0)
    assert gate.publish_primary() == 1
    gate.mark_auxiliary(1)
    gate.assert_auxiliary_current()


@pytest.mark.parametrize(
    ("primary", "auxiliary", "fsdp_size"), [(4, 12, 4), (12, 4, 4), (8, 8, 8), (8, 8, -1), (2, 6, 2)]
)
def test_config_accepts_common_shards(primary, auxiliary, fsdp_size):
    validate_partition_config(primary, auxiliary, fsdp_size, 1, "fsdp2")


@pytest.mark.parametrize(
    ("fsdp_size", "sp_size", "match"),
    [
        (6, 1, "divide both"),
        (0, 1, "divide both"),
        (-1, 1, "explicit positive"),
        (4, 2, "ulysses_sequence_parallel_size"),
    ],
)
def test_config_rejects_invalid_asymmetric_mesh(fsdp_size, sp_size, match):
    with pytest.raises(ValueError, match=match):
        validate_partition_config(4, 12, fsdp_size, sp_size, "fsdp2")


@pytest.mark.parametrize(("primary_size", "auxiliary_size", "shards"), [(4, 12, 4), (12, 4, 4), (8, 8, 8), (8, 8, 4)])
def test_peer_topology_orders_members_by_replica_and_uses_distinct_endpoints(primary_size, auxiliary_size, shards):
    primary = mesh_metadata(primary_size, shards, 20000)
    auxiliary = mesh_metadata(auxiliary_size, shards, 30000)
    topology = validate_peer_topology(primary[::-1], auxiliary[::-1])
    (p_weight, p_grad), (a_weight, a_grad) = topology.group_memberships()
    assert set(p_weight) == set(a_grad) == set(range(shards))
    assert set(p_grad) == set(range(primary_size))
    assert set(a_weight) == set(range(auxiliary_size))
    ports = set()
    for shard in range(shards):
        for source, receivers, source_pool, receiver_size in (
            (p_weight[shard], a_weight, primary, auxiliary_size),
            (a_grad[shard], p_grad, auxiliary, primary_size),
        ):
            assert (source.address, source.port) == (source_pool[shard].address, source_pool[shard].port)
            assert source.rank == 0
            assert source.port not in ports
            ports.add(source.port)
            assert source.world_size == 1 + receiver_size // shards
            for rank, worker_rank in enumerate(range(shard, receiver_size, shards), 1):
                assert receivers[worker_rank] == replace(source, rank=rank)


@pytest.mark.parametrize("field,value", [("shape", (8, 8)), ("dtype", "torch.float32"), ("name", "other")])
def test_peer_topology_checks_layout_of_noncanonical_replicas(field, value):
    primary = mesh_metadata(4, 4, 20000)
    auxiliary = mesh_metadata(12, 4, 30000)
    last = auxiliary[-1]
    auxiliary[-1] = replace(last, parameter_specs=(replace(last.parameter_specs[0], **{field: value}),))
    with pytest.raises(ValueError, match="layout mismatch at shard 3"):
        validate_peer_topology(primary, auxiliary)


def test_peer_topology_rejects_missing_or_duplicate_coordinates():
    primary = mesh_metadata(4, 4, 20000)
    auxiliary = mesh_metadata(12, 4, 30000)
    with pytest.raises(ValueError, match="rank coverage"):
        validate_peer_topology(primary, auxiliary[:-1])
    auxiliary[-1] = replace(auxiliary[-1], shard_id=0)
    with pytest.raises(ValueError, match="shard/replica coverage"):
        validate_peer_topology(primary, auxiliary)
    with pytest.raises(ValueError, match="same FSDP shard_size"):
        validate_peer_topology(primary, mesh_metadata(12, 3, 30000))


def test_peer_topology_rejects_tcp_store_endpoint_collision():
    primary = mesh_metadata(4, 4, 20000)
    auxiliary = mesh_metadata(12, 4, 20000)
    with pytest.raises(ValueError, match="duplicate peer group endpoint"):
        validate_peer_topology(primary, auxiliary).group_memberships()
