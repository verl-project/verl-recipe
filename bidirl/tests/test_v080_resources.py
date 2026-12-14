import asyncio

import pytest

from bidirl.compat.v080 import HybridReplicaAdapter, normalize_resource_spec, prime_worker_mesh


class FakeRollouter:
    def __init__(self):
        self.active = set()

    async def add_replicas(self, resource_ids):
        self.active.update(resource_ids)
        return len(resource_ids)

    async def remove_replicas(self, resource_ids):
        removed = len(self.active.intersection(resource_ids))
        self.active.difference_update(resource_ids)
        return removed

    def get_all_hybrid_replicas(self):
        return {resource_id: object() for resource_id in self.active}

    def get_hybrid_statistics(self):
        return {"hybrid/num_hybrid_replicas": len(self.active)}


class FakeWorkerGroup:
    def __init__(self):
        self.world_size = 2
        self._dispatch_info = {}
        self._collect_info = {}
        self.queries = []

    def _query_dispatch_info(self, mesh_name):
        self.queries.append(("dispatch", mesh_name))
        return [0, 1]

    def _query_collect_info(self, mesh_name):
        self.queries.append(("collect", mesh_name))
        return [True, True]


def test_normalize_resource_spec_supports_mapping_config():
    spec = normalize_resource_spec(
        {
            "trainer": {"nnodes": 2, "n_gpus_per_node": 4},
            "rollout": {"nnodes": 1, "n_gpus_per_node": 8},
        }
    )
    assert spec.trainer_processes == (4, 4)
    assert spec.rollout_processes == (8,)
    assert (spec.trainer_world_size, spec.rollout_world_size) == (8, 8)


def test_normalize_resource_spec_rejects_empty_pool():
    with pytest.raises(ValueError, match="positive"):
        normalize_resource_spec(
            {
                "trainer": {"nnodes": 1, "n_gpus_per_node": 0},
                "rollout": {"nnodes": 1, "n_gpus_per_node": 8},
            }
        )


def test_replica_adapter_delegates_without_policy():
    async def scenario():
        target = FakeRollouter()
        adapter = HybridReplicaAdapter(target)
        assert await adapter.activate(["hybrid_0", "hybrid_1"]) == 2
        assert set(await adapter.registered()) == {"hybrid_0", "hybrid_1"}
        assert (await adapter.statistics())["hybrid/num_hybrid_replicas"] == 2
        assert await adapter.deactivate(["hybrid_1"]) == 1

    asyncio.run(scenario())


def test_prime_worker_mesh_resolves_v080_lazy_metadata_once():
    worker_group = FakeWorkerGroup()

    prime_worker_mesh(worker_group, "actor")
    prime_worker_mesh(worker_group, "actor")

    assert worker_group._dispatch_info["actor"] == [0, 1]
    assert worker_group._collect_info["actor"] == [True, True]
    assert worker_group.queries == [("dispatch", "actor"), ("collect", "actor")]
