"""Resource configuration and worker-group helpers for veRL v0.8.0."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResourceSpec:
    trainer_processes: tuple[int, ...]
    rollout_processes: tuple[int, ...]

    @property
    def trainer_world_size(self) -> int:
        return sum(self.trainer_processes)

    @property
    def rollout_world_size(self) -> int:
        return sum(self.rollout_processes)


def _read(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        return value[key]
    return getattr(value, key)


def _pool_processes(config: Any, section: str) -> tuple[int, ...]:
    pool = _read(config, section)
    nnodes = int(_read(pool, "nnodes"))
    per_node = int(_read(pool, "n_gpus_per_node"))
    if nnodes <= 0 or per_node <= 0:
        raise ValueError(f"{section} resource sizes must be positive")
    return (per_node,) * nnodes


def normalize_resource_spec(config: Any) -> ResourceSpec:
    return ResourceSpec(
        trainer_processes=_pool_processes(config, "trainer"),
        rollout_processes=_pool_processes(config, "rollout"),
    )


def build_worker_groups(resource_pool_to_cls, ray_worker_group_cls, *, config, device_name: str):
    """Build colocated groups using the public v0.8.0 controller APIs."""

    from verl.single_controller.ray.base import create_colocated_worker_cls

    worker_groups = {}
    trainer_config = _read(config, "trainer")
    timeout = getattr(trainer_config, "ray_wait_register_center_timeout", None)
    for resource_pool, class_dict in resource_pool_to_cls.items():
        worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
        kwargs = {"device_name": device_name}
        if timeout is not None:
            kwargs["ray_wait_register_center_timeout"] = timeout
        worker_group = ray_worker_group_cls(
            resource_pool=resource_pool,
            ray_cls_with_init=worker_dict_cls,
            **kwargs,
        )
        worker_groups.update(worker_group.spawn(prefix_set=class_dict.keys()))
    return worker_groups


def prime_worker_mesh(worker_group: Any, mesh_name: str) -> None:
    """Resolve v0.8.0 lazy mesh metadata before paired worker collectives.

    The v0.8.0 lazy collector queries this metadata after submitting worker
    tasks. Paired BiDiRL tasks enter a peer collective immediately, so both
    caches must be populated while the workers are still idle.
    """

    if mesh_name not in worker_group._dispatch_info:
        worker_group._dispatch_info[mesh_name] = worker_group._query_dispatch_info(mesh_name)
        assert len(worker_group._dispatch_info[mesh_name]) == worker_group.world_size
    if mesh_name not in worker_group._collect_info:
        worker_group._collect_info[mesh_name] = worker_group._query_collect_info(mesh_name)
        assert len(worker_group._collect_info[mesh_name]) == worker_group.world_size
