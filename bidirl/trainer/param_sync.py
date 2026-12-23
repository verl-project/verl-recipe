"""Driver-side topology and version checks for Primary/Aux worker groups."""

from dataclasses import dataclass

from .gradient_sync import ParameterSpec


@dataclass(frozen=True)
class WorkerMesh:
    rank: int
    world_size: int
    replica_id: int
    shard_id: int
    num_replicas: int
    shard_size: int
    address: str
    port: int
    parameter_specs: tuple[ParameterSpec, ...]


@dataclass(frozen=True)
class GroupMember:
    address: str
    port: int
    rank: int
    world_size: int


@dataclass(frozen=True)
class PeerTopology:
    # Indexed by shard, then by replica, independently of worker RPC return order.
    primary_shards: tuple[tuple[WorkerMesh, ...], ...]
    auxiliary_shards: tuple[tuple[WorkerMesh, ...], ...]

    def group_memberships(
        self,
    ) -> tuple[tuple[dict[int, GroupMember], dict[int, GroupMember]], ...]:
        """Return (weight, gradient) assignments for primary and auxiliary ranks."""
        primary_weights, primary_grads = {}, {}
        auxiliary_weights, auxiliary_grads = {}, {}
        endpoints = set()
        for primary, auxiliary in zip(self.primary_shards, self.auxiliary_shards, strict=True):
            for source, receivers, sender_map, receiver_map in (
                (primary[0], auxiliary, primary_weights, auxiliary_weights),
                (auxiliary[0], primary, auxiliary_grads, primary_grads),
            ):
                endpoint = source.address, source.port
                if not source.address or not 0 < source.port <= 65535 or endpoint in endpoints:
                    raise ValueError(f"invalid or duplicate peer group endpoint {endpoint}")
                endpoints.add(endpoint)
                size = 1 + len(receivers)
                sender_map[source.rank] = GroupMember(*endpoint, 0, size)
                for rank, worker in enumerate(receivers, start=1):
                    receiver_map[worker.rank] = GroupMember(*endpoint, rank, size)
        return (primary_weights, primary_grads), (auxiliary_weights, auxiliary_grads)


def validate_partition_config(
    primary_world_size: int, auxiliary_world_size: int, fsdp_size: int, sp_size: int, strategy: str
) -> None:
    if min(primary_world_size, auxiliary_world_size) <= 0:
        raise ValueError("trainer_on_rollout requires positive trainer and rollout world sizes")
    if strategy not in {"fsdp", "fsdp2"}:
        raise ValueError("trainer_on_rollout supports fsdp and fsdp2 actor strategies")
    if primary_world_size != auxiliary_world_size:
        if sp_size > 1:
            raise ValueError("Asymmetric trainer_on_rollout does not support ulysses_sequence_parallel_size > 1")
        if fsdp_size == -1:
            raise ValueError(
                "Asymmetric trainer_on_rollout requires an explicit positive "
                "actor_rollout_ref.actor.fsdp_config.fsdp_size"
            )
        if strategy != "fsdp2":
            raise ValueError("Asymmetric trainer_on_rollout requires the fsdp2 actor strategy")
    shard_size = primary_world_size if fsdp_size == -1 else fsdp_size
    if shard_size <= 0 or primary_world_size % shard_size or auxiliary_world_size % shard_size:
        raise ValueError(
            "actor_rollout_ref.actor.fsdp_config.fsdp_size must divide both worker groups "
            f"(fsdp_size={fsdp_size}, trainer_world_size={primary_world_size}, "
            f"rollout_world_size={auxiliary_world_size})"
        )


def _validate_pool(workers: list[WorkerMesh], pool: str) -> tuple[tuple[WorkerMesh, ...], ...]:
    if not workers:
        raise ValueError(f"{pool} mesh metadata is empty")
    first = workers[0]
    world_size, shard_size, replicas = first.world_size, first.shard_size, first.num_replicas
    if shard_size <= 0 or replicas <= 0 or world_size != replicas * shard_size:
        raise ValueError(f"{pool} has an invalid FSDP mesh shape")
    if {worker.rank for worker in workers} != set(range(world_size)) or len(workers) != world_size:
        raise ValueError(f"{pool} has incomplete or duplicate rank coverage")
    coordinates = {}
    for worker in workers:
        if (worker.world_size, worker.shard_size, worker.num_replicas) != (world_size, shard_size, replicas):
            raise ValueError(f"{pool} workers disagree on the FSDP mesh shape")
        coordinates[worker.shard_id, worker.replica_id] = worker
    expected = {(shard, replica) for shard in range(shard_size) for replica in range(replicas)}
    if coordinates.keys() != expected:
        raise ValueError(f"{pool} has incomplete or duplicate shard/replica coverage")
    return tuple(tuple(coordinates[shard, replica] for replica in range(replicas)) for shard in range(shard_size))


def validate_peer_topology(primary: list[WorkerMesh], auxiliary: list[WorkerMesh]) -> PeerTopology:
    primary_shards = _validate_pool(primary, "primary")
    auxiliary_shards = _validate_pool(auxiliary, "auxiliary")
    if len(primary_shards) != len(auxiliary_shards):
        raise ValueError("primary and auxiliary workers must have the same FSDP shard_size")
    for shard_id, (primary_replicas, auxiliary_replicas) in enumerate(
        zip(primary_shards, auxiliary_shards, strict=True)
    ):
        layout = primary_replicas[0].parameter_specs
        if any(worker.parameter_specs != layout for worker in (*primary_replicas, *auxiliary_replicas)):
            raise ValueError(f"primary/auxiliary parameter layout mismatch at shard {shard_id}")
    return PeerTopology(primary_shards, auxiliary_shards)


class ParameterVersionGate:
    def __init__(self, current_version: int = 0):
        self.current_version = current_version
        self.auxiliary_version: int | None = None

    def mark_auxiliary(self, version: int) -> None:
        if version != self.current_version:
            raise ValueError("auxiliary parameters must match the Primary Trainer version")
        self.auxiliary_version = version

    def assert_auxiliary_current(self) -> None:
        if self.auxiliary_version != self.current_version:
            raise RuntimeError("auxiliary parameter version is stale")

    def publish_primary(self) -> int:
        self.current_version += 1
        self.auxiliary_version = None
        return self.current_version
