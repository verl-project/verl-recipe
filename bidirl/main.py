"""BiDiRL entry point assembled only from veRL v0.8.0 extension points."""

import logging
import os
from functools import reduce

import hydra
import ray
from omegaconf import OmegaConf

from bidirl.compat.v080.resources import normalize_resource_spec
from bidirl.rollout import BiDiRLRollouter
from bidirl.scheduler import (
    AdmissionPolicy,
    BidirectionalCoordinator,
    BorrowDecision,
    BorrowDirection,
    DirectionConfig,
    SchedulerMode,
)
from bidirl.trainer import BiDiRLTrainer
from bidirl.trainer.param_sync import validate_partition_config, validate_peer_topology
from bidirl.trainer.worker import BiDiRLAuxiliaryActorWorker, BiDiRLPrimaryActorWorker
from verl.experimental.fully_async_policy.fully_async_main import FullyAsyncTaskRunner
from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.experimental.separation.utils import create_resource_pool_manager
from verl.single_controller.ray import RayClassWithInitArgs
from verl.single_controller.ray.base import merge_resource_pool
from verl.trainer.ppo.utils import Role
from verl.utils.device import auto_set_device

_TaskRunnerBase = FullyAsyncTaskRunner.__ray_metadata__.modified_class
_CoordinatorActor = ray.remote(num_cpus=0)(BidirectionalCoordinator)
logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _wait_worker_group(result):
    getter = getattr(result, "get", None)
    if getter is not None:
        return getter()
    return ray.get(result)


def _merge_rollout_pools(replicas):
    pools = [replica.resource_pool for replica in replicas]
    if not pools:
        raise RuntimeError("rollout replicas did not expose a v0.8.0 resource pool")
    return reduce(merge_resource_pool, pools)


def _validate_config(config) -> None:
    directions = config.bidirl.directions
    if directions.rollout_on_trainer and not config.async_training.use_trainer_do_validate:
        raise ValueError("rollout_on_trainer requires async_training.use_trainer_do_validate=true")
    if directions.trainer_on_rollout:
        resources = normalize_resource_spec(config)
        actor = config.actor_rollout_ref.actor
        validate_partition_config(
            resources.trainer_world_size,
            resources.rollout_world_size,
            int(actor.fsdp_config.fsdp_size),
            max(
                int(actor.get("ulysses_sequence_parallel_size", 1)),
                int(actor.fsdp_config.get("ulysses_sequence_parallel_size", 1)),
            ),
            actor.strategy,
        )


@ray.remote(num_cpus=1)
class BiDiRLTaskRunner(_TaskRunnerBase):
    """Wire BiDiRL policy around the unmodified v0.8.0 Fully Async lifecycle."""

    def _initialize_components(self, config) -> None:
        _validate_config(config)
        super()._initialize_components(config)
        self._initialize_bidirl(config)

    def _create_trainer(self, config) -> None:
        trainer_role_mapping = {
            role: worker_cls
            for role, worker_cls in self.components["role_worker_mapping"].items()
            if role != Role.Rollout
        }
        train_role = Role.ActorRollout if config.async_training.use_trainer_do_validate else Role.Actor
        trainer_role_mapping[train_role] = ray.remote(BiDiRLPrimaryActorWorker)
        trainer = BiDiRLTrainer.remote(
            config=config,
            tokenizer=self.components["tokenizer"],
            role_worker_mapping=trainer_role_mapping,
            resource_pool_manager=create_resource_pool_manager(config, roles=list(trainer_role_mapping)),
            ray_worker_group_cls=self.components["ray_worker_group_cls"],
            device_name=config.trainer.device,
        )
        ray.get(trainer.init_workers.remote())
        self.components["trainer"] = trainer

    def _create_rollouter(self, config) -> None:
        rollouter = BiDiRLRollouter.remote(
            config=config,
            tokenizer=self.components["tokenizer"],
            processor=self.components["processor"],
            device_name=config.trainer.device,
        )
        if "hybrid_worker_group" in self.components:
            ray.get(rollouter.set_hybrid_worker_group.remote(self.components["hybrid_worker_group"]))
        ray.get(rollouter.init_workers.remote())
        ray.get(rollouter.set_max_required_samples.remote())
        self.components["rollouter"] = rollouter

    def _create_auxiliary_actor_group(self, config):
        replicas = ray.get(self.components["rollouter"].get_replicas.remote())
        rollout_pool = _merge_rollout_pools(replicas)
        expected_slots = normalize_resource_spec(config).rollout_world_size
        if rollout_pool.world_size != expected_slots:
            raise ValueError(
                f"Standalone rollout replicas expose {rollout_pool.world_size} slots, expected {expected_slots}. "
                "Check that rollout parallelism fills the configured pool."
            )
        auxiliary_config = OmegaConf.create(OmegaConf.to_container(config.actor_rollout_ref, resolve=True))
        actor_cls = RayClassWithInitArgs(
            cls=ray.remote(BiDiRLAuxiliaryActorWorker),
            config=auxiliary_config,
            distillation_config=config.get("distillation"),
            role=str(Role.Actor),
        )
        return self.components["ray_worker_group_cls"](
            resource_pool=rollout_pool,
            ray_cls_with_init=actor_cls,
            bin_pack=False,
            name_prefix="bidirl_aux_actor_",
            device_name=config.trainer.device,
        )

    def _initialize_peer_groups(self, primary, auxiliary) -> None:
        topology = validate_peer_topology(primary.bidirl_mesh_metadata(), auxiliary.bidirl_mesh_metadata())
        primary_memberships, auxiliary_memberships = topology.group_memberships()
        primary_init = primary.bidirl_init_peer_groups(*primary_memberships, True)
        auxiliary_init = auxiliary.bidirl_init_peer_groups(*auxiliary_memberships, False)
        _wait_worker_group(primary_init)
        _wait_worker_group(auxiliary_init)
        primary_mesh = topology.primary_shards[0][0]
        auxiliary_mesh = topology.auxiliary_shards[0][0]
        primary_weights = primary_memberships[0]
        auxiliary_grads = auxiliary_memberships[1]
        if not logger.hasHandlers():
            logger.addHandler(logging.StreamHandler())
        logger.info(
            "T-on-R HSDP peer groups initialized. "
            "primary_mesh=(%d, %d) primary_world_size=%d auxiliary_mesh=(%d, %d) auxiliary_world_size=%d "
            "fsdp_size=%d weight_groups=%d (size=%d each) grad_groups=%d (size=%d each)",
            primary_mesh.num_replicas,
            primary_mesh.shard_size,
            primary_mesh.world_size,
            auxiliary_mesh.num_replicas,
            auxiliary_mesh.shard_size,
            auxiliary_mesh.world_size,
            primary_mesh.shard_size,
            len(primary_weights),
            next(iter(primary_weights.values())).world_size,
            len(auxiliary_grads),
            next(iter(auxiliary_grads.values())).world_size,
        )
        primary_sync = primary.bidirl_sync_parameters()
        auxiliary_sync = auxiliary.bidirl_sync_parameters()
        _wait_worker_group(primary_sync)
        _wait_worker_group(auxiliary_sync)

    @staticmethod
    def _acquire_lease(coordinator, direction: BorrowDirection, resources: tuple[str, ...]):
        decision = BorrowDecision(direction, resources, 0.0, "configured BiDiRL direction")
        lease = ray.get(coordinator.acquire.remote(decision))
        ray.get(coordinator.activate.remote(lease))
        return lease

    def _initialize_bidirl(self, config) -> None:
        directions = config.bidirl.directions
        mode = SchedulerMode(str(config.bidirl.scheduler.mode))
        coordinator = _CoordinatorActor.remote(
            DirectionConfig(
                allow_rollout_on_trainer=bool(directions.rollout_on_trainer),
                allow_trainer_on_rollout=bool(directions.trainer_on_rollout),
            ),
            AdmissionPolicy(mode, float(config.bidirl.scheduler.minimum_model_confidence)),
        )
        self.components["bidirl_coordinator"] = coordinator
        ray.get(self.components["rollouter"].set_bidirl_runtime.remote(coordinator))

        primary = ray.get(self.components["trainer"].get_actor_wg.remote())
        auxiliary = None
        trainer_lease = None
        if directions.trainer_on_rollout:
            trainer_lease = self._acquire_lease(
                coordinator,
                BorrowDirection.ROLLOUT_TO_TRAINER,
                ("rollout_pool",),
            )
            borrow = ray.get(self.components["rollouter"].begin_trainer_borrow.remote(trainer_lease))
            if not borrow["replicas"]:
                raise RuntimeError("standalone rollout did not drain for auxiliary actor initialization")
            try:
                auxiliary = self._create_auxiliary_actor_group(config)
            except BaseException:
                logger.exception(
                    "T-on-R setup failed with auxiliary actor release unconfirmed. Rollout remains isolated."
                )
                raise
            try:
                auxiliary.init_model()
                self._initialize_peer_groups(primary, auxiliary)
                self.components["bidirl_auxiliary_actor_wg"] = auxiliary
            finally:
                try:
                    auxiliary.bidirl_offload()
                except BaseException:
                    logger.exception("T-on-R setup auxiliary actor release unconfirmed. Rollout remains isolated.")
                    raise
                ray.get(self.components["rollouter"].end_trainer_borrow.remote(trainer_lease))

        rollout_lease = None
        hybrid_resource_ids = ()
        standalone_replica_count = 0
        if directions.rollout_on_trainer:
            rollouter = self.components["rollouter"]
            standalone_replica_count = len(ray.get(rollouter.get_replicas.remote()))
            hybrid_replicas = ray.get(rollouter.get_all_hybrid_replicas.remote())
            hybrid_resource_ids = tuple(hybrid_replicas)
            rollout_lease = self._acquire_lease(
                coordinator,
                BorrowDirection.TRAIN_TO_ROLLOUT,
                hybrid_resource_ids,
            )

        ray.get(
            self.components["trainer"].set_bidirl_runtime.remote(
                coordinator,
                auxiliary,
                trainer_lease,
                rollout_lease,
                hybrid_resource_ids,
                standalone_replica_count,
            )
        )


@hydra.main(config_path="config", config_name="bidirl_ppo_trainer", version_base=None)
def main(config):
    from verl.trainer.main_ppo import run_ppo

    auto_set_device(config)
    config.actor_rollout_ref.rollout.nnodes = config.rollout.nnodes
    config.actor_rollout_ref.rollout.n_gpus_per_node = config.rollout.n_gpus_per_node
    config = migrate_legacy_reward_impl(config)
    run_ppo(config, task_runner_class=BiDiRLTaskRunner)


if __name__ == "__main__":
    main()
