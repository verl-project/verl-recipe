# SPDX-License-Identifier: Apache-2.0
"""Hydra entry point for a synchronous V1 student and one trainable teacher."""

from contextlib import ExitStack

import hydra
import ray
import transfer_queue as tq
from omegaconf import OmegaConf

from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.trainer.ppo.v1.streaming_dataloader import create_streaming_dataloader_actor_cls
from verl.trainer.utils.config import validate_config
from verl.utils.logger import configure_verl_logging

from .scout_trainer import ScoutTrainer, validate_scout
from .teacher import TeacherWorker


@ray.remote
class ScoutTaskRunner:
    def run(self, config):
        configure_verl_logging()
        OmegaConf.resolve(config)
        required = config.trainer.nnodes * config.trainer.n_gpus_per_node + 1
        if ray.cluster_resources().get("GPU", 0) < required:
            raise RuntimeError(f"SCOUT requires {required} GPUs including one dedicated teacher GPU")
        with ExitStack() as stack:
            tq.init(config.transfer_queue)
            stack.callback(tq.close)
            teacher = ray.remote(num_gpus=1)(TeacherWorker).remote(config)
            stack.callback(ray.kill, teacher)
            trainer = ScoutTrainer(config, teacher)
            trainer.init_tokenizer()
            ray.get(teacher.check_tokenizer.remote(trainer.tokenizer))
            loader = create_streaming_dataloader_actor_cls(config).remote(
                config=config,
                tokenizer=trainer.tokenizer,
                processor=trainer.processor,
                filter_groups_metric=trainer.filter_groups_metric,
            )
            stack.callback(ray.kill, loader)
            trainer.init(streaming_dataloader=loader)
            success = False
            try:
                trainer.fit(streaming_dataloader=loader)
                success = True
            finally:
                if getattr(trainer, "logger", None) is not None:
                    trainer.logger.finish(exit_code=0 if success else 1)
                ray.get(loader.shutdown.remote(), timeout=30)


@hydra.main(config_path="config", config_name="scout_trainer", version_base=None)
def main(config):
    validate_scout(config)
    validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    run_ppo(config, task_runner_class=ScoutTaskRunner)


if __name__ == "__main__":
    main()
