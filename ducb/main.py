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

"""Recipe entry point using VERL's supported custom TaskRunner interface."""

import os

import hydra
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf

from verl.trainer.constants_ppo import available_physical_cores
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.trainer.ppo.v1 import AgentLoopManagerTQ
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.logging_utils import configure_verl_logging

from .core.trainer import DucbSyncTrainer, validate_recipe_config


@ray.remote
class DucbTaskRunner:
    """Own a recipe trainer without replacing the upstream trainer registry."""

    def __init__(self):
        self.trainer = None
        cores = available_physical_cores()
        os.environ["OMP_NUM_THREADS"] = str(cores)
        torch.set_num_threads(int(cores))

    def run(self, config):
        """Use the V1 driver lifecycle with only the trainer class substituted."""
        configure_verl_logging()
        validate_recipe_config(config)
        config.transfer_queue.enable = True
        OmegaConf.resolve(config)
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = DucbSyncTrainer(config)
            self.trainer.init()
            manager_fqn = config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
            manager_cls = load_class_from_fqn(manager_fqn, "AgentLoopManager") if manager_fqn else AgentLoopManagerTQ
            manager = manager_cls.create(
                config=config,
                llm_client=self.trainer.get_llm_client(),
                teacher_client=self.trainer.get_teacher_client(),
                reward_loop_worker_handles=self.trainer.get_reward_handles(),
            )
            self.trainer.fit(manager)
            succeeded = True
        finally:
            try:
                if self.trainer is not None:
                    self.trainer.close_dataloaders()
            finally:
                try:
                    tracking = getattr(self.trainer, "logger", None)
                    if tracking is not None:
                        tracking.finish(exit_code=0 if succeeded else 1)
                finally:
                    tq.close()


@hydra.main(config_path="config", config_name="ducb", version_base=None)
def main(config):
    """Launch a synchronous GRPO run with DUCB or uniform source selection."""
    auto_set_device(config)
    validate_recipe_config(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    run_ppo(config, task_runner_class=DucbTaskRunner)


if __name__ == "__main__":
    main()
