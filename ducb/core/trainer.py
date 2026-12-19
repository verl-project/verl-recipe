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

"""V1 synchronous PPO adapter. Upstream metric_utils is not modified."""

import transfer_queue as tq
from omegaconf import OmegaConf

from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.tensordict_utils import assign_non_tensor_stack


def validate_recipe_config(config):
    """Fail before initialization for unsupported prefetch/refill semantics."""
    v1 = config.trainer.v1
    if v1.trainer_mode != "sync" or v1.sync.get("parameter_sync_step", 1) != 1:
        raise ValueError("DUCB currently requires V1 sync with parameter_sync_step=1")
    if config.data.get("dataloader_num_workers", 0) != 0:
        raise ValueError("DUCB requires zero dataloader workers")
    if config.data.get("gen_batch_size") not in (None, config.data.train_batch_size):
        raise ValueError("DUCB requires one complete prompt batch per trainer step")
    if config.trainer.get("critic_warmup", 0) != 0:
        raise ValueError("DUCB currently requires critic_warmup=0")
    if (config.algorithm.get("filter_groups") or {}).get("enable", False):
        raise ValueError("DUCB group filtering/refill is not implemented")
    if v1.sampler.get("sync_refill_failed_groups", False):
        raise ValueError("DUCB failure refill is not implemented")
    custom = v1.sampler.get("custom_sampler") or {}
    if custom.get("path") or custom.get("name"):
        raise ValueError("DUCB uses the built-in synchronous replay buffer")
    loader = config.data.get("custom_dataloader")
    if loader is None or loader.get("_target_") != "recipe.ducb.core.loader.AdaptivePromptLoader":
        raise ValueError("configure the DUCB AdaptivePromptLoader")
    budget = loader.get("prompt_budget")
    if type(budget) is not int or budget < config.data.train_batch_size:
        raise ValueError("prompt_budget must cover at least one full training batch")
    if config.trainer.total_training_steps is not None or config.trainer.total_epochs != 1:
        raise ValueError("DUCB requires one epoch with total_training_steps inferred from the prompt budget")


class DucbSyncTrainer(PPOTrainerSync):
    """Fetch raw reward feedback from TransferQueue rather than trainer metrics."""

    def __init__(self, config):
        validate_recipe_config(config)
        super().__init__(config)

    def _init_dataloader(self):
        """Include the model/objective configuration in resume compatibility checks."""
        super()._init_dataloader()
        self.train_dataloader.controller.config["training_signature"] = {
            key: OmegaConf.to_container(self.config[key], resolve=True)
            for key in ("actor_rollout_ref", "algorithm", "reward")
        }

    def _source_feedback_records(self, batch):
        """Exclude padding and retain source/identity alignment after balancing."""
        keys = [key for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        if not keys:
            return []
        data = tq.kv_batch_get(
            keys=keys,
            partition_id=batch.partition_id,
            select_fields=["ducb_draw_id", "data_source", "rm_scores", "response_mask"],
        )
        draw_ids = list(data["ducb_draw_id"])
        sources = list(data["data_source"])
        records = []
        for i, key in enumerate(keys):
            uid, session, output_index = key.rsplit("_", 2)
            if uid != f"ducb-{draw_ids[i]}":
                raise ValueError("rollout identity and source feedback metadata are not aligned")
            mask = data["response_mask"][i]
            valid = bool(mask.any().item())
            score = float(data["rm_scores"][i].sum().item()) if valid else None
            records.append(
                dict(
                    draw_id=draw_ids[i],
                    source=sources[i],
                    session=int(session),
                    output_index=int(output_index),
                    score=score,
                    valid=valid,
                )
            )
        return records

    def _fetch_one_gen_batch(self):
        """Make rollout group identities reproducible across checkpoint resume."""
        batch = super()._fetch_one_gen_batch()
        assign_non_tensor_stack(batch, "uid", [f"ducb-{draw_id}" for draw_id in list(batch["ducb_draw_id"])])
        return batch

    def step(self, metrics, timing_raw):
        """Observe each successful fresh rollout batch once, after actor updates."""
        controller = self.train_dataloader.controller
        if controller.policy.step + 1 != self.global_steps:
            raise RuntimeError("trainer and sampler step clocks differ")
        batch = super().step(metrics, timing_raw)
        statistics, skipped = controller.finish(self.global_steps, self._source_feedback_records(batch))
        metrics["sampler/valid_prompts"] = sum(n for _, n in statistics.values())
        metrics["sampler/skipped_prompts"] = skipped
        for source, probability in zip(controller.policy.sources, controller.policy.probabilities(), strict=True):
            metrics[f"sampler/{source}/probability"] = float(probability)
        return batch

    def _save_checkpoint(self):
        """Refuse a checkpoint with feedback from an earlier training step."""
        controller = self.train_dataloader.controller
        if controller.policy.step != self.global_steps:
            raise RuntimeError("sampler feedback must be committed before checkpoint saving")
        self.train_dataloader.state_dict()
        return super()._save_checkpoint()

    def _load_checkpoint(self):
        """Check that upstream restored the loader together with model weights."""
        result = super()._load_checkpoint()
        if self.train_dataloader.controller.policy.step != self.global_steps:
            raise RuntimeError("model and sampler checkpoints are from different steps")
        return result
