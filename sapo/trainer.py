"""Synchronous V1 training with one complete trajectory per prompt."""

from functools import partial

import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch.nn.utils.rnn import pad_sequence

from verl.trainer.ppo.v1 import AgentLoopManagerTQ, PPOTrainerSync
from verl.utils.logging_utils import configure_verl_logging
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.utils.padding import response_to_nested

from .core import Predictions, SAPOConfig, build_sapo_targets
from .engine import sapo_actor_loss


class SAPOClient(LLMServerClient):
    async def generate(self, request_id, *, sampling_params, **kwargs):
        # verl passes the dict directly to vLLM's SamplingParams constructor on every agent turn.
        bias = dict(sampling_params.get("logit_bias") or {})
        bias.update(dict.fromkeys(self.config.sapo.value_token_ids, -torch.inf))
        return await super().generate(request_id, sampling_params={**sampling_params, "logit_bias": bias}, **kwargs)


class SAPOTrainer(PPOTrainerSync):
    def on_init_end(self):
        self.sapo = SAPOConfig(**self.config.sapo)
        self.actor_rollout_wg.set_loss_fn(partial(sapo_actor_loss, config=self.sapo))
        super().on_init_end()

    def get_llm_client(self):
        return self.llm_server_manager.get_client(client_cls=SAPOClient)

    def _compute_old_log_prob(self, batch, metrics):
        # One frozen actor evaluation produces all three response-aligned fields directly in TQ.
        batch.extra_info.update(
            compute_loss=False, temperature=self.config.actor_rollout_ref.rollout.temperature, sapo_config=self.sapo
        )
        return self.actor_rollout_wg.compute_log_prob(batch)

    def _update_actor(self, batch, metrics):
        batch.extra_info["sapo_config"] = self.sapo
        return super()._update_actor(batch, metrics)

    def _compute_advantage(self, batch, metrics):
        if any(
            not tag.get("is_padding") and key.rsplit("_", 2)[-2:] != ["0", "0"]
            for key, tag in zip(batch.keys, batch.tags, strict=True)
        ):
            raise ValueError("SAPO expects one concatenated AgentLoopOutput per trajectory")
        fields = ["response_mask", "rm_scores", "log_probs", "sapo_v", "sapo_q"]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        # Jagged outputs reconstructed from offsets can lack a cached max length. Pad from
        # the actual rows so every field has the same width and never allocates [B, total_tokens].
        padded = {k: pad_sequence(data[k].unbind(), batch_first=True) for k in fields}
        old = Predictions(padded["log_probs"], padded["sapo_v"], padded["sapo_q"])
        targets = build_sapo_targets(padded["response_mask"], padded["rm_scores"], old, self.sapo)
        metrics["sapo/turns"] = targets.starts.sum().item()
        names = ("advantages", "returns", "sapo_q_targets", "sapo_starts", "sapo_ends")
        output = {
            name: response_to_nested(value, data["response_mask"]) for name, value in zip(names, targets, strict=True)
        }
        output["old_log_probs"] = data["log_probs"]
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=TensorDict(output, len(batch)))


class SAPOTaskRunner:
    """Run the recipe's sync subclass inside the Ray task using V1's TransferQueue lifecycle."""

    def run(self, config):
        configure_verl_logging()
        OmegaConf.resolve(config)
        tq.init(config.transfer_queue)
        trainer = None
        succeeded = False
        try:
            trainer = SAPOTrainer(config)
            trainer.init()
            manager = AgentLoopManagerTQ.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            trainer.fit(manager)
            succeeded = True
        finally:
            try:
                if trainer is not None:
                    trainer.close_dataloaders()
                    if getattr(trainer, "logger", None) is not None:
                        trainer.logger.finish(exit_code=0 if succeeded else 1)
            finally:
                tq.close()
