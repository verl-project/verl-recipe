# SPDX-License-Identifier: Apache-2.0
"""V1 synchronous student training with a separately trainable SCOUT teacher."""

import math

import ray
import transfer_queue as tq
from tensordict import TensorDict
from torch.nn.utils.rnn import pad_sequence

from verl.trainer.ppo.v1 import PPOTrainerSync
from verl.utils.profiler import marked_timer
from verl.utils.tensor.padding import response_to_nested

from .objectives import opd_advantages
from .off_policy_buffer import OffPolicyReplayBuffer, Trajectory


def validate_scout(config):
    s = config.scout
    for key in ("teacher_refresh_interval", "off_policy_buffer_size", "refresh_batch_size", "grpo_group_size"):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f"scout.{key} must be a positive integer")
    if s.grpo_group_size < 2:
        raise ValueError("scout.grpo_group_size must be at least two")
    for key in ("opd_kl_coef", "advantage_clip", "teacher_lr"):
        if not math.isfinite(s[key]) or s[key] <= 0:
            raise ValueError(f"scout.{key} must be finite and positive")
    if not math.isfinite(s.min_reward) or not 0 < s.prefix_ratio_start <= s.prefix_ratio_end < 1:
        raise ValueError("Use a finite min_reward and prefix ratios 0 < start <= end < 1")
    if s.opd_loss_mode not in ("reverse_kl", "mixed"):
        raise ValueError("scout.opd_loss_mode must be reverse_kl or mixed")
    actor, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
    if s.opd_loss_mode == "mixed" and rollout.n < 2:
        raise ValueError("Mixed OPD requires at least two student rollouts per prompt")
    if not config.trainer.use_v1 or config.trainer.v1.trainer_mode != "sync" or not config.transfer_queue.enable:
        raise ValueError("SCOUT requires V1 sync training with TransferQueue")
    if config.trainer.resume_mode != "disable":
        raise ValueError("Student-only checkpoints cannot restore the SCOUT teacher and replay buffer")
    if config.algorithm.adv_estimator != "grpo" or config.critic.enable or config.trainer.critic_warmup:
        raise ValueError("Use GRPO without a critic or warmup")
    correction = config.algorithm.rollout_correction
    if correction and (correction.rollout_is or correction.rollout_rs or correction.bypass_mode):
        raise ValueError("SCOUT uses the synchronous recomputed old policy without rollout correction")
    if config.distillation.enabled or actor.use_kl_loss or config.algorithm.use_kl_in_reward:
        raise ValueError("Disable static distillation and reference KL when using SCOUT")
    if actor.policy_loss.loss_mode != "vanilla" or actor.loss_agg_mode != "token-mean":
        raise ValueError("SCOUT expects V1's vanilla token-mean policy loss")
    if (
        config.reward.reward_model.enable
        or config.reward.custom_reward_function.path
        or config.reward.reward_manager.source != "register"
        or config.reward.reward_manager.name != "naive"
    ):
        raise ValueError("SCOUT uses the built-in rule-based verifiers with the naive reward manager")
    if rollout.agent.default_agent_loop != "single_turn_agent" or config.data.max_response_length < 2:
        raise ValueError("SCOUT needs single-turn text responses with room for a continuation")
    if (rollout.temperature, rollout.top_p, rollout.top_k) != (1.0, 1.0, -1):
        raise ValueError("Use untruncated student sampling at temperature one")


class ScoutTrainer(PPOTrainerSync):
    """Keep V1's rollout, reward, old-policy, actor and weight-sync lifecycle intact."""

    def __init__(self, config, teacher):
        validate_scout(config)
        super().__init__(config)
        self.teacher = teacher
        self.teacher_version = 0
        self.scout = config.scout
        self.buffer = OffPolicyReplayBuffer(self.scout.off_policy_buffer_size, self.scout.min_reward, self.scout.seed)

    def _get_n_gpus_for_throughput(self):
        return super()._get_n_gpus_for_throughput() + 1  # Dedicated Ray teacher.

    def _compute_advantage(self, batch, metrics):
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=[
                "uid",
                "prompts",
                "responses",
                "response_mask",
                "rm_scores",
                "old_log_probs",
                "data_source",
                "reward_model",
            ],
        )
        # Only value objects survive V1's kv_clear at the end of this step.
        mask = data["response_mask"]
        padded = data.select("response_mask", "old_log_probs", "rm_scores").to_padded_tensor()
        valid = padded["response_mask"].bool()
        rewards = padded["rm_scores"].masked_fill(~valid, 0).sum(-1)
        rows = [
            Trajectory(tuple(prompt.tolist()), tuple(response.tolist()), score, source, reward_model["ground_truth"])
            for prompt, response, score, source, reward_model in zip(
                data["prompts"].unbind(),
                data["responses"].unbind(),
                rewards.tolist(),
                data.get("data_source").tolist(),
                data.get("reward_model").tolist(),
                strict=True,
            )
        ]
        if not valid.any():
            raise ValueError("SCOUT needs at least one valid response token")
        version, scores = ray.get(self.teacher.score.remote(rows))
        if version != self.teacher_version:
            raise RuntimeError(f"Expected teacher version {self.teacher_version}, got {version}")
        if [len(score) for score in scores] != [len(row.response) for row in rows]:
            raise ValueError("Teacher returned a different number of response tokens")
        old = padded["old_log_probs"]
        teacher = pad_sequence(scores, batch_first=True)
        advantages = opd_advantages(old, teacher, valid, rewards, data.get("uid").tolist(), self.scout)
        metrics["scout/opd_k1"] = (old - teacher)[valid].mean().item()
        metrics["scout/scoring_version"] = version
        for row in rows:
            self.buffer.add(row)
        nested = response_to_nested(advantages, mask)
        fields = TensorDict({"advantages": nested, "returns": nested}, batch_size=len(rows))
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=fields)

    def step(self, metrics, timing_raw):
        # V1 counts student updates from 1. Refresh only after a successful actor update.
        batch = super().step(metrics, timing_raw)
        metrics["scout/buffer_size"] = len(self.buffer)
        metrics["scout/refreshed"] = 0
        if self.global_steps % self.scout.teacher_refresh_interval == 0 and self.buffer:
            rows = self.buffer.sample(self.scout.refresh_batch_size)
            progress = (self.global_steps - 1) / max(1, self.total_training_steps - 1)
            ratio = self.scout.prefix_ratio_start + progress * (
                self.scout.prefix_ratio_end - self.scout.prefix_ratio_start
            )
            with marked_timer("teacher_refresh", timing_raw):
                stats = ray.get(self.teacher.refresh.remote(rows, ratio))
            metrics.update(stats)
            if stats["scout/active_groups"]:
                # Wait for publication before allowing the next OPD step to read the scorer.
                version = ray.get(self.teacher.sync_weights.remote())
                if version != self.teacher_version + 1:
                    raise RuntimeError(f"Unexpected teacher version after sync: {version}")
                self.teacher_version = version
                metrics["scout/refreshed"] = 1
        metrics["scout/teacher_version"] = self.teacher_version
        return batch
