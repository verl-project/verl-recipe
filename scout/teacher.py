# SPDX-License-Identifier: Apache-2.0
"""One Ray actor owns both teacher training and a frozen inference snapshot."""

from copy import deepcopy

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from verl.experimental.reward_loop.reward_score import default_compute_score
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.utils.misc.config import omega_conf_to_dataclass

from .objectives import group_advantages


def response_log_probs(model, prompt, response):
    """Causal alignment: the last prompt logit predicts the first response token."""
    ids = torch.tensor([prompt + response], device=model.device, dtype=torch.long)
    logits = model(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1 : -1]
    targets = ids[0, len(prompt) :]
    return -torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")


class TeacherWorker:
    def __init__(self, config):
        self.config = config.scout
        self.max_response_length = config.data.max_response_length
        self.preset = config.reward.preset
        self.loss_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
        torch.manual_seed(self.config.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.teacher_model)
        # No dropout in either copy, including during the differentiable policy forward.
        self.policy = (
            AutoModelForCausalLM.from_pretrained(self.config.teacher_model, dtype=torch.float32)
            .to(config.trainer.device)
            .eval()
        )
        self.scorer = deepcopy(self.policy).requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=self.config.teacher_lr, weight_decay=0.0, foreach=False
        )
        self.version = 0

    def check_tokenizer(self, student):
        if self.tokenizer.get_vocab() != student.get_vocab() or self.tokenizer.eos_token_id != student.eos_token_id:
            raise ValueError("The teacher and student must share token IDs and EOS")

    @torch.no_grad()
    def score(self, rows):
        return self.version, [response_log_probs(self.scorer, row.prompt, row.response).cpu() for row in rows]

    @torch.no_grad()
    def _continue(self, row, ratio):
        # Keep the student's sampled prefix in the context, outside the optimized tokens.
        split = min(len(row.response) - 1, max(1, int(len(row.response) * ratio)))
        prefix = row.response[:split]
        context = row.prompt + prefix
        ids = torch.tensor([context], device=self.scorer.device)
        eos = self.scorer.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos)
        params = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            max_new_tokens=self.max_response_length - split,
            num_return_sequences=self.config.grpo_group_size,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos,
        )
        output = self.scorer.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=params)
        group = []
        for tokens in output[:, len(context) :].tolist():
            # HF pads finished sequences up to the longest completion. Include the first EOS only.
            end = next((i + 1 for i, token in enumerate(tokens) if token in stops), len(tokens))
            continuation = tuple(tokens[:end])
            result = default_compute_score(
                data_source=row.data_source,
                solution_str=self.tokenizer.decode(prefix + continuation, skip_special_tokens=True),
                ground_truth=row.ground_truth,
                preset=self.preset,
            )
            reward = result["score"] if isinstance(result, dict) else result
            group.append((context, continuation, float(reward)))
        return group

    def refresh(self, rows, ratio):
        """Accumulate a single token-mean GRPO update over freshly verified continuation groups."""
        groups = [self._continue(row, ratio) for row in rows]
        samples = [sample for group in groups for sample in group]
        group_ids = [index for index, group in enumerate(groups) for _ in group]
        rewards = torch.tensor([reward for _, _, reward in samples])
        advantages = group_advantages(rewards, group_ids, torch.ones(len(samples), 1), self.config.advantage_clip)
        active = len({g for g, a in zip(group_ids, advantages, strict=True) if a.item() != 0})
        stats = {
            "scout/active_groups": active,
            "scout/teacher_reward": rewards.mean().item(),
            "scout/prefix_ratio": ratio,
        }
        if not active:
            return stats

        total_tokens = sum(len(response) for _, response, _ in samples)
        self.optimizer.zero_grad(set_to_none=True)
        for (context, response, _), advantage in zip(samples, advantages, strict=True):
            if advantage.item() == 0:
                continue
            old = response_log_probs(self.scorer, context, response)[None, :]
            current = response_log_probs(self.policy, context, response)[None, :]
            loss, _ = compute_policy_loss_vanilla(
                old_log_prob=old,
                log_prob=current,
                advantages=advantage.to(current).expand_as(current),
                response_mask=torch.ones_like(current),
                config=self.loss_config,
            )
            (loss * (len(response) / total_tokens)).backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return stats

    def sync_weights(self):
        self.scorer.load_state_dict(self.policy.state_dict())
        self.version += 1
        return self.version
