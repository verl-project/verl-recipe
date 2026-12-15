# Copyright 2026 Google LLC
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
"""DeepSWE-style TPU recipe hooks: warm GKE sandboxes one training step ahead, and just in time for evaluation.

This module lives in the TPU DeepSWE recipe folder (``verl-recipe/deepswe_tpu/deepswe.py``) and is loaded through
``VERL_USE_EXTERNAL_MODULES`` so core ``verl`` trainer files remain untouched. The decisions about what to warm are
in ``sandbox_lookahead.py``; the sandbox provider only supplies ``prewarm`` and ``unwarm``. When training ends, also
when it fails, everything the run created in the sandbox namespace is deleted (see ``_cleanup_run_sandboxes``).
"""

from __future__ import annotations

import logging
import math
import os
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict
from uni_agent.sandbox.gke import GKEAgentSandbox
from uni_agent.tasks import TaskConfigResolver

from verl.trainer.ppo.core_algos import ADV_ESTIMATOR_REGISTRY, register_adv_est
from verl.trainer.ppo.v1.streaming_dataloader import DataLoaderExhausted, StreamingDataloaderAsync
from verl.trainer.ppo.v1.trainer_base import TRAINER_REGISTRY, PPOTrainer
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.tensor import tensordict_utils as tu

from .sandbox_lookahead import LookaheadBatches, PoolKey, WarmPools, sandbox_requests

logger = logging.getLogger(__name__)

_EVAL_BATCH = "eval"


def _cleanup_run_sandboxes() -> None:
    """Delete everything this run (``SANDBOX_RUN_ID``) created in the sandbox namespace. Never raises.

    Sandboxes and warm pools are otherwise deleted only by the processes that created them, and only when those
    exit cleanly; a rollout worker that dies, or a failed run, leaves its pods running. The run ID scopes the
    deletion, so other runs in the namespace are not touched. ``SANDBOX_RUN_CLEANUP=0`` keeps the sandboxes.
    """
    if os.getenv("SANDBOX_RUN_CLEANUP", "1").strip().lower() in ("0", "false", "no"):
        return
    run_id = os.getenv("SANDBOX_RUN_ID")
    if not run_id:
        logger.warning("SANDBOX_RUN_ID is not set, so this run's sandboxes cannot be told apart; not cleaning up")
        return
    try:
        counts = GKEAgentSandbox.cleanup_run()
    except Exception:
        logger.warning(
            "Sandbox cleanup for run %s failed; remove what is left with "
            "`python -m agent_sandbox_rl.reaper --in-cluster --namespace <namespace> --run-id %s`",
            run_id,
            run_id,
            exc_info=True,
        )
    else:
        # WARNING so it shows with verl's default log level: this is the record of what the run left behind.
        logger.warning("Sandbox cleanup for run %s deleted: %s", run_id, counts)


class _DeepSWESandboxLookaheadMixin:
    """Mixin adding sandbox warming to ``PPOTrainer``: one training batch ahead, and just in time for evaluation.

    Evaluation sandboxes are not kept warm for the whole run. They start warming in the background once the rollouts
    of a step that ends in validation are sampled (so they warm during that step's update and weight sync), validation
    waits for them, and they are released as soon as validation ends.
    """

    _sandbox_lookahead_initialized: bool = False
    _warm_pools: WarmPools | None = None
    _lookahead_batches: LookaheadBatches | None = None
    _task_config_resolver: TaskConfigResolver | None = None
    _eval_sandbox_requests: dict[PoolKey, int] | None = None
    _eval_sandboxes_warming: bool = False

    def _resolve_task_config_path(self: PPOTrainer) -> str | None:
        try:
            custom = self.config.actor_rollout_ref.rollout.get("custom", {}) or {}
            af = custom.get("agent_framework", {}) or {}
            runners = af.get("agent_runners", {}) or {}
            task_runner = runners.get("task", {}) or {}
            runner_kwargs = task_runner.get("runner_kwargs", {}) or {}
            path = runner_kwargs.get("task_config_path")
            return str(path) if path else None
        except Exception:
            return None

    def _train_sandbox_requests(self: PPOTrainer, batch: Any) -> dict[PoolKey, int]:
        rollout_n = int(self.config.actor_rollout_ref.rollout.get("n", 8) or 8)
        return sandbox_requests(batch, self._task_config_resolver, per_sample=rollout_n)

    def _init_sandbox_lookahead(self: PPOTrainer) -> None:
        if getattr(self, "_sandbox_lookahead_initialized", False):
            return
        self._sandbox_lookahead_initialized = True

        if os.getenv("VERL_SANDBOX_LOOKAHEAD", "1").strip().lower() in ("0", "false", "no"):
            return
        if not callable(getattr(super(), "_next_train_batch", None)):
            # verl#8978-era main fetches training batches in the StreamingDataloader actor, so the trainer has no
            # ``_next_train_batch`` to wrap; use ``DeepSWEStreamingDataloaderAsync`` via
            # ``trainer.v1.sampler.custom_sampler`` instead.
            logger.warning(
                "VERL_SANDBOX_LOOKAHEAD: this verl's trainer has no _next_train_batch (batches come from the "
                "StreamingDataloader actor); trainer-side lookahead is disabled (set "
                "VERL_SANDBOX_LOOKAHEAD_CUSTOM_SAMPLER=1 or trainer.v1.sampler.custom_sampler to enable "
                "dataloader-side lookahead)."
            )
            return

        path = self._resolve_task_config_path()
        self._task_config_resolver = TaskConfigResolver.from_file(path) if path else TaskConfigResolver()
        eval_replicas = int(
            os.getenv(
                "SANDBOX_EVAL_REPLICAS",
                str(self.config.actor_rollout_ref.rollout.val_kwargs.get("n", 1) or 1),
            )
        )
        self._eval_sandbox_requests = (
            sandbox_requests(self.val_dataset, self._task_config_resolver, per_sample=eval_replicas) or None
        )
        self._warm_pools = WarmPools(GKEAgentSandbox.prewarm, GKEAgentSandbox.unwarm)
        self._lookahead_batches = LookaheadBatches(
            self._raw_next_train_batch, self._train_sandbox_requests, self._warm_pools
        )

    def _prime_sandbox_lookahead(self: PPOTrainer) -> None:
        self._init_sandbox_lookahead()
        if self._lookahead_batches is not None:
            self._lookahead_batches.prime()

    def _step_ends_in_validation(self: PPOTrainer) -> bool:
        """Mirror ``PPOTrainer._fit``: validation follows the last step and every ``test_freq``-th step."""
        test_freq = int(self.config.trainer.get("test_freq", 0) or 0)
        if test_freq <= 0:
            return False
        return self.global_steps >= self.total_training_steps or self.global_steps % test_freq == 0

    def _start_eval_sandboxes(self: PPOTrainer) -> None:
        if self._warm_pools is None or not self._eval_sandbox_requests or self._eval_sandboxes_warming:
            return
        self._eval_sandboxes_warming = True
        logger.info(
            "Pre-warming %d evaluation sandbox images for validation at step %d",
            len(self._eval_sandbox_requests),
            self.global_steps,
        )
        self._warm_pools.start(_EVAL_BATCH, self._eval_sandbox_requests)

    def _wait_eval_sandboxes_ready(self: PPOTrainer) -> None:
        """Block until the evaluation sandboxes are Ready, warming them now if no prefetch was started."""
        self._init_sandbox_lookahead()
        self._start_eval_sandboxes()
        if self._eval_sandboxes_warming:
            self._warm_pools.wait(_EVAL_BATCH)

    def _release_eval_sandboxes(self: PPOTrainer) -> None:
        """Let the evaluation warm pools be deleted now that validation has ended."""
        if getattr(self, "_eval_sandboxes_warming", False):
            self._eval_sandboxes_warming = False
            self._warm_pools.finish(_EVAL_BATCH)

    def _finish_sampled_sandbox_batch(self: PPOTrainer) -> None:
        if self._lookahead_batches is not None and self.local_trigger_step == self.parameter_sync_step - 1:
            self._lookahead_batches.finish_oldest()
            if self._step_ends_in_validation():
                self._start_eval_sandboxes()

    def _close_sandbox_lookahead(self: PPOTrainer) -> None:
        self._eval_sandboxes_warming = False
        self._lookahead_batches = None
        pools, self._warm_pools = getattr(self, "_warm_pools", None), None
        if pools is not None:
            pools.close()

    def fit(self: PPOTrainer, *args: Any, **kwargs: Any) -> Any:
        """Train, then delete every sandbox of the run, also when training raises.

        ``PPOTrainer`` calls ``on_train_end`` only after a successful loop, so the cleanup cannot live there alone.
        Forwards ``*args, **kwargs`` so both pre-``verl#8978`` (``fit(agent_loop_manager)``) and ``verl#8978+``
        (``fit(streaming_dataloader=...)``) signatures work cleanly.
        """
        try:
            return super().fit(*args, **kwargs)  # type: ignore[misc]
        finally:
            try:
                self._close_sandbox_lookahead()
            finally:
                _cleanup_run_sandboxes()

    def _raw_next_train_batch(self: PPOTrainer, num_prompts: int | None = None) -> TensorDict:
        return super()._next_train_batch(num_prompts)  # type: ignore[misc]

    def _next_train_batch(self: PPOTrainer, num_prompts: int | None = None) -> TensorDict:
        train_batch_size = self.config.data.train_batch_size
        if num_prompts is None:
            num_prompts = train_batch_size
        lookahead = getattr(self, "_lookahead_batches", None)
        if lookahead is not None and num_prompts == train_batch_size:
            batch = lookahead.next_batch()
        else:
            batch = self._raw_next_train_batch(num_prompts)
            if lookahead is not None:
                # A batch of another size bypasses the lookahead, such as the async trainer's warm-up batches, which
                # arrive as one batch several steps long. Warm it now; it is released like any other batch.
                lookahead.warm_now(batch, num_prompts / train_batch_size)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        return batch


# If core verl already handles post-sample batch refill (either via an env-var hook
# ``_should_refill_after_sample`` or via the config-driven ``_refill_after_sample`` from
# verl-project/verl#8661 when enabled), defer to it so we never submit two batches per step.
_CORE_HAS_ENV_REFILL_AFTER_SAMPLE = hasattr(PPOTrainerSeparateAsync, "_should_refill_after_sample")


class DeepSWESeparateAsyncPPOTrainer(_DeepSWESandboxLookaheadMixin, PPOTrainerSeparateAsync):
    """Separate-async PPO trainer with one-step-ahead GKE sandbox warming for DeepSWE."""

    def _should_refill_after_sample(self) -> bool:
        num_warmup = self.config.trainer.v1.separate_async.get("num_warmup_batches", 0) or 0
        return (
            num_warmup > 0
            and not self.hybrid_rollout_config.enable_switch
            and os.getenv("VERL_REFILL_AFTER_SAMPLE", "0").strip().lower() in ("1", "true", "yes")
        )

    def _recipe_refills(self) -> bool:
        if _CORE_HAS_ENV_REFILL_AFTER_SAMPLE or bool(getattr(self, "_refill_after_sample", False)):
            return False
        return self._should_refill_after_sample()

    def on_train_begin(self) -> None:
        self._prime_sandbox_lookahead()
        super().on_train_begin()

    def on_train_end(self) -> None:
        try:
            super().on_train_end()
        finally:
            self._close_sandbox_lookahead()

    def on_validate_begin(self) -> None:
        self._wait_eval_sandboxes_ready()
        super().on_validate_begin()

    def on_validate_end(self) -> None:
        try:
            super().on_validate_end()
        finally:
            self._release_eval_sandboxes()

    def on_sample_end(self) -> None:
        self._finish_sampled_sandbox_batch()
        super().on_sample_end()
        if (
            self._recipe_refills()
            and self.local_trigger_step == self.parameter_sync_step - 1
            and self.global_steps < self.total_training_steps
        ):
            self._add_batch_to_generate()

    def prepare_step(self) -> dict:
        if self._recipe_refills():
            return self._wait_for_sampleable_and_switch()
        return super().prepare_step()


class DeepSWESyncPPOTrainer(_DeepSWESandboxLookaheadMixin, PPOTrainerSync):
    """Synchronous PPO trainer with one-step-ahead GKE sandbox warming for DeepSWE."""

    def on_train_begin(self) -> None:
        self._prime_sandbox_lookahead()
        super().on_train_begin()

    def on_train_end(self) -> None:
        try:
            super().on_train_end()
        finally:
            self._close_sandbox_lookahead()

    def on_validate_begin(self) -> None:
        self._wait_eval_sandboxes_ready()
        super().on_validate_begin()

    def on_validate_end(self) -> None:
        try:
            super().on_validate_end()
        finally:
            self._release_eval_sandboxes()

    def on_sample_end(self) -> None:
        self._finish_sampled_sandbox_batch()
        super().on_sample_end()


_LOO_VAR_NOISE_FLOOR = 1e-5
_MIN_VALID_TRAJECTORIES_FOR_ADVANTAGE = 2


@register_adv_est("grpo_loo")
@register_adv_est("grpo-loo")
def compute_grpo_loo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    config: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-relative outcome advantage with leave-one-out baseline and LOO std scale."""
    del config, kwargs
    scores = token_level_rewards.sum(dim=-1)
    advantages_1d = torch.zeros_like(scores, dtype=torch.float32)

    id2indices: dict[Any, list[int]] = defaultdict(list)
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2indices[index[i]].append(i)

        for row_indices in id2indices.values():
            group_size = len(row_indices)
            if group_size < _MIN_VALID_TRAJECTORIES_FOR_ADVANTAGE:
                continue
            group_scores = scores[row_indices].float()
            group_mean = group_scores.mean()
            centered = group_scores - group_mean
            loo_centered = centered * (group_size / (group_size - 1))
            sum_sq = (centered * centered).sum()
            if group_size > 2 and sum_sq > 0:
                loo_var = (sum_sq - (centered * centered) * (group_size / (group_size - 1))) / (group_size - 2)
                group_adv = torch.where(
                    loo_var > _LOO_VAR_NOISE_FLOOR * sum_sq,
                    loo_centered / (torch.sqrt(loo_var.clamp_min(0.0)) + epsilon),
                    torch.zeros_like(loo_centered),
                )
            else:
                group_adv = loo_centered
            advantages_1d[row_indices] = group_adv

    advantages = advantages_1d.to(dtype=token_level_rewards.dtype).unsqueeze(-1) * response_mask
    return advantages, advantages


class DeepSWEStreamingDataloaderAsync(StreamingDataloaderAsync):
    """Async ``StreamingDataloader`` subclass with GKE sandbox lookahead for ``verl#8978``+ main.

    Enabled via ``VERL_SANDBOX_LOOKAHEAD_CUSTOM_SAMPLER=1`` (``trainer.v1.sampler.custom_sampler.{path,name}``).
    On ``verl#8978``+, trainer-side lookahead is disabled unless this custom sampler is selected.

    To keep the Ray actor's asyncio coordinator loop non-blocking and WarmPools bounded under stale/DAPO drops,
    this adapter always runs non-blocking prewarming (``nonblock=True``, ``wait_on_prime=False``) and defaults
    the high-water eviction fuse to ``in_flight_batches + 2`` when ``VERL_SANDBOX_MAX_HANDED_OUT`` is unset.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._sandbox_lookahead_initialized: bool = False
        self._warm_pools: WarmPools | None = None
        self._lookahead_batches: LookaheadBatches | None = None
        self._task_config_resolver: TaskConfigResolver | None = None
        self._partial_batch: TensorDict | None = None
        self._partial_offset: int = 0
        super().__init__(*args, **kwargs)

    def _resolve_task_config_path(self) -> str | None:
        try:
            custom = self.config.actor_rollout_ref.rollout.get("custom", {}) or {}
            af = custom.get("agent_framework", {}) or {}
            runners = af.get("agent_runners", {}) or {}
            task_runner = runners.get("task", {}) or {}
            runner_kwargs = task_runner.get("runner_kwargs", {}) or {}
            path = runner_kwargs.get("task_config_path")
            return str(path) if path else None
        except Exception:
            return None

    def _train_sandbox_requests(self, batch: Any) -> dict[PoolKey, int]:
        rollout_n = getattr(self, "default_rollout_n", None)
        if rollout_n is None:
            rollout_n = self.config.actor_rollout_ref.rollout.get("n", 8)
        return sandbox_requests(batch, self._task_config_resolver, per_sample=int(rollout_n or 8))

    def _default_max_handed_out(self) -> int:
        """Compute a bounded default high-water cap so stale/DAPO drops cannot leak WarmPools."""
        in_flight: float | None = None
        max_groups = getattr(self, "max_outstanding_groups", None)
        if isinstance(max_groups, (int, float)) and max_groups > 0:
            try:
                train_bs = int(self.config.data.train_batch_size)
            except Exception:
                train_bs = 0
            if train_bs > 0:
                in_flight = math.ceil(max_groups / train_bs)
        if in_flight is None:
            for attr in ("max_outstanding_batches", "watermark_batches"):
                val = getattr(self, attr, None)
                if isinstance(val, (int, float)) and val > 0:
                    in_flight = val
                    break
        if in_flight is None:
            try:
                sa = self.config.trainer.v1.separate_async
                for key in ("max_outstanding_batches", "watermark_batches", "num_warmup_batches"):
                    val = sa.get(key)
                    if isinstance(val, (int, float)) and val > 0:
                        in_flight = val
                        break
            except Exception:
                in_flight = None
        return max(2, math.ceil(in_flight if in_flight is not None else 4) + 2)

    def _reset_sandbox_lookahead(self) -> None:
        """Close any live lookahead pools and drop buffered prompts (e.g. before checkpoint reload or shutdown)."""
        self._sandbox_lookahead_initialized = False
        self._lookahead_batches = None
        self._partial_batch = None
        self._partial_offset = 0
        pools, self._warm_pools = getattr(self, "_warm_pools", None), None
        if pools is not None:
            pools.close()

    def _init_sandbox_lookahead(self) -> None:
        if getattr(self, "_sandbox_lookahead_initialized", False):
            return
        self._sandbox_lookahead_initialized = True
        if os.getenv("VERL_SANDBOX_LOOKAHEAD", "1").strip().lower() in ("0", "false", "no"):
            return
        raw_nonblock = os.getenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "").strip().lower()
        if raw_nonblock in ("0", "false", "no"):
            logger.warning(
                "DeepSWEStreamingDataloaderAsync forces non-blocking sandbox prewarm (nonblock=True, "
                "wait_on_prime=False) even with VERL_SANDBOX_LOOKAHEAD_NONBLOCK=%s so the actor's asyncio "
                "event loop is never blocked.",
                raw_nonblock,
            )
        path = self._resolve_task_config_path()
        self._task_config_resolver = TaskConfigResolver.from_file(path) if path else TaskConfigResolver()
        self._warm_pools = WarmPools(GKEAgentSandbox.prewarm, GKEAgentSandbox.unwarm, nonblock=True)
        self._lookahead_batches = LookaheadBatches(
            self._raw_next_train_batch,
            self._train_sandbox_requests,
            self._warm_pools,
            wait_on_prime=False,
            default_max_handed_out=self._default_max_handed_out(),
            exhausted_exceptions=(DataLoaderExhausted, StopIteration),
        )

    def load_checkpoint(self, local_global_step_folder: str | None, global_steps: int) -> dict:
        """Reset lookahead state before restoring dataloader position.

        Note: prompts already prefetched into lookahead ahead of the saved checkpoint step are dropped (not
        duplicated) on resume.
        """
        # ``super().load_checkpoint()`` resets ``train_dataloader_it = None`` (or restores it), so clear any
        # prefetched batches beforehand; lookahead initializes lazily on the first ``_next_train_batch()``.
        self._reset_sandbox_lookahead()
        return super().load_checkpoint(local_global_step_folder, global_steps)

    def _raw_next_train_batch(self, num_prompts: int | None = None) -> TensorDict:
        if num_prompts is None:
            num_prompts = int(self.config.data.train_batch_size)
        return super()._next_train_batch(num_prompts)

    def _next_train_batch(self, num_prompts: int) -> TensorDict:
        self._init_sandbox_lookahead()
        lookahead = self._lookahead_batches
        if lookahead is None:
            return super()._next_train_batch(num_prompts)

        # Drain every request (multi-batch warmup, full batch, or trickle 1..N watermark refill) sequentially
        # through LookaheadBatches via a FIFO partial-batch buffer. This preserves strict prompt order, keeps
        # steady-state trickle refills prewarmed, and records 1 handed-out entry per full train_batch_size.
        parts: list[TensorDict] = []
        remaining = num_prompts
        while remaining > 0:
            if self._partial_batch is None or self._partial_offset >= len(self._partial_batch):
                try:
                    self._partial_batch = lookahead.next_batch()
                    self._partial_offset = 0
                except (DataLoaderExhausted, StopIteration):
                    if not parts:
                        raise
                    break

            avail = len(self._partial_batch) - self._partial_offset
            take = min(remaining, avail)
            if self._partial_offset == 0 and take == len(self._partial_batch):
                parts.append(self._partial_batch)
                self._partial_batch = None
                self._partial_offset = 0
            else:
                parts.append(self._partial_batch[self._partial_offset : self._partial_offset + take])
                self._partial_offset += take
                if self._partial_offset >= len(self._partial_batch):
                    self._partial_batch = None
                    self._partial_offset = 0
            remaining -= take

        batch = parts[0] if len(parts) == 1 else tu.concat_tensordict(parts)
        # Stamp the dispatch step on prefetched batches so off-policy age is measured from dispatch, not prefetch.
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        return batch

    def materialize_sampleable(
        self, global_steps: int, partition_id: str, sampleable_keys: set[str], batch_size: int
    ) -> Any:
        batch = super().materialize_sampleable(global_steps, partition_id, sampleable_keys, batch_size)
        if partition_id == "train" and self._lookahead_batches is not None:
            self._lookahead_batches.finish_oldest()
        return batch

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            self._reset_sandbox_lookahead()


def register_deepswe_trainers() -> None:
    """Register DeepSWE lookahead trainers in ``TRAINER_REGISTRY`` and ``grpo_loo`` in ``ADV_ESTIMATOR_REGISTRY``."""
    TRAINER_REGISTRY["separate_async"] = DeepSWESeparateAsyncPPOTrainer
    TRAINER_REGISTRY["sync"] = DeepSWESyncPPOTrainer
    ADV_ESTIMATOR_REGISTRY["grpo_loo"] = compute_grpo_loo_outcome_advantage
    ADV_ESTIMATOR_REGISTRY["grpo-loo"] = compute_grpo_loo_outcome_advantage


register_deepswe_trainers()
