"""Single-turn GRPO integration with the public veRL 0.8.0 agent interfaces."""

import logging
from time import perf_counter

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopManager, AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.ray_utils import auto_await

from .generation_reuse import cache_path, rollout

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class GenCacheManager(AgentLoopManager):
    """Attach stable rollout slots before veRL splits the batch across workers."""

    @auto_await
    async def generate_sequences(self, prompts):
        if prompts.meta_info.get("validate", False) or not self.config.trainer.gen_cache.use_gen_cache:
            return await super().generate_sequences(prompts)

        cfg = self.rollout_config
        if cfg.name != "vllm" or (cfg.temperature, cfg.top_p, cfg.top_k) != (1.0, 1.0, -1):
            raise ValueError("GenCache requires unfiltered vLLM sampling at temperature 1")
        if not cfg.calculate_log_probs or cfg.enable_prefix_caching:
            raise ValueError("Enable rollout log probabilities and disable vLLM prefix caching")
        n = cfg.n
        if len(prompts) % n or "__do_sample__" in prompts.non_tensor_batch:
            raise ValueError("GenCache expects interleaved GRPO samples")
        rows = prompts.non_tensor_batch
        if "agent_name" in rows and any(name != "single_turn_agent" for name in rows["agent_name"]):
            raise ValueError("GenCache supports single-turn text samples only")
        rows["agent_name"] = np.full(len(prompts), "gen_cache", dtype=object)
        rows["cache_slot"] = np.arange(len(prompts)) % n
        rows["cache_step"] = np.full(len(prompts), prompts.meta_info["global_steps"])
        output = await super().generate_sequences(prompts)
        stats = output.non_tensor_batch
        logger.info(
            "GenCache step=%d hit_ratio=%.4f avg_cut_idx=%.2f skip_ratio=%.4f",
            prompts.meta_info["global_steps"],
            np.mean(stats.pop("cache_hit")),
            np.mean(stats.pop("cache_count")),
            np.mean(stats.pop("cache_complete")),
        )
        return output


class GenCacheAgent(SingleTurnAgentLoop):
    """Reconstruct the full response before veRL pads it or calculates rewards."""

    async def run(self, sampling_params, **kwargs):
        messages = list(kwargs["raw_prompt"])
        media = await self.process_multi_modal_info(messages)
        if any(media.get(key) is not None for key in ("images", "videos", "audios")):
            raise ValueError("GenCache supports text-only prompts")
        prompt = await self.apply_chat_template(messages)
        config = self.config.trainer.gen_cache
        path = cache_path(config.save_path, self.config.actor_rollout_ref.model.path, prompt, int(kwargs["cache_slot"]))
        start = perf_counter()
        result, hit, count, complete = await rollout(
            self.server_manager.generate,
            prompt,
            sampling_params,
            self.response_length,
            path,
            int(kwargs["cache_step"]),
            config,
        )
        return AgentLoopOutput(
            prompt_ids=prompt,
            response_ids=result.tokens,
            response_mask=[1] * len(result.tokens),
            response_logprobs=result.logps,
            num_turns=2,
            multi_modal_data=media,
            metrics={"generate_sequences": perf_counter() - start},
            extra_fields={
                "turn_scores": [],
                "tool_rewards": [],
                "cache_hit": hit,
                "cache_count": count,
                "cache_complete": complete,
            },
        )
