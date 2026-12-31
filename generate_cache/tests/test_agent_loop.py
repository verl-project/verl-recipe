"""Exercise the recipe adapter without starting Ray or loading an accelerator."""

import sys
import tempfile
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np


class Batch:
    def __init__(self, validate=False):
        self.meta_info = {"validate": validate, "global_steps": 1}
        self.non_tensor_batch = {}

    def __len__(self):
        return 4


class Manager:
    async def generate_sequences(self, prompts):
        if "cache_slot" not in prompts.non_tensor_batch:
            return prompts
        output = Batch()
        output.non_tensor_batch = dict.fromkeys(("cache_hit", "cache_count", "cache_complete"), [0] * 4)
        return output


class AgentTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        modules = {
            "verl.experimental.agent_loop.agent_loop": SimpleNamespace(
                AgentLoopManager=Manager, AgentLoopOutput=SimpleNamespace
            ),
            "verl.experimental.agent_loop.single_turn_agent_loop": SimpleNamespace(SingleTurnAgentLoop=object),
            "verl.utils.ray_utils": SimpleNamespace(auto_await=lambda fn: fn),
        }
        with patch.dict(sys.modules, modules):
            sys.modules.pop("generate_cache.agent_loop", None)
            self.adapter = import_module("generate_cache.agent_loop")
        self.manager = self.adapter.GenCacheManager()
        self.manager.rollout_config = SimpleNamespace(
            n=2,
            name="vllm",
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            calculate_log_probs=True,
            enable_prefix_caching=False,
        )
        self.manager.config = SimpleNamespace(trainer=SimpleNamespace(gen_cache=SimpleNamespace(use_gen_cache=True)))

    async def test_validation_and_disabled_path(self):
        batch = Batch(validate=True)
        self.assertIs(await self.manager.generate_sequences(batch), batch)
        self.assertFalse(batch.non_tensor_batch)
        self.manager.config.trainer.gen_cache.use_gen_cache = False
        train = Batch()
        self.assertIs(await self.manager.generate_sequences(train), train)
        self.assertFalse(train.non_tensor_batch)

    async def test_slots_before_worker_split(self):
        batch = Batch()
        await self.manager.generate_sequences(batch)
        np.testing.assert_array_equal(batch.non_tensor_batch["cache_slot"], [0, 1, 0, 1])
        self.assertEqual(list(batch.non_tensor_batch["agent_name"]), ["gen_cache"] * 4)

    async def test_full_response_reaches_reward_path(self):
        with tempfile.TemporaryDirectory() as root:
            agent = self.adapter.GenCacheAgent()
            agent.process_multi_modal_info = AsyncMock(return_value={})
            agent.apply_chat_template = AsyncMock(return_value=[1, 2])
            agent.response_length = 4
            config = SimpleNamespace(
                save_path=root, reuse_max_len=4, reuse_factor=0, dry_run=False, max_staleness_steps=0, p_abs_thresh=0.1
            )
            agent.config = SimpleNamespace(
                trainer=SimpleNamespace(gen_cache=config),
                actor_rollout_ref=SimpleNamespace(model=SimpleNamespace(path="model")),
            )
            generate = AsyncMock(
                side_effect=[
                    SimpleNamespace(token_ids=[3, 4], log_probs=[-1.0, -1.0], stop_reason="completed"),
                    SimpleNamespace(
                        extra_fields={
                            "prompt_ids": [[2], [3], [4], [0]],
                            "prompt_logprobs": [[-1.0], [-0.1], [-6.0], [0.0]],
                        }
                    ),
                    SimpleNamespace(token_ids=[5], log_probs=[-0.3], stop_reason="completed"),
                ]
            )
            agent.server_manager = SimpleNamespace(generate=generate)
            messages = [{"role": "user", "content": "hello"}]
            await agent.run({}, raw_prompt=messages, cache_slot=0, cache_step=1)
            result = await agent.run({}, raw_prompt=messages, cache_slot=0, cache_step=2)
            self.assertEqual(generate.await_args.kwargs["prompt_ids"], [1, 2, 3])
            self.assertEqual(result.prompt_ids, [1, 2])
            self.assertEqual(result.response_ids, [3, 5])
            self.assertEqual(result.response_logprobs, [-0.1, -0.3])
            self.assertEqual(result.response_mask, [1, 1])
