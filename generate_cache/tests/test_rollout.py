import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from generate_cache.generation_reuse import Response, cache_path, load_response, rollout, save_response


def answer(tokens):
    return SimpleNamespace(token_ids=tokens, log_probs=[-0.5] * len(tokens), stop_reason="completed")


def probe(tokens, scores):
    # A two-token prompt followed by the candidate. Last row is veRL's dummy.
    return SimpleNamespace(
        extra_fields={
            "prompt_ids": [[2]] + [[token] for token in tokens] + [[0]],
            "prompt_logprobs": [[-10.0]] + [[score] for score in scores] + [[0.0]],
        }
    )


class RolloutTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = cache_path(root.name, "model", [1, 2], 0)
        self.config = SimpleNamespace(
            reuse_factor=0, reuse_max_len=4, dry_run=False, max_staleness_steps=0, staleness_beta=0, p_abs_thresh=0.1
        )
        self.params = {"temperature": 1.0}
        self.generate = AsyncMock()
        self.old = Response([3, 4, 5], [-1.0] * 3, 1)
        save_response(self.path, self.old)

    async def run_step(self, step=2):
        return await rollout(self.generate, [1, 2], self.params, 4, self.path, step, self.config)

    async def test_cold_then_full(self):
        self.path.unlink()
        self.generate.side_effect = [answer([3, 4]), probe([3, 4], [-0.3, -0.4])]
        result, hit, count, complete = await self.run_step(1)
        self.assertEqual((result.tokens, hit, count, complete), ([3, 4], False, 0, False))
        result, hit, count, complete = await self.run_step()
        self.assertEqual((result.logps, hit, count, complete), ([-0.3, -0.4], True, 2, True))
        self.assertEqual(self.generate.await_count, 2)
        self.assertEqual(self.generate.await_args.kwargs["sampling_params"]["max_tokens"], 1)

    async def test_partial_continuation(self):
        self.generate.side_effect = [probe([3, 4, 5], [-0.2, -5, -1]), answer([7, 8])]
        result, hit, count, complete = await self.run_step()
        self.assertEqual((hit, count, complete), (True, 1, False))
        call = self.generate.await_args.kwargs
        self.assertEqual(call["prompt_ids"], [1, 2, 3])
        self.assertEqual(call["sampling_params"]["max_tokens"], 3)
        self.assertEqual(result, Response([3, 7, 8], [-0.2, -0.5, -0.5], 2))
        self.assertEqual(load_response(self.path), result)
        self.assertEqual(self.params, {"temperature": 1.0})

    async def test_zero_prefix(self):
        self.generate.side_effect = [probe([3, 4, 5], [-5, -1, -1]), answer([9])]
        result, _, count, _ = await self.run_step()
        self.assertEqual((result.tokens, count), ([9], 0))
        self.assertEqual(self.generate.await_args.kwargs["prompt_ids"], [1, 2])

    async def test_scoring_cap(self):
        self.config.reuse_max_len = 1
        self.generate.side_effect = [probe([3], [-1]), answer([9])]
        result, _, _, complete = await self.run_step()
        self.assertFalse(complete)
        self.assertEqual(result.tokens, [3, 9])
        self.assertEqual(self.generate.await_args_list[0].kwargs["prompt_ids"], [1, 2, 3])

    async def test_alignment_failure_preserves_cache(self):
        self.generate.return_value = probe([3, 8, 5], [-1] * 3)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            await self.run_step()
        self.assertEqual(load_response(self.path), self.old)

    async def test_dry_run(self):
        self.config.dry_run = True
        self.generate.return_value = answer([9])
        _, hit, count, _ = await self.run_step()
        self.assertEqual((hit, count), (True, 0))
        self.generate.assert_awaited_once()

    async def test_same_step(self):
        self.generate.return_value = answer([9])
        _, hit, _, _ = await self.run_step(1)
        self.assertFalse(hit)
        self.generate.assert_awaited_once()
