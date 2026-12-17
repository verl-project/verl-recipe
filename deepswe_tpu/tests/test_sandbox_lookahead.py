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
"""Unit tests for non-blocking, configurable-depth sandbox lookahead in deepswe_tpu."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

# Keep the unit test self-contained even in environments without uni-agent installed.
if "uni_agent" not in sys.modules and importlib.util.find_spec("uni_agent") is None:
    uni_agent_mod = types.ModuleType("uni_agent")
    sandbox_mod = types.ModuleType("uni_agent.sandbox")
    sandbox_base_mod = types.ModuleType("uni_agent.sandbox.base")
    tasks_mod = types.ModuleType("uni_agent.tasks")
    sandbox_base_mod.SandboxConfig = object
    tasks_mod.TaskConfigResolver = object
    sys.modules["uni_agent"] = uni_agent_mod
    sys.modules["uni_agent.sandbox"] = sandbox_mod
    sys.modules["uni_agent.sandbox.base"] = sandbox_base_mod
    sys.modules["uni_agent.tasks"] = tasks_mod

from deepswe_tpu.sandbox_lookahead import LookaheadBatches, WarmPools


def _make_pools(
    *, nonblock: bool | None = None
) -> tuple[WarmPools, list[tuple[dict[str, int], bool]], list[list[str]]]:
    prewarms: list[tuple[dict[str, int], bool]] = []
    unwarms: list[list[str]] = []

    def prewarm(images: dict[str, int], *, wait: bool = True, timeout: float | None = None, **kwargs: object) -> dict:
        del timeout, kwargs
        prewarms.append((dict(images), wait))
        return {img: True for img in images} if wait else {}

    def unwarm(images: list[str], **kwargs: object) -> None:
        del kwargs
        unwarms.append(sorted(images))

    return WarmPools(prewarm, unwarm, nonblock=nonblock), prewarms, unwarms


def test_warm_pools_nonblock_and_blocking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    pools, prewarms, unwarms = _make_pools()
    try:
        pools.start("b1", {("img1", "{}"): 2})
        pools.wait("b1")
        assert prewarms == [({"img1": 2}, False)]
        assert pools.stats() == (1, 1)

        monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "")
        pools.start("b2", {("img2", "{}"): 3})
        pools.wait("b2")
        assert prewarms[-1] == ({"img2": 3}, True)
    finally:
        pools.close()
    assert sorted(img for group in unwarms for img in group) == ["img1", "img2"]


def test_lookahead_depth_and_prompt_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "3")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "6")
    pools, _, _ = _make_pools()
    fetched = iter(range(1, 20))

    def fetch() -> int:
        return next(fetched)

    def reqs(batch: int) -> dict[tuple[str, str], int]:
        return {(f"img-{batch}", "{}"): 1}

    la = LookaheadBatches(fetch, reqs, pools)
    try:
        la.prime()
        assert [b for _, b in la._ahead_queue] == [1]

        # Warmup batch (e.g. 2 steps) fetched outside lookahead preserves prompt order, then fills ahead to depth=3.
        la.warm_now(0, 2.0)
        assert [b for _, b in la._ahead_queue] == [1, 2, 3]
        assert la.next_batch() == 1
        assert [b for _, b in la._ahead_queue] == [2, 3, 4]
        assert la.next_batch() == 2
        assert [b for _, b in la._ahead_queue] == [3, 4, 5]
    finally:
        pools.close()


def test_fractional_step_accounting_prevents_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "1")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "10")
    pools, _, _ = _make_pools()
    counter = iter(range(100))
    la = LookaheadBatches(lambda: next(counter), lambda b: {(f"img-{b}", "{}"): 1}, pools)
    try:
        # Four quarter-step refills equal 1.0 total training step: one finish_oldest() drains all four by default.
        for i in range(4):
            la.warm_now(10 + i, 0.25)
        assert len(la._handed_out) == 4
        la.finish_oldest()
        assert len(la._handed_out) == 0

        # A 2.5-step warmup followed by a 0.5-step refill drains across exactly 3 training steps.
        la.warm_now(20, 2.5)
        la.warm_now(21, 0.5)
        la.finish_oldest()
        assert len(la._handed_out) == 2 and pytest.approx(la._handed_out[0][1]) == 1.5
        la.finish_oldest()
        assert len(la._handed_out) == 2 and pytest.approx(la._handed_out[0][1]) == 0.5
        la.finish_oldest()
        assert len(la._handed_out) == 0
    finally:
        pools.close()


def test_high_water_fuse_evicts_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "1")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "3")
    pools, _, _ = _make_pools()
    counter = iter(range(100))
    la = LookaheadBatches(lambda: next(counter), lambda b: {(f"img-{b}", "{}"): 1}, pools)
    try:
        for _ in range(5):
            la.next_batch()
        assert len(la._handed_out) == 3
        assert la._fuse_evictions == 2
    finally:
        pools.close()


@pytest.mark.parametrize("mode", ["unset", "empty"])
def test_empty_and_unset_env_vars_match_stock_upstream_defaults(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    # Both unset and empty strings (as pinned by run_qwen3_5_397b_deepswe.sh) keep stock lookahead defaults:
    # blocking wait=True, depth=1, fuse disabled (max_handed_out=0), and identical integer-step accounting,
    # while fractional refills drain cleanly by default without leaking.
    for var in (
        "VERL_SANDBOX_LOOKAHEAD_NONBLOCK",
        "VERL_SANDBOX_LOOKAHEAD_DEPTH",
        "VERL_SANDBOX_MAX_HANDED_OUT",
    ):
        if mode == "unset":
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, "")

    pools, prewarms, _ = _make_pools()
    counter = iter(range(100))
    la = LookaheadBatches(lambda: next(counter), lambda b: {(f"img-{b}", "{}"): 1}, pools)
    try:
        assert la._depth == 1
        assert la._max_handed_out() == 0
        la.prime()
        assert prewarms == [({"img-0": 1}, True)]

        # Fuse disabled: handing out 5 batches evicts nothing.
        for _ in range(5):
            la.next_batch()
        assert len(la._handed_out) == 5
        assert la._fuse_evictions == 0

        # Integer-step batches match stock 1-step-per-finish_oldest behavior (2-step warmup + 1-step batch).
        la._handed_out.clear()
        la.warm_now(40, 2.0)
        la.warm_now(41, 1.0)
        la.finish_oldest()
        assert len(la._handed_out) == 2 and pytest.approx(la._handed_out[0][1]) == 1.0
        la.finish_oldest()
        assert len(la._handed_out) == 1 and pytest.approx(la._handed_out[0][1]) == 1.0
        la.finish_oldest()
        assert len(la._handed_out) == 0

        # Fractional-step bugfix is active by default: four 0.25-step refills drain in one finish_oldest().
        for i in range(4):
            la.warm_now(50 + i, 0.25)
        assert len(la._handed_out) == 4
        la.finish_oldest()
        assert len(la._handed_out) == 0
    finally:
        pools.close()


def test_nonblock_override_and_wait_on_prime_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "0")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "2")
    pools, prewarms, _ = _make_pools(nonblock=True)
    wait_calls: list[str] = []
    orig_wait = pools.wait

    def spy_wait(batch_id: str) -> None:
        wait_calls.append(batch_id)
        orig_wait(batch_id)

    monkeypatch.setattr(pools, "wait", spy_wait)
    counter = iter(range(10))
    la = LookaheadBatches(
        lambda: next(counter),
        lambda b: {(f"img-{b}", "{}"): 1},
        pools,
        wait_on_prime=False,
    )
    try:
        assert la.next_batch() == 0
        assert wait_calls == []
        # Wait directly via orig_wait to observe worker thread completion, then confirm wait=False was used.
        orig_wait("train_1")
        assert prewarms and all(w is False for _, w in prewarms)
    finally:
        pools.close()


def test_default_max_handed_out_bounds_drop_drift_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERL_SANDBOX_MAX_HANDED_OUT", raising=False)
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "2")
    pools, _, _ = _make_pools(nonblock=True)
    counter = iter(range(200))
    la = LookaheadBatches(
        lambda: next(counter),
        lambda b: {(f"img-{b}", "{}"): 1},
        pools,
        wait_on_prime=False,
        default_max_handed_out=6,
    )
    try:
        # Simulate 30 steps where stale/DAPO drops cause extra dispatches (1.25 batches handed out per step).
        for step in range(30):
            la.next_batch()
            if step % 4 == 0:
                la.next_batch()
            la.finish_oldest()
            assert len(la._handed_out) <= 6
        assert la._fuse_evictions > 0
    finally:
        pools.close()


def test_finite_dataloader_exhaustion_during_fill_ahead_preserves_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "3")
    pools, _, _ = _make_pools(nonblock=True)
    finite = iter([10, 20])
    la = LookaheadBatches(
        lambda: next(finite),
        lambda b: {(f"img-{b}", "{}"): 1},
        pools,
        wait_on_prime=False,
    )
    try:
        assert la.next_batch() == 10
        assert la.next_batch() == 20
        with pytest.raises(StopIteration):
            la.next_batch()
    finally:
        pools.close()


def test_env_var_validation_and_positive_fuse_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    pools, _, _ = _make_pools(nonblock=True)
    assert pools.nonblock is True
    try:
        monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "1")
        monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "1")
        la = LookaheadBatches(lambda: 1, lambda _b: {}, pools)
        # Positive cap < 2 is floored to 2, and parsed once at __init__.
        assert la._max_handed_out() == 2
        monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "99")
        assert la._max_handed_out() == 2

        monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "not-an-int")
        with pytest.raises(ValueError, match="VERL_SANDBOX_MAX_HANDED_OUT"):
            LookaheadBatches(lambda: 1, lambda _b: {}, pools)

        monkeypatch.delenv("VERL_SANDBOX_MAX_HANDED_OUT", raising=False)
        monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "bad-depth")
        with pytest.raises(ValueError, match="VERL_SANDBOX_LOOKAHEAD_DEPTH"):
            LookaheadBatches(lambda: 1, lambda _b: {}, pools)
    finally:
        pools.close()
