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
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_FRAC_ACCOUNTING", "1")
    pools, _, _ = _make_pools()
    counter = iter(range(100))
    la = LookaheadBatches(lambda: next(counter), lambda b: {(f"img-{b}", "{}"): 1}, pools)
    try:
        # Four quarter-step refills equal 1.0 total training step: one finish_oldest() must drain all four.
        for i in range(4):
            la.warm_now(10 + i, 0.25)
        assert len(la._handed_out) == 4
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
    # Both unset and empty strings (as pinned by run_qwen3_5_397b_deepswe.sh) must behave identically to stock:
    # blocking wait=True, depth=1, fuse disabled (max_handed_out=0), and legacy per-entry finish_oldest().
    for var in (
        "VERL_SANDBOX_LOOKAHEAD_NONBLOCK",
        "VERL_SANDBOX_LOOKAHEAD_DEPTH",
        "VERL_SANDBOX_MAX_HANDED_OUT",
        "VERL_SANDBOX_LOOKAHEAD_FRAC_ACCOUNTING",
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

        # Legacy integer-step accounting: one finish_oldest() pops only one fractional entry, not all four.
        la._handed_out.clear()
        for i in range(4):
            la.warm_now(50 + i, 0.25)
        assert len(la._handed_out) == 4
        la.finish_oldest()
        assert len(la._handed_out) == 3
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


def test_streaming_dataloader_adapter_warmup_trickle_checkpoint_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DeepSWEStreamingDataloaderAsync when verl#8978 StreamingDataloaderAsync is present."""
    deepswe = pytest.importorskip("deepswe_tpu.deepswe")
    adapter_cls = getattr(deepswe, "DeepSWEStreamingDataloaderAsync", None)
    if adapter_cls is None:
        pytest.skip("verl.trainer.ppo.v1.streaming_dataloader.StreamingDataloaderAsync not installed")

    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "2")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_FRAC_ACCOUNTING", "1")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "6")

    created_pools: list[WarmPools] = []
    prewarms: list[tuple[dict[str, int], bool]] = []
    unwarms: list[list[str]] = []

    def make_pool(*_a: object, **kw: object) -> WarmPools:
        p, pw, uw = _make_pools(nonblock=kw.get("nonblock"))  # type: ignore[arg-type]
        created_pools.append(p)
        prewarms.append((pw, True))  # type: ignore[arg-type]
        unwarms.append(uw)  # type: ignore[arg-type]
        return p

    monkeypatch.setattr(deepswe, "WarmPools", make_pool)
    fake_resolver = type("FakeResolver", (), {"from_file": staticmethod(lambda _p: None)})
    monkeypatch.setattr(deepswe, "TaskConfigResolver", fake_resolver)

    class _FakeBatch:
        def __init__(self, ids: list[int], global_steps: int = 0) -> None:
            self.ids = list(ids)
            self.global_steps = global_steps

        def __len__(self) -> int:
            return len(self.ids)

        def __getitem__(self, s: slice) -> _FakeBatch:
            return _FakeBatch(self.ids[s], self.global_steps)

    base_cls = adapter_cls.__mro__[1]
    shutdown_called = {"v": False}

    def fake_base_next(self: object, num_prompts: int) -> _FakeBatch:
        if getattr(self, "train_dataloader_it", None) is None:
            self.train_dataloader_it = iter(range(1000))
        ids = [next(self.train_dataloader_it) for _ in range(num_prompts)]
        return _FakeBatch(ids, getattr(self, "global_steps", 0))

    def fake_load_ckpt(self: object, folder: str | None, global_steps: int) -> dict:
        del folder
        self.train_dataloader_it = None
        self.global_steps = global_steps
        return {}

    def fake_concat(parts: list[_FakeBatch]) -> _FakeBatch:
        merged: list[int] = []
        for p in parts:
            merged.extend(p.ids)
        return _FakeBatch(merged, parts[-1].global_steps)

    def fake_assign(batch: _FakeBatch, key: str, value: object) -> None:
        setattr(batch, key, value)

    def fake_materialize(
        self: object,
        global_steps: int,
        partition_id: str,
        sampleable_keys: set[str],
        batch_size: int,
    ) -> dict:
        del global_steps, partition_id, sampleable_keys, batch_size
        return {"ok": True}

    def fake_shutdown(self: object) -> None:
        shutdown_called["v"] = True

    monkeypatch.setattr(base_cls, "_next_train_batch", fake_base_next)
    monkeypatch.setattr(base_cls, "load_checkpoint", fake_load_ckpt)
    monkeypatch.setattr(base_cls, "materialize_sampleable", fake_materialize)
    monkeypatch.setattr(base_cls, "shutdown", fake_shutdown)
    monkeypatch.setattr(deepswe.tu, "concat_tensordict", fake_concat)
    monkeypatch.setattr(deepswe.tu, "assign_non_tensor_data", fake_assign)
    monkeypatch.setattr(
        deepswe,
        "sandbox_requests",
        lambda batch, _res, per_sample=1: {(f"img-{batch.ids[0]}", "{}"): per_sample},
    )

    cfg = types.SimpleNamespace(
        data=types.SimpleNamespace(train_batch_size=4),
        actor_rollout_ref=types.SimpleNamespace(rollout={"n": 2, "custom": {}}),
    )
    dl = adapter_cls.__new__(adapter_cls)
    dl.config = cfg
    dl.global_steps = 0
    dl.train_dataloader_it = None
    dl._sandbox_lookahead_initialized = False
    dl._warm_pools = None
    dl._lookahead_batches = None
    dl._task_config_resolver = None
    dl._partial_batch = None
    dl._partial_offset = 0

    # 1. load_checkpoint(None, 0) before first _next_train_batch must not duplicate prompts 0..3.
    dl.load_checkpoint(None, 0)
    assert dl._lookahead_batches is None

    # 2. Warmup request of 2 * train_batch_size (=8) preserves [0..7] and warms ahead to depth=2.
    dl.global_steps = 1
    b_warm = dl._next_train_batch(8)
    assert b_warm.ids == list(range(8))
    assert b_warm.global_steps == 1
    assert len(dl._lookahead_batches._handed_out) == 2
    assert len(dl._lookahead_batches._ahead_queue) == 2

    # 3. Continuous 1-prompt & 2-prompt trickle refills stay strictly contiguous, re-stamp step, and do NOT fuse-evict.
    seen = list(b_warm.ids)
    dl.global_steps = 5
    for n in (1, 1, 2, 1, 2, 1, 1, 1, 2):  # 12 prompts = 3 full batches across batch boundaries
        b = dl._next_train_batch(n)
        assert b.global_steps == 5
        seen.extend(b.ids)
    assert seen == list(range(20))
    assert dl._lookahead_batches._fuse_evictions == 0
    assert len(dl._lookahead_batches._handed_out) == 5
    assert len(dl._lookahead_batches._ahead_queue) == 2

    # 4. materialize_sampleable("train") releases oldest; "val" does not.
    dl.materialize_sampleable(5, "val", set(), 4)
    assert len(dl._lookahead_batches._handed_out) == 5
    dl.materialize_sampleable(5, "train", set(), 4)
    assert len(dl._lookahead_batches._handed_out) == 4

    # 5. Reloading a checkpoint resets stale buffers/pools and cleanly restarts from iterator position 0.
    dl.load_checkpoint(None, 0)
    assert dl._lookahead_batches is None
    assert dl._partial_batch is None
    b_reloaded = dl._next_train_batch(4)
    assert b_reloaded.ids == [0, 1, 2, 3]

    # 6. shutdown() calls base shutdown and closes WarmPools cleanly.
    dl.shutdown()
    assert shutdown_called["v"] is True
    assert dl._warm_pools is None
    assert dl._partial_batch is None
    assert len(created_pools) == 2
    assert any(len(pw) > 0 for pw, _ in prewarms)
    assert any(len(uw) > 0 for uw in unwarms)
