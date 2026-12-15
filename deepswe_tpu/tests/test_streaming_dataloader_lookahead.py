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
"""Unit tests for DeepSWEStreamingDataloaderAsync (verl#8978+ StreamingDataloader lookahead adapter)."""

from __future__ import annotations

import logging
import types
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from deepswe_tpu.sandbox_lookahead import WarmPools


def _make_pools(
    *, nonblock: bool | None = None
) -> tuple[WarmPools, list[tuple[dict[str, int], bool]], list[list[str]]]:
    from deepswe_tpu.sandbox_lookahead import WarmPools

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


class _FakeBatch:
    def __init__(self, ids: list[int], global_steps: int = 0) -> None:
        self.ids = list(ids)
        self.global_steps = global_steps

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, s: slice) -> _FakeBatch:
        return _FakeBatch(self.ids[s], self.global_steps)


def test_streaming_dataloader_adapter_warmup_trickle_checkpoint_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DeepSWEStreamingDataloaderAsync warmup, trickle, checkpoint, and shutdown."""
    deepswe = pytest.importorskip("deepswe_tpu.deepswe")
    adapter_cls = deepswe.DeepSWEStreamingDataloaderAsync

    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "2")
    monkeypatch.setenv("VERL_SANDBOX_MAX_HANDED_OUT", "6")

    created_pools: list[WarmPools] = []
    prewarms: list[list[tuple[dict[str, int], bool]]] = []
    unwarms: list[list[list[str]]] = []

    def make_pool(*_a: object, **kw: object) -> WarmPools:
        p, pw, uw = _make_pools(nonblock=kw.get("nonblock"))  # type: ignore[arg-type]
        created_pools.append(p)
        prewarms.append(pw)
        unwarms.append(uw)
        return p

    monkeypatch.setattr(deepswe, "WarmPools", make_pool)
    fake_resolver = type("FakeResolver", (), {"from_file": staticmethod(lambda _p: None)})
    monkeypatch.setattr(deepswe, "TaskConfigResolver", fake_resolver)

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
    assert any(len(pw) > 0 for pw in prewarms)
    assert any(len(uw) > 0 for uw in unwarms)


def test_streaming_dataloader_adapter_defaults_nonblock_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify forced non-blocking mode, bounded default fuse cap, and DataLoaderExhausted handling."""
    deepswe = pytest.importorskip("deepswe_tpu.deepswe")
    adapter_cls = deepswe.DeepSWEStreamingDataloaderAsync

    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD", "1")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "0")
    monkeypatch.setenv("VERL_SANDBOX_LOOKAHEAD_DEPTH", "2")
    monkeypatch.delenv("VERL_SANDBOX_MAX_HANDED_OUT", raising=False)

    created_pools: list[WarmPools] = []

    def make_pool(*_a: object, **kw: object) -> WarmPools:
        p, _, _ = _make_pools(nonblock=kw.get("nonblock"))  # type: ignore[arg-type]
        created_pools.append(p)
        return p

    monkeypatch.setattr(deepswe, "WarmPools", make_pool)
    fake_resolver = type("FakeResolver", (), {"from_file": staticmethod(lambda _p: None)})
    monkeypatch.setattr(deepswe, "TaskConfigResolver", fake_resolver)

    base_cls = adapter_cls.__mro__[1]
    remaining_batches = [[0, 1, 2, 3], [4, 5]]

    def fake_base_next(self: object, num_prompts: int) -> _FakeBatch:
        del num_prompts
        if not remaining_batches:
            raise deepswe.DataLoaderExhausted()
        return _FakeBatch(remaining_batches.pop(0), getattr(self, "global_steps", 0))

    def fake_concat(parts: list[_FakeBatch]) -> _FakeBatch:
        merged: list[int] = []
        for p in parts:
            merged.extend(p.ids)
        return _FakeBatch(merged, parts[-1].global_steps)

    monkeypatch.setattr(base_cls, "_next_train_batch", fake_base_next)
    monkeypatch.setattr(base_cls, "shutdown", lambda self: None)
    monkeypatch.setattr(deepswe.tu, "concat_tensordict", fake_concat)
    monkeypatch.setattr(deepswe.tu, "assign_non_tensor_data", lambda b, k, v: setattr(b, k, v))
    monkeypatch.setattr(deepswe, "sandbox_requests", lambda batch, _res, per_sample=1: {("img", "{}"): per_sample})

    cfg = types.SimpleNamespace(
        data=types.SimpleNamespace(train_batch_size=4),
        actor_rollout_ref=types.SimpleNamespace(rollout={"n": 2, "custom": {}}),
        trainer=types.SimpleNamespace(
            v1=types.SimpleNamespace(separate_async={"max_outstanding_batches": 3, "watermark_batches": 2})
        ),
    )
    dl = adapter_cls.__new__(adapter_cls)
    dl.config = cfg
    dl.global_steps = 2
    dl._sandbox_lookahead_initialized = False
    dl._warm_pools = None
    dl._lookahead_batches = None
    dl._task_config_resolver = None
    dl._partial_batch = None
    dl._partial_offset = 0

    try:
        with caplog.at_level(logging.WARNING, logger="deepswe_tpu.deepswe"):
            # Request 8 prompts when only 6 exist across 2 batches: returns [0..5] without dropping partial tail.
            b = dl._next_train_batch(8)
        assert b.ids == [0, 1, 2, 3, 4, 5]
        assert b.global_steps == 2
        assert any("forces non-blocking sandbox prewarm" in r.message for r in caplog.records)
        assert created_pools[0]._nonblock is True
        assert dl._lookahead_batches._wait_on_prime is False
        assert dl._lookahead_batches._max_handed_out() == 5  # max_outstanding_batches(3) + 2

        # Verify max_outstanding_groups and float watermark_batches use math.ceil (never floored).
        dl.max_outstanding_groups = 10  # ceil(10 / 4) = 3 -> 3 + 2 = 5
        assert dl._default_max_handed_out() == 5
        dl.max_outstanding_groups = 13  # ceil(13 / 4) = 4 -> 4 + 2 = 6
        assert dl._default_max_handed_out() == 6
        del dl.max_outstanding_groups
        dl.config = types.SimpleNamespace(
            data=types.SimpleNamespace(train_batch_size=4),
            actor_rollout_ref=types.SimpleNamespace(rollout={"n": 2, "custom": {}}),
            trainer=types.SimpleNamespace(
                v1=types.SimpleNamespace(separate_async={"max_outstanding_batches": None, "watermark_batches": 2.5})
            ),
        )
        assert dl._default_max_handed_out() == 5  # ceil(2.5) = 3 -> 3 + 2 = 5

        # Next request raises DataLoaderExhausted cleanly when no prompts remain.
        with pytest.raises(deepswe.DataLoaderExhausted):
            dl._next_train_batch(4)
    finally:
        dl.shutdown()


def test_lookahead_mixin_fit_forwards_args_kwargs_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _DeepSWESandboxLookaheadMixin.fit forwards *args/**kwargs and runs cleanup on success and failure."""
    deepswe = pytest.importorskip("deepswe_tpu.deepswe")
    mixin_cls = deepswe._DeepSWESandboxLookaheadMixin

    events: list[object] = []

    class _FakeBaseTrainer:
        def __init__(self, *, should_raise: bool = False) -> None:
            self.should_raise = should_raise

        def fit(self, *args: object, **kwargs: object) -> str:
            events.append(("super_fit", args, kwargs))
            if self.should_raise:
                raise RuntimeError("boom")
            return "fit_ok"

    class _FakeTrainer(mixin_cls, _FakeBaseTrainer):
        def _close_sandbox_lookahead(self) -> None:
            events.append("close_lookahead")

    monkeypatch.setattr(deepswe, "_cleanup_run_sandboxes", lambda: events.append("cleanup_run"))

    # 1. verl#8978+ keyword call: fit(streaming_dataloader=...)
    sentinel_dl = object()
    trainer = _FakeTrainer()
    result = trainer.fit(streaming_dataloader=sentinel_dl)
    assert result == "fit_ok"
    assert events == [
        ("super_fit", (), {"streaming_dataloader": sentinel_dl}),
        "close_lookahead",
        "cleanup_run",
    ]

    # 2. Pre-verl#8978 positional call: fit(agent_loop_manager)
    events.clear()
    sentinel_alm = object()
    assert trainer.fit(sentinel_alm) == "fit_ok"
    assert events == [
        ("super_fit", (sentinel_alm,), {}),
        "close_lookahead",
        "cleanup_run",
    ]

    # 3. Exception path: cleanup still runs in order and original error propagates.
    events.clear()
    failing_trainer = _FakeTrainer(should_raise=True)
    with pytest.raises(RuntimeError, match="boom"):
        failing_trainer.fit(streaming_dataloader=sentinel_dl)
    assert events == [
        ("super_fit", (), {"streaming_dataloader": sentinel_dl}),
        "close_lookahead",
        "cleanup_run",
    ]
