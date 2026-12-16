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
"""CPU tests for early sandbox warming (``VERL_EARLY_SANDBOX_WARM=1``): warm at dataloader creation, not at fit."""

import threading

import pytest
from omegaconf import OmegaConf

import deepswe_tpu.deepswe as deepswe
from deepswe_tpu.deepswe import DeepSWESeparateAsyncPPOTrainer
from deepswe_tpu.sandbox_lookahead import LookaheadBatches, WarmPools
from verl.trainer.ppo.v1.trainer_base import PPOTrainer


class _FakeProvider:
    """prewarm / unwarm that record calls; prewarm blocks until ``release`` is set, like waiting for pods."""

    def __init__(self, block: bool = False):
        self.events: list[tuple[str, dict]] = []
        self.release = threading.Event()
        if not block:
            self.release.set()

    def prewarm(self, images, wait=True, timeout=None, **kwargs):
        self.events.append(("prewarm", dict(images)))
        assert self.release.wait(10)
        return {image: True for image in images}

    def unwarm(self, images, **kwargs):
        self.events.append(("unwarm", list(images)))


def _requests_of(batch):
    return {(image, "{}"): 16 for image in batch}


def test_start_ahead_and_prefetch_keep_order_and_do_not_block():
    provider = _FakeProvider(block=True)
    pools = WarmPools(provider.prewarm, provider.unwarm)
    batches = iter([["img1", "img2"], ["img3", "img4"]])
    lookahead = LookaheadBatches(lambda: next(batches), _requests_of, pools)

    lookahead.start_ahead()  # returns although prewarm is still blocked
    warmup = ["w1", "w2", "w3", "w4"]
    lookahead.prefetch_extra(warmup, 2.0)
    assert lookahead.take_prefetched(3) is None  # size mismatch: not this batch

    provider.release.set()
    assert lookahead.take_prefetched(4) == warmup  # waits for its warming, then hands it out
    assert lookahead.next_batch() == ["img1", "img2"]  # the first lookahead batch, already warm
    # The first prewarm covers the first batch; it may also include the warm-up batch, because WarmPools warms all
    # live batches in one call and the worker thread may start after prefetch_extra registered it.
    first_prewarm = [names for kind, names in provider.events if kind == "prewarm"][0]
    assert {"img1": 16, "img2": 16}.items() <= first_prewarm.items()
    pools.close()


def _make_trainer(monkeypatch, tmp_path, *, resume_mode="disable", env="1"):
    if env is None:
        monkeypatch.delenv(deepswe._EARLY_WARM_ENV, raising=False)
    else:
        monkeypatch.setenv(deepswe._EARLY_WARM_ENV, env)
    trainer = object.__new__(DeepSWESeparateAsyncPPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "data": {"train_batch_size": 2, "gen_batch_size": None},
            "trainer": {
                "resume_mode": resume_mode,
                "default_local_dir": str(tmp_path / "ckpt"),
                "v1": {"separate_async": {"num_warmup_batches": 2}},
            },
            "skip": {"rollout_tq": {"enable": False}},
        }
    )
    stream = iter([f"p{i}" for i in range(100)])  # the dataloader's prompts, in order
    fetches: list[list[str]] = []

    def raw_next(self, num_prompts=None):
        batch = [next(stream) for _ in range(num_prompts or 2)]
        fetches.append(batch)
        return batch

    provider = _FakeProvider()
    calls = {"init_dataloader": 0, "init_lookahead": 0}

    def base_init_dataloader(self):
        calls["init_dataloader"] += 1

    def init_lookahead(self):
        calls["init_lookahead"] += 1
        self._warm_pools = WarmPools(provider.prewarm, provider.unwarm)
        self._lookahead_batches = LookaheadBatches(lambda: self._raw_next_train_batch(), _requests_of, self._warm_pools)

    monkeypatch.setattr(PPOTrainer, "_init_dataloader", base_init_dataloader)
    monkeypatch.setattr(DeepSWESeparateAsyncPPOTrainer, "_raw_next_train_batch", raw_next)
    monkeypatch.setattr(DeepSWESeparateAsyncPPOTrainer, "_init_sandbox_lookahead", init_lookahead)
    monkeypatch.setattr(deepswe.tu, "assign_non_tensor_data", lambda *args, **kwargs: None)
    return trainer, fetches, provider, calls


def test_early_warm_fetches_first_batch_then_warmup_and_hands_them_out(monkeypatch, tmp_path):
    trainer, fetches, provider, calls = _make_trainer(monkeypatch, tmp_path)

    trainer._init_dataloader()

    assert calls == {"init_dataloader": 1, "init_lookahead": 1}
    # Same order as without early warming: first lookahead batch (2 prompts), then the warm-up batch (2 x 2).
    assert fetches == [["p0", "p1"], ["p2", "p3", "p4", "p5"]]
    trainer.global_steps = 1  # _fit sets it before on_train_begin
    assert trainer._next_train_batch(4) == ["p2", "p3", "p4", "p5"]  # the prefetched warm-up batch, no new fetch
    assert len(fetches) == 2
    assert trainer._next_train_batch(2) == ["p0", "p1"]  # step 1's batch, warmed at dataloader init
    assert fetches[-1] == ["p6", "p7"]  # the lookahead now warms the next one
    trainer._warm_pools.close()


@pytest.mark.parametrize("env", [None, "0"])
def test_off_by_default(monkeypatch, tmp_path, env):
    trainer, fetches, _, calls = _make_trainer(monkeypatch, tmp_path, env=env)
    trainer._init_dataloader()
    assert calls == {"init_dataloader": 1, "init_lookahead": 0}
    assert fetches == []


def test_skipped_when_resuming_from_a_checkpoint(monkeypatch, tmp_path):
    trainer, fetches, _, calls = _make_trainer(monkeypatch, tmp_path, resume_mode="auto")
    monkeypatch.setattr(deepswe, "find_latest_ckpt_path", lambda folder: str(tmp_path / "ckpt" / "global_step_5"))
    trainer._init_dataloader()
    assert calls["init_lookahead"] == 0 and fetches == []


def test_runs_with_auto_resume_and_no_checkpoint(monkeypatch, tmp_path):
    trainer, fetches, _, calls = _make_trainer(monkeypatch, tmp_path, resume_mode="auto")
    monkeypatch.setattr(deepswe, "find_latest_ckpt_path", lambda folder: None)
    trainer._init_dataloader()
    assert calls["init_lookahead"] == 1 and len(fetches) == 2
    trainer._warm_pools.close()


def test_skipped_for_resume_path(monkeypatch, tmp_path):
    trainer, fetches, _, calls = _make_trainer(monkeypatch, tmp_path, resume_mode="resume_path")
    trainer._init_dataloader()
    assert calls["init_lookahead"] == 0 and fetches == []
