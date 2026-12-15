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
"""Unit tests for the end-of-training sandbox cleanup in deepswe_tpu."""

import pytest

from deepswe_tpu import deepswe
from deepswe_tpu.deepswe import (
    DeepSWESeparateAsyncPPOTrainer,
    DeepSWESyncPPOTrainer,
    _DeepSWESandboxLookaheadMixin,
)


class _FakePools:
    def __init__(self, error: Exception | None = None):
        self.closed = 0
        self._error = error

    def close(self):
        self.closed += 1
        if self._error is not None:
            raise self._error


class _FakeBaseTrainer:
    def __init__(self, error: Exception | None = None):
        self.fit_calls = []
        self._error = error

    def fit(self, agent_loop_manager):
        self.fit_calls.append(agent_loop_manager)
        if self._error is not None:
            raise self._error


class _Trainer(_DeepSWESandboxLookaheadMixin, _FakeBaseTrainer):
    pass


@pytest.fixture
def cleanups(monkeypatch):
    calls = []

    def cleanup_run(cls, **kw):
        calls.append(kw)
        return {"claims": 7, "warmpools": 3}

    monkeypatch.setattr(deepswe.GKEAgentSandbox, "cleanup_run", classmethod(cleanup_run))
    monkeypatch.setenv("SANDBOX_RUN_ID", "run-x")
    monkeypatch.delenv("SANDBOX_RUN_CLEANUP", raising=False)
    return calls


def test_cleanup_logs_what_it_deleted_at_warning_level(cleanups, caplog) -> None:
    with caplog.at_level("WARNING"):
        _Trainer().fit("manager")
    assert "Sandbox cleanup for run run-x deleted: {'claims': 7, 'warmpools': 3}" in caplog.text


@pytest.mark.parametrize("trainer_cls", [DeepSWESyncPPOTrainer, DeepSWESeparateAsyncPPOTrainer])
def test_registered_trainers_use_the_cleanup_fit(trainer_cls) -> None:
    assert trainer_cls.fit is _DeepSWESandboxLookaheadMixin.fit


def test_fit_cleans_up_after_success(cleanups) -> None:
    trainer, pools = _Trainer(), _FakePools()
    trainer._warm_pools = pools
    trainer.fit("manager")
    assert trainer.fit_calls == ["manager"]
    assert pools.closed == 1
    assert cleanups == [{}]


def test_fit_cleans_up_when_training_raises(cleanups) -> None:
    trainer, pools = _Trainer(error=RuntimeError("step failed")), _FakePools()
    trainer._warm_pools = pools
    with pytest.raises(RuntimeError, match="step failed"):
        trainer.fit("manager")
    assert pools.closed == 1
    assert cleanups == [{}]


def test_fit_cleans_up_when_closing_pools_raises(cleanups) -> None:
    trainer = _Trainer()
    trainer._warm_pools = _FakePools(error=RuntimeError("unwarm failed"))
    with pytest.raises(RuntimeError, match="unwarm failed"):
        trainer.fit("manager")
    assert cleanups == [{}]


def test_fit_after_on_train_end_closed_pools_still_cleans_up(cleanups) -> None:
    trainer = _Trainer()
    trainer._close_sandbox_lookahead()  # what on_train_end does after a successful loop
    trainer.fit("manager")
    assert cleanups == [{}]


def test_cleanup_failure_does_not_mask_training_result(monkeypatch, caplog) -> None:
    def failing_cleanup(cls, **kwargs):
        raise RuntimeError("api down")

    monkeypatch.setattr(deepswe.GKEAgentSandbox, "cleanup_run", classmethod(failing_cleanup))
    monkeypatch.setenv("SANDBOX_RUN_ID", "run-x")
    monkeypatch.delenv("SANDBOX_RUN_CLEANUP", raising=False)
    _Trainer().fit("manager")  # does not raise
    assert "agent_sandbox_rl.reaper" in caplog.text
    with pytest.raises(ValueError, match="bad batch"):
        _Trainer(error=ValueError("bad batch")).fit("manager")  # the training error, not the cleanup's


@pytest.mark.parametrize("env", [{"SANDBOX_RUN_CLEANUP": "0"}, {"SANDBOX_RUN_CLEANUP": "false"}, {}])
def test_cleanup_skipped_when_disabled_or_without_run_id(cleanups, monkeypatch, env) -> None:
    if env:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
    else:
        monkeypatch.delenv("SANDBOX_RUN_ID")
    _Trainer().fit("manager")
    assert cleanups == []
