# Copyright 2026 Individual Contributor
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

"""CPU tests independent of Ray, TransferQueue, or a model installation."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from recipe.ducb.core.loader import SourceController
from recipe.ducb.core.policy import DUCBSampler, UniformSampler


def controller(sampler="ducb", seed=42, **options):
    return SourceController(
        list("aaaabbbbbcc"),
        batch_size=8,
        horizon=100,
        fingerprint="synthetic-v1",
        sampler=sampler,
        seed=seed,
        **options,
    )


def records(batch, reward=0.4):
    return [
        dict(draw_id=draw_id, source=s, session=0, output_index=0, score=reward, valid=True) for draw_id, s, _ in batch
    ]


def test_historical_dpo_fixture():
    sampler = DUCBSampler(list("abc"), horizon=1000, samples_per_step=16)
    fixture = json.loads((Path(__file__).parent / "dpo_updates.json").read_text())
    for row in fixture:
        sampler.update(row["step"], {s: (v["loss"], v["n_samples"]) for s, v in row["input"].items()})
        np.testing.assert_array_equal(sampler.probabilities(), row["weights"])
        np.testing.assert_array_equal([sampler.losses[s].val for s in sampler.sources], row["losses"])
        counts = np.array([sampler.frequencies[s].val for s in sampler.sources])
        np.testing.assert_array_equal(counts / counts.sum(), row["counts_normalized"])


@pytest.mark.parametrize("kind", ["ducb", "uniform"])
def test_state_and_rng_continue_exactly(tmp_path, kind):
    original = controller(kind)
    for step in range(1, 10):
        original.finish(step, records(original.draw_batch(), 0.1 + step / 100))
    original.save(tmp_path / "sampler.json")
    restored = controller(kind, seed=999).load(tmp_path / "sampler.json")
    assert original.state_dict() == restored.state_dict()
    for step in range(10, 80):
        batch = original.draw_batch()
        assert batch == restored.draw_batch()
        feedback = records(batch, 0.1 + step / 100)
        original.finish(step, feedback)
        restored.finish(step, feedback)
        assert original.state_dict() == restored.state_dict()


def test_per_prompt_weighting_not_trajectory_weighting_or_token_weighting():
    c = SourceController(["a"], batch_size=2, horizon=10, fingerprint="toy")
    first, second = c.draw_batch()
    feedback = records([first], 0.0) + [
        dict(draw_id=second[0], source="a", session=i, output_index=0, score=1.0, valid=True) for i in range(3)
    ]
    statistics, skipped = c.finish(1, feedback)
    assert statistics == {"a": (0.5, 2)}
    assert skipped == 0
    assert c.policy.losses["a"].step == 1


def test_missing_aborted_and_multiple_outputs_are_handled_before_source_reduction():
    c = controller()
    batch = c.draw_batch()
    feedback = records(batch)
    feedback[0]["valid"] = False
    feedback[0]["score"] = float("nan")
    feedback.pop()  # One failed prompt had no stored trajectories at all.
    later = {**feedback[1], "output_index": 1, "score": 0.8}
    feedback.append(later)
    statistics, skipped = c.finish(1, list(reversed(feedback)))
    assert sum(n for _, n in statistics.values()) == 6
    assert skipped == 2
    assert sum(c.policy.counts.values()) == 6
    assert sum(c.rows.positions.values()) == 8
    c.state_dict()


def test_reordering_feedback_does_not_change_state():
    a, b = controller(), controller()
    for step in range(1, 30):
        batch = a.draw_batch()
        assert batch == b.draw_batch()
        feedback = records(batch)
        a.finish(step, feedback)
        b.finish(step, list(reversed(feedback)))
        assert a.state_dict() == b.state_dict()


def test_no_prefetch_midbatch_checkpoint_or_duplicate_update():
    c = controller()
    batch = c.draw_batch()
    with pytest.raises(RuntimeError, match="finish"):
        c.draw_batch()
    with pytest.raises(RuntimeError, match="checkpoint"):
        c.state_dict()
    c.finish(1, records(batch))
    with pytest.raises(RuntimeError, match="already committed"):
        c.finish(1, records(batch))


@pytest.mark.parametrize("case", ["all_invalid", "nan", "out_of_range", "duplicate", "wrong_source", "wrong_id"])
def test_bad_feedback_does_not_update_trackers(case):
    c = controller()
    batch = c.draw_batch()
    feedback = records(batch)
    if case == "all_invalid":
        for r in feedback:
            r["valid"] = False
    elif case == "nan":
        feedback[0]["score"] = float("nan")
    elif case == "out_of_range":
        feedback[0]["score"] = 2.0
    elif case == "duplicate":
        feedback.append(feedback[0])
    elif case == "wrong_source":
        feedback[0]["source"] = "missing"
    else:
        feedback[0]["draw_id"] = "missing"
    before = c.policy.state_dict()
    with pytest.raises(ValueError):
        c.finish(1, feedback)
    assert c.policy.state_dict() == before
    assert c.pending


@pytest.mark.parametrize("case", ["fingerprint", "positions", "rng", "probabilities", "trackers"])
def test_invalid_checkpoint_is_rejected_without_mutating_live_state(case):
    c = controller()
    c.finish(1, records(c.draw_batch()))
    before = c.state_dict()
    bad = copy.deepcopy(before)
    if case == "fingerprint":
        bad["config"]["fingerprint"] = "other-data"
    elif case == "positions":
        bad["rows"]["positions"]["a"] += 1
    elif case == "rng":
        bad["rows"]["source_rng"] = {}
    elif case == "probabilities":
        bad["policy"]["probabilities"] = [0.0, 0.0, 0.0]
    else:
        bad["policy"]["trackers"]["losses"]["a"]["val"] = float("nan")
    with pytest.raises((ValueError, KeyError)):
        c.load_state_dict(bad)
    assert c.state_dict() == before


def test_explicit_seed_and_source_order_ignore_global_numpy_state():
    np.random.seed(37)
    a = controller()
    np.random.seed(11)
    b = controller()
    before = np.random.get_state()
    assert a.draw_batch() == b.draw_batch()
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert controller(seed=43).draw_batch() != controller(seed=42).draw_batch()


def test_uniform_sources_and_probability_floor():
    uniform = controller("uniform")
    counts = dict.fromkeys(uniform.policy.sources, 0)
    for step in range(1, 101):
        batch = uniform.draw_batch()
        for _, source, _ in batch:
            counts[source] += 1
        uniform.finish(step, records(batch))
        np.testing.assert_array_equal(uniform.policy.probabilities(), [1 / 3] * 3)
    assert all(abs(n / 800 - 1 / 3) < 0.06 for n in counts.values())
    s = DUCBSampler(["a", "b"], horizon=1000, samples_per_step=8)
    negative_seen = False
    for step in range(1, 301):
        s.update(step, {"a" if step < 100 else "b": (0.2, 8)})
        p = s.probabilities()
        assert np.isfinite(p).all() and (p >= 0).all()
        assert p.sum() == pytest.approx(1)
        negative_seen |= any(t.val < 0 for t in s.frequencies.values())
    assert negative_seen


@pytest.mark.parametrize("sources", [[], [""], ["a", "a"]])
def test_invalid_sources_fail_early(sources):
    with pytest.raises(ValueError):
        UniformSampler(sources)


def test_horizon_budget_and_custom_reward_bounds():
    c = SourceController(["a"], batch_size=1, horizon=2, fingerprint="toy", reward_min=-1.0, reward_max=1.0)
    for step in (1, 2):
        statistics, _ = c.finish(step, records(c.draw_batch(), -1.0))
        assert statistics == {"a": (1.0, 1)}
    with pytest.raises(StopIteration):
        c.draw_batch()
