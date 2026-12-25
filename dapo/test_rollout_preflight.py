# Copyright 2026 The verl-recipe contributors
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

import json

import pytest
from rollout_preflight import summarize

from verl.utils.reward_score.math_dapo import compute_score

FILL = 0
RIGHT = 1
WRONG = 2
CONFLICTING_ANSWER = 3
SHORT = 4096
LONG = 8192


def decode(tokens):
    pieces = {
        FILL: "x",
        RIGHT: "\nAnswer: 7\n",
        WRONG: "\nAnswer: 8\n",
        # The default verifier uses the explicit answer. The strict verifier uses the box.
        CONFLICTING_ANSWER: "\nAnswer: 8\n" + r"\boxed{7}",
    }
    return "".join(pieces[token] for token in tokens)


def row(uid, tokens, acc, question=None, score=None):
    return {
        "uid": uid,
        "input": question or uid,
        "gts": "7",
        "response_token_ids": tokens,
        "capture_response_length": LONG,
        "acc": acc,
        "score": score if score is not None else acc,
    }


def write_export(path, rows):
    path.write_text("".join(json.dumps(record) + "\n" for record in rows), encoding="utf-8")
    return path


def test_prefix_replay_counts_mixed_groups_and_net_questions(tmp_path):
    after_short = [FILL] * SHORT + [RIGHT]
    wrong_after_short = [FILL] * (SHORT - 1) + [RIGHT, WRONG]
    dump1 = write_export(
        tmp_path / "first.jsonl",
        [
            row("a", after_short, 1),
            row("b", wrong_after_short, 0),
            row("a", [WRONG], 0),
            row("c", [WRONG], 0, score=-0.5),
            row("c", [WRONG], 0, score=-1.0),
            row("b", [WRONG], 0),
            row("d", [RIGHT], 1),
            row("d", [RIGHT], 1),
            row("incomplete", [RIGHT], 1),
        ],
    )
    dump2 = write_export(
        tmp_path / "second.jsonl",
        [
            row("repeat", after_short, 1, question="a"),
            row("repeat", [WRONG], 0, question="a"),
            row("e", [FILL] * (LONG - 1) + [RIGHT], 1),
            row("e", [], 0),
        ],
    )
    report = summarize([dump1, dump2], 2, SHORT, LONG, decode, compute_score)

    assert report["complete_groups"] == 6
    assert report["incomplete_groups"] == 1
    assert report["captured_responses"] == 13
    assert report["responses_past_short_budget"] == 4
    assert report["verifiers"]["rescore"]["preset"] == "math-dapo"
    assert report["capture_consistency"] == dict(status="verified", checked_responses=13)
    assert report["rescore_full_response_comparisons"] == 13
    assert report["rescore_full_response_disagreements"] == 0
    assert report["groups"]["observed"] == dict(all_wrong=2, mixed=3, all_correct=1, mixed_ratio=0.5)
    assert report["groups"]["short"]["mixed"] == 1
    assert report["groups"]["long"]["mixed"] == 3
    assert report["questions"] == dict(
        count=5,
        short_wrong_long_correct=2,
        short_correct_long_wrong=1,
        net_new_correct=1,
    )


def test_alternative_replay_preserves_capture_acc(tmp_path):
    export = write_export(
        tmp_path / "record.jsonl",
        [
            row("boxed", [FILL] * SHORT + [CONFLICTING_ANSWER], 0),
            row("boxed", [WRONG], 0),
            row("answer", [RIGHT], 1),
            row("answer", [WRONG], 0),
        ],
    )
    original = export.read_bytes()
    report = summarize([export], 2, SHORT, LONG, decode, compute_score, rescore_verifier="math-dapo-strict-boxed")

    assert export.read_bytes() == original
    assert report["verifiers"]["rescore"]["options"] == {"strict_box_verify": True}
    assert report["capture_consistency"] == dict(status="verified", checked_responses=4)
    assert report["rescore_full_response_comparisons"] == 4
    assert report["rescore_full_response_disagreements"] == 2
    assert report["groups"]["observed"]["mixed"] == 1
    assert report["groups"]["short"]["mixed"] == 0
    assert report["groups"]["long"]["mixed"] == 1
    assert report["correct_responses"] == dict(observed=1, short=0, long=1)
    assert report["questions"]["net_new_correct"] == 1


@pytest.mark.parametrize(
    ("capture_verifier", "status", "checked"),
    [("math-dapo-strict-boxed", "verified", 2), ("unknown", "unverified", 0)],
)
def test_capture_verifier_selection(tmp_path, capture_verifier, status, checked):
    export = write_export(tmp_path / "record.jsonl", [row("a", [CONFLICTING_ANSWER], 1), row("a", [WRONG], 0)])
    report = summarize([export], 2, SHORT, LONG, decode, compute_score, capture_verifier=capture_verifier)

    assert report["verifiers"]["capture"]["preset"] == capture_verifier
    assert report["capture_consistency"] == dict(status=status, checked_responses=checked)
    assert report["rescore_full_response_comparisons"] == 2
    assert report["correct_responses"] == dict(observed=1, short=0, long=0)
    assert report["rescore_full_response_disagreements"] == 1


def test_matching_alternative_replay_does_not_hide_capture_mismatch(tmp_path):
    export = write_export(tmp_path / "record.jsonl", [row("a", [CONFLICTING_ANSWER], 1), row("a", [WRONG], 0)])
    with pytest.raises(ValueError, match="disagrees with logged acc for the capture verifier"):
        summarize([export], 2, SHORT, LONG, decode, compute_score, rescore_verifier="math-dapo-strict-boxed")


@pytest.mark.parametrize(
    ("second_fits", "status", "checked"), [(True, "partially_verified", 1), (False, "unverified", 0)]
)
def test_longer_captures_preserve_default_comparison_scope(tmp_path, second_fits, status, checked):
    # The 8K prefix is wrong. Its result cannot establish whether the logged full answer is correct.
    beyond_long = [FILL] * LONG + [WRONG]
    export = write_export(
        tmp_path / "record.jsonl",
        [
            row("a", beyond_long, 1) | {"capture_response_length": LONG + 1},
            row("a", [RIGHT] if second_fits else beyond_long, 1) | {"capture_response_length": LONG + 1},
        ],
    )
    report = summarize([export], 2, SHORT, LONG, decode, compute_score)

    assert report["capture_consistency"] == dict(status=status, checked_responses=checked)
    assert report["rescore_full_response_comparisons"] == checked
    assert report["rescore_full_response_disagreements"] == 0
    assert report["correct_responses"] == dict(observed=2, short=checked, long=checked)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"capture_response_length": SHORT}, "Long budget exceeds"),
        ({"acc": 0}, "re-score disagrees"),
        ({"acc": 0.5}, "Expected binary acc"),
        ({"uid": None}, "Expected a prompt uid"),
    ],
)
def test_invalid_exports_are_rejected(tmp_path, change, message):
    export = write_export(tmp_path / "record.jsonl", [row("a", [RIGHT], 1) | change])
    with pytest.raises(ValueError, match=message):
        summarize([export], 2, SHORT, LONG, decode, compute_score)


def test_duplicate_group_rows_are_rejected(tmp_path):
    export = write_export(tmp_path / "record.jsonl", [row("a", [RIGHT], 1), row("a", [WRONG], 0)])
    with pytest.raises(ValueError, match="Too many rollouts"):
        summarize([export, export], 2, SHORT, LONG, decode, compute_score)
