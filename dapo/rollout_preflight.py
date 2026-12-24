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

"""Re-score pre-filter DAPO rollouts at two response lengths."""

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

DEFAULT_VERIFIER = "math-dapo"
VERIFIER_OPTIONS = {
    DEFAULT_VERIFIER: {},
    "math-dapo-strict-boxed": {"strict_box_verify": True},
}


def summarize(
    paths,
    rollouts_per_group,
    short_budget,
    long_budget,
    decode,
    compute_score,
    *,
    capture_verifier=DEFAULT_VERIFIER,
    rescore_verifier=DEFAULT_VERIFIER,
):
    if rollouts_per_group < 2 or not 0 < short_budget < long_budget:
        raise ValueError("Expected at least two rollouts per prompt and 0 < short budget < long budget.")
    if rescore_verifier not in VERIFIER_OPTIONS:
        raise ValueError(f"Unknown replay verifier: {rescore_verifier!r}.")
    if capture_verifier != "unknown" and capture_verifier not in VERIFIER_OPTIONS:
        raise ValueError(f"Unknown capture verifier: {capture_verifier!r}.")

    rescore_options = VERIFIER_OPTIONS[rescore_verifier]
    capture_options = VERIFIER_OPTIONS.get(capture_verifier)
    rescore = partial(compute_score, **rescore_options)
    capture_score = None
    if capture_options is not None:
        capture_score = rescore if capture_verifier == rescore_verifier else partial(compute_score, **capture_options)

    groups = defaultdict(list)
    questions_by_uid = {}
    responses_past_short_budget = 0
    capture_checked = 0
    rescore_compared = 0
    rescore_disagreements = 0
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    uid = row["uid"]
                    question = (row["input"], row["gts"])
                    acc = row["acc"]
                    tokens = row["response_token_ids"]
                    if not isinstance(uid, str) or not uid or not all(isinstance(part, str) for part in question):
                        raise ValueError("Expected a prompt uid, input text and string ground truth.")
                    if acc not in (0, 1) or not isinstance(tokens, list):
                        raise ValueError("Expected binary acc and response token IDs.")
                    if long_budget > row["capture_response_length"]:
                        raise ValueError("Long budget exceeds the configured capture response length.")
                    if questions_by_uid.setdefault(uid, question) != question:
                        raise ValueError(f"Inconsistent question within group {uid!r}.")
                    if len(groups[uid]) >= rollouts_per_group:
                        raise ValueError(f"Too many rollouts for group {uid!r}; check n and duplicate inputs.")

                    ground_truth = question[1]
                    short_response = decode(tokens[:short_budget]) if tokens else ""
                    short_acc = bool(tokens) and rescore(short_response, ground_truth)["acc"]
                    long_response = short_response
                    long_acc = short_acc
                    if len(tokens) > short_budget:
                        long_response = decode(tokens[:long_budget])
                        long_acc = rescore(long_response, ground_truth)["acc"]
                    if len(tokens) <= long_budget:
                        if capture_score is not None:
                            capture_acc = long_acc
                            if capture_score is not rescore and tokens:
                                capture_acc = capture_score(long_response, ground_truth)["acc"]
                            if capture_acc != acc:
                                raise ValueError("Full re-score disagrees with logged acc for the capture verifier.")
                            capture_checked += 1
                        rescore_compared += 1
                        rescore_disagreements += long_acc != acc
                    groups[uid].append((bool(acc), bool(short_acc), bool(long_acc)))
                    responses_past_short_budget += len(tokens) > short_budget
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc

    counts = {label: dict(all_wrong=0, mixed=0, all_correct=0) for label in ("observed", "short", "long")}
    correct_responses = dict.fromkeys(counts, 0)
    solved_by_question = defaultdict(lambda: (False, False))
    complete_groups = 0
    for uid, group in groups.items():
        if len(group) != rollouts_per_group:
            continue
        complete_groups += 1
        for label, outcomes in zip(counts, zip(*group, strict=True), strict=True):
            category = "all_correct" if all(outcomes) else "mixed" if any(outcomes) else "all_wrong"
            counts[label][category] += 1
            correct_responses[label] += sum(outcomes)

        question = questions_by_uid[uid]
        previous_short, previous_long = solved_by_question[question]
        solved_by_question[question] = (
            previous_short or any(short for _, short, _ in group),
            previous_long or any(long for _, _, long in group),
        )

    if complete_groups == 0:
        raise ValueError("No complete prompt groups found; check the export paths and rollouts per prompt.")
    for count in counts.values():
        count["mixed_ratio"] = count["mixed"] / complete_groups
    captured_responses = sum(map(len, groups.values()))
    capture_status = "unverified"
    if capture_checked:
        capture_status = "verified" if capture_checked == captured_responses else "partially_verified"
    gained = sum(not short and long for short, long in solved_by_question.values())
    lost = sum(short and not long for short, long in solved_by_question.values())
    return {
        "short_budget": short_budget,
        "long_budget": long_budget,
        "complete_groups": complete_groups,
        "incomplete_groups": len(groups) - complete_groups,
        "captured_responses": captured_responses,
        "responses_past_short_budget": responses_past_short_budget,
        "verifiers": {
            "capture": {"preset": capture_verifier, "options": capture_options},
            "rescore": {"preset": rescore_verifier, "options": rescore_options},
        },
        "capture_consistency": {
            "status": capture_status,
            "checked_responses": capture_checked,
        },
        "rescore_full_response_comparisons": rescore_compared,
        "rescore_full_response_disagreements": rescore_disagreements,
        "groups": counts,
        "correct_responses": correct_responses,
        "questions": {
            "count": len(solved_by_question),
            "short_wrong_long_correct": gained,
            "short_correct_long_wrong": lost,
            "net_new_correct": gained - lost,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path, help="Pre-filter rollout JSONL files.")
    parser.add_argument("--tokenizer", required=True, help="Local copy of the rollout tokenizer.")
    parser.add_argument("--rollouts-per-group", required=True, type=int, help="Rollout n used at capture.")
    parser.add_argument("--short-budget", type=int, default=4096)
    parser.add_argument("--long-budget", type=int, default=8192)
    parser.add_argument(
        "--capture-verifier",
        choices=(*VERIFIER_OPTIONS, "unknown"),
        default=DEFAULT_VERIFIER,
        help="Verifier that produced logged acc. Use unknown to leave it unverified. Default: %(default)s.",
    )
    parser.add_argument(
        "--rescore-verifier",
        choices=VERIFIER_OPTIONS,
        default=DEFAULT_VERIFIER,
        help="Verifier used at both replay budgets. Default: %(default)s.",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from verl.utils.reward_score.math_dapo import compute_score

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    try:
        result = summarize(
            args.exports,
            args.rollouts_per_group,
            args.short_budget,
            args.long_budget,
            lambda tokens: tokenizer.decode(tokens, skip_special_tokens=True),
            compute_score,
            capture_verifier=args.capture_verifier,
            rescore_verifier=args.rescore_verifier,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
