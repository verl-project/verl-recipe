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

"""Reasoning prompt conversion and deterministic parquet processing contracts."""

import copy
import hashlib
import json
from io import BytesIO

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from recipe.ducb.data import prepare_reasoning
from recipe.ducb.data.prepare_reasoning import SYSTEM_PROMPT, convert_row, prepare


def raw_row(task, index=0):
    question = {
        "arc": "Example 1: input 1 output 2. Apply the same rule to the test input.",
        "countdown": "Using the numbers 2, 3 and basic arithmetic operations, make an expression that equals 5.",
        "zebra": "Alice lives in House 1. What is Name of the person who lives in House 1?",
    }[task]
    return dict(
        ability=task,
        prompt=[dict(role="user", content=question + "\nAssistant: Let me solve this step by step.")],
        reward_model=dict(
            ground_truth=dict(
                target={"arc": "2", "countdown": "5", "zebra": "Alice"}[task],
                numbers=[2, 3] if task == "countdown" else None,
            )
        ),
        extra_info=dict(question=question, index=index),
    )


@pytest.mark.parametrize("task", ["arc", "countdown", "zebra"])
def test_conversion_keeps_truth_and_notebook_prompt_contract(task):
    raw = raw_row(task)
    before = copy.deepcopy(raw)
    row = convert_row(raw, task, "train", 0)
    assert raw == before
    assert row["data_source"] == f"StructuredReasoning/{task}"
    assert row["prompt"][0] == dict(role="system", content=SYSTEM_PROMPT)
    assert "Assistant:" not in row["extra_info"]["original_prompt_text"]
    assert "\\boxed{}" in row["prompt"][1]["content"]
    assert row["reward_model"]["ground_truth"] == raw["reward_model"]["ground_truth"]
    assert "ability" not in row
    if task == "countdown":
        assert "Numbers: 2, 3\nTarget: 5" in row["prompt"][1]["content"]
    if task == "zebra":
        assert "Who lives in House 1?" in row["prompt"][1]["content"]


@pytest.mark.parametrize("numbers", ["2, 3", np.array([2, 3])])
def test_countdown_falls_back_to_reward_metadata(numbers):
    raw = raw_row("countdown")
    raw["extra_info"]["question"] = ""
    raw["reward_model"]["ground_truth"]["numbers"] = numbers
    row = convert_row(raw, "countdown", "train", 0)
    assert "Numbers: 2, 3\nTarget: 5" in row["prompt"][1]["content"]
    assert row["reward_model"]["ground_truth"]["numbers"] == [2, 3]


def test_invalid_truth_is_rejected():
    raw = raw_row("arc")
    del raw["reward_model"]["ground_truth"]["target"]
    with pytest.raises(ValueError, match="target"):
        convert_row(raw, "arc", "train", 0)


def test_parquet_processing_is_deterministic_and_preserves_splits(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for split, offset in (("train", 0), ("test", 100)):
        for task in ("arc", "countdown", "zebra"):
            pd.DataFrame([raw_row(task, offset + i) for i in range(10)]).to_parquet(
                inputs / f"{split}_{task}.parquet", index=False
            )
    first = prepare(inputs, tmp_path / "a", train_size=24, seed=42)
    second = prepare(inputs, tmp_path / "b", train_size=24, seed=42)
    assert first == second
    assert json.loads((tmp_path / "a/manifest.json").read_text()) == first
    train = pq.read_table(tmp_path / "a/train.parquet").to_pylist()
    test = pq.read_table(tmp_path / "a/test.parquet").to_pylist()
    assert len(train) == 24 and len(test) == 30
    assert all(row["extra_info"]["index"] < 100 for row in train)
    assert all(row["extra_info"]["index"] >= 100 for row in test)
    assert len({row["data_source"] for row in train}) == 3
    with pytest.raises(FileExistsError):
        prepare(inputs, tmp_path / "a", train_size=24)
    with pytest.raises(ValueError, match="only 30"):
        prepare(inputs, tmp_path / "oversize", train_size=31)
    assert not (tmp_path / "oversize").exists()
    subset = prepare(inputs, tmp_path / "sub", tasks=("arc", "countdown"), train_size=0)
    assert subset["outputs"]["train.parquet"]["rows"] == 20


def test_pinned_download_only_fetches_selected_splits(tmp_path, monkeypatch):
    content = pd.DataFrame([raw_row("arc")]).to_parquet(index=False)
    names = ["train_arc.parquet", "test_arc.parquet"]
    urls = []

    def fetch(url, timeout):
        urls.append(url)
        return BytesIO(content)

    monkeypatch.setattr(prepare_reasoning.urllib.request, "urlopen", fetch)
    for name in names:
        monkeypatch.setitem(prepare_reasoning.SEC_SHA256, name, hashlib.sha256(content).hexdigest())
    manifest = prepare(None, tmp_path / "prepared", tasks=("arc",), train_size=0)
    assert urls == [f"{prepare_reasoning.SEC_URL}/{name}" for name in names]
    assert manifest["source_url"] == prepare_reasoning.SEC_URL
    assert list(manifest["inputs"]) == names


def test_checksum_failure_precedes_parquet_read(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_reasoning.urllib.request, "urlopen", lambda url, timeout: BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="SHA-256 mismatch for train_arc"):
        prepare(None, tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()
