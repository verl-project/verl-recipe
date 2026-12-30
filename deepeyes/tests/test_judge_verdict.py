"""Exercise the DeepEyes reward with a local judge stub."""

import runpy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


@pytest.fixture(scope="module")
def scorer():
    # The recipe discovers the judge model at import time.
    with patch("requests.get") as get, patch("openai.OpenAI") as client:
        get.return_value.json.return_value = {"data": [{"id": "test-judge"}]}
        recipe = runpy.run_path(str(Path(__file__).parents[1] / "deepeyes.py"))
    return recipe["compute_score"], client.return_value.chat.completions.create


@pytest.mark.parametrize("use_tool", [False, True])
@pytest.mark.parametrize(
    ("verdict", "correct"),
    [
        ("CORRECT", True),
        ("  correct\n", True),
        ("INCORRECT", False),
        ("INCORRECT. The correct answer is 4.", False),
        ("Not correct", False),
        ("CORRECT\nINCORRECT", False),
        ("", False),
    ],
)
def test_judge_verdict(scorer, verdict, correct, use_tool):
    compute_score, create = scorer
    choice = Mock()
    choice.message.content = verdict
    create.return_value.choices = [choice]
    prefix = "<tool_call>{}</tool_call><tool_response>ok</tool_response>" if use_tool else ""
    score = compute_score("test", prefix + "<answer>4</answer>", "4", {"question": "2 + 2?"})
    expected = 2.0 if use_tool else 0.8
    assert score == pytest.approx(expected if correct else 0.0)
