import asyncio
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from fapo import reward_fn_reasoning as reward


def score(outputs, text="", *, answer="42", split="train", **kwargs):
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1]
    tokenizer.decode.return_value = text
    with patch.object(reward, "generate_aiohttp", AsyncMock(return_value=outputs)) as generate:
        result = asyncio.run(
            reward.compute_score_fapo(
                "math",
                rf"\boxed{{{answer}}}",
                "42",
                {"question": "6 * 7", "split": split},
                "router",
                tokenizer,
                **kwargs,
            )
        )
    return result, generate


@pytest.mark.parametrize("answer,split", [("41", "train"), ("42", "test")])
def test_skipped(answer, split):
    result, generate = score({}, answer=answer, split=split, unknown_verification_penalty=0.25)
    generate.assert_not_called()
    assert result == {
        "score": 1.0 if answer == "42" else -1.0,
        "acc": answer == "42",
        "pred": answer,
        "is_flawed_positive": False,
        "grm_status": "skipped",
        "grm_verified": False,
    }


@pytest.mark.parametrize("step,status,expected", [(-1, "verified_correct", 1.0), (3, "flawed", 0.0)])
def test_verdict(step, status, expected):
    result, generate = score({"output_ids": [2]}, rf"\boxed{{{step}}}", unknown_verification_penalty=0.25)
    generate.assert_awaited_once()
    assert result == {
        "score": expected,
        "acc": True,
        "pred": "42",
        "is_flawed_positive": step != -1,
        "grm_status": status,
        "grm_verified": True,
    }


@pytest.mark.parametrize(
    "outputs,text,status",
    [
        ({}, "", "missing"),
        ({"output_ids": []}, "", "missing"),
        ({"output_ids": None}, "", "missing"),
        ({"output_ids": [2]}, "", "unparseable"),
        ({"output_ids": [2]}, "unknown", "unparseable"),
        ({"output_ids": [2]}, r"\boxed{abc}", "unparseable"),
        ({"output_ids": [2]}, r"\boxed{}", "unparseable"),
    ],
)
@pytest.mark.parametrize("kwargs,expected", [({}, 1.0), ({"unknown_verification_penalty": 0.25}, 0.75)])
def test_unknown_verification(outputs, text, status, kwargs, expected, caplog):
    result, generate = score(outputs, text, **kwargs)
    generate.assert_awaited_once()
    assert result == {
        "score": expected,
        "acc": True,
        "pred": "42",
        "is_flawed_positive": False,
        "grm_status": status,
        "grm_verified": False,
    }
    assert f"GenRM verification {status}" in caplog.text


@pytest.mark.parametrize("failure", ["http", "json", "connection"])
def test_router_failure(failure):
    with patch.object(reward.aiohttp, "ClientSession") as session:
        client = session.return_value.__aenter__.return_value
        client.post = MagicMock()
        response = client.post.return_value.__aenter__.return_value
        response.raise_for_status = Mock()
        response.text.return_value = "invalid JSON" if failure == "json" else '{"output_ids":[2]}'
        if failure == "http":
            response.raise_for_status.side_effect = reward.aiohttp.ClientError()
        elif failure == "connection":
            client.post.side_effect = reward.aiohttp.ClientConnectionError()
        assert asyncio.run(reward.generate_aiohttp("router", [1], {})) == {}
