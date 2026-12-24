"""Policy-based prefix selection and atomic per-sample storage for GenCache."""

import asyncio
import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class Response:
    tokens: list[int]
    logps: list[float]
    step: int

    def __post_init__(self):
        if not isinstance(self.step, int) or self.step < 0:
            raise ValueError("Invalid training step")
        if not isinstance(self.tokens, list) or not isinstance(self.logps, list):
            raise ValueError("Expected arrays for tokens and scores")
        if not self.tokens or len(self.tokens) != len(self.logps):
            raise ValueError("Expected one log probability per response token")
        if not all(isinstance(t, int) and t >= 0 for t in self.tokens):
            raise ValueError("Invalid token ID")
        if not all(math.isfinite(p) and p <= 0 for p in self.logps):
            raise ValueError("Invalid response log probability")


def cache_path(root, model, prompt, slot):
    # The slot is assigned before dispatch so worker placement never changes the key.
    key = json.dumps([model, prompt, slot], separators=(",", ":")).encode()
    digest = hashlib.sha256(key).hexdigest()
    return Path(root) / digest[:2] / (digest + ".json")


def load_response(path):
    try:
        return Response(**json.loads(path.read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError, TypeError):
        return None


def save_response(path, response):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False, encoding="utf-8")
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(asdict(response), stream, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def accepted_length(old, current, factor, threshold=None, draw=random.random):
    """Stop at the first rejection. A positive factor relaxes acceptance."""
    if threshold is not None and not 0 < threshold <= 1:
        raise ValueError("p_abs_thresh must be in (0, 1]")
    floor = math.log(threshold) if threshold is not None else -math.inf
    for i, (before, now) in enumerate(zip(old[: len(current)], current, strict=True)):
        if not math.isfinite(now) or now > 0 or now < floor:
            return i
        if draw() >= math.exp(min(0.0, now - before + factor)):
            return i
    return len(current)


async def score_prefix(generate, prompt, tokens, params):
    # v0.8.0 shifts prompt scores left and appends one dummy position.
    # vLLM requires a positive generation budget. Discard the probe token.
    probe = await generate(
        request_id=uuid4().hex,
        prompt_ids=prompt + tokens,
        sampling_params={**params, "prompt_logprobs": 0, "logprobs": False, "max_tokens": 1},
    )
    fields = probe.extra_fields or {}
    offset = len(prompt) - 1
    window = slice(offset, offset + len(tokens))
    ids = fields.get("prompt_ids", [])[window]
    scores = fields.get("prompt_logprobs", [])[window]
    if ids != [[t] for t in tokens] or len(scores) != len(tokens):
        raise ValueError("Missing or misaligned vLLM prompt log probabilities")
    return [float(row[0]) for row in scores]


async def rollout(generate, prompt, params, limit, path, step, config):
    """Return the complete response before the agent worker computes rewards."""
    if not prompt or limit < 1 or config.reuse_max_len < 1:
        raise ValueError("Expected nonempty prompt and positive response and scoring limits")
    old = await asyncio.to_thread(load_response, path)
    tokens, logps = [], []
    complete = False
    hit = old is not None and old.step < step
    if hit and not config.dry_run:
        candidate = old.tokens[: min(limit, config.reuse_max_len)]
        scores = await score_prefix(generate, prompt, candidate, params)
        factor = config.reuse_factor
        if config.max_staleness_steps > 0:
            age = min((step - old.step) / config.max_staleness_steps, 1.0)
            factor -= config.staleness_beta * age
        count = accepted_length(old.logps, scores, factor, config.p_abs_thresh)
        tokens = candidate[:count]
        logps = scores[:count]
        complete = count == len(old.tokens) or count == limit

    reused = len(tokens)
    if not complete:
        remaining = limit - reused
        out = await generate(
            request_id=uuid4().hex,
            prompt_ids=prompt + tokens,
            sampling_params={**params, "max_tokens": remaining, "logprobs": True},
        )
        if out.stop_reason == "aborted" or not out.token_ids or out.log_probs is None:
            raise RuntimeError("Incomplete vLLM continuation or missing log probabilities")
        if len(out.token_ids) > remaining or len(out.token_ids) != len(out.log_probs):
            raise ValueError("Invalid continuation length")
        tokens.extend(out.token_ids)
        logps.extend(out.log_probs)

    result = Response(tokens, logps, step)
    await asyncio.to_thread(save_response, path, result)
    return result, hit, reused, complete
