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

"""Source statistics only: no training framework or dataset dependencies."""

import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np


class StateIO:
    def save(self, path):
        path = Path(path)
        payload = json.dumps(self.state_dict(), allow_nan=False) + "\n"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(self, path):
        self.load_state_dict(json.loads(Path(path).read_text()))
        return self


class DEMA:
    def __init__(self, beta):
        self.beta = beta
        self.ema1 = self.ema2 = self.val = 0.0
        self.step = 0

    def update(self, x):
        self.step += 1
        self.ema1 = self.beta * self.ema1 + (1 - self.beta) * x
        ema1_hat = self.ema1 / (1 - self.beta**self.step)
        self.ema2 = self.beta * self.ema2 + (1 - self.beta) * ema1_hat
        ema2_hat = self.ema2 / (1 - self.beta**self.step)
        self.val = 2 * ema1_hat - ema2_hat
        return self.val


class UniformSampler(StateIO):
    """Uniform over sources, irrespective of source size. Counts are observation counts."""

    def __init__(self, sources):
        self.sources = tuple(sources)
        if (
            not self.sources
            or any(not isinstance(s, str) or not s for s in self.sources)
            or len(set(self.sources)) != len(self.sources)
        ):
            raise ValueError("sources must be distinct nonempty string identifiers")
        self.step = 0
        self.counts = dict.fromkeys(self.sources, 0)
        self._probabilities = np.ones(len(self.sources)) / len(self.sources)

    def probabilities(self):
        return self._probabilities.copy()

    def _validate_update(self, step, statistics):
        if type(step) is not int or step != self.step + 1:
            raise ValueError("update exactly once per consecutive optimizer step, starting at 1")
        if not statistics or not set(statistics) <= set(self.sources):
            raise ValueError("statistics must contain known sources")
        for loss, count in statistics.values():
            if not np.isfinite(loss) or type(count) is not int or count <= 0:
                raise ValueError("expected (finite mean loss, positive integer observation count)")

    def update(self, step, statistics):
        self._validate_update(step, statistics)
        for source, (_, count) in statistics.items():
            self.counts[source] += count
        self.step = step

    def state_dict(self):
        return copy.deepcopy(
            {
                "version": 1,
                "kind": type(self).__name__,
                "sources": list(self.sources),
                "step": self.step,
                "counts": self.counts,
                "probabilities": self._probabilities.tolist(),
            }
        )

    def load_state_dict(self, state):
        if state["version"] != 1 or state["kind"] != type(self).__name__ or tuple(state["sources"]) != self.sources:
            raise ValueError("incompatible sampler state")
        probabilities = np.asarray(state["probabilities"], dtype=float)
        if (
            probabilities.shape != (len(self.sources),)
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.isclose(probabilities.sum(), 1)
        ):
            raise ValueError("invalid saved probabilities")
        if (
            type(state["step"]) is not int
            or state["step"] < 0
            or set(state["counts"]) != set(self.sources)
            or any(type(n) is not int or n < 0 for n in state["counts"].values())
        ):
            raise ValueError("invalid saved step or counts")
        if type(self) is UniformSampler and not np.array_equal(
            probabilities, np.ones(len(self.sources)) / len(self.sources)
        ):
            raise ValueError("uniform sampler state must have uniform probabilities")
        self.step = state["step"]
        self.counts = copy.deepcopy(state["counts"])
        self._probabilities = probabilities.copy()


class DUCBSampler(UniformSampler):
    """DUCB for GRPO with DEMA estimates of source loss and sampling frequency.

    Only observed sources update their loss. Every source updates its frequency
    once per training step, including a zero share for unobserved sources.
    Negative DEMA count estimates are intentionally retained until the confidence
    calculation applies the legacy floor. Sources follow the supplied order.
    """

    def __init__(self, sources, *, horizon, samples_per_step, beta=None, eps=1.0, clamp=None):
        super().__init__(sources)
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if type(samples_per_step) is not int or samples_per_step <= 0:
            raise ValueError("samples_per_step must be a positive integer")
        self.beta = float(1 - np.sqrt(len(self.sources) / horizon) / 2 if beta is None else beta)
        if not np.isfinite(self.beta) or not 0 <= self.beta < 1:
            raise ValueError("beta must be in [0, 1); increase horizon for many sources")
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        if clamp is not None and (not np.isfinite(clamp) or clamp <= 0):
            raise ValueError("clamp must be positive and finite, or None")
        self.config = dict(
            horizon=horizon, samples_per_step=samples_per_step, beta=self.beta, eps=float(eps), clamp=clamp
        )
        self.losses = {s: DEMA(self.beta) for s in self.sources}
        self.frequencies = {s: DEMA(self.beta) for s in self.sources}

    def update(self, step, statistics):
        self._validate_update(step, statistics)
        for source in self.sources:
            if source in statistics:
                loss, count = statistics[source]
                loss = np.clip(loss, 0, self.config["clamp"] or np.inf)
                self.losses[source].update(loss)
                self.frequencies[source].update(count / self.config["samples_per_step"])
            else:
                self.frequencies[source].update(0.0)
        super().update(step, statistics)
        losses = np.array([self.losses[s].val for s in self.sources])
        counts = np.array([self.frequencies[s].val for s in self.sources])
        proportions = counts / counts.sum()
        effective_counts = proportions * (1 - self.beta**step) / (1 - self.beta)
        sigma = self.config["eps"] / np.sqrt(2 * effective_counts.clip(min=self.config["eps"]))
        bonus = 2 * np.sqrt(-np.log(1 - self.beta)) * sigma
        logits = (losses + bonus) / sigma.mean()
        weights = np.exp(logits - np.max(logits))
        weights /= weights.sum()
        r = 1 - self.beta**step
        weights = r * weights + (1 - r) * np.ones_like(weights) / len(self.sources)
        self._probabilities = weights / weights.sum()

    def state_dict(self):
        state = super().state_dict()
        state.update(
            config=copy.deepcopy(self.config),
            trackers={
                name: {
                    s: {k: float(v) if k != "step" else v for k, v in vars(tracker).items()}
                    for s, tracker in trackers.items()
                }
                for name, trackers in (("losses", self.losses), ("frequencies", self.frequencies))
            },
        )
        return state

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("sampler configuration differs from saved state")
        for name in ("losses", "frequencies"):
            if set(state["trackers"][name]) != set(self.sources):
                raise ValueError("saved trackers differ from sources")
            for source in self.sources:
                tracker = state["trackers"][name][source]
                if (
                    set(tracker) != {"beta", "ema1", "ema2", "step", "val"}
                    or tracker["beta"] != self.beta
                    or type(tracker["step"]) is not int
                    or not 0 <= tracker["step"] <= state["step"]
                    or not all(np.isfinite(v) for v in tracker.values())
                    or (name == "frequencies" and tracker["step"] != state["step"])
                ):
                    raise ValueError("invalid saved tracker")
        super().load_state_dict(state)
        for name in ("losses", "frequencies"):
            for source in self.sources:
                vars(getattr(self, name)[source]).update(copy.deepcopy(state["trackers"][name][source]))
