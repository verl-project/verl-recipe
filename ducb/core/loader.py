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

"""Prompt loading, source row ordering, feedback aggregation, and resume state."""

import copy
import hashlib
import math
from collections import defaultdict

import numpy as np

from .policy import DUCBSampler, StateIO, UniformSampler


class SourceRows(StateIO):
    """Draw lazily; cycle each independently shuffled source order without replacement.

    Orders are shuffled once, matching the legacy cycle behavior. Row IDs must
    index the same dataset on restore. Use without worker prefetching.
    """

    def __init__(self, sampler, rows_by_source, *, seed=42):
        self.sampler = sampler
        if set(rows_by_source) != set(sampler.sources):
            raise ValueError("rows must cover exactly the sampler sources")
        self.rows = {s: list(rows_by_source[s]) for s in sampler.sources}
        flat = [row for rows in self.rows.values() for row in rows]
        if (
            any(not rows for rows in self.rows.values())
            or any(not isinstance(row, int) or row < 0 for row in flat)
            or len(set(flat)) != len(flat)
        ):
            raise ValueError("provide nonempty sources with unique nonnegative integer row IDs")
        streams = np.random.SeedSequence(seed).spawn(len(sampler.sources) + 1)
        self.source_rng = np.random.default_rng(streams[0])
        self.row_rngs = {
            s: np.random.default_rng(stream) for s, stream in zip(sampler.sources, streams[1:], strict=True)
        }
        self.orders = {s: self.row_rngs[s].permutation(rows).tolist() for s, rows in self.rows.items()}
        self.positions = dict.fromkeys(sampler.sources, 0)

    def draw(self):
        source = self.sampler.sources[
            int(self.source_rng.choice(len(self.sampler.sources), p=self.sampler.probabilities()))
        ]
        position = self.positions[source]
        row = self.orders[source][position % len(self.orders[source])]
        self.positions[source] += 1
        return source, row

    def state_dict(self):
        return copy.deepcopy(
            {
                "version": 1,
                "sources": list(self.sampler.sources),
                "rows": self.rows,
                "orders": self.orders,
                "positions": self.positions,
                "source_rng": self.source_rng.bit_generator.state,
                "row_rngs": {s: rng.bit_generator.state for s, rng in self.row_rngs.items()},
            }
        )

    def load_state_dict(self, state):
        if state["version"] != 1 or tuple(state["sources"]) != self.sampler.sources or state["rows"] != self.rows:
            raise ValueError("row mapping or source order differs from saved state")
        for source in self.sampler.sources:
            if sorted(state["orders"][source]) != sorted(self.rows[source]):
                raise ValueError("invalid saved row permutation")
        if set(state["positions"]) != set(self.sampler.sources) or any(
            not isinstance(n, int) or n < 0 for n in state["positions"].values()
        ):
            raise ValueError("invalid saved row positions")
        # Validate RNG states before changing any live cursor.
        source_rng = np.random.default_rng()
        source_rng.bit_generator.state = copy.deepcopy(state["source_rng"])
        row_rngs = {}
        for source in self.sampler.sources:
            rng = np.random.default_rng()
            rng.bit_generator.state = copy.deepcopy(state["row_rngs"][source])
            row_rngs[source] = rng
        self.orders = copy.deepcopy(state["orders"])
        self.positions = copy.deepcopy(state["positions"])
        self.source_rng = source_rng
        self.row_rngs = row_rngs


class SourceController(StateIO):
    """Keep one outstanding prompt batch and commit feedback before checkpointing.

    Each prompt contributes its mean valid rollout reward once, irrespective of
    rollout count or response length. Difficulty is (reward_max - reward) / range,
    defaulting to 1-reward for accuracy rewards. Each valid prompt contributes
    one observation to its source count.
    """

    def __init__(
        self,
        labels,
        *,
        batch_size,
        horizon,
        fingerprint,
        sampler="ducb",
        seed=42,
        eps=1.0,
        beta=None,
        reward_min=0.0,
        reward_max=1.0,
    ):
        if type(batch_size) is not int or batch_size <= 0 or type(horizon) is not int or horizon <= 0:
            raise ValueError("batch_size and horizon must be positive integers")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("a dataset fingerprint is required for safe resume")
        if not labels or any(not isinstance(s, str) or not s for s in labels):
            raise ValueError("dataset must have nonempty string source labels")
        if not math.isfinite(reward_min) or not math.isfinite(reward_max) or reward_min >= reward_max:
            raise ValueError("reward bounds must be finite and increasing")
        rows = defaultdict(list)
        for index, source in enumerate(labels):
            rows[source].append(index)
        sources = sorted(rows)
        if sampler == "ducb":
            policy = DUCBSampler(sources, horizon=horizon, samples_per_step=batch_size, beta=beta, eps=eps)
        elif sampler == "uniform":
            policy = UniformSampler(sources)
        else:
            raise ValueError("sampler must be ducb or uniform")
        self.rows = SourceRows(policy, rows, seed=seed)
        self.policy = policy
        self.config = dict(
            batch_size=batch_size,
            horizon=horizon,
            fingerprint=fingerprint,
            sampler=sampler,
            reward_min=reward_min,
            reward_max=reward_max,
        )
        self.pending = {}

    def draw_batch(self):
        """Draw lazily; reject prefetch that would outrun feedback."""
        if self.pending:
            raise RuntimeError("finish the current batch before drawing another; prefetch is unsupported")
        if self.policy.step >= self.config["horizon"]:
            raise StopIteration
        start = sum(self.rows.positions.values())
        result = []
        for i in range(self.config["batch_size"]):
            source, row = self.rows.draw()
            draw_id = str(start + i)
            self.pending[draw_id] = (source, row)
            result.append((draw_id, source, row))
        return result

    def finish(self, step, trajectories):
        """Aggregate raw trajectory records, then update exactly once.

        Records have draw_id, source, session, output_index, score, and valid.
        Only the final output per rollout session is an observation. Failed or
        zero-token sessions are ignored, and prompts with no valid sessions do
        not update the loss tracker. All-invalid updates fail explicitly.
        """
        if not self.pending:
            raise RuntimeError("no outstanding batch (or feedback was already committed)")
        final = {}
        seen = set()
        for record in trajectories:
            draw_id = record["draw_id"]
            if draw_id not in self.pending or self.pending[draw_id][0] != record["source"]:
                raise ValueError("feedback does not match the outstanding source batch")
            session = record["session"]
            index = record["output_index"]
            if type(session) is not int or session < 0 or type(index) is not int or index < 0:
                raise ValueError("session and output_index must be nonnegative integers")
            identity = (draw_id, session, index)
            if identity in seen:
                raise ValueError("duplicate trajectory feedback")
            seen.add(identity)
            key = (draw_id, session)
            if key not in final or index > final[key]["output_index"]:
                final[key] = record
        by_prompt = defaultdict(list)
        for (draw_id, _), record in final.items():
            if not record["valid"]:
                continue
            score = float(record["score"])
            if not math.isfinite(score) or not self.config["reward_min"] <= score <= self.config["reward_max"]:
                raise ValueError("valid rewards must be finite and within the configured reward bounds")
            by_prompt[draw_id].append(score)
        by_source = defaultdict(list)
        for draw_id, scores in by_prompt.items():
            mean_reward = math.fsum(scores) / len(scores)
            difficulty = (self.config["reward_max"] - mean_reward) / (
                self.config["reward_max"] - self.config["reward_min"]
            )
            by_source[self.pending[draw_id][0]].append(difficulty)
        statistics = {s: (math.fsum(values) / len(values), len(values)) for s, values in by_source.items()}
        self.policy.update(step, statistics)
        skipped = len(self.pending) - len(by_prompt)
        self.pending.clear()
        return statistics, skipped

    def state_dict(self):
        """Return a detached snapshot only after the complete batch feedback."""
        if self.pending or sum(self.rows.positions.values()) != self.policy.step * self.config["batch_size"]:
            raise RuntimeError("checkpoint only after completing batch feedback")
        return copy.deepcopy(
            dict(version=1, config=self.config, policy=self.policy.state_dict(), rows=self.rows.state_dict())
        )

    def load_state_dict(self, state):
        """Validate the complete snapshot on a copy before changing live state."""
        if self.pending or state["version"] != 1 or state["config"] != self.config:
            raise ValueError("incompatible sampler checkpoint or pending feedback")
        candidate = copy.deepcopy(self.rows)
        candidate.sampler.load_state_dict(state["policy"])
        candidate.load_state_dict(state["rows"])
        step = candidate.sampler.step
        if not 0 <= step <= self.config["horizon"]:
            raise ValueError("saved step is outside the configured horizon")
        if sum(candidate.positions.values()) != step * self.config["batch_size"]:
            raise ValueError("saved row positions do not match the completed batch count")
        if any(candidate.sampler.counts[s] > candidate.positions[s] for s in candidate.sampler.sources):
            raise ValueError("observed prompt counts exceed drawn prompt counts")
        self.rows, self.policy = candidate, candidate.sampler


def dataset_fingerprint(frame):
    """Hash retained rows in draw-index order, independently of HF cache keys.

    Arrow indexing honors filtering and selection. Rebuilding fixed-size batches
    discards physical chunk boundaries, slice offsets and cache metadata.
    """
    import pyarrow as pa

    if isinstance(frame, dict):
        frame = pa.table(frame)
    elif not isinstance(frame, pa.Table):
        frame = frame.with_format("arrow")
    digest = hashlib.sha256()
    for start in range(0, len(frame), 1024):
        table = frame[start : start + 1024]
        schema = table.schema.remove_metadata()
        batch = pa.RecordBatch.from_pylist(table.to_pylist(), schema=schema)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, schema) as writer:
            writer.write_batch(batch)
        digest.update(sink.getvalue())
    return "arrow-v1:" + digest.hexdigest()


class AdaptivePromptLoader:
    """Own the training sampler and preserve finite, ordered validation passes."""

    def __init__(
        self,
        *,
        _data_config,
        _split,
        _batch_size,
        _tokenizer,
        _processor,
        _collate_fn,
        prompt_budget,
        sampler="ducb",
        seed=42,
        eps=1.0,
        beta=None,
        reward_min=0.0,
        reward_max=1.0,
        dataset=None,
    ):
        if _split not in ("train", "val") or type(_batch_size) is not int or _batch_size <= 0:
            raise ValueError("expected train/val split and positive batch size")
        self.split, self.batch_size, self.collate = _split, _batch_size, _collate_fn
        if dataset is None:
            from verl.trainer.ppo.utils import create_rl_dataset

            dataset = create_rl_dataset(
                _data_config.train_files if _split == "train" else _data_config.val_files,
                _data_config,
                _tokenizer,
                _processor,
                is_train=_split == "train",
                max_samples=_data_config.get("train_max_samples" if _split == "train" else "val_max_samples", -1),
            )
        if not len(dataset):
            raise ValueError(f"empty {_split} dataset")
        self.dataset = dataset
        self.controller = None
        if _split == "train":
            frame = dataset.dataframe
            self.controller = SourceController(
                list(frame["data_source"]),
                batch_size=_batch_size,
                horizon=prompt_budget // _batch_size,
                fingerprint=dataset_fingerprint(frame),
                sampler=sampler,
                seed=seed,
                eps=eps,
                beta=beta,
                reward_min=reward_min,
                reward_max=reward_max,
            )

    def __len__(self):
        """Count full training batches or all validation batches."""
        return self.controller.config["horizon"] if self.controller else math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        """Never rewind training; each validation iteration starts fresh."""
        if self.controller:
            return self
        return (
            self.collate([self.dataset[i] for i in range(start, min(start + self.batch_size, len(self.dataset)))])
            for start in range(0, len(self.dataset), self.batch_size)
        )

    def __next__(self):
        """Yield one prompt batch and attach an identity retained through rollout."""
        if self.controller is None:
            raise TypeError("iterate the validation loader with iter(loader)")
        features = []
        for draw_id, source, index in self.controller.draw_batch():
            row = dict(self.dataset[index])
            if row["data_source"] != source:
                raise ValueError("dataset source labels changed after sampler initialization")
            row["ducb_draw_id"] = draw_id
            features.append(row)
        return self.collate(features)

    def state_dict(self):
        """Include policy, row positions, and all sampler RNG state in data.pt."""
        if self.controller is None:
            raise TypeError("validation loader has no training checkpoint state")
        return self.controller.state_dict()

    def load_state_dict(self, state):
        """Restore only a complete compatible training snapshot."""
        if self.controller is None:
            raise TypeError("validation loader has no training checkpoint state")
        self.controller.load_state_dict(state)
