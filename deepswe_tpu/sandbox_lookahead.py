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
"""Decide which sandbox images to keep warm, one or more training steps ahead.

The sandbox provider only offers ``prewarm`` and ``unwarm``. When to call them is this recipe's decision, made here:

* :func:`sandbox_requests` reads which image each sample of a batch or dataset will run in.
* :class:`WarmPools` turns the batches that are currently live into ``prewarm``/``unwarm`` calls, with optional
  non-blocking CRD prewarming (``VERL_SANDBOX_LOOKAHEAD_NONBLOCK=1``).
* :class:`LookaheadBatches` hands out training batches while warming up to ``VERL_SANDBOX_LOOKAHEAD_DEPTH`` future
  batches in the background, tracking fractional-step refills and enforcing an optional high-water cap on live
  handed-out batches (``VERL_SANDBOX_MAX_HANDED_OUT``).

Nothing here imports ``verl``, so the module can be tested without a trainer.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from uni_agent.sandbox.base import SandboxConfig
from uni_agent.tasks import TaskConfigResolver

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL") or "INFO")

GKE_PROVIDER = "gke_agent_sandbox"
_STEP_EPS = 1e-9

# One warm pool: the image plus the provider options (JSON) its sandboxes are created with.
PoolKey = tuple[str, str]


def _env_truthy(name: str, default: str = "0") -> bool:
    raw = os.getenv(name)
    value = default if raw is None or not raw.strip() else raw
    return value.strip().lower() in ("1", "true", "yes")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _task_of(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    tools_kwargs = row.get("tools_kwargs") or (row.get("extra_info") or {}).get("tools_kwargs") or {}
    task = tools_kwargs.get("task")
    return task if isinstance(task, Mapping) else None


def _sample_tasks(samples: Any) -> list[Mapping[str, Any]]:
    """Return the serialized task of every sample in a dataset, a batch, or a list of rows."""
    frame = getattr(samples, "dataframe", samples)
    if hasattr(frame, "iloc"):  # pandas.DataFrame
        return [task for row in frame.to_dict(orient="records") if (task := _task_of(row))]
    if not hasattr(frame, "keys"):  # a datasets.Dataset or a plain list of rows
        return [task for row in frame if (task := _task_of(row))]
    # A batch (TensorDict or dict) holds one column per field.
    for column in ("tools_kwargs", "extra_info"):
        try:
            values = frame[column]
        except KeyError:
            continue
        values = values.tolist() if hasattr(values, "tolist") else values
        values = [values] if isinstance(values, Mapping) else values
        tasks = [task for value in values if isinstance(value, Mapping) and (task := _task_of({column: value}))]
        if tasks:
            return tasks
    return []


def sandbox_requests(samples: Any, resolver: TaskConfigResolver, per_sample: int = 1) -> dict[PoolKey, int]:
    """Count the GKE sandboxes ``samples`` will ask for, ``per_sample`` for each sample.

    Each sample is resolved against the Task Config exactly as the task runner does, so the image (after
    ``image_map``) and the provider options are the ones its sandbox will really use.
    """
    counts: collections.Counter[PoolKey] = collections.Counter()
    for task in _sample_tasks(samples):
        sandbox = resolver.resolve(task).get("sandbox") or {}
        if sandbox.get("provider") != GKE_PROVIDER:
            continue
        config = SandboxConfig.model_validate(sandbox)
        if config.image:
            counts[(config.image, json.dumps(config.sandbox_kwargs, sort_keys=True))] += per_sample
    return dict(counts)


class WarmPools:
    """Keep warm what the live batches need, and nothing else.

    A batch is live from :meth:`start` to :meth:`finish`. A pool is sized to the sum of what the live batches ask
    for, and deleted once no live batch uses its image. ``prewarm`` and ``unwarm`` are the provider's calls; they
    block, so they run one at a time on a worker thread. A failed call is logged and training carries on, because a
    sandbox without a warm pool still starts, only slower.
    """

    def __init__(
        self,
        prewarm: Callable[..., Any],
        unwarm: Callable[..., Any],
        timeout: float | None = None,
        *,
        nonblock: bool | None = None,
    ) -> None:
        self._prewarm = prewarm
        self._unwarm = unwarm
        self._timeout = timeout
        self._nonblock = nonblock
        self._lock = threading.Lock()
        self._live: dict[str, dict[PoolKey, int]] = {}
        self._pending: dict[str, Future[None]] = {}
        self._warmed: dict[PoolKey, int] = {}  # only touched on the worker thread
        self._warmed_count: int = 0
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sandbox-warm")

    @property
    def nonblock(self) -> bool | None:
        """Explicit non-blocking override (``None`` defers to ``VERL_SANDBOX_LOOKAHEAD_NONBLOCK``)."""
        return self._nonblock

    def stats(self) -> tuple[int, int]:
        """Return thread-safe ``(live_batch_count, warmed_pool_count)``."""
        with self._lock:
            return len(self._live), self._warmed_count

    def start(self, batch_id: str, requests: Mapping[PoolKey, int]) -> None:
        """Start warming the pools for ``batch_id`` in the background."""
        with self._lock:
            self._live[batch_id] = dict(requests)
            self._pending[batch_id] = self._worker.submit(self._reconcile)

    def wait(self, batch_id: str) -> None:
        """Block until the warming started for ``batch_id`` has finished."""
        with self._lock:
            pending = self._pending.get(batch_id)
        if pending is not None:
            pending.result()

    def finish(self, batch_id: str) -> None:
        """Mark ``batch_id`` as done; pools no other live batch needs are deleted in the background."""
        with self._lock:
            self._pending.pop(batch_id, None)
            if self._live.pop(batch_id, None) is not None:
                self._worker.submit(self._reconcile)

    def close(self) -> None:
        """Delete every pool and stop the worker thread."""
        with self._lock:
            self._live.clear()
            self._pending.clear()
            done = self._worker.submit(self._reconcile)
        done.result()
        self._worker.shutdown()

    def _reconcile(self) -> None:
        with self._lock:
            wanted: collections.Counter[PoolKey] = collections.Counter()
            for requests in self._live.values():
                wanted.update(requests)
        grow: dict[str, dict[str, int]] = {}
        for (image, kwargs), replicas in wanted.items():
            if replicas > self._warmed.get((image, kwargs), 0):  # prewarm never shrinks a pool
                grow.setdefault(kwargs, {})[image] = replicas
        drop: dict[str, list[str]] = {}
        for image, kwargs in self._warmed:
            if (image, kwargs) not in wanted:
                drop.setdefault(kwargs, []).append(image)
        for kwargs, images in drop.items():
            try:
                self._unwarm(images, **json.loads(kwargs))
            except Exception:
                logger.warning("Could not delete %d sandbox warm pools", len(images), exc_info=True)
            for image in images:
                del self._warmed[(image, kwargs)]
        with self._lock:
            self._warmed_count = len(self._warmed)
        if self._nonblock is None:
            nonblock = _env_truthy("VERL_SANDBOX_LOOKAHEAD_NONBLOCK", "0")
        else:
            nonblock = bool(self._nonblock)
        for kwargs, images in grow.items():
            try:
                # Allow non-blocking CRD prewarm so on_sample_end and the reconciler thread
                # never stall on the slowest pod out of a batch.
                ready = self._prewarm(images, wait=not nonblock, timeout=self._timeout, **json.loads(kwargs))
            except Exception:
                logger.warning("Could not warm %d sandbox images; they will cold-start", len(images), exc_info=True)
                continue
            for image, replicas in images.items():
                self._warmed[(image, kwargs)] = replicas
            with self._lock:
                self._warmed_count = len(self._warmed)
                live_batches = len(self._live)
            logger.info(
                "[SANDBOX_LOOKAHEAD] prewarmed %d images (wait=%s, total_warmed=%d, live_batches=%d)",
                len(images),
                not nonblock,
                len(self._warmed),
                live_batches,
            )
            late = [image for image, ok in (ready or {}).items() if not ok]
            if late:
                logger.warning("%d of %d sandbox warm pools were not ready in time", len(late), len(images))


class LookaheadBatches:
    """Hand out training batches whose sandboxes are warm, while future batches warm in the background.

    ``fetch`` returns the next batch and ``requests_of`` the pools it needs. Batches are trained on in the order they
    were handed out, so call :meth:`finish_oldest` once per training step, when its rollouts have been sampled: it
    releases the pools of the oldest batches once every step they feed has been sampled.

    ``VERL_SANDBOX_LOOKAHEAD_DEPTH`` and ``VERL_SANDBOX_MAX_HANDED_OUT`` are parsed once at construction time;
    positive ``VERL_SANDBOX_MAX_HANDED_OUT`` values below ``2`` (i.e. ``1``) are floored to ``2`` so the currently
    sampling batch is not immediately evicted.
    """

    def __init__(
        self,
        fetch: Callable[[], Any],
        requests_of: Callable[[Any], Mapping[PoolKey, int]],
        pools: WarmPools,
        depth: int | None = None,
        *,
        wait_on_prime: bool = True,
        default_max_handed_out: int = 0,
        exhausted_exceptions: tuple[type[BaseException], ...] = (StopIteration,),
    ) -> None:
        self._fetch = fetch
        self._requests_of = requests_of
        self._pools = pools
        self._wait_on_prime = wait_on_prime
        self._default_max_handed_out = max(0, int(default_max_handed_out))
        self._exhausted_exceptions = exhausted_exceptions
        self._count = 0
        if depth is None:
            depth = _parse_int_env("VERL_SANDBOX_LOOKAHEAD_DEPTH", 1)
        self._depth = max(1, int(depth))
        raw_cap = _parse_int_env("VERL_SANDBOX_MAX_HANDED_OUT", self._default_max_handed_out)
        self._max_handed_out_cap = 0 if raw_cap <= 0 else max(2, raw_cap)
        self._ahead_queue: collections.deque[tuple[str, Any]] = collections.deque()
        self._handed_out: collections.deque[list[Any]] = collections.deque()  # [batch id, training steps left]
        self._fuse_evictions = 0
        self._step_calls = 0
        logger.info(
            "[SANDBOX_LOOKAHEAD] LookaheadBatches initialized "
            "(depth=%d, nonblock=%s, wait_on_prime=%s, max_handed_out=%d)",
            self._depth,
            os.getenv("VERL_SANDBOX_LOOKAHEAD_NONBLOCK") or ("1" if pools.nonblock else "0"),
            self._wait_on_prime,
            self._max_handed_out_cap,
        )

    def _fetch_ahead(self) -> None:
        self._count += 1
        batch_id = f"train_{self._count}"
        batch = self._fetch()
        self._pools.start(batch_id, self._requests_of(batch))
        self._ahead_queue.append((batch_id, batch))

    def _fill_ahead(self) -> None:
        while len(self._ahead_queue) < self._depth:
            try:
                self._fetch_ahead()
            except self._exhausted_exceptions:
                break

    def prime(self) -> None:
        """Fetch the first batch (preserving warmup prompt order) and optionally wait for its prewarm call."""
        if not self._ahead_queue:
            self._fetch_ahead()
        if self._wait_on_prime:
            self._pools.wait(self._ahead_queue[0][0])

    def _max_handed_out(self) -> int:
        return self._max_handed_out_cap

    def _evict_overflow_handed_out(self) -> None:
        """High-water safety fuse capping live handed-out batches."""
        max_handed = self._max_handed_out()
        if max_handed <= 0:
            return
        while len(self._handed_out) > max_handed:
            evicted = self._handed_out.popleft()
            self._fuse_evictions += 1
            logger.warning(
                "[SANDBOX_LOOKAHEAD_FUSE] Evicting overflow batch %s "
                "(steps_left=%.3f, cap=%d, handed_out_remaining=%d, total_evictions=%d)",
                evicted[0],
                float(evicted[1]),
                max_handed,
                len(self._handed_out),
                self._fuse_evictions,
            )
            self._pools.finish(evicted[0])

    def _log_step_state(self) -> None:
        live_batches, warmed_pools = self._pools.stats()
        steps_left = sum(float(e[1]) for e in self._handed_out)
        logger.info(
            "[SANDBOX_LOOKAHEAD_STATS] step=%d handed_out=%d (steps_left=%.3f) "
            "ahead=%d live_batches=%d warmed_pools=%d fuse_evictions=%d",
            self._step_calls,
            len(self._handed_out),
            steps_left,
            len(self._ahead_queue),
            live_batches,
            warmed_pools,
            self._fuse_evictions,
        )

    def next_batch(self) -> Any:
        """Return the oldest warmed batch and refill the lookahead queue to depth."""
        self.prime()
        batch_id, batch = self._ahead_queue.popleft()
        self._handed_out.append([batch_id, 1.0])
        self._evict_overflow_handed_out()
        self._fill_ahead()
        return batch

    def warm_now(self, batch: Any, steps: float) -> None:
        """Warm a batch that was fetched outside the lookahead and feeds ``steps`` training steps.

        The async trainer fetches its warm-up batches and stale-drop refills this way.
        After registering it (preserving exact prompt order), fill the lookahead queue to depth.
        """
        self._count += 1
        batch_id = f"extra_{self._count}"
        self._pools.start(batch_id, self._requests_of(batch))
        self._handed_out.append([batch_id, float(steps)])
        self._evict_overflow_handed_out()
        self._fill_ahead()
        self._pools.wait(batch_id)

    def finish_oldest(self) -> None:
        """Consume one sampled training step from ``_handed_out`` and release finished batches."""
        self._step_calls += 1
        self._evict_overflow_handed_out()
        if not self._handed_out:
            self._log_step_state()
            return

        # Consume exactly 1.0 step across handed-out entries so fractional stale-drop refills
        # (k / train_batch_size < 1.0) never leak WarmPools; integer-step batches behave identically.
        remaining = 1.0
        while remaining > _STEP_EPS and self._handed_out:
            oldest = self._handed_out[0]
            entry_steps = float(oldest[1])
            if entry_steps <= remaining + _STEP_EPS:
                remaining -= max(0.0, entry_steps)
                self._handed_out.popleft()
                self._pools.finish(oldest[0])
            else:
                oldest[1] = entry_steps - remaining
                remaining = 0.0
        self._log_step_state()
