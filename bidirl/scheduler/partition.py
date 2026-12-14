"""Divisor-safe, tail-aware workload partitioning."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkloadSplit:
    primary_samples: int
    auxiliary_samples: int
    predicted_seconds: float

    @property
    def counts(self) -> tuple[int, int]:
        return self.primary_samples, self.auxiliary_samples


def trainer_chunk_cap(
    samples: int,
    *,
    divisor: int,
    world_size: int,
    total_world_size: int,
    micro_batch_size: int,
    configured_size: int | None,
) -> int:
    """Align a pool's chunk cap with its dispatch quantum."""

    if configured_size is not None and configured_size <= 0:
        raise ValueError("bidirl.trainer.chunk_size must be positive")
    target = (
        configured_size
        if configured_size is not None
        else max(world_size * micro_batch_size * 2, samples * world_size // (2 * total_world_size))
    )
    return max(divisor, target // divisor * divisor)


class TrainerChunkQueue:
    """Share pending ranges while preserving a feasible split for both pools."""

    def __init__(self, samples: int, divisors: tuple[int, int], chunk_caps: tuple[int, int]):
        if (
            samples <= sum(chunk_caps)
            or any(divisor <= 0 or cap <= 0 or cap % divisor for divisor, cap in zip(divisors, chunk_caps, strict=True))
            or not any(_divisible_primary_counts(samples, divisors, divisors))
        ):
            raise ValueError("lazy pull requires a divisible batch larger than two safe chunks")
        self._samples = samples
        self._divisors = divisors
        self._caps = chunk_caps
        self._minimum = list(divisors)  # Reserve at least one chunk for each pool.
        self._cursor = 0
        self._tails: list[range] | None = None
        self.tail_counts: tuple[int, int] | None = None

    def pull(self, side: int, *, rates: tuple[float, float], backlog_s: tuple[float, float]) -> range | None:
        remaining = self._samples - self._cursor
        cap = self._caps[side]
        if self._tails is None:
            if not remaining:
                return None
            counts = list(_divisible_primary_counts(remaining, self._divisors, tuple(self._minimum)))
            available = counts[-1] if side == 0 else remaining - counts[0]
            if any(self._minimum) or (remaining > sum(self._caps) and available >= cap):
                # Subtracting from one feasible partition leaves another
                # feasible partition of the outstanding ranges.
                end = self._cursor + min(cap, available)
                chunk = range(self._cursor, end)
                self._cursor = end
                if chunk:
                    self._minimum[side] = 0
                return chunk or None

            def score(primary: int) -> tuple[float, float]:
                primary_eta = backlog_s[0] + primary / rates[0]
                auxiliary_eta = backlog_s[1] + (remaining - primary) / rates[1]
                return max(primary_eta, auxiliary_eta), abs(primary_eta - auxiliary_eta)

            primary = min(counts, key=score)
            boundary = self._cursor + primary
            self._tails = [range(self._cursor, boundary), range(boundary, self._samples)]
            self.tail_counts = primary, remaining - primary
        tail = self._tails[side]
        self._tails[side] = tail[cap:]
        return tail[:cap] or None


def _divisible_primary_counts(samples: int, divisors: tuple[int, int], minimum: tuple[int, int]):
    primary_divisor, auxiliary_divisor = divisors
    return (
        primary
        for primary in range(minimum[0], samples - minimum[1] + 1, primary_divisor)
        if (samples - primary) % auxiliary_divisor == 0
    )


def split_tail(samples: int, primary_rate: float, auxiliary_rate: float) -> WorkloadSplit:
    if samples < 0:
        raise ValueError("samples must be non-negative")
    if primary_rate <= 0 or auxiliary_rate <= 0:
        raise ValueError("worker rates must be positive")
    candidates = []
    for primary in range(samples + 1):
        auxiliary = samples - primary
        completion = max(primary / primary_rate, auxiliary / auxiliary_rate)
        candidates.append((completion, abs(primary - auxiliary), -primary, primary, auxiliary))
    completion, _, _, primary, auxiliary = min(candidates)
    return WorkloadSplit(primary, auxiliary, completion)


def find_divisible_tail(
    samples: int,
    primary_rate: float,
    auxiliary_rate: float,
    *,
    primary_divisor: int,
    auxiliary_divisor: int,
) -> WorkloadSplit | None:
    """Return a safe non-empty split, or ``None`` when borrowing cannot help."""

    if samples <= 0:
        raise ValueError("samples must be positive")
    if primary_rate <= 0 or auxiliary_rate <= 0:
        raise ValueError("worker rates must be positive")
    if primary_divisor <= 0 or auxiliary_divisor <= 0:
        raise ValueError("worker divisors must be positive")
    candidates = []
    divisors = primary_divisor, auxiliary_divisor
    for primary in _divisible_primary_counts(samples, divisors, divisors):
        auxiliary = samples - primary
        completion = max(primary / primary_rate, auxiliary / auxiliary_rate)
        candidates.append((completion, abs(primary - auxiliary), -primary, primary, auxiliary))
    if not candidates:
        return None
    completion, _, _, primary, auxiliary = min(candidates)
    return WorkloadSplit(primary, auxiliary, completion)


def split_divisible_tail(
    samples: int,
    primary_rate: float,
    auxiliary_rate: float,
    *,
    primary_divisor: int,
    auxiliary_divisor: int,
) -> WorkloadSplit:
    """Balance a tail while preserving both worker groups' dispatch quanta."""

    split = find_divisible_tail(
        samples,
        primary_rate,
        auxiliary_rate,
        primary_divisor=primary_divisor,
        auxiliary_divisor=auxiliary_divisor,
    )
    if split is None:
        raise ValueError("no non-empty divisor-safe split exists")
    return split


def split_ranges(total: int, primary_count: int, *, divisor: int) -> tuple[tuple[int, int], tuple[int, int]]:
    if total < 0 or not 0 <= primary_count <= total:
        raise ValueError("invalid workload counts")
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    if primary_count % divisor or (total - primary_count) % divisor:
        raise ValueError("both partitions must be divisible by the worker quantum")
    return (0, primary_count), (primary_count, total)
