import pytest

from bidirl.scheduler import find_divisible_tail, split_divisible_tail, split_ranges, split_tail


def test_tail_split_balances_predicted_completion():
    split = split_tail(samples=10, primary_rate=2.0, auxiliary_rate=1.0)
    assert split.counts == (7, 3)
    assert split.predicted_seconds == 3.5


def test_ranges_preserve_order_and_worker_divisors():
    assert split_ranges(12, 8, divisor=4) == ((0, 8), (8, 12))
    with pytest.raises(ValueError, match="divisible"):
        split_ranges(10, 7, divisor=2)


def test_divisible_tail_balances_only_valid_non_empty_partitions():
    split = split_divisible_tail(
        16,
        primary_rate=3.0,
        auxiliary_rate=1.0,
        primary_divisor=4,
        auxiliary_divisor=4,
    )
    assert split.counts == (12, 4)
    with pytest.raises(ValueError, match="no non-empty"):
        split_divisible_tail(6, 1.0, 1.0, primary_divisor=4, auxiliary_divisor=4)


def test_divisible_tail_admission_declines_an_undersized_batch():
    assert find_divisible_tail(4, 1.0, 1.0, primary_divisor=4, auxiliary_divisor=4) is None


def test_lazy_pull_gives_fast_pool_more_chunks_and_balances_tail():
    from bidirl.scheduler.partition import TrainerChunkQueue

    pending = TrainerChunkQueue(samples=256, divisors=(8, 8), chunk_caps=(32, 32))
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 0)) == range(0, 32)
    assert pending.pull(1, rates=(2, 1), backlog_s=(16, 0)) == range(32, 64)
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 16)) == range(64, 96)
    assert pending.pull(1, rates=(2, 1), backlog_s=(0, 0)) == range(96, 128)
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 32)) == range(128, 160)
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 16)) == range(160, 192)

    # The auxiliary's 32-s backlog has just cleared. Among the 8-sample
    # quanta, a 40:24 split yields max(20, 24)=24 s, the lowest makespan.
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 0)) == range(192, 224)
    assert pending.pull(1, rates=(2, 1), backlog_s=(16, 0)) == range(232, 256)
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 8)) == range(224, 232)
    assert pending.pull(1, rates=(2, 1), backlog_s=(0, 0)) is None
    assert pending.tail_counts == (40, 24)


def test_tail_counts_inflight_work_at_the_time_of_the_split():
    from bidirl.scheduler.partition import TrainerChunkQueue

    pending = TrainerChunkQueue(samples=48, divisors=(8, 8), chunk_caps=(16, 16))
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 0)) == range(0, 16)
    # The first two dispatches use the cap, so both pools start right away.
    assert pending.pull(1, rates=(2, 1), backlog_s=(8, 0)) == range(16, 32)
    assert pending.pull(0, rates=(2, 1), backlog_s=(0, 8)) == range(32, 48)
    assert pending.tail_counts == (16, 0)


@pytest.mark.parametrize(("divisors", "expected"), [((4, 12), (128, 384)), ((12, 4), (384, 128)), ((8, 8), (256, 256))])
def test_static_split_matches_pool_capacity(divisors, expected):
    split = split_divisible_tail(512, *divisors, primary_divisor=divisors[0], auxiliary_divisor=divisors[1])
    assert split.counts == expected


@pytest.mark.parametrize(
    ("samples", "divisors", "caps"),
    [
        (512, (4, 12), (64, 192)),
        (512, (12, 4), (192, 64)),
        (44, (4, 12), (24, 12)),
        (38, (6, 10), (18, 10)),
    ],
)
@pytest.mark.parametrize("fast_side", [0, 1])
def test_asymmetric_lazy_pull_keeps_tail_feasible(samples, divisors, caps, fast_side):
    from bidirl.scheduler.partition import TrainerChunkQueue

    queue = TrainerChunkQueue(samples, divisors, caps)
    chunks = [[], []]
    rates = (4, 1) if fast_side == 0 else (1, 4)

    def pull(side):
        chunk = queue.pull(side, rates=rates, backlog_s=(0, 0))
        if chunk:
            assert len(chunk) % divisors[side] == 0
            assert len(chunk) <= caps[side]
            chunks[side].extend(chunk)
        return chunk

    assert pull(0)
    assert pull(1)
    for side in (fast_side, 1 - fast_side):
        while pull(side):
            pass
    assert sorted(chunks[0] + chunks[1]) == list(range(samples))
