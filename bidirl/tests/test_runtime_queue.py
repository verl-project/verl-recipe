from dataclasses import dataclass

from bidirl.runtime import PromptGroupStore, StalenessPolicy


@dataclass(frozen=True)
class Group:
    group_id: str
    model_version: int
    complete: bool = True


def test_only_complete_groups_are_visible_and_ack_is_exactly_once():
    store = PromptGroupStore(capacity=4)
    assert not store.publish(Group("partial", model_version=3, complete=False))
    assert store.publish(Group("fresh", model_version=3))

    reservation = store.reserve(count=1, training_version=3, staleness=0)

    assert [item.group_id for item in reservation.items] == ["fresh"]
    assert store.ack(reservation.token) == 1
    assert store.ack(reservation.token) == 0


def test_release_returns_items_once_and_fractional_policy_caps_stale_share():
    store = PromptGroupStore(capacity=6)
    store.extend(
        [
            Group("fresh-0", 3),
            Group("stale-0", 2),
            Group("fresh-1", 3),
            Group("stale-1", 2),
        ]
    )
    reservation = store.reserve(count=4, training_version=3, staleness=0.5)
    versions = [item.model_version for item in reservation]
    assert StalenessPolicy(0.5).accepts_batch(versions, training_version=3)
    assert store.release(reservation) == 4
    assert store.release(reservation) == 0
    assert store.available_count == 4


def test_capacity_never_evicts_reserved_work():
    store = PromptGroupStore(capacity=1)
    store.publish(Group("reserved", 1))
    reservation = store.reserve(1, training_version=1, staleness=0)

    assert not store.publish(Group("new", 1))
    assert store.dropped_count == 1
    assert store.commit(reservation)[0].group_id == "reserved"
