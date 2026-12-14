from bidirl.runtime import ChunkState, LeaseRegistry, LeaseState


def test_epochs_increase_and_late_completion_is_rejected():
    registry = LeaseRegistry()
    first = registry.acquire("rollout", "trainer")
    registry.activate(first)
    running = registry.register_chunk(first)
    queued = registry.register_chunk(first)
    registry.start(first, running)

    revocation = registry.revoke(first)

    assert revocation.cancelled == (queued,)
    assert revocation.must_finish == (running,)
    assert not registry.finish(first, running)
    assert registry.state_of(running) is ChunkState.REJECTED
    assert registry.release(first)
    assert not registry.release(first)
    second = registry.acquire("rollout", "trainer")
    assert second.epoch == first.epoch + 1


def test_activation_and_release_are_fail_closed():
    registry = LeaseRegistry()
    lease = registry.acquire("trainer", "rollout")
    assert registry.lease_state(lease) is LeaseState.PREPARING
    registry.activate(lease)
    chunk = registry.register_chunk(lease)
    registry.start(lease, chunk)
    assert registry.finish(lease, chunk)
    assert registry.state_of(chunk) is ChunkState.FINISHED
