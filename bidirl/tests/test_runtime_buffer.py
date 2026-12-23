from bidirl.runtime import BoundedTaskBuffer, OperationEvent, TaskState, TraceCollector


def test_buffer_backpressure_and_requeue_only_submitted_tasks():
    buffer = BoundedTaskBuffer(capacity=2)
    first = buffer.put("first")
    second = buffer.put("second")
    assert first is not None and second is not None
    assert buffer.put("overflow") is None
    assert buffer.submit_next() == first
    assert buffer.requeue_not_running() == (first.task_id,)
    assert buffer.state_of(first.task_id) is TaskState.QUEUED


def test_trace_collector_is_bounded_and_accounts_for_drops():
    collector = TraceCollector(capacity=2)
    for index in range(3):
        collector.record(OperationEvent("actor_update", "compute", float(index), chunk_id=index))

    assert [event.chunk_id for event in collector.snapshot()] == [1, 2]
    assert collector.dropped == 1
