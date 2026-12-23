from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from bidirl.scheduler.partition import TrainerChunkQueue
from bidirl.tests.test_borrow_lifecycle import load_actor, stub
from bidirl.tests.test_primary_authority import mesh_metadata
from bidirl.trainer.param_sync import validate_peer_topology


class LocalShard:
    def __init__(self, value):
        self.value = value
        self.grad = None
        self.requires_grad = True

    def contiguous(self):
        return self

    def numel(self):
        return 1

    def mul_(self, scale):
        self.value *= scale
        return self

    def add_(self, other):
        self.value += other.value


@pytest.mark.parametrize(("primary_size", "auxiliary_size"), [(4, 12), (12, 4)])
def test_asymmetric_workers_initialize_and_use_canonical_groups(
    worker_module, monkeypatch, primary_size, auxiliary_size
):
    topology = validate_peer_topology(mesh_metadata(primary_size, 4, 20000), mesh_metadata(auxiliary_size, 4, 30000))
    workers = ([], [])
    distributed = SimpleNamespace(rank=0, get_rank=lambda: distributed.rank)
    monkeypatch.setattr(worker_module.torch, "distributed", distributed, raising=False)
    initialization = []
    messages = {}
    broadcasts = []

    def initialize(address, port, rank, world_size, device):
        assert type(port) is int
        initialization.append(port)

        def broadcast(payload, *, src, stream):
            assert src == 0
            broadcasts.append((port, rank, world_size))
            if rank == src:
                messages[port] = payload.value
            else:
                payload.value = messages[port]

        return SimpleNamespace(broadcast=broadcast)

    monkeypatch.setattr(worker_module, "stateless_init_process_group", initialize)
    sizes = primary_size, auxiliary_size
    for side, (weights, gradients) in enumerate(topology.group_memberships()):
        for rank in range(sizes[side]):
            distributed.rank = rank
            worker = worker_module._BiDiRLSyncMixin()
            shard = LocalShard(10 + rank % 4 if side == 0 else -1)
            shard.grad = LocalShard(2 if side == 0 else 4)
            worker.actor = SimpleNamespace(
                engine=SimpleNamespace(
                    module=SimpleNamespace(parameters=lambda shard=shard: iter([shard])),
                    optimizer_zero_grad=lambda shard=shard: setattr(shard, "grad", None),
                )
            )
            worker._bidirl_peer_socket = SimpleNamespace(close=lambda: None)
            initialization.clear()
            worker.bidirl_init_peer_groups(weights, gradients, side == 0)
            assert initialization == [m[rank].port for m in (weights, gradients) if rank in m]
            workers[side].append((worker, shard))

    for side in workers:
        for worker, shard in side:
            worker.bidirl_sync_parameters()
    assert [shard.value for _, shard in workers[1]] == [10 + rank % 4 for rank in range(auxiliary_size)]
    assert len(broadcasts) == 4 + auxiliary_size

    broadcasts.clear()
    for side in reversed(workers):
        for worker, shard in side:
            worker._merge_paired_gradients(0.25, 0.75)
    assert [shard.grad.value for _, shard in workers[0]] == [3.5] * primary_size
    assert all(shard.grad is None for _, shard in workers[1][4:])
    assert len(broadcasts) == 4 + primary_size


@pytest.mark.parametrize(
    ("mesh_names", "shape", "coordinate", "expected"),
    [(("fsdp",), (4,), (3,), (0, 3, 1, 4)), (("ddp", "fsdp"), (3, 4), (2, 3), (2, 3, 3, 4))],
)
def test_worker_reports_mesh_coordinates(worker_module, monkeypatch, mesh_names, shape, coordinate, expected):
    worker = worker_module._BiDiRLSyncMixin()
    world_size = 4 * expected[2]
    monkeypatch.setattr(
        worker_module.torch,
        "distributed",
        SimpleNamespace(get_rank=lambda: world_size - 1, get_world_size=lambda: world_size),
        raising=False,
    )
    worker._get_node_ip = lambda: "127.0.0.1"
    mesh = SimpleNamespace(mesh_dim_names=mesh_names, shape=shape, ndim=len(shape), get_coordinate=lambda: coordinate)
    local = SimpleNamespace(shape=(3, 8), dtype="torch.bfloat16")
    worker.actor = SimpleNamespace(
        engine=SimpleNamespace(device_mesh=mesh, module=SimpleNamespace(named_parameters=lambda: [("weight", local)]))
    )
    metadata = worker.bidirl_mesh_metadata()
    worker._bidirl_peer_socket.close()
    assert (metadata.replica_id, metadata.shard_id, metadata.num_replicas, metadata.shard_size) == expected
    assert (metadata.rank, metadata.world_size, metadata.address) == (world_size - 1, world_size, "127.0.0.1")
    assert metadata.port > 0
    assert metadata.parameter_specs == (worker_module.ParameterSpec("weight", (3, 8), "torch.bfloat16"),)


@pytest.fixture
def worker_module(monkeypatch):
    stub(
        monkeypatch,
        "torch",
        Tensor=LocalShard,
        no_grad=nullcontext,
        empty_like=lambda tensor, **kwargs: LocalShard(None),
        zeros_like=lambda tensor, **kwargs: LocalShard(0),
        contiguous_format=object(),
        tensor=lambda data, **kwargs: data,
    )
    stub(monkeypatch, "torch.distributed.tensor", DTensor=type("DTensor", (), {}))
    stub(monkeypatch, "verl.experimental.separation.engine_workers", DetachActorWorker=object)
    stub(
        monkeypatch,
        "verl.single_controller.base.decorator",
        Dispatch=SimpleNamespace(ONE_TO_ALL=1),
        register=lambda **kwargs: lambda function: function,
        make_nd_compute_dataproto_dispatch_fn=lambda **kwargs: {},
        collect_all_to_all=lambda _, output: output,
    )
    stub(
        monkeypatch,
        "verl.utils",
        tensordict_utils=SimpleNamespace(
            get=lambda data, key: data[key],
            assign_non_tensor=lambda data, **metadata: data.update(metadata),
            get_tensordict=lambda *, tensor_dict: tensor_dict,
        ),
    )
    stub(
        monkeypatch,
        "verl.utils.device",
        get_device_name=lambda: "cpu",
        get_torch_device=lambda: SimpleNamespace(
            current_stream=lambda: None, current_device=lambda: 0, synchronize=lambda: None
        ),
    )
    stub(monkeypatch, "verl.utils.distributed", stateless_init_process_group=None)
    stub(monkeypatch, "verl.utils.tensordict_utils", maybe_fix_3d_position_ids=lambda data: None)
    return load_actor(monkeypatch, "bidirl.trainer.worker")


@pytest.mark.parametrize("primary", [True, False])
def test_worker_finishes_partition_before_explicit_parameter_sync(worker_module, primary):
    worker = (worker_module.BiDiRLPrimaryActorWorker if primary else worker_module.BiDiRLAuxiliaryActorWorker)()
    shard = LocalShard(8.0)
    broadcast_sources = []
    optimizer_inputs = []

    def backward(data, loss_fn, *, forward_only):
        shard.grad = LocalShard(2.0 if primary else 4.0)

    @contextmanager
    def train_mode(**kwargs):
        try:
            yield
        finally:
            shard.grad = None

    def broadcast_weight(payload, *, src, stream):
        assert src == 0
        broadcast_sources.append("weight")
        assert payload is shard  # Receives directly into the contiguous shard.
        if not primary:
            assert shard.grad is None
            payload.value = 9.0

    def broadcast_gradient(payload, *, src, stream):
        assert src == 0
        broadcast_sources.append("gradient")
        if primary:
            payload.value = 3.0
        else:
            assert payload is shard.grad  # Gradient is scaled in place.
            assert payload.value == 3.0

    worker.actor = SimpleNamespace(
        model_config={},
        loss_fn=lambda: None,
        engine_config=SimpleNamespace(
            use_dynamic_bsz=False, max_token_len_per_gpu=16, micro_batch_size_per_gpu=1, use_fused_kernels=False
        ),
        engine=SimpleNamespace(
            module=SimpleNamespace(parameters=lambda: iter([shard])),
            train_mode=train_mode,
            optimizer_zero_grad=lambda: setattr(shard, "grad", None),
            forward_backward_batch=backward,
            optimizer_step=lambda: optimizer_inputs.append(shard.grad.value),
            lr_scheduler_step=lambda: optimizer_inputs.append("lr"),
        ),
    )
    worker._bidirl_weight_group = SimpleNamespace(broadcast=broadcast_weight)
    worker._bidirl_grad_group = SimpleNamespace(broadcast=broadcast_gradient)
    worker._bidirl_is_primary = primary
    for last in (False, True):
        output = worker.bidirl_train_partition(
            {
                "bidirl_primary_weight": 0.25,
                "bidirl_auxiliary_weight": 0.75,
                "bidirl_update_lr_scheduler": last,
            }
        )
        assert output["grad_merge_s"] >= 0
        assert broadcast_sources == (["gradient"] if not last else ["gradient", "weight", "gradient"])
        if not last:
            worker.bidirl_sync_parameters()

    assert broadcast_sources == ["gradient", "weight", "gradient"]
    if primary:
        assert optimizer_inputs == [3.5, 3.5, "lr"]
    else:
        assert optimizer_inputs == []
        assert shard.grad is None
        assert shard.value == 9.0


@pytest.mark.parametrize(
    "mode",
    ["token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm", "seq-mean-token-mean"],
)
def test_lazy_pull_and_tail_merge_match_full_batch_gradient(worker_module, mode):
    # Different response lengths, interior mask holes and one entirely empty chunk.
    rows = [
        [(0.031 * (i - 17) + token * 0.17, i >= 8 and (i + token) % 3 != 0) for token in range(1 + i % 7)]
        for i in range(64)
    ]
    total_tokens = sum(use for row in rows for _, use in row)
    horizon = 7
    theta = 0.73

    def reference_loss(parameter):
        valid = [[(parameter * value + 0.2) ** 2 for value, use in row if use] for row in rows]
        if mode == "token-mean":
            return sum(sum(row) for row in valid) / total_tokens
        if mode == "seq-mean-token-mean":
            return sum(sum(row) / len(row) for row in valid if row) / len(rows)
        total = sum(sum(row) for row in valid) / len(rows)
        return total / horizon if mode == "seq-mean-token-sum-norm" else total

    expected = (reference_loss(theta + 1e-5) - reference_loss(theta - 1e-5)) / 2e-5
    broadcasts = []
    optimizer_inputs = []
    enters = []
    exits = []

    def build_worker(side):
        cls = worker_module.BiDiRLPrimaryActorWorker if side == 0 else worker_module.BiDiRLAuxiliaryActorWorker
        worker = cls()
        shard = LocalShard(theta)

        @contextmanager
        def train_mode(*, disable_auto_offload):
            assert disable_auto_offload == (side == 1)
            enters.append(side)
            try:
                yield
            finally:
                exits.append(side)
                shard.grad = None  # v0.8.0 clears gradients on context exit.

        def loss_fn(*, model_output, data, dp_group):
            mask = data["mask"]
            sums = [
                sum(gradient for gradient, use in zip(row, keep, strict=True) if use)
                for row, keep in zip(model_output, mask, strict=True)
            ]
            if mode == "token-mean":
                return sum(sums) / data["batch_num_tokens"]
            if mode == "seq-mean-token-mean":
                sums = [grad / max(sum(keep), 1) for grad, keep in zip(sums, mask, strict=True)]
            denominator = data["global_batch_size"]
            if mode == "seq-mean-token-sum-norm":
                denominator *= horizon
            return sum(sums) / denominator

        def backward(chunk, loss_function, *, forward_only):
            assert not forward_only
            assert side in enters and side not in exits
            # Model the engine's chunk DP reduction and two micro backwards.
            chunk_tokens = sum(use for row in chunk["rows"] for _, use in row)
            for start in range(0, len(chunk["rows"]), 4):
                micro = chunk["rows"][start : start + 4]
                mask = [[use for _, use in row] for row in micro]
                derivative = [[2 * value * (theta * value + 0.2) for value, _ in row] for row in micro]
                metadata = dict(mask=mask, batch_num_tokens=chunk_tokens, global_batch_size=chunk["global_batch_size"])
                contribution = loss_function(model_output=derivative, data=metadata, dp_group=None)
                if shard.grad is None:
                    shard.grad = LocalShard(0.0)
                shard.grad.value += contribution

        def broadcast(payload, *, src, stream):
            assert src == 0
            if side == 1:
                broadcasts.append(payload.value)
            else:
                payload.value = broadcasts[0]

        worker.actor = SimpleNamespace(
            model_config={},
            loss_fn=loss_fn,
            engine_config=SimpleNamespace(
                use_dynamic_bsz=True, max_token_len_per_gpu=16, micro_batch_size_per_gpu=1, use_fused_kernels=False
            ),
            engine=SimpleNamespace(
                module=SimpleNamespace(parameters=lambda: iter([shard])),
                train_mode=train_mode,
                optimizer_zero_grad=lambda: setattr(shard, "grad", None),
                forward_backward_batch=backward,
                optimizer_step=lambda: optimizer_inputs.append(shard.grad.value),
                lr_scheduler_step=lambda: optimizer_inputs.append("lr"),
            ),
        )
        worker._bidirl_grad_group = SimpleNamespace(broadcast=broadcast)
        worker._bidirl_is_primary = side == 0
        return worker, shard

    workers = [build_worker(side) for side in (0, 1)]
    queue = TrainerChunkQueue(len(rows), divisors=(4, 4), chunk_caps=(8, 8))
    chunks = [0, 0]
    assigned = []
    for side in (0, 1, 0, 1, 0, 0, 1, 0, 0, 1):
        selection = queue.pull(side, rates=(2.0, 1.0), backlog_s=(0.0, 0.0))
        if selection is None:
            continue
        chunks[side] += 1
        assigned.extend(selection)
        workers[side][0].bidirl_accumulate_chunk(
            {
                "rows": [rows[index] for index in selection],
                "global_batch_size": len(rows),
                "bidirl_logical_tokens": total_tokens if mode == "token-mean" else None,
            }
        )

    assert sorted(assigned) == list(range(len(rows)))
    assert chunks[0] > chunks[1] > 1
    assert queue.tail_counts is not None and all(queue.tail_counts)
    assert enters == [0, 1] and exits == []
    assert broadcasts == optimizer_inputs == []
    for side in (1, 0):
        workers[side][0].bidirl_finish_chunks(update_lr_scheduler=True)
    assert optimizer_inputs == [pytest.approx(expected, rel=0, abs=1e-6), "lr"]
    assert len(broadcasts) == 1
    assert exits == [1, 0]
    assert all(shard.grad is None for _, shard in workers)


def test_abort_cannot_acknowledge_a_train_context_that_failed_to_close(worker_module):
    worker = worker_module.BiDiRLAuxiliaryActorWorker()

    @contextmanager
    def train_mode():
        yield
        raise RuntimeError("context cleanup failed")

    worker._bidirl_chunk_context = ExitStack()
    worker._bidirl_chunk_context.enter_context(train_mode())
    with pytest.raises(RuntimeError, match="context cleanup failed"):
        worker.bidirl_abort_chunks()
    with pytest.raises(RuntimeError, match="did not close"):
        worker.bidirl_abort_chunks()
