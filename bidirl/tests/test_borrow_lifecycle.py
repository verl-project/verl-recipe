"""CPU tests of the recipe actors with local stand-ins for Ray and veRL."""

import ast
import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Optional

import pytest

from bidirl.models.rate import OnlineBorrowProfile, OnlineRate
from bidirl.scheduler import AdmissionPolicy, BidirectionalCoordinator, BorrowDirection, DirectionConfig, SchedulerMode

ROOT = Path(__file__).resolve().parents[1]


class Remote:
    def __init__(self, callback):
        self.remote = callback


def stub(monkeypatch, name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def load_actor(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath(*name.split(".")[1:]).with_suffix(".py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def rollouter_modules(monkeypatch):
    class BaseRollouter:
        async def _should_pause_generation(self):
            return False

        async def _process_single_sample_streaming(self, published):
            if await published:
                self.total_generated_samples += 1

    class BaseClient:
        def __init__(self, config, load_balancer_handle):
            self.config = config
            self._load_balancer = load_balancer_handle

        async def _acquire_server(self, request_id):
            return await self.balance.acquire_server(request_id)

    stub(monkeypatch, "ray", remote=lambda cls=None, **kwargs: cls or (lambda cls: cls))
    stub(monkeypatch, "torch")
    stub(monkeypatch, "verl.utils", normalize_token_ids=list)
    stub(monkeypatch, "verl.utils.rollout_trace", rollout_trace_op=lambda method: method)
    stub(
        monkeypatch,
        "verl.workers.rollout.llm_server",
        GlobalRequestLoadBalancer=SimpleNamespace(__ray_actor_class__=LocalLoadBalancer),
    )
    stub(
        monkeypatch,
        "verl.experimental.fully_async_policy.fully_async_rollouter",
        FullyAsyncAgentLoopManager=object,
        FullyAsyncLLMServerClient=BaseClient,
        FullyAsyncLLMServerManager=object,
        FullyAsyncRollouter=SimpleNamespace(__ray_actor_class__=BaseRollouter),
    )
    stub(monkeypatch, "verl.workers.rollout.vllm_rollout.vllm_async_server", vLLMHttpServer=object, vLLMReplica=object)

    def token_output(**fields):
        defaults = dict(log_probs=None, routed_experts=None, stop_reason=None, extra_fields={}, num_preempted=None)
        return SimpleNamespace(**(defaults | fields))

    stub(monkeypatch, "verl.workers.rollout.replica", TokenOutput=token_output)
    server = load_actor(monkeypatch, "bidirl.rollout.server_manager")
    rollouter = load_actor(monkeypatch, "bidirl.rollout.rollouter")
    return rollouter, server


class LocalLoadBalancer:
    def __init__(self, servers):
        self._servers = dict(servers)
        self._inflight_requests = dict.fromkeys(servers, 0)
        self._request_id_to_server = {}

    def add_servers(self, servers):
        self._servers.update(servers)
        self._inflight_requests.update(dict.fromkeys(servers, 0))

    def remove_servers(self, server_ids):
        for server in server_ids:
            self._servers.pop(server, None)
            self._inflight_requests.pop(server, None)

    def acquire_server(self, session):
        server = self._request_id_to_server.get(session)
        if server not in self._servers:
            server = min(self._inflight_requests, key=self._inflight_requests.__getitem__)
            self._request_id_to_server[session] = server
        self._inflight_requests[server] += 1
        return server, self._servers[server]

    def release_server(self, server):
        if server in self._servers:
            self._inflight_requests[server] -= 1


def local_balancer_handle(balancer):
    def remote(method):
        async def call(*args, **kwargs):
            return method(*args, **kwargs)

        return Remote(call)

    return SimpleNamespace(
        **{
            name: remote(getattr(balancer, name))
            for name in (
                "acquire_tracked",
                "release_tracked",
                "abandon_retry",
                "select_rebalance",
                "cancel_rebalance",
                "remove_servers",
                "finish_window",
            )
        }
    )


def rollout_window(cls, events, *, partial=True, fail=None):
    class Replica:
        server_address = "standalone"
        server_handle = object()

        async def abort_for_handoff(self):
            events.append("abort")
            return 2

        async def drain_for_auxiliary(self):
            events.append("drain")

        async def sleep_for_auxiliary(self):
            events.append("sleep")
            if fail == "sleep":
                raise RuntimeError("sleep failed")

        async def wake_after_auxiliary(self):
            events.append("wake")

        async def resume_generation(self):
            events.append("resume backend")

    replica = Replica()
    owner = cls()
    owner.required_samples = 2
    owner.total_generated_samples = 0
    owner.config = SimpleNamespace(
        async_training=SimpleNamespace(partial_rollout=partial),
        bidirl=SimpleNamespace(
            rollout=SimpleNamespace(trainer_borrow_drain_timeout_s=0.01),
            directions=SimpleNamespace(trainer_on_rollout=True),
            scheduler=SimpleNamespace(require_rollout_headroom=True, ema_alpha=0.25),
        ),
    )
    owner.set_bidirl_runtime(SimpleNamespace(assert_current=lambda lease: None))
    owner.paused = False
    owner.active_tasks = set()
    owner.lock = asyncio.Lock()
    owner._resume_event = asyncio.Event()
    owner._resume_event.set()

    async def remove(*, server_ids):
        assert owner.paused
        assert await owner._should_pause_generation()
        events.append("unpublish")

    async def add(*, servers):
        assert owner.paused
        events.append("publish")

    owner.llm_server_manager = SimpleNamespace(
        get_replicas=lambda: [replica],
        global_load_balancer=SimpleNamespace(remove_servers=Remote(remove), add_servers=Remote(add)),
        alive_replicas={},
    )
    return owner


def test_partial_rollout_handoff_does_not_wait_for_a_client_that_resumes_after_publish(rollouter_modules):
    rollouter, _ = rollouter_modules

    async def run():
        events = []
        owner = rollout_window(rollouter.BiDiRLRollouter, events)
        finished = asyncio.Event()
        task = asyncio.create_task(finished.wait())
        owner.active_tasks.add(task)
        try:
            async with owner.lock:  # v0.8.0 can hold this lock while waiting for the client.
                result = await asyncio.wait_for(owner.begin_trainer_borrow(None), 0.2)
            assert result["replicas"] == 1
            assert result["aborted_requests"] == 2
            assert {"drain_s", "sleep_s"} <= result.keys()
            assert not task.done()
            assert events == ["unpublish", "abort", "drain", "sleep"]
            assert (await owner.end_trainer_borrow(None))["wake_s"] >= 0
            assert events[-3:] == ["wake", "resume backend", "publish"]
            assert owner._resume_event.is_set()
        finally:
            finished.set()
            await task

    asyncio.run(run())


def test_non_partial_rollout_times_out_without_abort_or_sleep(rollouter_modules):
    rollouter, _ = rollouter_modules

    async def run():
        events = []
        owner = rollout_window(rollouter.BiDiRLRollouter, events, partial=False)
        finished = asyncio.Event()
        task = asyncio.create_task(finished.wait())
        owner.active_tasks.add(task)
        try:
            result = await asyncio.wait_for(owner.begin_trainer_borrow(None), 0.2)
            assert result["replicas"] == 0
            assert result["drain_s"] > 0
            assert events == []
            assert owner._resume_event.is_set()
        finally:
            finished.set()
            await task

    asyncio.run(run())


def test_failed_reverse_sleep_rolls_back_the_handoff(rollouter_modules):
    rollouter, _ = rollouter_modules

    async def run():
        events = []
        owner = rollout_window(rollouter.BiDiRLRollouter, events, fail="sleep")
        with pytest.raises(RuntimeError, match="sleep failed"):
            await owner.begin_trainer_borrow(None)
        assert events == ["unpublish", "abort", "drain", "sleep", "wake", "resume backend", "publish"]
        assert owner._resume_event.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("supports_tags", [True, False])
def test_standalone_sleep_preserves_weights_and_wake_supports_both_signatures(rollouter_modules, supports_tags):
    _, server_module = rollouter_modules
    server = server_module.BiDiRLVLLMHttpServer()
    server.node_rank = 0
    server.config = SimpleNamespace(free_cache_engine=True)
    events = []

    async def sleep(*, level):
        events.append(("sleep", level))

    async def wake_tagged(*, tags):
        events.append(("wake", tags))

    async def wake_untagged():
        events.append(("wake", None))

    async def clear_kv_cache():
        events.append(("clear", None))

    server.engine = SimpleNamespace(sleep=sleep, wake_up=wake_tagged if supports_tags else wake_untagged)
    server._get_wake_up_tags = lambda: ["kv_cache", "weights"]
    server.clear_kv_cache = clear_kv_cache

    async def run():
        await server.bidirl_sleep_for_auxiliary()
        await server.bidirl_wake_after_auxiliary()

    asyncio.run(run())
    assert events == [("sleep", 1), ("wake", ["kv_cache", "weights"] if supports_tags else None), ("clear", None)]


@pytest.fixture
def trainer_module(monkeypatch):
    class BaseTrainer:
        async def _get_samples_from_queue(self):
            return await self.collect()

        def _update_actor(self, batch):
            return self.update_primary(batch)

    stub(monkeypatch, "ray", remote=lambda **kwargs: lambda cls: cls, get=lambda result: result)
    stub(
        monkeypatch,
        "verl.experimental.fully_async_policy.fully_async_trainer",
        FullyAsyncTrainer=SimpleNamespace(__ray_actor_class__=BaseTrainer),
    )
    stub(monkeypatch, "verl.trainer.distillation.losses", is_distillation_enabled=bool)
    stub(monkeypatch, "verl.workers.utils.padding", left_right_2_no_padding=lambda data: data)
    stub(
        monkeypatch,
        "verl.utils",
        tensordict_utils=SimpleNamespace(
            get=lambda data, key: data[key],
            make_iterator=lambda data, *, epochs, **kwargs: (
                batch for _ in range(epochs) for batch in data.mini_batches
            ),
            index_select_tensor_dict=lambda data, indices: data.select(indices),
            assign_non_tensor=lambda data, **info: data.update(info),
        ),
    )
    stub(monkeypatch, "verl", DataProto=SimpleNamespace(from_single_dict=lambda **result: SimpleNamespace(**result)))
    return load_actor(monkeypatch, "bidirl.trainer.trainer")


def new_trainer(trainer_module):
    trainer = trainer_module.BiDiRLTrainer()
    trainer._bidirl_rollout_lease = "rollout"
    trainer._bidirl_trainer_lease = "trainer"
    trainer._bidirl_hybrid_resource_ids = ("hybrid_0",)
    trainer._bidirl_standalone_replica_count = 1
    trainer._assert_current_lease = lambda lease: None
    trainer._admit = lambda *args, **kwargs: kwargs["block_reason"] is None
    trainer.current_param_version = 1
    trainer.global_steps = 2
    trainer.required_samples = 4
    trainer.metrics = {}
    trainer.metrics_aggregator = SimpleNamespace(aggregation_rules={})
    trainer.config = {
        "async_training": SimpleNamespace(staleness_threshold=1.0),
        "actor_rollout_ref": SimpleNamespace(
            actor=SimpleNamespace(
                ppo_mini_batch_size=4,
                ppo_epochs=1,
                data_loader_seed=17,
                shuffle=False,
                loss_agg_mode="token-mean",
                policy_loss={},
                fsdp_config={},
            ),
            rollout=SimpleNamespace(n=1),
        ),
        "bidirl": SimpleNamespace(
            scheduler=SimpleNamespace(
                primary_samples_per_second=1,
                auxiliary_samples_per_second=1,
                rollout_primary_samples_per_second=1,
                rollout_auxiliary_samples_per_second=1,
                online_profiling=False,
                ema_alpha=0.25,
                profiler_warmup_steps=1,
                probe_interval=20,
                zero_gain_probe_interval=4,
                require_rollout_headroom=True,
                trainer_min_headroom_ratio=1.0,
                switch_cost=SimpleNamespace(switch_in=2, synchronize=3, switch_out=2),
                memory_required_gib=0,
                memory_free_gib=10,
                model_confidence=1,
            )
        ),
    }

    class Config(dict):
        __getattr__ = dict.__getitem__

    trainer.config = Config(trainer.config)

    async def queue_size():
        return 0

    trainer.message_queue_client = SimpleNamespace(
        get_queue_size=queue_size, queue_actor=SimpleNamespace(get_queue_size=Remote(lambda: trainer.required_samples))
    )
    trainer.rollouter = SimpleNamespace(get_bidirl_rollout_status=Remote(rollout_busy))
    return trainer


async def rollout_busy():
    return {"finished": False, "idle": False}


@pytest.mark.parametrize(
    ("hybrid_count", "standalone_count", "expected_auxiliary"),
    [(4, 4, 0.25), (4, 8, 0.125), (4, 12, 1 / 12), (12, 4, 0.75)],
)
def test_forward_first_probe_projects_rate_from_replica_counts(
    trainer_module, hybrid_count, standalone_count, expected_auxiliary
):
    trainer = new_trainer(trainer_module)
    trainer.config.bidirl.scheduler.online_profiling = True
    direction = BorrowDirection.TRAIN_TO_ROLLOUT
    trainer.set_bidirl_runtime(
        None,
        rollout_lease="rollout",
        hybrid_resource_ids=tuple(f"hybrid_{index}" for index in range(hybrid_count)),
        standalone_replica_count=standalone_count,
    )
    profile = trainer._profile(direction)

    assert trainer._rates(direction) == (1.0, 1.0)
    profile.primary.observe(1, 4.0)
    assert trainer._rates(direction) == pytest.approx((0.25, expected_auxiliary))
    profile.combined.observe(1, 2.0)
    assert trainer._rates(direction) == (0.25, 0.25)


@pytest.mark.parametrize("warmup_steps", [0, 1, 2])
def test_forward_profiler_uses_only_steady_primary_and_combined_windows(trainer_module, monkeypatch, warmup_steps):
    trainer = new_trainer(trainer_module)
    del trainer._admit
    scheduler = trainer.config.bidirl.scheduler
    scheduler.online_profiling = True
    scheduler.profiler_warmup_steps = warmup_steps
    coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_rollout_on_trainer=True), AdmissionPolicy(SchedulerMode.RATE_BASED)
    )
    trainer.set_bidirl_runtime(
        coordinator, rollout_lease="rollout", hybrid_resource_ids=("hybrid_0",), standalone_replica_count=1
    )
    trainer.required_samples = 100
    activated_steps = []
    wait_times = [95.0] * warmup_steps + [50.0, 25.0, 25.0]
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    async def update_weights(**kwargs):
        pass

    async def activate(*args):
        activated_steps.append(trainer.global_steps)
        return 1

    async def revoke(*args):
        return {}

    async def collect():
        clock.now += wait_times[trainer.global_steps - 1]
        return 0, SimpleNamespace(meta_info={"fully_async/total_wait_time": 1.0})

    trainer.collect = collect
    trainer.hybrid_checkpoint_manager = SimpleNamespace(update_weights=update_weights)
    trainer.actor_rollout_wg = SimpleNamespace(to=lambda *args, **kwargs: None)
    trainer.rollouter = SimpleNamespace(
        activate_borrowed_replicas=Remote(activate),
        revoke_borrowed_replicas=Remote(revoke),
        get_bidirl_rollout_status=Remote(rollout_busy),
    )

    for step in range(1, warmup_steps + 4):
        trainer.global_steps = step
        trainer.metrics.clear()
        asyncio.run(trainer._get_samples_from_queue())
        if step <= warmup_steps:
            assert trainer.metrics["bidirl/rollout/profiler/warmup_skipped_windows"] == 1

    expected_cold_activation = [1] if warmup_steps else []
    assert activated_steps == [*expected_cold_activation, warmup_steps + 2, warmup_steps + 3]
    assert trainer.metrics["bidirl/rollout/admission/rate_gain_total"] == 1
    assert trainer.metrics["bidirl/rollout/admission/primary_rate"] == 2
    assert trainer.metrics["bidirl/rollout/admission/combined_rate"] == 4
    assert trainer.metrics["bidirl/rollout/admission/aux_rate"] == 2


@pytest.mark.parametrize(
    ("queue_before", "queue_after", "collect_s", "expected_rate"),
    [(6, 4, 28.85, 14 / 28.85), (16, 7, 14.0, 0.5), (16, 0, 1.0, None), (16, 1, 0.049, None)],
)
def test_forward_combined_rate_uses_net_production_and_collection_wall_time(
    trainer_module, monkeypatch, queue_before, queue_after, collect_s, expected_rate
):
    trainer = new_trainer(trainer_module)
    trainer.required_samples = 16
    profile = OnlineBorrowProfile()
    profile.primary.observe(1, 4.0)
    trainer._bidirl_profiles = {BorrowDirection.TRAIN_TO_ROLLOUT: profile}
    queue_sizes = iter((0, queue_before, queue_after))
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    async def queue_size():
        return next(queue_sizes)

    async def update_weights(**kwargs):
        clock.now += 7.7

    async def activate(*args):
        return 1

    async def revoke(*args):
        return {}

    async def collect():
        clock.now += collect_s
        return 0, SimpleNamespace(meta_info={"fully_async/total_wait_time": 1.0})

    trainer.collect = collect
    trainer.message_queue_client.get_queue_size = queue_size
    trainer.hybrid_checkpoint_manager = SimpleNamespace(update_weights=update_weights)
    trainer.actor_rollout_wg = SimpleNamespace(to=lambda *args, **kwargs: None)
    trainer.rollouter.activate_borrowed_replicas = Remote(activate)
    trainer.rollouter.revoke_borrowed_replicas = Remote(revoke)

    asyncio.run(trainer._get_samples_from_queue())

    assert trainer.metrics["bidirl/rollout/collect_s"] == pytest.approx(collect_s)
    if expected_rate is None:
        assert profile.combined.value is None
    else:
        assert profile.combined.value == pytest.approx(expected_rate)


@pytest.mark.parametrize("failure", [None, "weights", "cpu", "activate", "collect", "revoke"])
def test_forward_window_requires_rollout_release_before_reloading_actor(trainer_module, monkeypatch, failure, caplog):
    trainer = new_trainer(trainer_module)
    profile = OnlineBorrowProfile()
    trainer._bidirl_profiles = {BorrowDirection.TRAIN_TO_ROLLOUT: profile}
    events = []
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    def record(stage):
        events.append(stage)
        if failure == stage:
            raise RuntimeError(stage)

    async def update_weights(*, global_steps):
        record("weights")

    async def activate(*args):
        record("activate")
        return 1

    async def collect():
        record("collect")
        clock.now += 1.0
        return 0, SimpleNamespace(meta_info={})

    queue_sizes = iter((0, 2, 0))

    async def queue_size():
        return next(queue_sizes)

    async def revoke(*args):
        record("revoke")
        return {
            "revoked_replicas": 1,
            "aborted_requests": 3,
            "rebalanced_requests": 2,
            "hybrid_quota_throttled_requests": 5,
            "handoff_returned_requests": 3,
            "handoff_pending_requests": 1,
            "standalone/assigned_requests": 4,
            "standalone/completed_requests": 4,
            "hybrid/assigned_requests": 2,
            "hybrid/completed_requests": 2,
        }

    trainer.collect = collect
    trainer.message_queue_client.get_queue_size = queue_size
    trainer.hybrid_checkpoint_manager = SimpleNamespace(update_weights=update_weights)
    trainer.actor_rollout_wg = SimpleNamespace(to=lambda device, **kwargs: record(device))
    trainer.rollouter = SimpleNamespace(
        activate_borrowed_replicas=Remote(activate),
        revoke_borrowed_replicas=Remote(revoke),
        get_bidirl_rollout_status=Remote(rollout_busy),
    )

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            asyncio.run(trainer._get_samples_from_queue())
        assert trainer.metrics["bidirl/rollout/borrow_cancellations"] == 1
        assert profile.costs is None
        assert profile.combined.value is None
    else:
        asyncio.run(trainer._get_samples_from_queue())
        assert trainer.metrics["bidirl/rollout/borrow_windows"] == 1
        assert trainer.metrics["bidirl/rollout/revoked_replicas"] == 1
        assert trainer.metrics["bidirl/rollout/aborted_requests"] == 3
        assert trainer.metrics["bidirl/rollout/rebalanced_requests"] == 2
        assert trainer.metrics["bidirl/rollout/hybrid_quota_throttled_requests"] == 5
        assert trainer.metrics["bidirl/rollout/handoff_returned_requests"] == 3
        assert trainer.metrics["bidirl/rollout/handoff_pending_requests"] == 1
        assert trainer.metrics["bidirl/rollout/standalone/completed_requests"] == 4
        assert trainer.metrics["bidirl/rollout/hybrid/completed_requests"] == 2
        assert profile.combined.value == 2.0
        assert profile.costs == (
            sum(trainer.metrics[f"bidirl/rollout/{key}_s"] for key in ("update_weights", "actor_offload", "activate")),
            0.0,
            sum(trainer.metrics[f"bidirl/rollout/{key}_s"] for key in ("revoke_sleep", "actor_reload")),
        )
        assert all(
            trainer.metrics[f"bidirl/rollout/{phase}_s"] >= 0
            for phase in ("update_weights", "actor_offload", "activate", "collect", "revoke_sleep", "actor_reload")
        )
    if failure == "revoke":
        assert events[-1] == "revoke"
        assert "device" not in events
        assert "hybrid rollout release unconfirmed" in caplog.text
    else:
        assert events[-2:] == ["revoke", "device"]


class MiniBatch(dict):
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows),)
        # Dense veRL loss_mask has padded width and may contain masked holes.
        super().__init__(loss_mask=self, global_batch_size=len(rows))

    def select(self, indices):
        result = MiniBatch([self.rows[index] for index in indices])
        result["global_batch_size"] = self["global_batch_size"]
        return result

    def sum(self):
        count = sum(sum(mask) for _, mask in self.rows)
        return SimpleNamespace(item=lambda: count)


@pytest.mark.parametrize(
    ("combined_rate", "reason"), [(None, "initial_auxiliary_probe"), (10.77, "periodic_auxiliary_probe")]
)
@pytest.mark.parametrize(
    ("world_sizes", "ppo_epochs", "expected"),
    [((4, 4), 1, (256, 256)), ((4, 12), 1, (128, 384)), ((4, 12), 2, (256, 768)), ((12, 4), 1, (384, 128))],
)
def test_reverse_probe_reports_static_sample_split(
    trainer_module, monkeypatch, combined_rate, reason, world_sizes, ppo_epochs, expected
):
    trainer = new_trainer(trainer_module)
    del trainer._admit
    coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_trainer_on_rollout=True), AdmissionPolicy(SchedulerMode.RATE_BASED)
    )
    trainer.config.actor_rollout_ref.actor.ppo_mini_batch_size = 32
    trainer.config.actor_rollout_ref.actor.ppo_epochs = ppo_epochs
    trainer.config.actor_rollout_ref.rollout.n = 8
    rows = [(None, [1])] * (32 * 8)
    batch = rows * 2
    batch_td = SimpleNamespace(shape=(len(batch),), mini_batches=[MiniBatch(rows), MiniBatch(rows)])
    trainer._prepare_actor_batch = lambda data: (batch_td, len(rows))
    partition_sizes = [[], []]

    def train(side, partition):
        partition_sizes[side].append(len(partition.rows))
        return [{"compute_s": 0.0, "grad_merge_s": 0.0}]

    trainer.actor_rollout_wg = SimpleNamespace(
        world_size=world_sizes[0],
        bidirl_sync_parameters=lambda: [],
        bidirl_train_partition=lambda data: train(0, data),
    )
    auxiliary = SimpleNamespace(
        world_size=world_sizes[1],
        worker_names=("aux",),
        bidirl_load=lambda: None,
        bidirl_offload=lambda: None,
        bidirl_sync_parameters=lambda: [],
        bidirl_train_partition=lambda data: train(1, data),
    )
    monkeypatch.setattr(trainer_module, "prime_worker_mesh", lambda *args: None)
    trainer.set_bidirl_runtime(coordinator, auxiliary, trainer_lease="trainer")
    profile = OnlineBorrowProfile()
    profile.primary.value = 10.77
    profile.combined.value = combined_rate
    trainer._bidirl_profiles = {BorrowDirection.ROLLOUT_TO_TRAINER: profile}
    trainer.rollouter.begin_trainer_borrow = Remote(lambda lease: {"replicas": 1, "drain_s": 0.0})
    trainer.rollouter.end_trainer_borrow = Remote(lambda lease: {"wake_s": 0.0})

    metrics = trainer._update_actor(batch).meta_info["metrics"]

    assert tuple(map(sum, partition_sizes)) == expected
    for side, count in zip(("primary", "auxiliary"), expected, strict=True):
        key = f"bidirl/trainer/{side}_samples"
        assert metrics[key] == [count]
        assert f"actor/bidirl_{side}_samples" not in metrics
        rules = trainer.metrics_aggregator.aggregation_rules
        assert [rule for rule, keys in rules.items() for metric in keys if metric == key] == ["sum"]
    assert trainer.metrics[f"bidirl/trainer/admission/{reason}_total"] == 1
    expected_aux_rate = 10.77 * (world_sizes[1] / world_sizes[0]) if combined_rate is None else 0.0
    assert trainer.metrics["bidirl/trainer/admission/aux_rate"] == expected_aux_rate


def test_reverse_profiler_skips_cold_compute_and_switching_costs(trainer_module, monkeypatch):
    trainer = new_trainer(trainer_module)
    del trainer._admit
    trainer.config.bidirl.scheduler.online_profiling = True
    trainer.config.actor_rollout_ref.actor.ppo_mini_batch_size = 100
    trainer.required_samples = 100
    coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_trainer_on_rollout=True), AdmissionPolicy(SchedulerMode.RATE_BASED)
    )
    trainer.set_bidirl_runtime(coordinator, trainer_lease="trainer")

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    batch = [(None, [1])] * 100
    batch_td = SimpleNamespace(shape=(100,), mini_batches=[MiniBatch(batch)])
    trainer._prepare_actor_batch = lambda data: (batch_td, 100)
    events = []

    def update_primary(data):
        events.append((trainer.global_steps, "primary"))
        clock.now += 50.0
        return SimpleNamespace(meta_info={"metrics": {}})

    def begin(lease):
        events.append((trainer.global_steps, "combined"))
        clock.now += 30.0 if trainer.global_steps == 1 else 1.0
        return {"replicas": 1, "drain_s": 0.0}

    def end(lease):
        clock.now += 30.0 if trainer.global_steps == 1 else 1.0
        return {"wake_s": 0.0}

    phase_timings = [{"compute_s": 0.0, "grad_merge_s": 0.0}]

    def train_primary(partition):
        clock.now += 95.0 if trainer.global_steps == 1 else 25.0
        return phase_timings

    trainer.update_primary = update_primary
    trainer.actor_rollout_wg = SimpleNamespace(
        world_size=1, bidirl_sync_parameters=lambda: [], bidirl_train_partition=train_primary
    )
    trainer._bidirl_auxiliary_actor_wg = SimpleNamespace(
        world_size=1,
        worker_names=("aux",),
        bidirl_load=lambda: None,
        bidirl_offload=lambda: None,
        bidirl_sync_parameters=lambda: [],
        bidirl_train_partition=lambda partition: phase_timings,
    )
    trainer.rollouter.begin_trainer_borrow = Remote(begin)
    trainer.rollouter.end_trainer_borrow = Remote(end)

    for step in range(1, 5):
        trainer.global_steps = step
        trainer.metrics.clear()
        trainer._update_actor(batch)
        if step == 1:
            assert trainer.metrics["bidirl/trainer/profiler/warmup_skipped_windows"] == 1

    assert events == [(1, "combined"), (2, "primary"), (3, "combined"), (4, "combined")]
    assert trainer.metrics["bidirl/trainer/admission/rate_gain_total"] == 1
    assert trainer.metrics["bidirl/trainer/admission/primary_rate"] == 2
    assert trainer.metrics["bidirl/trainer/admission/combined_rate"] == 4
    assert trainer.metrics["bidirl/trainer/admission/aux_rate"] == 2
    assert trainer.metrics["bidirl/trainer/admission/switch_cost_s"] == 2


def test_forward_eof_skips_entire_switch_and_drains_the_sentinel(trainer_module):
    trainer = new_trainer(trainer_module)
    del trainer._admit
    trainer._bidirl_coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_rollout_on_trainer=True), AdmissionPolicy(SchedulerMode.RATE_BASED)
    )
    trainer._bidirl_profiles = {BorrowDirection.TRAIN_TO_ROLLOUT: OnlineBorrowProfile()}

    async def eof():
        return {"finished": True, "idle": True}

    async def collect():
        return None, None

    trainer.rollouter = SimpleNamespace(get_bidirl_rollout_status=Remote(eof))
    trainer.collect = collect
    assert asyncio.run(trainer._get_samples_from_queue()) == (None, None)
    assert trainer.metrics["bidirl/rollout/admission/rollout_eof_total"] == 1
    assert "bidirl/rollout/borrow_windows" not in trainer.metrics


def test_forward_activation_checks_for_eof_again_after_waking_hybrid(rollouter_modules):
    rollouter, _ = rollouter_modules
    owner = rollout_window(rollouter.BiDiRLRollouter, [])

    async def run():
        owner._bidirl_stream_started = True
        processor = asyncio.get_running_loop().create_future()
        owner.processor_task = processor

        async def wake():
            processor.set_result(None)

        async def resume():
            pass

        owner.llm_server_manager = SimpleNamespace(
            hybrid_replicas={"hybrid": SimpleNamespace(wake_up=wake, resume_generation=resume)}
        )
        assert await owner.activate_borrowed_replicas("lease", ["hybrid"]) == 0
        assert (await owner.get_bidirl_rollout_status())["finished"]

    owner.active_tasks = set()
    asyncio.run(run())


def test_rollouter_rate_uses_complete_group_spans_and_discards_interrupted_cohorts(rollouter_modules, monkeypatch):
    rollouter, _ = rollouter_modules
    owner = rollout_window(rollouter.BiDiRLRollouter, [])
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(rollouter, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    async def run():
        async def start():
            published = asyncio.get_running_loop().create_future()
            task = asyncio.create_task(owner._process_single_sample_streaming(published))
            await asyncio.sleep(0)
            return task, published

        async def complete(sample, *, success=True):
            task, published = sample
            published.set_result(success)
            await task

        before_borrow = await start()
        clock.now = 1.0
        await owner.begin_trainer_borrow("lease")
        clock.now = 80.0
        await owner.end_trainer_borrow("lease")
        await complete(before_borrow)
        first = await start()
        clock.now = 81.0
        dropped = await start()
        await complete(dropped, success=False)
        second = await start()
        clock.now = 129.0
        await complete(second)
        # The consumer starts here and only sees the final second of work.
        assert (await owner.get_bidirl_rollout_status())["standalone_groups_per_s"] is None
        clock.now = 130.0
        await complete(first)
        assert (await owner.get_bidirl_rollout_status())["standalone_groups_per_s"] == pytest.approx(2 / 50)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("queue_size", "idle", "staleness", "ratio", "require_headroom", "admitted"),
    [
        (0, False, 1.0, 1.0, True, False),
        (64, False, 1.0, 1.0, True, True),
        (0, True, 1.0, 1.0, True, True),
        (5, False, 0.1, 1.0, True, False),
        (6, False, 0.1, 1.0, True, True),
        (1, False, 0.1, 0.03125, True, False),
        (2, False, 0.1, 0.03125, True, True),
        (0, False, 0.1, 0.0, True, True),
        (0, False, 0.1, 1.0, False, True),
        (0, False, 0.0, 1.0, True, False),
        (1, False, 0.0, 1.0, True, True),
    ],
)
def test_reverse_admission_requires_rollout_headroom_or_real_idle(
    trainer_module, queue_size, idle, staleness, ratio, require_headroom, admitted
):
    trainer = new_trainer(trainer_module)
    trainer.required_samples = 64
    trainer.config.async_training.staleness_threshold = staleness
    trainer.config.bidirl.scheduler.trainer_min_headroom_ratio = ratio
    trainer.config.bidirl.scheduler.require_rollout_headroom = require_headroom
    del trainer._admit
    trainer._bidirl_coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_trainer_on_rollout=True), AdmissionPolicy(SchedulerMode.RATE_BASED)
    )
    trainer.actor_rollout_wg = SimpleNamespace(world_size=1)
    trainer._bidirl_auxiliary_actor_wg = SimpleNamespace(world_size=1, worker_names=("aux",))
    trainer.message_queue_client.queue_actor.get_queue_size = Remote(lambda: queue_size)
    begin_calls = []

    def begin(lease):
        begin_calls.append(lease)
        return {"replicas": 0, "drain_s": 5.0}

    trainer.rollouter = SimpleNamespace(
        get_bidirl_rollout_status=Remote(lambda: {"finished": False, "idle": idle}),
        begin_trainer_borrow=Remote(begin),
    )
    trainer.update_primary = lambda data: SimpleNamespace(meta_info={"metrics": {}})
    trainer._update_actor([None] * 100)
    assert begin_calls == (["trainer"] if admitted else [])
    assert trainer.metrics["bidirl/trainer/admission/queue_size"] == queue_size
    assert trainer.metrics["bidirl/trainer/admission/t_no_s"] == 100
    assert trainer.metrics["bidirl/trainer/admission/t_joint_s"] == 50
    assert trainer.metrics["bidirl/trainer/admission/switch_cost_s"] == 7
    reason = "rate_gain" if admitted else "rollout_queue_headroom"
    assert trainer.metrics[f"bidirl/trainer/admission/{reason}_total"] == 1


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("token-mean", 8 / 3),
        ("seq-mean-token-mean", 13 / 6),
        ("seq-mean-token-sum", 4.0),
        ("seq-mean-token-sum-norm", 4 / 3),
    ],
)
def test_reverse_partition_matches_single_pool_gradient_and_reports_all_phases(
    trainer_module, monkeypatch, mode, expected
):
    trainer = new_trainer(trainer_module)
    wall_times = iter((0.0, 4.0, 9.0, 15.0))
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(perf_counter=lambda: next(wall_times)))
    profile = OnlineBorrowProfile()
    trainer._bidirl_profiles = {BorrowDirection.ROLLOUT_TO_TRAINER: profile}
    trainer.config.actor_rollout_ref.actor.loss_agg_mode = mode
    # Gradient of a linear token loss. The two equally sized pools contain
    # 2 vs 4 valid tokens, and the shared sequence denominator includes a
    # fully masked sample. The padded horizon is 3 for both sides.
    rows = [
        ([1, 100, 3], [1, 0, 1]),
        ([100, 100, 100], [0, 0, 0]),
        ([3, 2, 3], [1, 1, 1]),
        ([4, 100, 100], [1, 0, 0]),
    ]
    batch = SimpleNamespace(shape=(8,), mini_batches=[MiniBatch(rows), MiniBatch(rows)])
    trainer._prepare_actor_batch = lambda data: (batch, 4)
    trainer._bidirl_versions = SimpleNamespace(mark_auxiliary=lambda version: None)
    events = []
    weighted = [[], []]

    def train(side, partition):
        seq_sums = [
            sum(value for value, use in zip(values, mask, strict=True) if use) for values, mask in partition.rows
        ]
        if mode == "token-mean":
            grad = sum(seq_sums) / partition.sum().item()
        else:
            if mode == "seq-mean-token-mean":
                seq_sums = [
                    total / max(sum(mask), 1) for total, (_, mask) in zip(seq_sums, partition.rows, strict=True)
                ]
            grad = sum(seq_sums) / partition["global_batch_size"]
            if mode == "seq-mean-token-sum-norm":
                grad /= 3
        weight = partition[f"bidirl_{'primary' if side == 0 else 'auxiliary'}_weight"]
        weighted[side].append(grad * weight)
        events.append((side, partition["bidirl_update_lr_scheduler"]))
        return [{"compute_s": 1.0, "grad_merge_s": 1.0}]

    trainer.actor_rollout_wg = SimpleNamespace(
        world_size=1,
        bidirl_sync_parameters=lambda: events.append(("sync", 0)) or [],
        bidirl_train_partition=lambda data: train(0, data),
    )
    trainer._bidirl_auxiliary_actor_wg = SimpleNamespace(
        world_size=1,
        worker_names=("aux",),
        bidirl_load=lambda: events.append("load"),
        bidirl_offload=lambda: events.append("offload"),
        bidirl_sync_parameters=lambda: events.append(("sync", 1)) or [],
        bidirl_train_partition=lambda data: train(1, data),
    )
    trainer.rollouter = SimpleNamespace(
        begin_trainer_borrow=Remote(
            lambda lease: {"replicas": 1, "drain_s": 1.0, "sleep_s": 2.0, "aborted_requests": 3}
        ),
        end_trainer_borrow=Remote(lambda lease: events.append("wake") or {"replicas": 1, "wake_s": 4.0}),
    )

    metrics = trainer._update_actor(rows * 2).meta_info["metrics"]
    assert [sum(parts) for parts in zip(*weighted, strict=True)] == pytest.approx([expected, expected])
    assert events == [
        "load",
        ("sync", 0),
        ("sync", 1),
        (0, False),
        (1, False),
        ("sync", 0),
        ("sync", 1),
        (0, True),
        (1, True),
        "offload",
        "wake",
    ]
    assert all(
        metrics[f"bidirl/trainer/{phase}_s"][0] >= 0
        for phase in ("drain", "sleep", "aux_load", "param_sync", "compute", "grad_merge", "aux_offload", "wake")
    )
    assert metrics["bidirl/trainer/drain_s"] == [1.0]
    assert metrics["bidirl/trainer/sleep_s"] == [2.0]
    switch_in, compute, switch_out = (
        metrics[f"bidirl/trainer/{phase}_wall_s"][0] for phase in ("switch_in", "compute", "switch_out")
    )
    assert (switch_in, compute, switch_out) == (4.0, 5.0, 6.0)
    assert metrics["actor/bidirl_borrow_window_s"] == [switch_in + compute + switch_out]
    assert metrics["bidirl/trainer/compute_s"] == [2.0]
    assert metrics["bidirl/trainer/grad_merge_s"] == [2.0]
    assert profile.combined.value == 8 / compute
    assert profile.costs == (switch_in, 0.0, switch_out)
    assert metrics["bidirl/trainer/wake_s"] == [4.0]


@pytest.mark.parametrize("world_sizes", [(8, 8), (4, 12), (12, 4)])
def test_chunked_actor_pulls_after_all_ranks_finish_and_merges_once(trainer_module, monkeypatch, world_sizes):
    trainer = new_trainer(trainer_module)
    trainer.config.bidirl.trainer = SimpleNamespace(dynamic_chunking=True, chunk_size=16)
    mini_batch_size = 144
    trainer.config.actor_rollout_ref.actor.ppo_mini_batch_size = mini_batch_size
    trainer.config.bidirl.scheduler.auxiliary_samples_per_second = None
    trainer._bidirl_versions = SimpleNamespace(mark_auxiliary=lambda version: None)
    trainer._bidirl_chunk_rates = (OnlineRate(), OnlineRate())
    rows = [(i, [1, i % 2]) for i in range(mini_batch_size)]
    batch = SimpleNamespace(shape=(mini_batch_size * 2,), mini_batches=[MiniBatch(rows), MiniBatch(rows)])
    trainer._prepare_actor_batch = lambda data: (batch, mini_batch_size)

    clock = SimpleNamespace(now=0.0)
    inflight = [set(), set()]
    assigned = [[], []]
    finishes = []

    def accumulate(side, payload):
        assert not inflight[side]
        assert len(payload.rows) % world_sizes[side] == 0
        assert payload["bidirl_logical_tokens"] == 216
        assigned[side].extend(i for i, _ in payload.rows)
        duration = len(payload.rows) / (2 if side == 0 else 1)
        refs = [
            (clock.now + duration - 0.25, side, duration - 0.25),
            (clock.now + duration, side, duration),
        ]
        inflight[side].update(refs)
        return refs

    def wait(refs, *, num_returns):
        assert num_returns == 1
        ref = min(refs)
        clock.now = max(ref[0], clock.now)
        return [ref], [pending for pending in refs if pending != ref]

    def resolve(ref):
        if not isinstance(ref, tuple):
            return ref
        _, side, duration = ref
        inflight[side].remove(ref)
        return duration

    def finish(side, **flags):
        assert not any(inflight)
        finishes.append((side, flags))
        # Historical merge waits must never be folded into the observed chunk rate.
        return [{"compute_s": 1.0, "grad_merge_s": 30.0, "param_sync_s": 0.0}]

    def group(side):
        return SimpleNamespace(
            world_size=world_sizes[side],
            worker_names=("aux",),
            bidirl_load=lambda: None,
            bidirl_offload=lambda: None,
            bidirl_sync_parameters=lambda: finishes.append(("sync", side)) or [],
            bidirl_accumulate_chunk=lambda payload: accumulate(side, payload),
            bidirl_finish_chunks=lambda **flags: finish(side, **flags),
        )

    monkeypatch.setattr(trainer_module.ray, "wait", wait, raising=False)
    monkeypatch.setattr(trainer_module.ray, "get", resolve)
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    trainer.actor_rollout_wg = group(0)
    trainer._bidirl_auxiliary_actor_wg = group(1)
    trainer.rollouter.begin_trainer_borrow = Remote(lambda lease: {"replicas": 1, "drain_s": 0.0})
    trainer.rollouter.end_trainer_borrow = Remote(lambda lease: {"wake_s": 0.0})

    assert trainer._rates(BorrowDirection.ROLLOUT_TO_TRAINER) == (1.0, world_sizes[1] / world_sizes[0])
    metrics = trainer._update_actor(rows * 2).meta_info["metrics"]

    assert sorted(assigned[0] + assigned[1]) == sorted(list(range(mini_batch_size)) * 2)
    assert metrics["bidirl/trainer/primary_samples"] == [len(assigned[0])]
    assert metrics["bidirl/trainer/auxiliary_samples"] == [len(assigned[1])]
    assert metrics["bidirl/trainer/primary_chunks"][0] > metrics["bidirl/trainer/auxiliary_chunks"][0] > 1
    assert metrics["bidirl/trainer/tail_splits"] == [2]
    assert metrics["bidirl/trainer/primary_chunk_rate"] == [2.0]
    assert metrics["bidirl/trainer/auxiliary_chunk_rate"] == [1.0]
    assert metrics["bidirl/trainer/chunk_finish_skew_s"][0] <= 16.0
    intermediate = {"update_lr_scheduler": False}
    final = {"update_lr_scheduler": True}
    assert finishes == [
        ("sync", 0),
        ("sync", 1),
        (0, intermediate),
        (1, intermediate),
        ("sync", 0),
        ("sync", 1),
        (0, final),
        (1, final),
    ]


@pytest.mark.parametrize(
    ("gen_s", "primary_s", "joint_s", "borrows"), [(3, 79, 45, 3), (50, 23, 12, 0), (None, 79, 45, 0)]
)
def test_empty_queue_admits_continuous_training_bound_borrows_and_keeps_small_batch_static(
    trainer_module, monkeypatch, gen_s, primary_s, joint_s, borrows
):
    trainer = new_trainer(trainer_module)
    del trainer._admit
    trainer._bidirl_rollout_lease = None
    trainer._bidirl_coordinator = BidirectionalCoordinator(
        DirectionConfig(allow_trainer_on_rollout=True), AdmissionPolicy(SchedulerMode.RATE_BASED)
    )
    trainer.required_samples = 16
    trainer.config.bidirl.trainer = SimpleNamespace(dynamic_chunking=True, chunk_size=8)
    actor = trainer.config.actor_rollout_ref.actor
    actor.ppo_mini_batch_size = 16
    trainer.config.actor_rollout_ref.rollout.n = 2
    trainer._bidirl_versions = SimpleNamespace(mark_auxiliary=lambda version: None)
    profile = OnlineBorrowProfile()
    profile.primary.observe(32, primary_s)
    profile.combined.observe(32, joint_s)
    collection_profile = OnlineBorrowProfile()
    collection_profile.primary.observe(16, 1)
    trainer._bidirl_profiles = {
        BorrowDirection.ROLLOUT_TO_TRAINER: profile,
        BorrowDirection.TRAIN_TO_ROLLOUT: collection_profile,
    }
    rows = [(i, [1]) for i in range(32)]
    batch = SimpleNamespace(shape=(32,), mini_batches=[MiniBatch(rows)])
    trainer._prepare_actor_batch = lambda data: (batch, 32)

    clock = SimpleNamespace(now=0.0)
    updates = []
    partitions = []
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    async def collect():
        # All but the final second of production overlaps earlier work.
        clock.now += 1.0
        return 0, rows

    def update_primary(data):
        clock.now += primary_s
        updates.append("primary")

    def train(side, partition):
        if side == 0:
            clock.now += joint_s
        partitions.append((side, len(partition.rows)))
        return [{"compute_s": 0.0, "grad_merge_s": 0.0}]

    trainer.collect = collect
    trainer.update_primary = update_primary
    trainer.message_queue_client.queue_actor.get_queue_size = Remote(lambda: 0)
    trainer.rollouter.get_bidirl_rollout_status = Remote(
        lambda: {"idle": False, "standalone_groups_per_s": 16 / gen_s if gen_s is not None else None}
    )
    trainer.rollouter.begin_trainer_borrow = Remote(
        lambda lease: updates.append("borrow") or {"replicas": 1, "drain_s": 0.0}
    )
    trainer.rollouter.end_trainer_borrow = Remote(lambda lease: {"wake_s": 0.0})
    trainer.actor_rollout_wg = SimpleNamespace(
        world_size=8, bidirl_sync_parameters=lambda: [], bidirl_train_partition=lambda data: train(0, data)
    )
    trainer._bidirl_auxiliary_actor_wg = SimpleNamespace(
        world_size=8,
        worker_names=("aux",),
        bidirl_load=lambda: None,
        bidirl_offload=lambda: None,
        bidirl_sync_parameters=lambda: [],
        bidirl_train_partition=lambda data: train(1, data),
    )

    for step in range(3, 6):
        trainer.global_steps = step
        _, collected = asyncio.run(trainer._get_samples_from_queue())
        trainer._update_actor(collected)
        assert trainer.metrics["bidirl/trainer/admission/estimated_rollout_stall_s"] == pytest.approx(gen_s or 0)
        assert trainer.metrics["bidirl/trainer/admission/headroom_bypassed"] == int(bool(borrows))

    assert updates == ["borrow"] * borrows + ["primary"] * (3 - borrows)
    assert partitions == [(0, 16), (1, 16)] * borrows
    if borrows:
        assert trainer.metrics["bidirl/trainer/admission/t_joint_s"] == pytest.approx(joint_s + gen_s)
    else:
        assert trainer.metrics["bidirl/trainer/admission/rollout_queue_headroom_total"] == 3


def test_partial_client_waits_for_republished_routes_and_surfaces_other_errors(rollouter_modules):
    rollouter, _ = rollouter_modules
    config = SimpleNamespace(
        async_training=SimpleNamespace(partial_rollout=True),
        bidirl=SimpleNamespace(directions=SimpleNamespace(trainer_on_rollout=True)),
    )
    client = rollouter.BiDiRLLLMServerClient(config)
    requests = []

    async def acquire(request_id):
        requests.append(request_id)
        if len(requests) == 1:
            raise RuntimeError("No available servers in load balancer")
        if len(requests) == 3:
            raise RuntimeError("load balancer failed")
        return "replica", "server"

    client.balance = SimpleNamespace(acquire_server=acquire)

    async def run():
        assert await client._acquire_server("sticky-id") == ("replica", "server")
        with pytest.raises(RuntimeError, match="load balancer failed"):
            await client._acquire_server("sticky-id")

    asyncio.run(run())
    assert requests == ["sticky-id", "sticky-id", "sticky-id"]


@pytest.mark.parametrize(
    ("partial", "enabled", "limit", "moved"),
    [(True, True, 64, 6), (True, True, 3, 3), (False, True, 64, 0), (True, False, 64, 0)],
)
def test_forward_rebalance_moves_only_budgeted_requests_and_resumes_their_prefix(
    rollouter_modules, monkeypatch, partial, enabled, limit, moved
):
    rollouter, server = rollouter_modules
    release_standalone = asyncio.Event()
    requests_started = asyncio.Event()
    active = {}
    aborts = []
    resumed = []
    standalone_ids = [f"p{i}" for i in range(4)]
    hybrid_ids = [f"h{i}" for i in range(4)]

    async def unexpected_delay(seconds):
        pytest.fail(f"targeted rebalances should resume without a retry delay, got {seconds}")

    monkeypatch.setattr(asyncio, "sleep", unexpected_delay)

    def handle(server_id):
        async def generate(*, request_id, prompt_ids, sampling_params, **_):
            if server_id in hybrid_ids:
                resumed.append((server_id, prompt_ids, sampling_params["max_tokens"]))
                return rollouter.TokenOutput(
                    token_ids=[13], log_probs=[-0.3], stop_reason="completed", extra_fields={"global_steps": 4}
                )
            cancel = asyncio.Event()
            active[request_id] = (server_id, cancel)
            if len(active) == 12:
                requests_started.set()
            if not release_standalone.is_set():
                await cancel.wait()
            aborted = (server_id, request_id) in aborts
            return rollouter.TokenOutput(
                token_ids=[11, 12],
                log_probs=[-0.1, -0.2],
                stop_reason="aborted" if aborted else "completed",
                extra_fields={"global_steps": 3},
            )

        async def abort(ids):
            assert server_id in standalone_ids
            assert ids
            for request_id in ids:
                assigned, cancel = active[request_id]
                assert assigned == server_id
                session, _ = balancer._attempts[request_id]
                assert session not in balancer._request_id_to_server
                aborts.append((server_id, request_id))
                cancel.set()
            return ids

        return SimpleNamespace(generate=Remote(generate), bidirl_abort_for_rebalance=Remote(abort))

    standalone = {sid: handle(sid) for sid in standalone_ids}
    hybrid = {sid: handle(sid) for sid in hybrid_ids}
    balancer = server.BiDiRLLoadBalancer(standalone, hybrid_max_inflight_per_replica=2, hybrid_window_max_requests=6)
    remote_balancer = local_balancer_handle(balancer)
    config = SimpleNamespace(
        async_training=SimpleNamespace(partial_rollout=partial),
        bidirl=SimpleNamespace(
            directions=SimpleNamespace(rollout_on_trainer=True, trainer_on_rollout=False),
            rollout=SimpleNamespace(rebalance_enabled=enabled, rebalance_max_requests=limit),
        ),
    )
    client = rollouter.BiDiRLLLMServerClient(config, remote_balancer, track_requests=True)
    manager = server.BiDiRLLLMServerManager.__new__(server.BiDiRLLLMServerManager)
    manager.config = config
    manager.rollout_config = SimpleNamespace(name="vllm")
    manager.global_load_balancer = remote_balancer
    all_servers = standalone | hybrid
    manager.server_addresses = list(all_servers)
    manager.server_handles = list(all_servers.values())

    async def run():
        tasks = [
            asyncio.create_task(client.generate(f"session_{index}", prompt_ids=[10], sampling_params={"max_tokens": 7}))
            for index in range(12)
        ]
        await requests_started.wait()
        original_attempts = dict(balancer._attempts)
        balancer.add_servers(hybrid)
        assert await manager.rebalance_active_sessions() == moved
        assert len(aborts) == len({request_id for _, request_id in aborts}) == moved
        release_standalone.set()
        for _, cancel in active.values():
            cancel.set()
        results = await asyncio.gather(*tasks)
        assert all(result.token_ids[:2] == [11, 12] for result in results)
        assert sum(result.token_ids == [11, 12, 13] for result in results) == moved
        for result in results:
            if len(result.token_ids) == 3:
                assert result.log_probs == [-0.1, -0.2, -0.3]
                assert result.extra_fields == {"global_steps": 4, "min_global_steps": 3, "max_global_steps": 4}
        assert len(resumed) == moved
        assert all(prompt == [10, 11, 12] and limit == 5 for _, prompt, limit in resumed)
        migrated_ids = {request_id for _, request_id in aborts}
        session, source = next(
            value for request_id, value in original_attempts.items() if request_id not in migrated_ids
        )
        await client.generate(session, prompt_ids=[20], sampling_params={"max_tokens": 7})
        assert balancer._request_id_to_server[session] == source
        balancer.remove_servers(hybrid_ids)
        assert balancer.finish_window() == {
            "rebalanced_requests": moved,
            "standalone/assigned_requests": 1,
            "standalone/completed_requests": 13 - moved,
            "hybrid/assigned_requests": moved,
            "hybrid/completed_requests": moved,
            "hybrid_quota_throttled_requests": 0,
            "handoff_returned_requests": 0,
            "handoff_pending_requests": 0,
        }

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("cancel_retry", [False, True])
@pytest.mark.parametrize("tracked_route", [True, False])
def test_forward_revoke_returns_before_late_clients_settle(rollouter_modules, cancel_retry, tracked_route):
    rollouter, server = rollouter_modules

    async def run():
        started = asyncio.Event()
        sleep_finished = asyncio.Event()
        deliver_hybrid_output = asyncio.Event()
        retry_acquiring = asyncio.Event()

        async def generate_hybrid(**kwargs):
            started.set()
            await deliver_hybrid_output.wait()
            return rollouter.TokenOutput(token_ids=[11], stop_reason="aborted", extra_fields={"global_steps": 3})

        async def generate_standalone(*, prompt_ids, sampling_params, **kwargs):
            assert prompt_ids == [10, 11]
            assert sampling_params["max_tokens"] == 1
            return rollouter.TokenOutput(token_ids=[12], stop_reason="length", extra_fields={"global_steps": 3})

        balancer = server.BiDiRLLoadBalancer({"p": SimpleNamespace(generate=Remote(generate_standalone))})
        remote = local_balancer_handle(balancer)
        owner = rollout_window(rollouter.BiDiRLRollouter, [])

        async def withdraw(resource_ids):
            assert resource_ids == ["hybrid"]
            balancer.remove_servers(["h"])
            return 1

        async def abort():
            assert "h" not in balancer._servers
            assert balancer._window_counts is None
            return 1

        async def sleep():
            sleep_finished.set()

        replica = SimpleNamespace(server_address="h", abort_for_handoff=abort, sleep=sleep)
        owner.remove_replicas = withdraw
        owner.llm_server_manager = SimpleNamespace(
            hybrid_replicas={"hybrid": replica},
            alive_replicas={"hybrid": replica} if tracked_route else {},
            global_load_balancer=remote,
            track_requests=True,
        )
        client = rollouter.BiDiRLLLMServerClient(owner.config, remote, track_requests=True)
        if cancel_retry:
            acquire = client._acquire_server

            async def stall_return(request_id, backend_id, *, retry_from):
                if retry_from is not None:
                    retry_acquiring.set()
                    await asyncio.Future()
                return await acquire(request_id, backend_id, retry_from=retry_from)

            client._acquire_server = stall_return

        balancer.add_servers({"h": SimpleNamespace(generate=Remote(generate_hybrid))})
        assert balancer.acquire_tracked("p-session", "p-before")[0] == "p"
        generation = asyncio.create_task(
            client.generate("h-session", prompt_ids=[10], sampling_params={"max_tokens": 2})
        )
        await started.wait()
        assert balancer.acquire_tracked("h-session", "h-late-completion")[0] == "h"
        assert await owner.revoke_borrowed_replicas(None, ["hybrid"]) == {
            "revoked_replicas": int(tracked_route),
            "aborted_requests": 1,
            "standalone/assigned_requests": 1,
            "standalone/completed_requests": 0,
            "hybrid/assigned_requests": 2,
            "hybrid/completed_requests": 0,
            "rebalanced_requests": 0,
            "hybrid_quota_throttled_requests": 0,
            "handoff_returned_requests": 0,
            "handoff_pending_requests": 2,
        }
        assert sleep_finished.is_set()

        balancer.add_servers({"h": object()})
        assert balancer.acquire_tracked("new-h", "h-next-window")[0] == "h"
        balancer.release_tracked("h-late-completion", completed=True, retrying=False)
        balancer.release_tracked("p-before", completed=True, retrying=False)
        assert balancer.acquire_tracked("p-session", "p-after")[0] == "p"
        balancer.release_tracked("p-after", completed=True, retrying=False)
        deliver_hybrid_output.set()
        if cancel_retry:
            await retry_acquiring.wait()
            generation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await generation
        else:
            assert (await generation).token_ids == [11, 12]
        assert balancer._inflight_requests == {"p": 0, "h": 1}
        balancer.release_tracked("h-next-window", completed=True, retrying=False)
        balancer.remove_servers(["h"])
        counts = balancer.finish_window()
        assert counts["standalone/assigned_requests"] == 1
        assert counts["hybrid/completed_requests"] == 1
        assert counts["handoff_returned_requests"] == int(not cancel_retry)
        assert counts["handoff_pending_requests"] == 0
        assert balancer.finish_window() == {"handoff_returned_requests": 0, "handoff_pending_requests": 0}
        assert balancer._attempts == {}
        assert balancer._inflight_requests == {"p": 0}

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_handoff_pending_survives_multiple_windows_after_release(rollouter_modules):
    _, server = rollouter_modules
    balancer = server.BiDiRLLoadBalancer({"p": object()})
    balancer.acquire_tracked("standalone", "p")
    balancer.add_servers({"h": object()})
    assert balancer.acquire_tracked("slow", "old-1")[0] == "h"
    assert balancer.acquire_tracked("slow", "old-2")[0] == "h"
    balancer.remove_servers(["h"])
    assert balancer.release_tracked("old-1", completed=False, retrying=True)
    assert balancer.release_tracked("old-2", completed=False, retrying=True)
    assert balancer.acquire_tracked("slow", "returned-1", retry_from="old-1")[0] == "p"
    first = balancer.finish_window()
    assert first["handoff_returned_requests"] == 1
    assert first["handoff_pending_requests"] == 1

    balancer.add_servers({"h": object()})
    balancer.remove_servers(["h"])
    second = balancer.finish_window()
    assert second["handoff_returned_requests"] == 0
    assert second["handoff_pending_requests"] == 1
    assert balancer.acquire_tracked("slow", "returned-2", retry_from="old-2")[0] == "p"
    assert balancer.finish_window() == {"handoff_returned_requests": 1, "handoff_pending_requests": 0}


def test_hybrid_inflight_quota_filters_new_and_sticky_routes(rollouter_modules):
    _, server = rollouter_modules
    balancer = server.BiDiRLLoadBalancer({"p": object()}, hybrid_max_inflight_per_replica=2)
    for index in range(4):
        balancer.acquire_tracked("standalone", f"p{index}")
    balancer.add_servers({"h": object()})
    assert balancer.acquire_tracked("session-a", "h1")[0] == "h"
    assert balancer.acquire_tracked("session-b", "h2")[0] == "h"
    assert balancer.acquire_tracked("session-c", "p4")[0] == "p"
    assert balancer.acquire_tracked("session-a", "p5")[0] == "p"
    assert balancer._inflight_requests == {"p": 6, "h": 2}
    balancer.release_tracked("h2", completed=True, retrying=False)
    assert balancer.acquire_tracked("session-d", "h3")[0] == "h"
    assert balancer.acquire_tracked("standalone", "p6")[0] == "p"
    for backend_id in ("h1", "h3"):
        balancer.release_tracked(backend_id, completed=True, retrying=False)
    balancer.remove_servers(["h"])
    counts = balancer.finish_window()
    assert counts["hybrid_quota_throttled_requests"] == 2
    assert counts["hybrid/assigned_requests"] == 3


def test_rebalance_reserves_only_available_replica_slots(rollouter_modules):
    _, server = rollouter_modules
    balancer = server.BiDiRLLoadBalancer(
        {"p": object()}, hybrid_max_inflight_per_replica=1, hybrid_window_max_requests=None
    )
    for index in range(8):
        balancer.acquire_tracked(f"session-{index}", f"p{index}")
    balancer.add_servers({"h1": object(), "h2": object()})
    assert balancer.select_rebalance(64) == {"p": ["p0", "p1"]}
    assert balancer.select_rebalance(64) == {}
    assert balancer.acquire_tracked("all-slots-reserved", "fresh")[0] == "p"
    assert balancer.release_tracked("p0", completed=False, retrying=True)
    balancer.cancel_rebalance(["p0"])
    assert balancer.acquire_tracked("released-slot", "fresh2")[0] == "h1"
    balancer.release_tracked("fresh2", completed=True, retrying=False)
    balancer.remove_servers(["h1", "h2"])
    assert balancer._reserved_by_replica == balancer._redirects == {}
    assert balancer._request_id_to_server["session-1"] == "p"
    assert balancer.finish_window()["hybrid_quota_throttled_requests"] == 1


def test_disabled_rebalance_keeps_new_dispatch_quotas(rollouter_modules, monkeypatch):
    _, server = rollouter_modules
    standalone = object()
    manager = server.BiDiRLLLMServerManager.__new__(server.BiDiRLLLMServerManager)
    manager.config = SimpleNamespace(
        async_training=SimpleNamespace(partial_rollout=True),
        bidirl=SimpleNamespace(
            directions=SimpleNamespace(rollout_on_trainer=True),
            rollout=SimpleNamespace(
                rebalance_enabled=False, hybrid_max_inflight_per_replica=1, hybrid_window_max_requests=2
            ),
        ),
    )
    manager.rollout_config = SimpleNamespace(name="vllm")
    manager.server_addresses = ["p"]
    manager.server_handles = [standalone]
    monkeypatch.setattr(server.BiDiRLLoadBalancer, "remote", server.BiDiRLLoadBalancer, raising=False)
    asyncio.run(manager._init_global_load_balancer())
    balancer = manager.global_load_balancer
    for index in range(3):
        balancer.acquire_tracked(f"session-{index}", f"p{index}")
    balancer.add_servers({"h": object()})
    assert asyncio.run(manager.rebalance_active_sessions()) == 0
    assert balancer.acquire_tracked("fresh", "h1")[0] == "h"
    assert balancer.acquire_tracked("per-replica-cap", "p3")[0] == "p"
    balancer.release_tracked("h1", completed=True, retrying=False)
    assert balancer.acquire_tracked("fresh", "h2")[0] == "h"
    balancer.release_tracked("h2", completed=True, retrying=False)
    assert balancer.acquire_tracked("fresh", "window-cap")[0] == "p"


def test_new_dispatch_and_rebalance_share_window_and_replica_capacity(rollouter_modules):
    _, server = rollouter_modules
    balancer = server.BiDiRLLoadBalancer(
        {"p": object()}, hybrid_max_inflight_per_replica=2, hybrid_window_max_requests=4
    )
    for index in range(10):
        balancer.acquire_tracked(f"session-{index}", f"p{index}")
    balancer.add_servers({"h1": object(), "h2": object()})
    assert balancer.acquire_tracked("fresh-1", "fresh-1")[0] == "h1"
    assert balancer.select_rebalance(64) == {"p": ["p0", "p1", "p2"]}
    assert balancer._reserved_by_replica == {"h1": 1, "h2": 2}
    assert balancer.acquire_tracked("at-cap", "at-cap")[0] == "p"
    assert balancer.select_rebalance(64) == {}

    balancer.cancel_rebalance(["p0"])
    assert balancer._request_id_to_server["session-0"] == "p"
    assert balancer.acquire_tracked("fresh-2", "fresh-2")[0] == "h2"
    assert not balancer.release_tracked("p1", completed=True, retrying=False)
    assert balancer.select_rebalance(64) == {"p": ["p0"]}
    assert balancer.release_tracked("p0", completed=False, retrying=True)
    assert balancer.acquire_tracked("session-0", "moved-0", retry_from="p0")[0] == "h1"
    assert balancer.release_tracked("p2", completed=False, retrying=True)
    assert balancer.acquire_tracked("session-2", "moved-2", retry_from="p2")[0] == "h2"
    assert balancer._reserved_by_replica == {}
    assert balancer._inflight_requests["h1"] == balancer._inflight_requests["h2"] == 2
    for backend_id in ("fresh-1", "fresh-2", "moved-0", "moved-2"):
        balancer.release_tracked(backend_id, completed=True, retrying=False)
    assert balancer.acquire_tracked("session-2", "after-cap")[0] == "p"
    balancer.remove_servers(["h1", "h2"])
    counts = balancer.finish_window()
    assert counts["hybrid/assigned_requests"] == 4
    assert counts["rebalanced_requests"] == 2
    assert counts["hybrid_quota_throttled_requests"] == 2

    balancer.add_servers({"h1": object()})
    assert balancer.acquire_tracked("new-window", "new-window")[0] == "h1"


def test_hybrid_null_quotas_allow_unlimited_dispatch(rollouter_modules):
    _, server = rollouter_modules
    balancer = server.BiDiRLLoadBalancer(
        {"p": object()}, hybrid_max_inflight_per_replica=None, hybrid_window_max_requests=None
    )
    balancer.acquire_tracked("standalone", "p")
    balancer.add_servers({"h": object()})
    for index in range(130):
        assert balancer.acquire_tracked("sticky-hybrid", str(index))[0] == "h"
    assert balancer._inflight_requests["h"] == 130


@pytest.mark.parametrize("key", ["hybrid_max_inflight_per_replica", "hybrid_window_max_requests"])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_hybrid_quota_raises_value_error(rollouter_modules, key, value):
    _, server = rollouter_modules
    with pytest.raises(ValueError, match=f"{key} must be positive or null"):
        server.BiDiRLLoadBalancer({"p": object()}, **{key: value})


def test_rebalance_skips_empty_backends_and_restores_binding_if_abort_misses(rollouter_modules):
    _, server = rollouter_modules
    balancer = server.BiDiRLLoadBalancer({"p": object()})
    assert balancer.select_rebalance(5) == {}
    balancer.add_servers({"h": object()})
    assert balancer.select_rebalance(5) == {}
    balancer.remove_servers(["h"])
    balancer.finish_window()

    balancer.acquire_tracked("session_a", "backend_a")
    balancer.acquire_tracked("session_b", "backend_b")
    balancer.add_servers({"h": object()})
    assert balancer.select_rebalance(5) == {"p": ["backend_a"]}
    balancer.cancel_rebalance(["backend_a"])
    assert balancer._request_id_to_server["session_a"] == "p"
    assert not balancer.release_tracked("backend_a", completed=True, retrying=False)
    assert balancer.acquire_tracked("session_a", "backend_c")[0] == "p"
    balancer.remove_servers(["h"])
    assert balancer.finish_window()["rebalanced_requests"] == 0


@pytest.mark.parametrize("remapped", [True, False])
def test_backend_rebalance_aborts_exact_ids_without_clearing_prefix_cache(rollouter_modules, remapped):
    _, server = rollouter_modules
    backend = server.BiDiRLVLLMHttpServer()
    calls = []

    async def engine_abort(request_ids):
        calls.extend(request_ids)

    async def abort_request(request_id, *, reset_prefix_cache):
        assert not reset_prefix_cache
        calls.append(request_id)
        return {"aborted": request_id == "chosen"}

    if remapped:
        processor = SimpleNamespace(external_req_ids={"chosen": ["internal-a"], "untouched": ["internal-b"]})
    else:
        processor = SimpleNamespace()
    backend.engine = SimpleNamespace(output_processor=processor, abort=engine_abort)
    backend.abort_request = abort_request

    assert asyncio.run(backend.bidirl_abort_for_rebalance(["chosen", "already_done"])) == ["chosen"]
    assert calls == (["chosen"] if remapped else ["chosen", "already_done"])


@pytest.mark.parametrize("failure", ["load", "offload"])
def test_reverse_window_requires_auxiliary_release_before_wake(trainer_module, failure, caplog):
    trainer = new_trainer(trainer_module)
    events = []

    def record(stage):
        events.append(stage)
        if failure == stage:
            raise RuntimeError(stage)

    trainer._prepare_actor_batch = lambda data: (SimpleNamespace(shape=(0,), mini_batches=[]), 4)
    trainer._bidirl_versions = SimpleNamespace(mark_auxiliary=lambda version: None)
    trainer.actor_rollout_wg = SimpleNamespace(world_size=1, bidirl_sync_parameters=lambda: [])
    trainer._bidirl_auxiliary_actor_wg = SimpleNamespace(
        world_size=1,
        worker_names=("aux",),
        bidirl_load=lambda: record("load"),
        bidirl_offload=lambda: record("offload"),
        bidirl_sync_parameters=lambda: [],
    )
    trainer.rollouter = SimpleNamespace(
        begin_trainer_borrow=Remote(lambda lease: {"replicas": 1, "drain_s": 1.0}),
        end_trainer_borrow=Remote(lambda lease: events.append("wake") or {"wake_s": 1.0}),
    )

    with pytest.raises(RuntimeError, match=failure):
        trainer._update_actor([None] * 4)
    if failure == "offload":
        assert events == ["load", "offload"]
        assert "auxiliary actor release unconfirmed" in caplog.text
    else:
        assert events == ["load", "offload", "wake"]


def test_reverse_window_falls_back_to_primary_on_drain_timeout(trainer_module):
    trainer = new_trainer(trainer_module)
    trainer.actor_rollout_wg = SimpleNamespace(world_size=1)
    trainer._bidirl_auxiliary_actor_wg = SimpleNamespace(world_size=1, worker_names=("aux",))
    trainer.rollouter = SimpleNamespace(
        begin_trainer_borrow=Remote(lambda lease: {"replicas": 0, "drain_s": 5.0}),
    )
    batch = [None] * 4

    def update_primary(data):
        assert data is batch
        return SimpleNamespace(meta_info={"metrics": {"actor/lr": [1.0]}})

    trainer.update_primary = update_primary
    metrics = trainer._update_actor(batch).meta_info["metrics"]
    assert metrics["actor/lr"] == [1.0]
    assert metrics["bidirl/trainer/borrow_windows"] == [0]
    assert metrics["bidirl/trainer/borrow_cancellations"] == [1]
    assert metrics["bidirl/trainer/drain_s"] == [5.0]


def test_non_partial_rollout_sleeps_after_safe_drain_when_clients_finish(rollouter_modules):
    rollouter, _ = rollouter_modules

    async def run():
        events = []
        owner = rollout_window(rollouter.BiDiRLRollouter, events, partial=False)

        async def generate():
            events.append("finished")

        owner.active_tasks.add(asyncio.create_task(generate()))
        assert (await owner.begin_trainer_borrow(None))["replicas"] == 1
        await owner.end_trainer_borrow(None)
        assert events == ["finished", "unpublish", "drain", "sleep", "wake", "publish"]
        assert owner._resume_event.is_set()

    asyncio.run(run())


def test_reverse_restore_retries_a_transient_wake_before_publishing(rollouter_modules):
    rollouter, _ = rollouter_modules

    async def run():
        events = []
        owner = rollout_window(rollouter.BiDiRLRollouter, events)
        replica = owner.llm_server_manager.get_replicas()[0]
        wake = replica.wake_after_auxiliary

        async def intermittent_wake():
            if "wake failed" not in events:
                events.append("wake failed")
                raise RuntimeError("transient wake RPC error")
            await wake()

        replica.wake_after_auxiliary = intermittent_wake
        await owner.begin_trainer_borrow(None)
        await owner.end_trainer_borrow(None)
        assert events[-4:] == ["wake failed", "wake", "resume backend", "publish"]

    asyncio.run(run())


def test_official_partial_client_resumes_prefix_across_unpublished_routes(rollouter_modules, monkeypatch):
    source_checkout = os.environ.get("BIDIRL_VERL_SOURCE")
    if not source_checkout:
        pytest.skip("requires the v0.8.0 source checkout")
    source = Path(source_checkout) / "verl/experimental/fully_async_policy/fully_async_rollouter.py"
    client_class = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "FullyAsyncLLMServerClient"
    )
    requests = []
    acquisitions = []

    def output(tokens, log_probs, reason, version):
        return SimpleNamespace(
            token_ids=tokens,
            log_probs=log_probs,
            stop_reason=reason,
            routed_experts=None,
            num_preempted=0,
            extra_fields={"global_steps": version},
        )

    class BaseClient:
        def __init__(self, config, load_balancer_handle):
            self.config = config

        async def _acquire_server(self, request_id):
            acquisitions.append(request_id)
            if len(acquisitions) == 2:
                raise RuntimeError("No available servers in load balancer")

        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            await self._acquire_server(request_id)
            requests.append((prompt_ids, sampling_params["max_tokens"]))
            if len(requests) == 1:
                return output([11, 12], [-0.1, -0.2], "aborted", 3)
            return output([13], [-0.3], "completed", 4)

    namespace = {
        "LLMServerClient": BaseClient,
        "rollout_trace_op": lambda method: method,
        "normalize_token_ids": lambda tokens: tokens,
        "TokenOutput": lambda **fields: SimpleNamespace(extra_fields={}, **fields),
        "Optional": Optional,
        "Any": Any,
        "asyncio": SimpleNamespace(sleep=lambda _: asyncio.sleep(0)),
    }
    exec(compile(ast.Module(body=[client_class], type_ignores=[]), str(source), "exec"), namespace)
    core_module = sys.modules["verl.experimental.fully_async_policy.fully_async_rollouter"]
    monkeypatch.setattr(core_module, "FullyAsyncLLMServerClient", namespace["FullyAsyncLLMServerClient"])
    config = SimpleNamespace(
        async_training=SimpleNamespace(partial_rollout=True),
        bidirl=SimpleNamespace(directions=SimpleNamespace(trainer_on_rollout=True)),
    )
    client = load_actor(monkeypatch, "bidirl.rollout.rollouter").BiDiRLLLMServerClient(config)

    result = asyncio.run(client.generate("trajectory", prompt_ids=[10], sampling_params={"max_tokens": 7}))
    assert requests == [([10], 7), ([10, 11, 12], 5)]
    assert result.token_ids == [11, 12, 13]
    assert result.log_probs == [-0.1, -0.2, -0.3]
    assert result.extra_fields["min_global_steps"] == 3
    assert result.extra_fields["max_global_steps"] == 4


@pytest.mark.parametrize("failure", [None, "construct", "init", "offload"])
def test_initialization_requires_auxiliary_release_before_wake(trainer_module, monkeypatch, failure, caplog):
    stub(monkeypatch, "hydra", main=lambda **kwargs: lambda function: function)
    stub(monkeypatch, "omegaconf", OmegaConf=object)
    stub(monkeypatch, "bidirl.rollout", BiDiRLRollouter=object)
    stub(monkeypatch, "bidirl.trainer.worker", BiDiRLAuxiliaryActorWorker=object, BiDiRLPrimaryActorWorker=object)
    stub(
        monkeypatch,
        "verl.experimental.fully_async_policy.fully_async_main",
        FullyAsyncTaskRunner=SimpleNamespace(__ray_metadata__=SimpleNamespace(modified_class=object)),
    )
    stub(monkeypatch, "verl.experimental.reward_loop", migrate_legacy_reward_impl=None)
    stub(monkeypatch, "verl.experimental.separation.utils", create_resource_pool_manager=None)
    stub(monkeypatch, "verl.single_controller.ray", RayClassWithInitArgs=None)
    stub(monkeypatch, "verl.single_controller.ray.base", merge_resource_pool=None)
    stub(monkeypatch, "verl.trainer.ppo.utils", Role=None)
    stub(monkeypatch, "verl.utils.device", auto_set_device=None)
    main = load_actor(monkeypatch, "bidirl.main")
    monkeypatch.setattr(main, "_CoordinatorActor", Remote(lambda *args: object()))

    events = []

    def record(stage):
        events.append(stage)
        if stage == failure:
            raise RuntimeError(stage)

    auxiliary = SimpleNamespace(init_model=lambda: record("init"), bidirl_offload=lambda: record("offload"))

    def create_auxiliary(config):
        record("construct")
        return auxiliary

    runner = main.BiDiRLTaskRunner()
    runner._acquire_lease = lambda *args: "lease"
    runner._create_auxiliary_actor_group = create_auxiliary
    runner._initialize_peer_groups = lambda *args: record("peers")
    runner.components = {
        "rollouter": SimpleNamespace(
            set_bidirl_runtime=Remote(lambda coordinator: None),
            begin_trainer_borrow=Remote(lambda lease: {"replicas": 1}),
            end_trainer_borrow=Remote(lambda lease: record("wake")),
        ),
        "trainer": SimpleNamespace(
            get_actor_wg=Remote(lambda: object()), set_bidirl_runtime=Remote(lambda *args: None)
        ),
    }
    config = SimpleNamespace(
        bidirl=SimpleNamespace(
            directions=SimpleNamespace(trainer_on_rollout=True, rollout_on_trainer=False),
            scheduler=SimpleNamespace(mode="rate_based", minimum_model_confidence=0.5),
        )
    )

    if failure is not None:
        with pytest.raises(RuntimeError, match=failure):
            runner._initialize_bidirl(config)
    else:
        runner._initialize_bidirl(config)

    if failure in {"construct", "offload"}:
        assert "wake" not in events
        assert "auxiliary actor release unconfirmed" in caplog.text
    else:
        assert events[-2:] == ["offload", "wake"]


def test_refusal_metrics_count_only_evaluated_candidates(trainer_module):
    from bidirl.scheduler import AdmissionPolicy, BidirectionalCoordinator, DirectionConfig, SchedulerMode

    trainer = new_trainer(trainer_module)
    del trainer._admit
    trainer.metrics_aggregator = SimpleNamespace(aggregation_rules={})
    coordinator = BidirectionalCoordinator(DirectionConfig(True, True), AdmissionPolicy(SchedulerMode.RATE_BASED))
    trainer.set_bidirl_runtime(coordinator, trainer_lease="trainer", rollout_lease="rollout")
    trainer.actor_rollout_wg = SimpleNamespace(world_size=1)
    trainer._bidirl_auxiliary_actor_wg = SimpleNamespace(worker_names=("aux",), world_size=1)
    trainer._assert_current_lease = lambda lease: None
    trainer.update_primary = lambda batch: "primary update"

    async def collect():
        return 0, SimpleNamespace(meta_info={})

    trainer.collect = collect
    assert asyncio.run(trainer._get_samples_from_queue())[0] == 0
    assert "bidirl/rollout/refused_count" not in trainer.metrics

    trainer._bidirl_hybrid_resource_ids = ("hybrid_0",)
    assert asyncio.run(trainer._get_samples_from_queue())[0] == 0
    assert trainer._update_actor([None] * 4) == "primary update"
    refused = {key: value for key, value in trainer.metrics.items() if key.endswith("/refused_count")}
    assert refused == {"bidirl/rollout/refused_count": 1, "bidirl/trainer/refused_count": 1}
    assert refused.keys() <= set(trainer.metrics_aggregator.aggregation_rules["sum"])


@pytest.mark.parametrize("failure", ["abort_timeout", "abort_error", "optimizer", "lr_scheduler"])
def test_chunk_failure_requires_confirmed_abort_before_releasing_rollout(trainer_module, monkeypatch, failure, caplog):
    trainer = new_trainer(trainer_module)
    trainer.config.bidirl.trainer = SimpleNamespace(dynamic_chunking=True, chunk_size=16, abort_timeout_s=2.5)
    trainer.config.actor_rollout_ref.actor.ppo_mini_batch_size = 64
    trainer._bidirl_versions = SimpleNamespace(mark_auxiliary=lambda version: None)
    trainer._bidirl_chunk_rates = (OnlineRate(), OnlineRate())
    rows = [(None, [1])] * 64
    # Test optimizer failure before the later parameter sync. LR failure
    # occurs at the final mini-batch boundary.
    batches = 1 if failure == "lr_scheduler" else 2
    batch = SimpleNamespace(shape=(64 * batches,), mini_batches=[MiniBatch(rows) for _ in range(batches)])
    trainer._prepare_actor_batch = lambda data: (batch, 64)
    events = []
    results = {}
    abort_waits = []

    def issue(value):
        ref = object()
        results[ref] = value
        return ref

    def wait(refs, *, num_returns, timeout=None):
        if timeout is not None:
            abort_waits.append((len(refs), num_returns, timeout))
            if failure == "abort_timeout":
                return refs[:1], refs[1:]
        return refs[:num_returns], refs[num_returns:]

    def get(ref):
        if isinstance(ref, list):
            return [get(item) for item in ref]
        value = results.get(ref, ref)
        if isinstance(value, RuntimeError):
            raise value
        return value

    def group(side):
        def accumulate(payload):
            chunk_failed = side == 0 and failure.startswith("abort_")
            return [issue(RuntimeError("chunk failed") if chunk_failed else 1.0)]

        def finish(**kwargs):
            assert kwargs == {"update_lr_scheduler": failure == "lr_scheduler"}
            events.append(("finish", side))
            if side == 0 and not failure.startswith("abort_"):
                return [issue(RuntimeError(f"{failure} failed"))]
            return [issue({"compute_s": 0.0, "grad_merge_s": 0.0})]

        def abort():
            events.append(("abort", side))
            error = RuntimeError("abort failed") if side == 1 and failure == "abort_error" else None
            return [issue(error)] + [issue(None) for _ in range(7)]

        return SimpleNamespace(
            world_size=8,
            worker_names=("aux",),
            bidirl_load=lambda: None,
            bidirl_offload=lambda: events.append("offload"),
            bidirl_sync_parameters=lambda: events.append(("sync", side)) or [issue(None)],
            bidirl_accumulate_chunk=accumulate,
            bidirl_finish_chunks=finish,
            bidirl_abort_chunks=abort,
        )

    def resolve(value):
        # Rollouter RPC results are plain dictionaries in this fixture.
        return value if isinstance(value, dict) else get(value)

    monkeypatch.setattr(trainer_module.ray, "wait", wait, raising=False)
    monkeypatch.setattr(trainer_module.ray, "get", resolve)
    trainer.actor_rollout_wg = group(0)
    trainer._bidirl_auxiliary_actor_wg = group(1)
    trainer.rollouter.begin_trainer_borrow = Remote(lambda lease: {"replicas": 1, "drain_s": 0.0})
    trainer.rollouter.end_trainer_borrow = Remote(lambda lease: events.append("wake") or {"wake_s": 0.0})

    expected_error = "rollout remains isolated" if failure.startswith("abort_") else f"{failure} failed"
    with pytest.raises(RuntimeError, match=expected_error):
        trainer._update_actor(rows * batches)
    assert abort_waits == [(16, 16, 2.5)]
    assert [event for event in events if isinstance(event, tuple) and event[0] == "sync"] == [("sync", 0), ("sync", 1)]
    if failure.startswith("abort_"):
        assert "rollout remains isolated" in caplog.text
        assert "offload" not in events and "wake" not in events
        with pytest.raises(RuntimeError, match="rollout remains isolated"):
            trainer._update_actor(rows * batches)
    else:
        assert [event for event in events if isinstance(event, tuple) and event[0] == "finish"] == [
            ("finish", 0),
            ("finish", 1),
        ]
        assert events[-2:] == ["offload", "wake"]
