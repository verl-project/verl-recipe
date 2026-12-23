import ast
from pathlib import Path

TRAINER_SOURCE = Path(__file__).resolve().parents[1] / "trainer" / "trainer.py"


def test_trainer_is_a_narrow_v080_subclass():
    tree = ast.parse(TRAINER_SOURCE.read_text())
    target = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLTrainer")
    methods = {node.name for node in target.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
    assert "fit" not in methods
    assert "_fit_update_weights" not in methods
    assert "_update_actor" in methods
    assert "_fit_update_local_step" in methods
    assert "_coordinator_decide" in methods
    assert "_admit" in methods
    assert "commit_bidirl_primary_update" in methods
    assert any(isinstance(base, ast.Name) and base.id == "_FullyAsyncTrainerBase" for base in target.bases)


def test_v080_local_step_publication_advances_the_bidirl_version_gate():
    source = TRAINER_SOURCE.read_text()
    update = source.index("def _fit_update_local_step(")
    base_update = source.index("super()._fit_update_local_step()", update)
    publish = source.index("self._bidirl_versions.publish_primary()", base_update)
    actor_update = source.index("def _update_actor(", publish)
    assert update < base_update < publish < actor_update


def test_worker_keeps_collectives_inside_the_train_context():
    worker_source = TRAINER_SOURCE.with_name("worker.py").read_text()
    tree = ast.parse(worker_source)
    mixin = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_BiDiRLSyncMixin")
    train_partition = next(
        node for node in mixin.body if isinstance(node, ast.FunctionDef) and node.name == "_train_partition"
    )
    context = next(node for node in ast.walk(train_partition) if isinstance(node, ast.Try))
    calls = {
        node.func.attr
        for node in ast.walk(context)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert {"forward_backward_batch", "_merge_paired_gradients", "optimizer_step", "bidirl_abort_chunks"} <= calls
    assert "bidirl_sync_parameters" not in calls


def test_rollout_borrow_restores_v080_semantic_device_target():
    source = TRAINER_SOURCE.read_text()
    assert 'actor_rollout_wg.to("cpu", model=True, optimizer=True, grad=True)' in source
    assert 'actor_rollout_wg.to("device", model=True, optimizer=True, grad=True)' in source
    assert "actor_rollout_wg.to(self.device_name" not in source


def test_reverse_borrow_checks_for_a_divisor_safe_split_before_switching_resources():
    source = TRAINER_SOURCE.read_text()
    split_check = source.index("split = find_divisible_tail(")
    fallback = source.index("if split is None:", split_check)
    borrow = source.index("begin_trainer_borrow", fallback)
    assert split_check < fallback < borrow


def test_reverse_partition_uses_v080_nested_tensor_safe_indexing():
    source = TRAINER_SOURCE.read_text()
    assert "tu.index_select_tensor_dict(mini_batch, list(chunk))" in source
    assert "mini_batch[: split.primary_samples]" not in source


def test_trainer_primes_paired_actor_meshes_in_worker_group_owner():
    source = TRAINER_SOURCE.read_text()
    runtime_setup = source.index("def set_bidirl_runtime(")
    prime = source.index('prime_worker_mesh(worker_group, "actor")', runtime_setup)
    train = source.index("def _update_actor(", prime)
    assert runtime_setup < prime < train
