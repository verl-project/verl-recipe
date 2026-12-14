import ast
from pathlib import Path

import pytest

from bidirl.rollout.agent_loop import RolloutCompletion, apply_completion
from bidirl.runtime import RecoveryStore

ROLLOUTER_SOURCE = Path(__file__).resolve().parents[1] / "rollout" / "rollouter.py"
SERVER_MANAGER_SOURCE = Path(__file__).resolve().parents[1] / "rollout" / "server_manager.py"


def test_completion_reuses_v080_resume_semantics_without_duplicate_prefix():
    store = RecoveryStore()
    store.start("sample-0")
    first = apply_completion(
        store,
        RolloutCompletion("sample-0", (), (1, 2), 3, 3, "aborted"),
    )
    final = apply_completion(
        store,
        RolloutCompletion("sample-0", first.token_ids, (3, 4), 3, 4, "stop"),
    )
    assert final.token_ids == (1, 2, 3, 4)
    assert final.complete


def test_completion_rejects_a_mismatched_prefix():
    store = RecoveryStore()
    store.start("sample-0")
    with pytest.raises(ValueError, match="prefix"):
        apply_completion(store, RolloutCompletion("sample-0", (9,), (1,), 2, 2, "stop"))


def test_rollouter_is_a_narrow_v080_subclass_not_a_copied_lifecycle():
    tree = ast.parse(ROLLOUTER_SOURCE.read_text())
    target = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLRollouter")
    methods = {node.name for node in target.body if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)}
    assert "fit" not in methods
    assert {
        "_init_async_rollout_manager",
        "set_bidirl_runtime",
        "activate_borrowed_replicas",
        "revoke_borrowed_replicas",
        "begin_trainer_borrow",
        "end_trainer_borrow",
    } <= methods
    assert any(isinstance(base, ast.Name) and base.id == "_FullyAsyncRollouterBase" for base in target.bases)


def test_hybrid_memory_cap_only_changes_train_pool_replicas():
    source = SERVER_MANAGER_SOURCE.read_text()
    tree = ast.parse(source)
    replica = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLVLLMReplica")
    methods = {node.name for node in replica.body if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)}
    assert "init_hybrid" in methods
    assert "init_standalone" not in methods
    assert "hybrid_gpu_memory_utilization" in source
    normalized = " ".join(source.split())
    assert "self.config = replace(" in normalized
    assert "gpu_memory_utilization=min(" in normalized


def test_standalone_rollout_has_an_explicit_auxiliary_borrow_lifecycle():
    source = SERVER_MANAGER_SOURCE.read_text()
    tree = ast.parse(source)
    server = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLVLLMHttpServer")
    server_methods = {node.name for node in server.body if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)}
    assert {"bidirl_sleep_for_auxiliary", "bidirl_wake_after_auxiliary"} <= server_methods

    replica = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLVLLMReplica")
    replica_methods = {node.name for node in replica.body if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)}
    assert {"sleep_for_auxiliary", "wake_after_auxiliary"} <= replica_methods

    rollouter_source = ROLLOUTER_SOURCE.read_text()
    assert "replica.sleep_for_auxiliary()" in rollouter_source
    assert "replica.wake_after_auxiliary" in rollouter_source


def test_server_manager_uses_bidirl_replica_for_standalone_and_hybrid_rollout():
    """Reverse borrowing must not fall back to veRL's plain standalone replica."""

    source = SERVER_MANAGER_SOURCE.read_text()
    tree = ast.parse(source)
    manager = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLLLMServerManager"
    )
    init = next(node for node in manager.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")

    assignments = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "rollout_replica_class" for target in node.targets)
    ]
    assert len(assignments) == 1
    assert isinstance(assignments[0].value, ast.Call)
    assert isinstance(assignments[0].value.func, ast.Name)
    assert assignments[0].value.func.id == "partial"
    assert isinstance(assignments[0].value.args[0], ast.Name)
    assert assignments[0].value.args[0].id == "BiDiRLVLLMReplica"

    conditions = [node.test for node in ast.walk(init) if isinstance(node, ast.If)]
    assert all("worker_group" not in ast.unparse(condition) for condition in conditions)


def test_trainer_borrow_has_a_dispatch_pause_hook():
    source = ROLLOUTER_SOURCE.read_text()
    tree = ast.parse(source)
    target = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BiDiRLRollouter")
    methods = {node.name for node in target.body if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)}
    assert {"_should_pause_generation", "_process_single_sample_streaming"} <= methods
