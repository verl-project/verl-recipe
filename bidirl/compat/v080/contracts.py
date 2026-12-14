"""Fail-fast source and runtime contracts for veRL v0.8.0."""

import ast
import importlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

EXPECTED_COMMIT = "7aed6b230776f963fa09509c10d9c3a767d1102c"
EXPECTED_VERSION_PREFIX = "0.8.0"

REQUIRED_CLASSES: dict[str, tuple[str, ...]] = {
    "verl/experimental/fully_async_policy/fully_async_main.py": ("FullyAsyncTaskRunner",),
    "verl/experimental/fully_async_policy/fully_async_rollouter.py": (
        "FullyAsyncLLMServerManager",
        "FullyAsyncRollouter",
    ),
    "verl/experimental/fully_async_policy/fully_async_trainer.py": ("FullyAsyncTrainer",),
    "verl/experimental/separation/engine_workers.py": ("DetachActorWorker",),
    "verl/checkpoint_engine/base.py": ("CheckpointEngineManager",),
}

REQUIRED_METHODS: dict[tuple[str, str], tuple[str, ...]] = {
    ("verl/experimental/fully_async_policy/fully_async_rollouter.py", "FullyAsyncRollouter"): (
        "set_hybrid_worker_group",
        "add_replicas",
        "remove_replicas",
        "get_all_hybrid_replicas",
    ),
    ("verl/experimental/fully_async_policy/fully_async_trainer.py", "FullyAsyncTrainer"): (
        "set_rollouter",
        "fit_step",
        "_fit_update_weights",
    ),
}

RUNTIME_SYMBOLS: dict[str, tuple[str, ...]] = {
    "verl.experimental.fully_async_policy.fully_async_main": ("FullyAsyncTaskRunner",),
    "verl.experimental.fully_async_policy.fully_async_rollouter": ("FullyAsyncRollouter",),
    "verl.experimental.fully_async_policy.fully_async_trainer": ("FullyAsyncTrainer",),
    "verl.experimental.separation.engine_workers": ("DetachActorWorker",),
    "verl.checkpoint_engine": ("CheckpointEngineManager",),
    "verl.utils.distributed": ("stateless_init_process_group",),
}


class VerlCompatibilityError(RuntimeError):
    """The installed veRL runtime does not satisfy the BiDiRL contract."""


@dataclass(frozen=True)
class VerlContract:
    tag: str = "v0.8.0"
    commit: str = EXPECTED_COMMIT
    runtime_version_prefix: str = EXPECTED_VERSION_PREFIX


def _git_head(source_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _source_commit(source_root: Path) -> str:
    """Read identity from Git or an explicitly exported archive manifest."""

    try:
        return _git_head(source_root)
    except (OSError, subprocess.CalledProcessError) as git_error:
        manifest = source_root / ".verl-source-commit"
        if not manifest.is_file():
            raise VerlCompatibilityError(
                f"cannot identify veRL checkout at {source_root}: {git_error}; "
                f"archive manifest {manifest.name} is missing"
            ) from git_error
        return manifest.read_text().strip()


def _class_methods(tree: ast.AST) -> dict[str, set[str]]:
    classes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes[node.name] = {
                child.name for child in node.body if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
            }
    return classes


def verify_source_checkout(source_root: str | Path) -> VerlContract:
    """Verify the exact Git identity and source-level extension points."""

    root = Path(source_root).resolve()
    problems = []
    head = _source_commit(root)
    if head != EXPECTED_COMMIT:
        problems.append(f"commit is {head}, expected {EXPECTED_COMMIT}")

    for relative_path, required_classes in REQUIRED_CLASSES.items():
        path = root / relative_path
        if not path.is_file():
            problems.append(f"missing {relative_path}")
            continue
        classes = _class_methods(ast.parse(path.read_text(), filename=str(path)))
        for class_name in required_classes:
            if class_name not in classes:
                problems.append(f"missing {class_name} in {relative_path}")
        for class_name in required_classes:
            required_methods = REQUIRED_METHODS.get((relative_path, class_name), ())
            for method_name in required_methods:
                if method_name not in classes.get(class_name, set()):
                    problems.append(f"missing {class_name}.{method_name} in {relative_path}")

    distributed_path = root / "verl/utils/distributed.py"
    if not distributed_path.is_file() or "stateless_init_process_group" not in {
        node.name for node in ast.walk(ast.parse(distributed_path.read_text())) if isinstance(node, ast.FunctionDef)
    }:
        problems.append("missing verl.utils.distributed.stateless_init_process_group")

    if problems:
        raise VerlCompatibilityError("veRL v0.8.0 source contract failed: " + "; ".join(problems))
    return VerlContract()


def validate_runtime() -> VerlContract:
    """Import the installed runtime and report every incompatible symbol."""

    problems = []
    try:
        verl = importlib.import_module("verl")
    except Exception as error:
        raise VerlCompatibilityError(f"cannot import veRL v0.8.0 runtime: {error}") from error

    version = str(getattr(verl, "__version__", ""))
    if not version.startswith(EXPECTED_VERSION_PREFIX):
        problems.append(f"runtime version is {version!r}, expected prefix {EXPECTED_VERSION_PREFIX!r}")

    for module_name, symbols in RUNTIME_SYMBOLS.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as error:
            problems.append(f"cannot import {module_name}: {error}")
            continue
        for symbol in symbols:
            if not hasattr(module, symbol):
                problems.append(f"missing {module_name}.{symbol}")

    if problems:
        raise VerlCompatibilityError("veRL v0.8.0 runtime contract failed: " + "; ".join(problems))
    return VerlContract()
