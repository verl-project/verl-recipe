"""Public documentation contracts, independent of private machine details."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_rfc_states_exact_version_opt_in_and_primary_ownership():
    text = (DOCS / "RFC_en.md").read_text()
    for term in (
        "7aed6b230776f963fa09509c10d9c3a767d1102c",
        "Primary",
        "Rollout-on-TrainPool",
        "Trainer-on-RollPool",
        "#6556",
        "#7373",
        "opt-in",
        "Draft",
        "GradientLedger",
        "BIDIRL_VERL_SOURCE",
    ):
        assert term in text, term
    assert "rollout_on_trainer: false" in text
    assert "trainer_on_rollout: false" in text


def test_public_document_local_links_resolve():
    for path in [ROOT / "README.md", ROOT / "README_zh.md", *DOCS.rglob("*.md")]:
        for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", path.read_text()):
            if target.startswith(("http://", "https://", "#")):
                continue
            relative = target.split("#", 1)[0]
            assert (path.parent / relative).resolve().exists(), (path, target)


def test_readmes_link_the_dependency_and_portable_launchers():
    for name in ("README.md", "README_zh.md"):
        text = (ROOT / name).read_text()
        assert "[REQUIRED_VERL.txt](REQUIRED_VERL.txt)" in text
        assert "scripts/run_ablation.sh" in text
        assert "scripts/manage_ray_cluster.sh" in text
        assert "/models/Qwen3-VL-4B-Instruct" in text
        assert "/data/geo3k/train.parquet" in text
        assert "DRY_RUN=1" in text
        assert "verl.experimental.fully_async_policy.fully_async_main" in text
        assert "docs/benchmarks/ascend-16npu-c864490.md" in text


def test_public_docs_do_not_leak_private_paths_or_hostnames():
    for path in [ROOT / "README.md", ROOT / "README_zh.md", *DOCS.rglob("*.md")]:
        text = path.read_text()
        assert "/home/" not in text, path.name
        assert "/root/" not in text, path.name
        assert "192.168." not in text, path.name
        assert "hw-npu" not in text, path.name
    assert not (DOCS / "results").exists()


def test_evaluation_protocol_retains_native_baseline_and_metric_definition():
    text = (DOCS / "performance.md").read_text()
    assert "verl.experimental.fully_async_policy.fully_async_main" in text
    assert "(median_full / median_default - 1) * 100%" in text
    assert "cache-reclaiming baseline" in text
    assert "repeated runs" in text
