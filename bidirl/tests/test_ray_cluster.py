import pytest

from bidirl.experiments.ray_cluster import build_cluster_snapshot, validate_cluster, write_cluster_snapshot


def test_validate_cluster_accepts_head_only_eight_npus():
    snapshot = build_cluster_snapshot([{"Alive": True, "NodeManagerAddress": "192.0.2.10", "Resources": {"NPU": 8}}])

    validate_cluster(snapshot, expected_nodes=1, expected_npus=8)

    assert snapshot.alive_nodes == ("192.0.2.10",)
    assert snapshot.total_npus == 8


def test_validate_cluster_accepts_two_nodes_and_sixteen_npus():
    snapshot = build_cluster_snapshot(
        [
            {"Alive": True, "NodeManagerAddress": "192.0.2.10", "Resources": {"NPU": 8}},
            {"Alive": True, "NodeManagerAddress": "192.0.2.11", "Resources": {"NPU": 8}},
        ]
    )

    validate_cluster(snapshot, expected_nodes=2, expected_npus=16)

    assert snapshot.alive_nodes == tuple(sorted(("192.0.2.10", "192.0.2.11")))


def test_validate_cluster_rejects_worker_loss():
    snapshot = build_cluster_snapshot([{"Alive": True, "NodeManagerAddress": "192.0.2.10", "Resources": {"NPU": 8}}])

    with pytest.raises(RuntimeError, match="expected 2 alive Ray nodes"):
        validate_cluster(snapshot, expected_nodes=2, expected_npus=16)


def test_validate_cluster_rejects_missing_npu_resources():
    snapshot = build_cluster_snapshot(
        [
            {"Alive": True, "NodeManagerAddress": "192.0.2.10", "Resources": {"NPU": 8}},
            {"Alive": True, "NodeManagerAddress": "192.0.2.11", "Resources": {"NPU": 4}},
        ]
    )

    with pytest.raises(RuntimeError, match="expected 16 NPU resources"):
        validate_cluster(snapshot, expected_nodes=2, expected_npus=16)


def test_dead_nodes_do_not_contribute_resources():
    snapshot = build_cluster_snapshot(
        [
            {"Alive": True, "NodeManagerAddress": "192.0.2.10", "Resources": {"NPU": 8}},
            {"Alive": False, "NodeManagerAddress": "192.0.2.11", "Resources": {"NPU": 8}},
        ]
    )

    assert snapshot.alive_nodes == ("192.0.2.10",)
    assert snapshot.total_npus == 8


def test_cluster_snapshot_is_readable_outside_root_container(tmp_path):
    path = tmp_path / "cluster.json"
    snapshot = build_cluster_snapshot([{"Alive": True, "NodeManagerAddress": "192.0.2.10", "Resources": {"NPU": 8}}])

    write_cluster_snapshot(path, snapshot)

    assert path.stat().st_mode & 0o777 == 0o644
