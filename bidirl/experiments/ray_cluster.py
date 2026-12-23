"""Ray node and NPU resource health checks for scaling experiments."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClusterSnapshot:
    alive_nodes: tuple[str, ...]
    total_npus: float
    nodes: tuple[dict, ...]


def build_cluster_snapshot(nodes: list[dict]) -> ClusterSnapshot:
    alive = [node for node in nodes if node.get("Alive")]
    return ClusterSnapshot(
        alive_nodes=tuple(sorted(node["NodeManagerAddress"] for node in alive)),
        total_npus=sum(float(node.get("Resources", {}).get("NPU", 0)) for node in alive),
        nodes=tuple(nodes),
    )


def validate_cluster(
    snapshot: ClusterSnapshot,
    *,
    expected_nodes: int,
    expected_npus: int,
    expected_addresses: tuple[str, ...] = (),
) -> None:
    if len(snapshot.alive_nodes) != expected_nodes:
        raise RuntimeError(f"expected {expected_nodes} alive Ray nodes, found {len(snapshot.alive_nodes)}")
    if snapshot.total_npus != expected_npus:
        raise RuntimeError(f"expected {expected_npus} NPU resources, found {snapshot.total_npus:g}")
    if expected_addresses and snapshot.alive_nodes != tuple(sorted(expected_addresses)):
        raise RuntimeError(
            f"expected Ray node addresses {tuple(sorted(expected_addresses))}, found {snapshot.alive_nodes}"
        )


def write_cluster_snapshot(path: Path, snapshot: ClusterSnapshot) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(snapshot), indent=2, sort_keys=True) + "\n")
    path.chmod(0o644)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-nodes", type=int, required=True)
    parser.add_argument("--expected-npus", type=int, required=True)
    parser.add_argument("--expected-address", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import ray

    ray.init(address="auto", ignore_reinit_error=True)
    try:
        snapshot = build_cluster_snapshot(ray.nodes())
        write_cluster_snapshot(args.output, snapshot)
        validate_cluster(
            snapshot,
            expected_nodes=args.expected_nodes,
            expected_npus=args.expected_npus,
            expected_addresses=tuple(args.expected_address),
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
