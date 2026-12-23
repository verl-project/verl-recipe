from pathlib import Path

import bidirl

RECIPE_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_VERL = RECIPE_ROOT / "REQUIRED_VERL.txt"
EXPECTED_COMMIT = "7aed6b230776f963fa09509c10d9c3a767d1102c"


def parse_required_verl(path: Path) -> dict[str, str]:
    fields = {}
    for line in path.read_text().splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        fields[key.strip()] = value.strip()
    return fields


def test_required_verl_is_public_v080():
    fields = parse_required_verl(REQUIRED_VERL)

    assert fields["UPSTREAM"] == "https://github.com/verl-project/verl.git"
    assert fields["MODE"] == "pinned_tag"
    assert fields["TAG"] == "v0.8.0"
    assert fields["COMMIT"] == EXPECTED_COMMIT
    assert EXPECTED_COMMIT in fields["PIP_INSTALL"]
    assert fields["PIP_INSTALL"].startswith('pip install "verl@git+https://github.com/verl-project/verl.git@')


def test_package_version_names_the_target_release():
    assert bidirl.__version__.startswith("0.8.0")
