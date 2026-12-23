import os

import pytest

from bidirl.compat.v080 import EXPECTED_COMMIT, VerlCompatibilityError, verify_source_checkout

VERL_SOURCE = os.environ.get("BIDIRL_VERL_SOURCE")


def test_external_source_is_an_explicit_test_input():
    expected = os.environ.get("BIDIRL_VERL_SOURCE")
    assert VERL_SOURCE == expected


@pytest.mark.skipif(VERL_SOURCE is None, reason="Set BIDIRL_VERL_SOURCE to an exact veRL v0.8.0 source checkout")
def test_exact_v080_source_exposes_required_extension_points():
    contract = verify_source_checkout(VERL_SOURCE)
    assert contract.commit == EXPECTED_COMMIT
    assert contract.tag == "v0.8.0"


def test_a_non_verl_checkout_fails_with_actionable_error(tmp_path):
    with pytest.raises(VerlCompatibilityError, match="identify veRL checkout"):
        verify_source_checkout(tmp_path)


def test_exported_archive_manifest_retains_exact_identity(tmp_path):
    (tmp_path / ".verl-source-commit").write_text(EXPECTED_COMMIT + "\n")
    with pytest.raises(VerlCompatibilityError, match="missing verl/"):
        verify_source_checkout(tmp_path)


def test_exported_archive_manifest_rejects_wrong_identity(tmp_path):
    (tmp_path / ".verl-source-commit").write_text("not-the-v080-commit\n")
    with pytest.raises(VerlCompatibilityError, match="expected"):
        verify_source_checkout(tmp_path)
