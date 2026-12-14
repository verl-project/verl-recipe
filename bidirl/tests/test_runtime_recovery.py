import pytest

from bidirl.runtime import RecoveryStore, group_is_complete


def test_partial_resume_appends_only_new_tokens_and_tracks_versions():
    store = RecoveryStore()
    store.start("sample-0")
    first = store.resume("sample-0", emitted_prefix=(), new_tokens=(1, 2), model_version=4)
    final = store.resume(
        "sample-0",
        emitted_prefix=first.token_ids,
        new_tokens=(3, 4),
        model_version=5,
        complete=True,
    )

    assert final.token_ids == (1, 2, 3, 4)
    assert (final.min_model_version, final.max_model_version) == (4, 5)
    assert group_is_complete([final])


def test_resume_rejects_a_prefix_that_would_duplicate_tokens():
    store = RecoveryStore()
    store.start("sample-0")
    store.resume("sample-0", emitted_prefix=(), new_tokens=(1, 2), model_version=4)

    with pytest.raises(ValueError, match="prefix"):
        store.resume("sample-0", emitted_prefix=(), new_tokens=(1, 2, 3), model_version=4)
