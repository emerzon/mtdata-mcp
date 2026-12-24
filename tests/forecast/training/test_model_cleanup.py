"""Previews and deletions of forecast_models_cleanup."""

import os
import time
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from mtdata.core import forecast_tasks
from mtdata.core._mcp_tools import shape_public_tool_output

DAY = 86400


@pytest.fixture
def cleanup(tools):
    return tools.cleanup


@pytest.fixture
def unused(store):
    """Store models that were last used the given numbers of days ago."""

    def unused(*days_ago):
        ids = []
        for number, days in enumerate(days_ago):
            model = store.save("made_up", "TEST_H1", f"model{number:02}", b"model")
            os.utime(store.model_path(model).with_name("metadata.json"), (time.time() - days * DAY,) * 2)
            ids.append(model.model_id)
        return ids

    return unused


def _ids(answer):
    return [row["model_id"] for row in answer["models"]]


def test_one_call_deletes_all_that_its_preview_shows(cleanup, unused, store):
    *old, new = unused(*[8] * 25, 1)
    preview = cleanup()
    assert _ids(preview) == old
    assert (preview["matched"], preview["deleted"]) == (25, 0)
    deleted = cleanup(dry_run=False)
    assert _ids(deleted) == old
    assert deleted["deleted"] == 25
    assert [model.model_id for model in store.list_models(include_expired=True)] == [new]


def test_age_can_be_shorter_than_the_time_after_which_models_expire(cleanup, unused, store):
    ids = unused(3, 1, 0)
    assert _ids(cleanup()) == []
    assert _ids(cleanup(older_than_days=2, dry_run=False)) == ids[:1]
    assert _ids(cleanup(older_than_days=0)) == ids[1:]


def test_limit_holds_for_preview_and_deletion(cleanup, unused):
    ids = unused(*[8] * 5)
    assert _ids(cleanup(limit=2)) == _ids(cleanup(limit=2, dry_run=False)) == ids[:2]
    preview = cleanup(limit=2, offset=1)
    assert _ids(preview) == ids[3:]
    assert preview["pagination"]["has_more"] is False


def test_deletion_refuses_an_offset_that_would_skip_models(cleanup):
    with pytest.raises(ValidationError, match="Repeat the call without offset"):
        cleanup(dry_run=False, offset=10)


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_whoever_follows_the_pages_of_a_deletion_deletes_all(cleanup, unused, store, detail):
    unused(*[8] * 5)
    page, left = {"next_offset": 0}, []
    while "next_offset" in page:
        answer = cleanup(limit=2, dry_run=False, offset=page["next_offset"], detail=detail)
        page = shape_public_tool_output(answer, tool_name="forecast_models_cleanup", detail=detail)["pagination"]
        left.append(len(store.list_models(include_expired=True)))
    assert left == [3, 1, 0]


def test_failed_deletions_are_named_and_do_not_stop_the_others(cleanup, unused, store, monkeypatch):
    first, second, third = unused(8, 8, 8)
    monkeypatch.setattr(store, "delete", Mock(side_effect=[False, OSError("lock unavailable"), True]))
    answer = cleanup(dry_run=False)
    assert answer["error_code"] == "forecast_models_cleanup_incomplete"
    assert answer["partial_failure"] is True
    assert answer["details"]["not_deleted"] == [first, second]
    assert answer["deleted"] == 1
    assert [row["deleted"] for row in answer["models"]] == [False, False, True]


def test_model_of_unknown_age_is_kept(cleanup, unused, store, monkeypatch):
    unknown, old = unused(8, 8)
    describe = store.describe_model
    monkeypatch.setattr(
        store, "describe_model",
        lambda model, **options: describe(model, **options) if model.model_id == old else Mock(side_effect=OSError)(),
    )
    answer = cleanup(dry_run=False)
    assert answer["success"] is False
    assert answer["unverified_examples"] == [unknown]
    assert answer["matched"] == answer["deleted"] == 1
    assert store.get(unknown, include_expired=True) is not None


@pytest.mark.parametrize("change", ["used", "replaced"])
def test_model_that_somebody_needs_after_the_selection_is_kept(cleanup, unused, store, monkeypatch, change):
    needed, old = unused(8, 8)
    describe = store.describe_model

    def meanwhile(model, **options):
        info = describe(model, **options)
        if model.model_id == needed:
            store.mark_used(needed) if change == "used" else store.save("made_up", "TEST_H1", "model00", b"new")
        return info

    monkeypatch.setattr(store, "describe_model", meanwhile)
    answer = cleanup(dry_run=False)
    assert answer["details"]["not_deleted"] == [needed]
    assert answer["deleted"] == 1
    assert store.load_bytes(needed) == (b"model" if change == "used" else b"new")


def test_full_detail_shows_ages_and_sizes(cleanup, unused):
    unused(9)
    (row,) = cleanup(detail="full")["models"]
    assert row["idle_days"] == pytest.approx(9, abs=0.1)
    assert row["expires_in_days"] == 0
    assert row["size_bytes"] > 5
    assert row["method"] == row["adapter_method"] == "made_up"


def test_adapter_selects_all_methods_of_a_library(cleanup, unused, store):
    unused(8)
    model = store.save("sf_theta", "TEST_H1", "model", b"model").model_id
    assert _ids(cleanup(older_than_days=0, adapter="statsforecast")) == [model]
    assert _ids(cleanup(older_than_days=0, method="statsforecast")) == []


def test_only_whole_numbers_count_models():
    for wrong in (True, 1.5, -1, 501):
        with pytest.raises(ValidationError):
            forecast_tasks.ForecastModelsCleanupRequest(limit=wrong)
