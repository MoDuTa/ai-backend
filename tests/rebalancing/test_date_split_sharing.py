import json
from dataclasses import replace
from shutil import copytree

import pytest

from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.date_split_sharing import (
    MANIFEST,
    PARQUET,
    ROOT,
    load_shared_split,
    publish_date_split,
    verify_registered_split,
)
from ai_backend.rebalancing.regions import DAEJEON, SEOUL


@pytest.mark.parametrize("region", [SEOUL, DAEJEON])
def test_another_pc_verifies_the_synced_dates(tmp_path, region):
    publisher = tmp_path / "publisher"
    teammate = tmp_path / "teammate"
    publisher.mkdir()
    expected = load_registered_split(region)
    folder = publish_date_split(publisher, expected)
    assert folder == publisher / ROOT / region / "v001"
    manifest = (folder / MANIFEST).read_bytes()

    assert publish_date_split(publisher, expected) == folder
    assert (folder / MANIFEST).read_bytes() == manifest
    copytree(publisher, teammate)
    assert verify_registered_split(teammate, region) == expected

    with pytest.raises(FileNotFoundError):
        load_shared_split(teammate, DAEJEON if region == SEOUL else SEOUL)


def test_existing_version_with_other_dates_is_rejected(tmp_path):
    registered = load_registered_split(SEOUL)
    alternative = replace(
        registered,
        days=(
            replace(registered.days[0], role=DateRole.VALIDATION),
            *registered.days[1:],
        ),
    )
    folder = publish_date_split(tmp_path, alternative)
    original = (folder / MANIFEST).read_bytes()

    with pytest.raises(ValueError, match="내용이 다릅니다"):
        publish_date_split(tmp_path, registered)
    with pytest.raises(ValueError, match="내용이 다릅니다"):
        verify_registered_split(tmp_path, SEOUL)
    assert (folder / MANIFEST).read_bytes() == original
    assert load_shared_split(tmp_path, SEOUL) == alternative


def test_incomplete_or_damaged_sync_does_not_load(tmp_path):
    expected = load_registered_split(DAEJEON)
    folder = publish_date_split(tmp_path, expected)
    content = (folder / PARQUET).read_bytes()
    (folder / PARQUET).unlink()
    with pytest.raises(FileNotFoundError):
        load_shared_split(tmp_path, DAEJEON)
    (folder / PARQUET).write_bytes(content[:-1])
    with pytest.raises(ValueError, match="체크섬"):
        load_shared_split(tmp_path, DAEJEON)


def test_moved_version_or_bad_manifest_is_rejected(tmp_path):
    folder = publish_date_split(tmp_path, load_registered_split(DAEJEON))
    misplaced = tmp_path / ROOT / SEOUL / "v001"
    copytree(folder, misplaced)
    with pytest.raises(ValueError, match="스키마·지역·판본"):
        load_shared_split(tmp_path, SEOUL)
    with pytest.raises(ValueError, match="판본"):
        load_shared_split(tmp_path, DAEJEON, "../v001")

    path = folder / MANIFEST
    manifest = json.loads(path.read_bytes())
    manifest["counts"]["train"] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="날짜 수"):
        load_shared_split(tmp_path, DAEJEON)


def test_operating_split_never_substitutes_v001(tmp_path):
    old = load_registered_split(DAEJEON)
    new = load_registered_split(DAEJEON, "v002")
    publish_date_split(tmp_path, old)
    with pytest.raises(FileNotFoundError):
        verify_registered_split(tmp_path, DAEJEON, new.version)
    publish_date_split(tmp_path, new)
    assert verify_registered_split(tmp_path, DAEJEON, new.version) == new
    assert verify_registered_split(tmp_path, DAEJEON) == old
    rows = tuple(
        replace(r, exclusion_reason="다른 근거") if r.exclusion_reason else r
        for r in new.days
    )
    other = replace(new, days=rows)
    assert new.coverage() == other.coverage() and new.identity() != other.identity()
    with pytest.raises(ValueError, match="내용"):
        publish_date_split(tmp_path, other)
