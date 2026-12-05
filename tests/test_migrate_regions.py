import csv
from pathlib import Path

import pytest

from ai_backend.preprocessing.migrate_regions import JOURNAL, MANIFEST, migrate


def test_preview_and_resume_region_move(tmp_path, monkeypatch):
    paths = [
        Path("raw/bike/nationwide/daily_usage/daejeon/2024/02/page_0001.json.gz"),
        Path("raw/bike/nationwide/station/2026-11-28/daejeon/page_0001.json.gz"),
        Path("raw/bike/nationwide/daily_usage/seoul/2024/02/page_0001.json.gz"),
    ]
    for index, path in enumerate(paths):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(f"fixture-{index}".encode())
    manifest = tmp_path / MANIFEST
    manifest.parent.mkdir()
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "detail"])
        writer.writerows((path.as_posix(), "원본") for path in paths)
    original = manifest.read_bytes()
    assert migrate(tmp_path, "daejeon") == (2, 2)
    assert manifest.read_bytes() == original
    assert not (tmp_path / "regions").exists()

    rename = Path.rename

    def interrupt(self, target):
        if self == tmp_path / paths[1]:
            raise OSError("test interruption")
        return rename(self, target)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "rename", interrupt)
        with pytest.raises(OSError, match="interruption"):
            migrate(tmp_path, "daejeon", apply=True)
    assert not (tmp_path / paths[0]).exists()
    assert (tmp_path / JOURNAL).is_file()
    assert manifest.read_bytes() == original
    with pytest.raises(ValueError, match="진행 중"):
        migrate(tmp_path, None, apply=True)
    assert migrate(tmp_path, "daejeon", apply=True) == (2, 2)
    assert not (tmp_path / JOURNAL).exists()
    assert not (tmp_path / paths[1]).exists()
    assert (tmp_path / paths[2]).is_file()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["path"] for row in rows] == [
        "regions/daejeon/raw/bike/daily_usage/2024/02/page_0001.json.gz",
        "regions/daejeon/raw/bike/station/2026-11-28/page_0001.json.gz",
        paths[2].as_posix(),
    ]
    assert all(row["detail"] == "원본" for row in rows)
    assert [
        path.read_bytes()
        for path in manifest.parent.glob("collection_manifest.before-regions-*.csv")
    ] == [original]
    assert migrate(tmp_path, "daejeon", apply=True) == (0, 0)
