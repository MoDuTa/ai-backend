from zipfile import ZipFile

import duckdb
import pytest

from ai_backend.preprocessing.tashu_10min import run


def archive(root, release, month, rows, encoding="utf-8-sig"):
    with ZipFile(root / f"타슈 대여이력 정보_{release}.zip", "w") as z:
        body = "대여일시,대여_대여소ID,반납일시,반납_대여소ID\n" + "\n".join(rows)
        z.writestr(f"타슈({month}).csv", body.encode(encoding))


def test_tashu_rollover_and_newer_release(tmp_path):
    archive(
        tmp_path,
        "20251231",
        "25년12월",
        ["2025-01-01 0:00,ST0011,2025-01-01 0:02,ST0022"],
    )
    archive(
        tmp_path,
        "20260101",
        "25년12월",
        [
            "2025-12-31 23:59,ST0011,2026-01-01 0:09,ST0022",
            "2025-12-31 23:58,ST0001,2025-12-31 23:59,ST0011",
            "2025-12-31 23:57,ST0011,2025-12-31 23:58,ST1418",
        ],
        "cp949",
    )
    archive(
        tmp_path,
        "20260131",
        "26년01월",
        [
            "2026-01-01 00:09:59,ST0022,2026-01-01 00:10:00,ST0022",
            "2026-01-01 00:10:00,ST0022,2026-01-01 00:11:00,UNKNOWN",
            "2026-01-31 23:59,ST0011,2026-02-01 0:13,ST0022",
        ],
    )
    out = tmp_path / "out"
    report = run(tmp_path, out)
    assert len(report["skipped_older_releases"]) == 1
    assert report["sources"]["2025-12"]["internal_trips"] == 2
    assert report["sources"]["2026-01"]["invalid_events"] == [0, 1]
    assert report["outside_months"] == ["2026-02"]
    assert not (out / "2026-02.parquet").exists()
    with duckdb.connect() as db:
        rows = db.execute(
            """
            SELECT station_no, strftime(bucket_start_kst,'%Y-%m-%d %H:%M'),
                   rental_count,return_count
            FROM read_parquet(?) ORDER BY bucket_start_kst
        """,
            [str(out / "*.parquet")],
        ).fetchall()
    assert rows == [
        ("ST0011", "2025-12-31 23:50", 1, 0),
        ("ST0022", "2026-01-01 00:00", 1, 1),
        ("ST0022", "2026-01-01 00:10", 1, 1),
        ("ST0011", "2026-01-31 23:50", 1, 0),
    ]


def test_reversed_returns_keep_rentals_without_counting_false_rollovers(tmp_path):
    archive(
        tmp_path,
        "20251231",
        "25년12월",
        [
            "2025-12-01 12:20,ST0011,2025-12-01 12:10,ST0022",
            "2025-12-01 00:00,ST0011,2025-11-30 23:50,ST0022",
            "2025-12-02 13:10,ST0011,2025-12-02 13:10,ST0022",
            "2025-12-31 23:59,ST0011,2026-01-01 00:01,ST0022",
        ],
    )
    result = run(tmp_path, tmp_path / "out")
    source = result["sources"]["2025-12"]
    assert source["invalid_events"] == [0, 2]
    assert source["cross_month_returns"] == 1
    assert source["by_event_month"] == {"2025-12": [4, 1], "2026-01": [0, 1]}


def test_tashu_changed_archive_is_not_published(tmp_path, monkeypatch):
    from ai_backend.preprocessing import tashu_10min

    archive(
        tmp_path,
        "20251231",
        "25년12월",
        ["2025-12-01 0:00,ST0011,2025-12-01 0:02,ST0022"],
    )
    stage = tashu_10min.stage_month

    def change_archive(db, path, *args):
        result = stage(db, path, *args)
        path.write_bytes(b"replaced")
        return result

    monkeypatch.setattr(tashu_10min, "stage_month", change_archive)
    with pytest.raises(ValueError, match="ZIP이 변경"):
        run(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_tashu_wrong_month_never_published(tmp_path):
    archive(
        tmp_path,
        "20251231",
        "25년12월",
        ["2025-01-01 0:00,ST0011,2025-01-01 0:02,ST0022"],
    )
    with pytest.raises(ValueError, match="불일치"):
        run(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
