from datetime import datetime, timedelta

import duckdb
import pytest

from ai_backend.preprocessing.daejeon_targets import build_month


@pytest.mark.parametrize(
    ("month", "next_month", "carry"),
    [
        ("2025-05", "2025-06", True),
        ("2025-06", "2025-07", False),
        ("2025-12", "2026-01", False),
        ("2026-06", "2026-07", False),
        ("2026-10", None, False),
    ],
)
def test_month_end_and_independent_halves(tmp_path, month, next_month, carry):
    begin = datetime.fromisoformat(month + "-01")
    end = (begin + timedelta(days=32)).replace(day=1)
    with duckdb.connect() as db:
        db.execute("CREATE TABLE gaps(lo TIMESTAMP, hi TIMESTAMP)")
        meta = {}
        paths = []
        for name, minutes in [(month, [-30, -20, -10]), (next_month, [0, 10, 20])]:
            if name is None:
                continue
            db.execute(
                "CREATE OR REPLACE TABLE bins(station_no VARCHAR,bucket_start_kst TIMESTAMP,rental_count INT,return_count INT)"
            )
            db.executemany(
                "INSERT INTO bins VALUES ('ST0002',?,0,1)",
                [(end + timedelta(minutes=m),) for m in minutes],
            )
            p = tmp_path / (name + ".parquet")
            db.table("bins").write_parquet(str(p))
            paths.append(p)
            meta[name] = {"sha256": "sample"}
        dest = tmp_path / "result"
        build_month(
            db, month, paths[0], paths[1] if next_month else None, None, dest, meta
        )
        rows = {
            t: (a, b, c, d)
            for t, a, b, c, d in db.execute(
                "SELECT * EXCLUDE(station_no) FROM read_parquet(?)",
                [str(dest / "targets.parquet")],
            ).fetchall()
        }
        assert rows[end - timedelta(minutes=60)] == (None, None, 0, 3)
        assert rows[end - timedelta(minutes=30)] == (
            0,
            3,
            0 if carry else None,
            3 if carry else None,
        )


@pytest.mark.parametrize("begin,expected", [("18:10", [(0, 3)]), ("12:00", [])])
def test_gap_must_be_known_before_validation(tmp_path, begin, expected):
    with duckdb.connect() as db:
        db.execute("CREATE TABLE gaps AS SELECT ?::TIMESTAMP lo, TIMESTAMP '2025-07-01 06:10' hi",
                   ["2025-06-30 " + begin])
        p = tmp_path / "2025-06.parquet"
        db.sql("""SELECT 'ST0002' station_no, t bucket_start_kst, 0 rental_count, 1 return_count
            FROM range(TIMESTAMP '2025-06-30 22:00', TIMESTAMP '2025-06-30 22:30',
                       INTERVAL '10 minutes') s(t)""").write_parquet(str(p))
        dest = tmp_path / "out"
        build_month(db, "2025-06", p, tmp_path / "2025-07.parquet", None, dest,
                    {"2025-06": {"sha256": "sample"}})
        assert db.execute("""SELECT target_rental_0_30, target_return_0_30
            FROM read_parquet(?) WHERE prediction_at_kst='2025-06-30 22:00'""",
            [str(dest / "targets.parquet")]).fetchall() == expected


def test_citywide_gap_and_missing_bucket_are_unknown(tmp_path):
    with duckdb.connect() as db:
        db.execute(
            "CREATE TABLE gaps AS SELECT TIMESTAMP '2024-05-21' AS lo, TIMESTAMP '2024-06-01' AS hi"
        )
        p = tmp_path / "2024-05.parquet"
        db.sql("""
            SELECT 'ST0002' AS station_no, t AS bucket_start_kst, 1 AS rental_count, 0 AS return_count
            FROM range(TIMESTAMP '2024-05-20 22:30', TIMESTAMP '2024-05-21 01:00', INTERVAL '10 minutes') s(t)
            WHERE t <> TIMESTAMP '2024-05-20 23:10'
        """).write_parquet(str(p))
        dest = tmp_path / "out"
        build_month(
            db, "2024-05", p, None, None, dest, {"2024-05": {"sha256": "sample"}}
        )
        actual = db.execute(
            """
            SELECT target_rental_0_30, target_return_0_30,target_rental_30_60,target_return_30_60
            FROM read_parquet(?) WHERE prediction_at_kst IN
            (TIMESTAMP '2024-05-20 23:00', TIMESTAMP '2024-05-20 23:30', TIMESTAMP '2024-05-21 00:00')
            ORDER BY prediction_at_kst
        """,
            [str(dest / "targets.parquet")],
        ).fetchall()
        assert actual == [(None, None, 3, 0), (3, 0, None, None)]
