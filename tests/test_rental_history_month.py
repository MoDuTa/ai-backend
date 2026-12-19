import gzip
import json
from datetime import datetime, timedelta

import pyarrow.parquet as pq
import pytest

from ai_backend.collection import realtime
from ai_backend.collection.sources import KST
from ai_backend.preprocessing.rental_history_month import convert

HOUR = datetime(2026, 12, 31, 23, tzinfo=KST)
RENT = HOUR + timedelta(minutes=48)
RETURN = RENT + timedelta(minutes=17)


def write(
    root, slot, received, *, returned=False, bike="one", destination="456", empty=False
):
    row = {
        "bike_id": bike,
        "rent_station_no": "123",
        "rent_at": RENT.isoformat(),
        "return_station_no": destination if returned else None,
        "return_at": RETURN.isoformat() if returned else None,
        "use_distance": 300.0 if returned else None,
        "use_minutes": 17 if returned else None,
    }
    rows = [] if empty else [row]
    page = {
        "collected_at": received.isoformat(),
        "response": {"rental_hour": HOUR.isoformat(), "total": len(rows), "rows": rows},
    }
    path = root / "seoul/rental_history" / slot / "20261231_23.json.gz"
    realtime.save_snapshot(path, lambda: [page], received, "seoul/rental_history")
    return path


def test_cross_year_first_seen_and_completed_return(tmp_path):
    first = RENT + timedelta(minutes=4)
    second = RETURN + timedelta(minutes=7)
    write(tmp_path, "2026-12-31/2350", first)
    write(tmp_path, "2027-01-01/0010", second, returned=True)
    write(tmp_path, "2027-01-01/0020", second + timedelta(minutes=10), returned=True)
    write(tmp_path, "2027-01-01/backfill", second + timedelta(hours=5), returned=True)
    out = tmp_path / "processed"
    summary = convert(tmp_path, "2026-12", out)
    folder = out / "seoul/rental_history"
    assert json.loads((folder / "2026-12.delays.json").read_text()) == summary
    assert summary["snapshots"] == 4 and summary["rental_hours"] == 1
    assert summary["rent"]["samples"] == summary["return"]["samples"] == 1
    assert summary["pending_returns"] == 0
    assert summary["rent"]["within_10min_pct"] == 100
    assert summary["return"]["p95_seconds"] == 420
    (row,) = pq.read_table(folder / "2026-12.parquet").to_pylist()
    assert row["rent_first_seen_at"] == first and row["return_first_seen_at"] == second
    assert row["return_at"] == RETURN and row["use_minutes"] == 17
    assert row["rent_delay_seconds"] == 240
    with pytest.raises(FileExistsError):
        convert(tmp_path, "2026-12", out)
    with pytest.raises(ValueError, match="원본"):
        convert(tmp_path, "2027-01", out)


def test_pending_and_empty_with_no_fabricated_return(tmp_path):
    out = tmp_path / "processed"
    write(tmp_path, "2026-12-31/2350", RENT, empty=True)
    empty = convert(tmp_path, "2026-12", out)
    assert empty["rent"]["samples"] == 0 and empty["rent"]["p95_seconds"] is None
    write(tmp_path, "2027-01-01/0000", RENT + timedelta(minutes=14))
    pending = convert(tmp_path, "2026-12", out, overwrite=True)
    assert (
        pending["pending_returns"] == 1
        and pending["return"]["within_10min_pct"] is None
    )
    assert pending["rent"]["within_10min_pct"] == 0
    (row,) = pq.read_table(out / "seoul/rental_history/2026-12.parquet").to_pylist()
    assert (
        row["return_at"]
        is row["return_first_seen_at"]
        is row["return_delay_seconds"]
        is None
    )


def test_cross_snapshot_conflicts_keep_rent_and_other_returns(tmp_path):
    out = tmp_path / "processed"
    write(tmp_path, "2026-12-31/2350", RENT)
    write(tmp_path, "2027-01-01/0010", RETURN, returned=True)
    write(tmp_path, "2027-01-01/0020", RETURN, returned=True, bike="two")
    for slot, dest in [
        ("backfill", "789"),
        ("backfill-1", "456"),
        ("backfill-2", "456"),
    ]:
        write(
            tmp_path,
            "2027-01-01/" + slot,
            RETURN + timedelta(hours=5),
            returned=True,
            destination=dest,
        )
    result = convert(tmp_path, "2026-12", out)
    assert result["return_conflicts"] == result["pending_returns"] == 1
    assert result["rent"]["samples"] == 2 and result["return"]["samples"] == 1
    rows = pq.read_table(out / "seoul/rental_history/2026-12.parquet").to_pylist()
    by_bike = {row["bike_id"]: row for row in rows}
    assert by_bike["two"]["return_at"] == RETURN
    assert by_bike["one"]["rent_first_seen_at"] == RENT
    for name in (
        "return_at",
        "return_station_no",
        "return_first_seen_at",
        "return_delay_seconds",
        "use_distance",
        "use_minutes",
    ):
        assert by_bike["one"][name] is None


def test_truncated_snapshot_preserves_result(tmp_path):
    out = tmp_path / "processed"
    write(tmp_path, "2027-01-01/0010", RETURN, returned=True)
    convert(tmp_path, "2026-12", out)
    file = out / "seoul/rental_history/2026-12.parquet"
    original = file.read_bytes()
    bad = write(tmp_path, "2027-01-01/backfill", RETURN, returned=True)
    with gzip.open(bad, "rt", encoding="utf8") as f:
        data = json.load(f)
    data["pages"][0]["response"]["total"] = 3
    with gzip.open(bad, "wt", encoding="utf8") as f:
        json.dump(data, f)
    with pytest.raises(ValueError, match="페이지 누락"):
        convert(tmp_path, "2026-12", out, overwrite=True)
    assert file.read_bytes() == original


def test_api_snapshots_to_monthly_report(tmp_path, monkeypatch):
    from ai_backend.collection import rental_history

    monkeypatch.setenv("SEOUL_API_KEY", "test")
    row = {
        "BIKE_ID": "one",
        "RENT_ID": "00123",
        "RENT_DT": "2026-12-31 23:48:00",
        "RTN_ID": "",
        "RTN_DT": "",
        "SEX_CD": "excluded",
    }

    def fetch(url, open_url):
        is_target = url.endswith("/2026-12-31/23")
        body = {"RESULT": {"CODE": "INFO-200"}}
        if is_target:
            body = {
                "rentData": {
                    "RESULT": {"CODE": "INFO-000"},
                    "list_total_count": 1,
                    "row": [row],
                }
            }
        return {"collected_at": received.isoformat(), "response": body}

    monkeypatch.setattr(rental_history, "fetch", fetch)
    for received in (RENT + timedelta(minutes=4), RETURN + timedelta(minutes=7)):
        if received >= RETURN:
            row.update(RTN_ID="00456", RTN_DT="2027-01-01 00:05:00")
        assert realtime.collect("rental_history", received, tmp_path, set(), None)
    out = tmp_path / "processed"
    summary = convert(tmp_path, "2026-12", out)
    assert summary["rent"]["samples"] == summary["return"]["samples"] == 1
    assert summary["rent"]["median_seconds"] == 240
    assert summary["return"]["median_seconds"] == 420
    (trip,) = pq.read_table(out / "seoul/rental_history/2026-12.parquet").to_pylist()
    assert trip["rent_station_no"] == "123" and trip["return_station_no"] == "456"
    assert "SEX_CD" not in trip


def test_recover_interrupted_pair_without_parsing_invalid_input(
    tmp_path, monkeypatch, capsys
):
    from ai_backend.preprocessing import rental_history_month as monthly

    out = tmp_path / "processed"
    write(tmp_path, "2027-01-01/0010", RETURN, returned=True)
    convert(tmp_path, "2026-12", out)
    folder = out / "seoul/rental_history"
    parquet = folder / "2026-12.parquet"
    report = folder / "2026-12.delays.json"
    before = (parquet.read_bytes(), report.read_bytes())
    pending = folder / ".publication-pending"
    (pending / "old").mkdir(parents=True)
    (pending / "ready").mkdir()
    (pending / "changes.json").write_text(
        json.dumps({parquet.name: True, report.name: True})
    )
    parquet.replace(pending / "old" / parquet.name)
    parquet.write_bytes(b"replacement")
    (pending / "ready" / report.name).write_bytes(b"waiting")
    bad = write(tmp_path, "2027-01-01/backfill", RETURN, returned=True)
    with gzip.open(bad, "wt", encoding="utf8") as stream:
        json.dump({"schema_version": 0}, stream)
    with pytest.raises(ValueError, match="지원하지 않는"):
        convert(tmp_path, "2026-12", out, overwrite=True)
    from ai_backend.preprocessing import publication

    monkeypatch.setattr("sys.argv", ["publication", "--inspect", str(folder)])
    publication.main()
    expected = capsys.readouterr().out.split("--expect ")[-1].strip()
    with pytest.raises(ValueError, match="같은 파일 목록"):
        monthly.recover(out, "2026-11", expected=expected)
    with pytest.raises(ValueError, match="일치하지 않습니다"):
        monthly.recover(out, "2026-12", expected="invalid")
    command = ["monthly", "--recover", "2026-12", "--output", str(out)]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit) as exc:
        monthly.main()
    assert exc.value.code == 2 and "--expect" in capsys.readouterr().err
    assert parquet.read_bytes() == b"replacement"
    monkeypatch.setattr("sys.argv", command + ["--expect", expected])
    monthly.main()
    assert json.loads(capsys.readouterr().out)["recovered"]
    assert before == (parquet.read_bytes(), report.read_bytes())
    assert not pending.exists()
    assert not monthly.recover(out, "2026-12", expected=expected)
