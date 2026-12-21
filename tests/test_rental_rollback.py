import gzip
import json
from datetime import datetime

import pytest

from ai_backend.collection import rental_backfill as rb
from ai_backend.collection import rental_history, rental_rollback
from ai_backend.collection.sources import KST

START = datetime(2027, 1, 1, 4, tzinfo=KST)
DAY = START.date()
PLAN = [task for task in rental_history.rental_tasks(START) if "/backfill/" in task[0]]
BASE, FIRST, SECOND = rb.variants(PLAN[0][0])


def put(root, key, content=b""):
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def snapshot(key, *, partial=False, legacy=False):
    hour = datetime.strptime(key.split("/")[-1], "%Y%m%d_%H.json.gz").replace(
        tzinfo=KST
    )
    obj = {"rental_hour": hour.isoformat(), "total": 0, "rows": []}
    if not legacy:
        obj["quality"] = {
            "raw_rows": 0,
            "invalid_rows": 0,
            "duplicate_rows": 0,
            "return_conflicts": 0,
            "total_changes": int(partial),
            "rejected_by_reason": {},
        }
    return gzip.compress(
        json.dumps(
            {
                "schema_version": 1,
                "pages": [{"collected_at": START.isoformat(), "response": obj}],
            }
        ).encode()
    )


@pytest.mark.parametrize("problem", ["missing", "duplicate", "hour", "total", "valid"])
def test_rollback_and_monthly_reader_agree_on_stored_trips(tmp_path, problem):
    from ai_backend.preprocessing.rental_history_month import _read

    for key, _ in PLAN:
        put(tmp_path, key, snapshot(key))
        rb.write_marker(tmp_path, key, "reported")

    data = json.loads(gzip.decompress(snapshot(BASE)))
    first = data["pages"][0]["response"]
    hour = datetime.fromisoformat(first["rental_hour"])
    trip = {
        "bike_id": "B1",
        "rent_at": hour.isoformat(),
        "rent_station_no": "101",
        "return_at": None,
        "return_station_no": None,
    }
    # 요약 수치는 서로 맞지만 저장된 거래가 누락되거나 페이지끼리 모순될 수 있다.
    first["total"] = first["quality"]["raw_rows"] = 1
    if problem != "missing":
        first["total"] = first["quality"]["raw_rows"] = 2
        first["rows"] = [trip]
        second = {
            "rental_hour": START.isoformat() if problem == "hour" else hour.isoformat(),
            "total": 1 if problem == "total" else 2,
            "rows": [trip if problem == "duplicate" else {**trip, "bike_id": "B2"}],
        }
        data["pages"].append({"collected_at": START.isoformat(), "response": second})
    put(tmp_path, BASE, gzip.compress(json.dumps(data).encode()))

    result = rental_rollback.check(DAY, drive=tmp_path)
    if problem == "valid":
        assert len(list(_read(tmp_path / BASE, hour))) == 2
        assert result["complete_hours"] == 24
        assert not result["issues"]
    else:
        with pytest.raises(ValueError):
            list(_read(tmp_path / BASE, hour))
        assert result["complete_hours"] == 23
        assert result["issues"] == [
            {"rental_hour_kst": "2026-12-31 00:00", "status": "unknown"}
        ]


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("problem", ["legacy", "unreadable", "partial"])
def test_reported_marker_cannot_certify_quality(tmp_path, remote, problem):
    from hashlib import sha256

    root = tmp_path / "raw"
    receipts = tmp_path / "receipts"
    for key, _ in PLAN:
        content = snapshot(key)
        if key == BASE:
            content = {
                "legacy": snapshot(key, legacy=True),
                "unreadable": b"broken",
                "partial": snapshot(key, partial=True),
            }[problem]
        put(root, key, content)
        if remote:
            rb.write_marker(root, key, "reported")
        else:
            rb.write_marker(
                receipts, key, "reported", root, sha256(content).hexdigest()
            )
    args = {"drive": root} if remote else {"output": root, "receipts": receipts}
    result = rental_rollback.check(DAY, **args)
    assert result["complete_hours"] == 23
    assert result["issues"] == [
        {"rental_hour_kst": "2026-12-31 00:00", "status": "unknown"}
    ]


def test_rollback_check_uses_remote_markers_and_never_collects(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(rental_history, "fetch", lambda *_: pytest.fail("API request"))
    for key, _ in PLAN:
        put(tmp_path, key, snapshot(key))
        rb.write_marker(tmp_path, key, "reported")
    args = ["--drive-root", str(tmp_path), "--day", str(DAY)]
    assert rental_rollback.main(args) == 0
    assert json.loads(capsys.readouterr().out)["complete_hours"] == 24

    rb.write_marker(tmp_path, BASE, "partial")
    assert (
        rental_rollback.check(DAY, drive=tmp_path)["issues"][0]["status"] == "unknown"
    )
    (tmp_path / rb.marker(BASE, "reported")).unlink()
    # 부분 상태와 정상 품질이 충돌할 때도 보완 횟수를 추측하지 않는다.
    assert (
        rental_rollback.check(DAY, drive=tmp_path)["issues"][0]["status"] == "unknown"
    )
    put(tmp_path, BASE, snapshot(BASE, partial=True))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert rental_rollback.main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["complete_hours"] == 23
    assert result["issues"] == [
        {
            "rental_hour_kst": "2026-12-31 00:00",
            "status": "pending",
            "next_key": FIRST,
            "remaining": 2,
        }
    ]
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    rb.write_marker(tmp_path, FIRST, "failed")
    issue = rental_rollback.check(DAY, drive=tmp_path)["issues"][0]
    assert issue["next_key"] == SECOND and issue["remaining"] == 1
    put(tmp_path, SECOND, snapshot(SECOND))
    rb.write_marker(tmp_path, SECOND, "reported")
    assert not rental_rollback.check(DAY, drive=tmp_path)["issues"]


def test_rollback_restores_drive_report_and_flags_exhaustion(tmp_path):
    known = {BASE, FIRST, rb.marker(BASE, "partial"), rb.marker(FIRST, "partial")}
    for key in known:
        put(tmp_path, key, snapshot(key, partial=True) if key in (BASE, FIRST) else b"")
    versions = rb.failed_versions(PLAN, {}, known, remote=known)
    failure = {
        "kind": "rental_history",
        "failed": [{"key": SECOND}],
        "failed_versions": versions,
    }
    put(
        tmp_path,
        f"metadata/failures/rental_history/{DAY}/run.json",
        json.dumps(failure).encode(),
    )
    report = rental_rollback.check(DAY, drive=tmp_path)
    assert report["issues"][0]["status"] == "exhausted"
    assert report["issues"][0]["remaining"] == 0
    assert all(row["status"] == "missing_base" for row in report["issues"][1:])


def test_rollback_local_checks_match_snapshot_and_detect_unreadable_file(tmp_path):
    from hashlib import sha256

    output = tmp_path / "raw"
    receipts = tmp_path / "other"
    original = snapshot(BASE, partial=True)
    put(output, BASE, original)
    rb.write_marker(receipts, BASE, "partial", output, sha256(original).hexdigest())
    result = rental_rollback.check(DAY, output=output, receipts=receipts)
    assert result["issues"][0]["next_key"] == FIRST
    put(output, BASE, b"different")
    result = rental_rollback.check(DAY, output=output, receipts=receipts)
    assert result["issues"][0]["status"] == "unknown"
    assert not (tmp_path / "raw.receipts").exists()
