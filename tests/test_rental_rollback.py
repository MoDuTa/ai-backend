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
        json.dumps({"schema_version": 1, "pages": [{"response": obj}]}).encode()
    )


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
