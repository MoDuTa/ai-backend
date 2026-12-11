import json
from datetime import date
from subprocess import CompletedProcess

import pytest

from ai_backend.collection import audit


@pytest.mark.parametrize(
    ("cron", "created", "expected"),
    [
        (
            "3,13,23,33,43,53 * * * *",
            "2026-12-09T22:03:30Z",
            "2026-12-10T07:03:00+09:00",
        ),
        ("3-53/10 * * * *", "2026-12-10T00:02:00Z", "2026-12-10T08:53:00+09:00"),
        ("3-53/10 * * * *", "2026-12-10T00:03:00Z", "2026-12-10T09:03:00+09:00"),
        ("3-53/10 * * * *", "2026-12-10T00:40:00Z", "2026-12-10T09:33:00+09:00"),
        ("52 * * * *", "2026-12-09T15:12:30Z", "2026-12-09T23:52:00+09:00"),
        (
            "22 2,5,8,11,14,17,20,23 * * *",
            "2026-12-10T00:40:00Z",
            "2026-12-10T08:22:00+09:00",
        ),
        ("20 15 * * *", "2026-12-10T01:00:00Z", "2026-12-10T00:20:00+09:00"),
    ],
)
def test_scheduled_slot_uses_creation_and_utc(cron, created, expected):
    scheduled, source = audit.scheduled_time(cron, None, created)
    assert scheduled.isoformat() == expected
    assert source == "estimated_from_run_created_at"


def test_run_record_keeps_upload_failure_and_collection_counts(monkeypatch, tmp_path):
    env = {
        "GITHUB_EVENT_NAME": "schedule",
        "SCHEDULE": "3-53/10 * * * *",
        "CREATED_AT": "2026-12-09T22:03:02Z",
        "LOOKUP_STATUS": "success",
        "COLLECT_STATUS": "success",
        "UPLOAD_STATUS": "failure",
        "AUDIT_STATUS": "skipped",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("SCHEDULED_AT", raising=False)
    summary = {"written": 2, "skipped": 0, "failed": []}
    (tmp_path / "collection-summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    reports = tmp_path / "reports"
    audit.record_run(
        reports, "123-2", audit.timestamp("2026-12-10T07:14:00+09:00"), "inventory"
    )
    path = reports / "metadata/runs/inventory/2026-12-10/123-2.json"
    log = json.loads(path.read_text(encoding="utf-8"))
    assert log["start_delay_seconds"] == 660
    assert log["upload"] == "failure" and log["collection_summary"] == summary
    assert log["finished_at"]


def test_manual_unknown_and_explicit_schedule_are_distinct():
    assert audit.scheduled_time("", None, "2026-12-10T01:00:00Z") == (None, "manual")
    assert audit.scheduled_time("52 * * * *", None, None) == (None, "unknown")
    supplied = "2026-12-09T17:52:00Z"
    assert audit.scheduled_time("52 * * * *", supplied, None) == (
        audit.timestamp(supplied),
        "event",
    )


@pytest.mark.parametrize("lookup_fails", [False, True])
def test_previous_day_audit_counts_each_region_and_preserves_lookup_failure(
    monkeypatch, tmp_path, lookup_fails
):
    day = date(2026, 12, 9)
    root = tmp_path / "reports"
    slots = audit.inventory_slots(day)
    existing = set(slots["seoul"])
    existing.remove("seoul/inventory/2026-12-09/0700.json.gz")
    existing.add("daejeon/inventory/2026-12-09/2350.json.gz")
    existing.add("daejeon/inventory/2026-12-10/0000.json.gz")

    def list_files(cmd, **kwargs):
        assert (
            len((tmp_path / "inventory-audit-keys.txt").read_text().splitlines()) == 288
        )
        return CompletedProcess(
            cmd, 1 if lookup_fails else 0, stdout="\n".join(existing)
        )

    monkeypatch.setenv("DRIVE_FOLDER_ID", "test")
    monkeypatch.setattr(audit.subprocess, "run", list_files)
    if lookup_fails:
        with pytest.raises(SystemExit):
            audit.audit_inventory(day, root, "200-1")
    else:
        audit.audit_inventory(day, root, "200-1")
    report = json.loads(
        (root / "metadata/inventory_coverage/2026-12-09/200-1.json").read_text()
    )
    if lookup_fails:
        assert report["status"] == "lookup_failed" and "regions" not in report
    else:
        assert report["regions"]["seoul"] == {
            "expected": 144,
            "present": 143,
            "missing_count": 1,
            "missing_slots_kst": ["07:00"],
        }
        assert report["regions"]["daejeon"]["present"] == 1
        assert report["regions"]["daejeon"]["missing_count"] == 143
