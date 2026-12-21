import io
import json
from datetime import date, datetime
from http.client import IncompleteRead
from urllib.error import HTTPError

import pytest

from ai_backend.collection import public_status, publish_status
from ai_backend.collection.sources import KST

DAY = date(2024, 12, 11)
NOW = datetime(2024, 12, 11, 9, 13, tzinfo=KST)


def test_publisher_and_anonymous_reader(tmp_path, monkeypatch):
    report = tmp_path / "123-1.json"
    report.write_text(
        json.dumps(
            {
                "run": "123-1",
                "started_at": NOW.isoformat(),
                "event": "workflow_dispatch",
                "collection": "failure",
                "upload": "success",
                "secret": "private",
                "collection_summary": {
                    "written": 1,
                    "failed": [{"key": "private/file"}],
                },
            }
        )
    )

    class Source:
        def inventory(self, region, day):
            return {"0910.json.gz", "0920.json.gz"} if region == "seoul" else set()

        def reports(self, kind, day, known):
            if kind == "inventory" and "123-1" not in known:
                yield report

    archive = tmp_path / "status"
    archive.mkdir()
    for _ in range(2):
        publish_status.publish_day(Source(), archive, DAY, NOW)
    payload = (archive / f"{DAY}.json").read_bytes()
    assert b"private" not in payload

    def open_status(url, *, timeout):
        assert url.endswith("/status/2024-12-11.json")
        return io.BytesIO(payload)

    monkeypatch.setattr(public_status, "urlopen", open_status)
    # 정해진 과거 날짜를 사용해 호스트의 현재 날짜와 독립적으로 검증한다.
    day_info, checked = public_status.decode_day(json.loads(payload), DAY)
    assert checked == NOW
    assert day_info.inventory["seoul"].expected == 56
    assert day_info.inventory["seoul"].last_slot == "09:10"
    assert day_info.inventory["daejeon"].last_slot is None
    assert len(day_info.runs) == 1
    assert day_info.runs[0]["collection_summary"] == {"written": 1, "failed": 1}
    assert public_status.read_public_day(DAY) == (day_info, checked)


def test_public_snapshot_at_schedule_boundary(tmp_path):
    class Source:
        def inventory(self, region, day):
            return {"0910.json.gz"} if region == "seoul" else set()

        def reports(self, kind, day, known):
            return ()

    before = NOW.replace(minute=12, second=59)
    path = tmp_path / f"{DAY}.json"
    publish_status.publish_day(Source(), tmp_path, DAY, before)
    payload = json.loads(path.read_bytes())
    assert payload["present"]["seoul"] == []
    # 이전 게시기가 예약 전에 파일을 기록했던 v1 보관본도 다시 집계할 수 있어야 한다.
    payload["present"]["seoul"] = ["09:10"]
    path.write_text(json.dumps(payload))
    early, _ = public_status.decode_day(payload, DAY)
    assert early.inventory["seoul"].last_slot is None
    assert early.inventory["daejeon"].expected == 55
    assert "09:10" not in early.inventory["daejeon"].missing

    publish_status.publish_day(Source(), tmp_path, DAY, NOW)
    ready, _ = public_status.decode_day(json.loads(path.read_bytes()), DAY)
    assert ready.inventory["seoul"].last_slot == "09:10"
    assert ready.inventory["daejeon"].expected == 56
    assert "09:10" in ready.inventory["daejeon"].missing


def test_interrupted_pages_body_is_a_readable_error(monkeypatch):
    class TruncatedBody(io.BytesIO):
        def read(self, *args):
            raise IncompleteRead(b"{", 30)

    monkeypatch.setattr(
        public_status, "urlopen", lambda url, *, timeout: TruncatedBody()
    )
    with pytest.raises(ValueError, match="Pages 연결에 실패") as exc:
        public_status.read_public_day(DAY)
    assert isinstance(exc.value.__cause__, IncompleteRead)


def test_drive_duplicate_folder_ids_and_slots(monkeypatch):
    children = {
        "root": [("seoul", "a"), ("seoul", "b")],
        "a": [("inventory", "c")],
        "b": [("inventory", "d")],
        "c": [(str(DAY), "e")],
        "d": [(str(DAY), "f")],
    }

    def list_files(command, folder, *args):
        if command == "lsjson":
            return json.dumps(
                [{"Name": name, "ID": id_} for name, id_ in children[folder]]
            )
        return {"e": "0900.json.gz\n", "f": "0900.json.gz\n0910.json.gz\n"}[folder]

    monkeypatch.setattr(publish_status, "rclone", list_files)
    assert publish_status.Drive("root").inventory("seoul", DAY) == {
        "0900.json.gz",
        "0910.json.gz",
    }


def test_unpublished_day_and_unavailable_pages(monkeypatch):
    for code, expected in [(404, "아직 Pages에 게시"), (503, "HTTP 503")]:

        def failed(url, *, timeout, code=code):
            raise HTTPError(url, code, "", {}, None)

        monkeypatch.setattr(public_status, "urlopen", failed)
        with pytest.raises(ValueError, match=expected):
            public_status.read_public_day(date(2020, 1, 1))


def test_drive_listing_error_preserves_previous_snapshot(tmp_path):
    class FailingDrive:
        def inventory(self, region, day):
            raise OSError("Drive 조회 실패")

    dest = tmp_path / f"{DAY}.json"
    before = json.dumps(
        {
            "version": 1,
            "date_kst": str(DAY),
            "checked_at": NOW.isoformat(),
            "present": {"seoul": ["09:10"], "daejeon": []},
            "runs": [],
            "unreadable": 0,
        }
    )
    dest.write_text(before)
    with pytest.raises(OSError):
        publish_status.publish_day(FailingDrive(), tmp_path, DAY, NOW)
    assert dest.read_text() == before


def test_rental_summary_survives_republish_without_raw_trip_fields(tmp_path):
    report = tmp_path / "321-1.json"
    report.write_text(
        json.dumps(
            {
                "run": "321-1",
                "started_at": NOW.isoformat(),
                "collection": "failure",
                "upload": "success",
                "collection_summary": {
                    "recent_files": 2,
                    "recent_rows": 123,
                    "rental_quality": {"private": {"bike_id": "private"}},
                    "quality_unavailable": ["private/a", "private/b"],
                    "invalid_rows": 5,
                    "duplicate_rows": 4,
                    "return_conflicts": 1,
                    "total_changes": 2,
                    "backfill_files": 24,
                    "backfill_rows": 400,
                    "failed": [{"key": "private"}],
                    "deferred": ["private"],
                    "bike_id": "private",
                    "recent_keys": ["private"],
                    "started_at": NOW.isoformat(),
                },
            }
        )
    )

    class Drive:
        def inventory(self, region, day):
            return set()

        def reports(self, kind, day, known):
            if kind == "rental_history" and "321-1" not in known:
                yield report

    for _ in range(2):
        publish_status.publish_day(Drive(), tmp_path, DAY, NOW)
    data = (tmp_path / f"{DAY}.json").read_text()
    assert "private" not in data
    payload = json.loads(data)
    assert payload["runs"] == []
    snapshot, _ = public_status.decode_day(payload, DAY)
    assert len(snapshot.runs) == 1
    counts = snapshot.runs[0]["collection_summary"]
    assert (
        counts["recent_files"],
        counts["recent_rows"],
        counts["backfill_files"],
        counts["backfill_rows"],
        counts["failed"],
        counts["deferred"],
        counts["quality_unavailable"],
    ) == (2, 123, 24, 400, 1, 1, 2)
    assert "rental_quality" not in counts
    assert (
        counts["invalid_rows"],
        counts["duplicate_rows"],
        counts["return_conflicts"],
        counts["total_changes"],
    ) == (5, 4, 1, 2)


def test_rental_report_outage_isolated_and_recovered_after_rollback(tmp_path):
    path = tmp_path / f"{DAY}.json"

    class Source:
        fail = False

        def inventory(self, region, day):
            return {"0910.json.gz"} if self.fail else set()

        def reports(self, kind, day, known):
            if kind != "rental_history":
                return
            assert 0 < publish_status.remaining_seconds() <= 120
            for run in ("123-1", "124-1") if self.fail else ("123-1",):
                if run not in known:
                    report = tmp_path / f"{run}.json"
                    report.write_text(
                        json.dumps({"run": run, "started_at": NOW.isoformat()})
                    )
                    yield report
            if self.fail:
                raise publish_status.subprocess.TimeoutExpired("rclone", 120)

    drive = Source()
    publish_status.publish_day(drive, tmp_path, DAY, NOW)
    drive.fail = True
    publish_status.publish_day(drive, tmp_path, DAY, NOW)
    payload = json.loads(path.read_bytes())
    snapshot, _ = public_status.decode_day(payload, DAY)
    assert not snapshot.rental_available
    assert [r["run"] for r in snapshot.runs] == ["123-1"]
    assert snapshot.inventory["daejeon"].last_slot == "09:10"
    assert snapshot.inventory["seoul"].last_slot == "09:10"
    # 구버전 게시기가 해당 날짜의 신규 필드를 지운 경우 Drive에서 다시 수집한다.
    del payload["rental_runs"], payload["rental_available"]
    path.write_text(json.dumps(payload))
    drive.fail = False
    publish_status.publish_day(drive, tmp_path, DAY, NOW)
    snapshot, _ = public_status.decode_day(json.loads(path.read_bytes()), DAY)
    assert snapshot.rental_available
    assert [r["run"] for r in snapshot.runs] == ["123-1"]


def test_midnight_run_is_listed_once_but_counts_for_next_day(tmp_path):
    from ai_backend.collection.status import read_collection_day, rental_attempts
    from ai_backend.ui.collection_workspace import _row

    prior = date(2024, 12, 10)
    report = tmp_path / "metadata/runs/rental_history" / str(prior) / "321-1.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps(
            {
                "run": "321-1",
                "started_at": "2024-12-10T14:59:00+00:00",
                "upload": "success",
                "collection": "failure",
                "collection_summary": {
                    "started_at": "2024-12-10T15:02:00+00:00",
                    "recent_files": 3,
                    "recent_rows": 7,
                    "invalid_rows": 0,
                    "duplicate_rows": 0,
                    "return_conflicts": 0,
                    "total_changes": 0,
                    "quality_unavailable": ["private/original"],
                    "failed": [],
                    "written": 3,
                    "deferred": ["private"],
                },
            }
        )
    )

    class Drive:
        def inventory(self, region, day):
            return set()

        def reports(self, kind, day, known):
            if kind == "rental_history" and day == prior and "321-1" not in known:
                yield report

    def publish(day):
        publish_status.publish_day(Drive(), tmp_path, day, NOW)
        data = (tmp_path / f"{day}.json").read_bytes()
        assert b"private" not in data
        return public_status.decode_day(json.loads(data), day)[0]

    # 단독으로 과거 날짜를 재게시한 뒤 날짜순 게시와 비교한다.
    standalone = publish(DAY)
    before = publish(prior)
    assert [r["run"] for r in before.runs] == ["321-1"]
    assert not rental_attempts(before.runs, prior)
    after = publish(DAY)
    assert after == standalone
    for snapshot in (after, read_collection_day(tmp_path, DAY, NOW)):
        assert not snapshot.runs
        (record,) = snapshot.rental_carryover
        assert record["run"] == "321-1"
        assert _row(record)["collection"] == "부분 성공"
        assert "미시도 1개" in _row(record)["coverage"]

    # 전날의 구버전 공개본만 남은 상태에서 다음 날 단독 게시로도 경고를 복원한다.
    path = tmp_path / f"{prior}.json"
    previous = json.loads(path.read_bytes())
    previous["checked_at"] = NOW.replace(minute=12).isoformat()
    del previous["rental_runs"][0]["collection_summary"]["quality_unavailable"]
    path.write_text(json.dumps(previous))
    (recovered,) = publish(DAY).rental_carryover
    assert recovered["collection_summary"]["quality_unavailable"] == 1


@pytest.mark.parametrize("missing", [[], ["private/a", "private/b"]])
def test_republish_restores_only_missing_quality_count(tmp_path, missing):
    path = tmp_path / f"{DAY}.json"
    report = tmp_path / "321-1.json"
    counts = {"invalid_rows": 5, "duplicate_rows": 4, "return_conflicts": 1, "total_changes": 2}

    class Drive:
        reads = 0

        def inventory(self, region, day):
            return set()

        def reports(self, kind, day, known):
            if kind == "rental_history" and day == DAY and report.stem not in known:
                self.reads += 1
                yield report

    drive = Drive()

    def publish(summary):
        report.write_text(json.dumps({
            "run": report.stem,
            "started_at": NOW.isoformat(),
            "collection_summary": summary,
        }))
        publish_status.publish_day(drive, tmp_path, DAY, NOW)
        assert b"private" not in path.read_bytes()
        snapshot, _ = public_status.decode_day(json.loads(path.read_bytes()), DAY)
        (run,) = snapshot.runs
        return run["collection_summary"]

    assert publish(counts) == counts
    assert publish({"quality_unavailable": -1}) == counts
    restored = {**counts, "quality_unavailable": len(missing)}
    assert publish({"quality_unavailable": missing}) == restored
    assert publish({}) == restored
    assert drive.reads == 3
