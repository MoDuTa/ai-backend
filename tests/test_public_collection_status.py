import io
import json
from datetime import date, datetime
from urllib.error import HTTPError

import pytest

from ai_backend.collection import public_status, publish_status
from ai_backend.collection.sources import KST

DAY = date(2024, 12, 11)
NOW = datetime(2024, 12, 11, 9, 10, tzinfo=KST)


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
