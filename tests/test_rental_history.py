import gzip
import json
from datetime import datetime, timedelta

import pytest

from ai_backend.collection import realtime
from ai_backend.collection import rental_history as trips
from ai_backend.collection.sources import KST, SourceError

HOUR = datetime(2026, 12, 16, 22, tzinfo=KST)


def ride(bike="bike-1"):
    return {
        "BIKE_ID": bike,
        "RENT_DT": "2026-12-16 22:01:00",
        "RENT_ID": "00123",
        "RTN_DT": "2026-12-16 22:05:00",
        "RTN_ID": "00456",
        "USE_MIN": "4",
        "USE_DST": "813.50",
        "BIRTH_YEAR": "private",
        "SEX_CD": "private",
        "USR_CLS_CD": "private",
    }


def response(rows, total=None, at=HOUR + timedelta(minutes=12)):
    return {
        "collected_at": at.isoformat(),
        "response": {
            "rentData": {
                "RESULT": {"CODE": "INFO-000"},
                "list_total_count": len(rows) if total is None else total,
                "row": rows,
            }
        },
    }


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("SEOUL_API_KEY", "test")


def test_pages_and_safe_fields(monkeypatch):
    calls = []

    def read(url, open_url):
        calls.append(url)
        if len(calls) == 1:
            return response([ride(str(i)) for i in range(1000)], 1001)
        return response(
            [dict(ride(), RTN_DT="", RTN_ID="")], 1001, HOUR + timedelta(minutes=13)
        )

    monkeypatch.setattr(trips, "fetch", read)
    pages = trips.rental_pages(HOUR)
    assert all(
        url.startswith("http://openapi.seoul.go.kr:8088/test/json/") for url in calls
    )
    assert calls[0].endswith("/tbCycleRentData/1/1000/2026-12-16/22")
    assert calls[1].endswith("/1001/2000/2026-12-16/22")
    assert pages[0]["collected_at"] != pages[1]["collected_at"]
    assert "private" not in json.dumps(pages)
    row = pages[0]["response"]["rows"][0]
    assert (row["rent_station_no"], row["return_station_no"], row["use_distance"]) == (
        "123",
        "456",
        813.5,
    )
    assert pages[1]["response"]["rows"][0]["return_at"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"RENT_DT": "2026-12-16 21:59:59"},
        {"RENT_ID": ""},
        {"BIKE_ID": ""},
        {"RTN_DT": "2026-12-16 22:00:00"},
        {"RTN_ID": ""},
        {"USE_DST": "nan"},
    ],
)
def test_rejects_invalid_trip(monkeypatch, bad):
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: response([ride() | bad]))
    with pytest.raises(SourceError):
        trips.rental_pages(HOUR)


@pytest.mark.parametrize("last", [response([], 2), response([ride("b"), ride("c")], 2)])
def test_rejects_incomplete_or_oversized_pages(monkeypatch, last):
    monkeypatch.setattr(trips, "PAGE_SIZE", 1)
    pages = iter([response([ride()], 2), last])
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: next(pages))
    with pytest.raises(SourceError, match="페이지 누락"):
        trips.rental_pages(HOUR)


@pytest.mark.parametrize(
    ("new_total", "last_rows"), [(5, [ride("c"), ride("d")]), (2, [])]
)
def test_total_drift_bounded_by_initial_page_count(monkeypatch, new_total, last_rows):
    monkeypatch.setattr(trips, "PAGE_SIZE", 2)
    pages = iter([response([ride("a"), ride("b")], 3), response(last_rows, new_total)])
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: next(pages))
    saved = trips.rental_pages(HOUR)
    assert len(saved) == 2
    assert saved[0]["response"]["quality"]["total_changes"] == 1
    assert [p["response"]["reported_total"] for p in saved] == [3, new_total]
    assert all(p["response"]["total"] == 2 + len(last_rows) for p in saved)


def test_filter_and_dedup_keep_raw_offsets_and_first_seen(monkeypatch, tmp_path):
    import pyarrow.parquet as pq

    from ai_backend.preprocessing.rental_history_month import convert

    monkeypatch.setattr(trips, "PAGE_SIZE", 3)
    first = HOUR + timedelta(minutes=3)
    second = HOUR + timedelta(minutes=8)
    pending = dict(ride(), RTN_DT="", RTN_ID="")
    pages = iter(
        [
            response([pending, pending, dict(ride(), RENT_ID="private")], 7, first),
            response([ride(), dict(ride("b"), USE_DST="nan"), ride("c")], 7, second),
            response([ride("d")], 7, second),
        ]
    )
    calls = []

    def read(url, open_url):
        calls.append(url)
        return next(pages)

    monkeypatch.setattr(trips, "fetch", read)
    plan = [next(trips.rental_tasks(HOUR))]
    summary = tmp_path / "report.json"
    assert realtime.collect_plan(
        "rental_history", HOUR, tmp_path, set(), plan, summary, sleep=lambda _: None
    )
    assert [url.split("/tbCycleRentData/")[1].split("/2026")[0] for url in calls] == [
        "1/3",
        "4/6",
        "7/9",
    ]
    report = json.loads(summary.read_text(encoding="utf8"))
    key = plan[0][0]
    assert report["recent_rows"] == 3
    assert report["invalid_rows"] == report["duplicate_rows"] == 2
    q = report["rental_quality"][key]
    assert q["raw_rows"] == 7
    assert q["cross_page_duplicates"] == 1
    assert q["rejected_by_reason"] == {"rent_station": 1, "use_distance": 1}
    with gzip.open(tmp_path / key, "rt", encoding="utf8") as f:
        saved = json.load(f)
    assert "private" not in json.dumps([report, saved])
    assert all(p["response"]["total"] == 3 for p in saved["pages"])
    assert saved["pages"][0]["response"]["quality"] == q
    out = tmp_path / "output"
    assert convert(tmp_path, "2026-12", out)["rent"]["samples"] == 3
    rows = pq.read_table(out / "seoul/rental_history/2026-12.parquet").to_pylist()
    (trip,) = [r for r in rows if r["bike_id"] == "bike-1"]
    assert trip["rent_first_seen_at"] == first
    assert trip["return_first_seen_at"] == second
    assert trip["rent_delay_seconds"] == 120 and trip["return_delay_seconds"] == 180


@pytest.mark.parametrize("recover", [True, False])
def test_reversed_page_time_retries_whole_hour_before_saving(
    monkeypatch, tmp_path, recover
):
    from ai_backend.preprocessing.rental_history_month import convert

    monkeypatch.setattr(trips, "PAGE_SIZE", 1)
    first = HOUR + timedelta(minutes=8)
    pending = dict(ride(), RTN_DT="", RTN_ID="")
    reversed_pages = [
        response([pending], 2, first),
        response([ride()], 2, first - timedelta(seconds=1)),
    ]
    # 재조회는 첫 페이지부터 다시 시작하며 같은 시각에 받은 두 페이지도 유효하다.
    retry_at = first + timedelta(seconds=5)
    normal = [response([pending], 2, retry_at), response([ride()], 2, retry_at)]
    pages = iter(reversed_pages + (normal if recover else reversed_pages * 2))
    starts = []
    plan = [next(trips.rental_tasks(HOUR))]
    key = plan[0][0]
    path = tmp_path / key

    def read(url, open_url):
        assert not path.exists()
        starts.append(url.split("/tbCycleRentData/")[1].split("/")[0])
        return next(pages)

    monkeypatch.setattr(trips, "fetch", read)
    summary = tmp_path / "summary.json"
    assert (
        realtime.collect_plan(
            "rental_history", HOUR, tmp_path, set(), plan, summary, sleep=lambda _: None
        )
        is recover
    )
    report = json.loads(summary.read_bytes())
    assert starts == ["1", "2"] * (2 if recover else 3)
    assert report["retries"] == {key: 1 if recover else 2}
    if not recover:
        assert not path.exists()
        assert report["written"] == 0
        assert report["failed"] == [
            {"key": key, "error": "대여이력 페이지 수신 시각 역전"}
        ]
        return

    with gzip.open(path, "rt", encoding="utf8") as stream:
        saved = json.load(stream)["pages"]
    assert saved[1]["response"]["rows"][0]["rent_first_seen_at"] == retry_at.isoformat()
    assert report["duplicate_rows"] == 1
    result = convert(tmp_path, "2026-12", tmp_path / "out")
    assert result["rent"]["samples"] == result["return"]["samples"] == 1


def test_conflicting_returns_do_not_invent_a_destination(monkeypatch):
    rows = [ride(), dict(ride(), RTN_ID="999"), ride(), ride("other")]
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: response(rows))
    obj = trips.rental_pages(HOUR)[0]["response"]
    assert obj["total"] == 2
    assert obj["quality"]["duplicate_rows"] == 2
    assert obj["quality"]["return_conflicts"] == 1
    first, other = obj["rows"]
    assert (
        first["return_at"]
        is first["return_station_no"]
        is first["use_distance"]
        is first["use_minutes"]
        is None
    )
    assert other["return_station_no"] == "456"


def test_all_invalid_reports_final_attempt_only(tmp_path, monkeypatch):
    plan = [next(trips.rental_tasks(HOUR))]
    rows = [None, dict(ride(), RENT_DT="bad"), dict(ride(), RTN_ID="0")]
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: response(rows))
    assert not realtime.collect_plan(
        "rental_history", HOUR, tmp_path, set(), plan, sleep=lambda _: None
    )
    assert not (tmp_path / plan[0][0]).exists()
    report = json.loads(
        next((tmp_path / "metadata").rglob("*.json")).read_text(encoding="utf8")
    )
    assert report["invalid_rows"] == 3
    assert report["recent_files"] == report["written"] == 0
    assert report["rental_quality"][plan[0][0]]["rejected_by_reason"] == {
        "bike_id": 1,
        "rent_time": 1,
        "return_station": 1,
    }


def test_no_data_is_distinct_from_api_failure(monkeypatch):
    page = response([])
    page["response"] = {"RESULT": {"CODE": "INFO-200"}}
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: page)
    assert trips.rental_pages(HOUR)[0]["response"]["rows"] == []
    page["response"]["RESULT"]["CODE"] = "INFO-100"
    with pytest.raises(SourceError, match="INFO-100"):
        trips.rental_pages(HOUR)


@pytest.mark.parametrize("remaining", [0, 1, 2])
def test_empty_later_page_checks_total_once_and_keeps_valid_rows(
    monkeypatch, remaining
):
    from ai_backend.collection.rental_backfill import needs_retry

    monkeypatch.setattr(trips, "PAGE_SIZE", 2)
    empty = {
        "collected_at": response([])["collected_at"],
        "response": {"RESULT": {"CODE": "INFO-200"}},
    }
    probe = (
        response([ride("probe"), ride("probe2")][:remaining]) if remaining else empty
    )
    replies = iter([response([ride("a"), ride("b")], 4), empty, probe])
    starts = []

    def read(url, _):
        starts.append(url.split("/tbCycleRentData/")[1].split("/")[0])
        return next(replies)

    monkeypatch.setattr(trips, "fetch", read)
    pages = trips.rental_pages(HOUR)
    assert starts == ["1", "3", "1"]
    first, last = (page["response"] for page in pages)
    assert [row["bike_id"] for row in first["rows"]] == ["a", "b"]
    assert last["reported_total"] == remaining and last["rows"] == []
    assert first["total"] == first["quality"]["raw_rows"] == 2
    assert first["quality"]["total_changes"] == 1
    assert needs_retry(first["quality"])


@pytest.mark.parametrize(
    "scenario", ["still_exists", "bad_count", "error", "probe_error"]
)
def test_empty_page_never_masks_a_query_failure(monkeypatch, scenario):
    monkeypatch.setattr(trips, "PAGE_SIZE", 2)
    empty = {
        "collected_at": response([])["collected_at"],
        "response": {"RESULT": {"CODE": "INFO-200"}},
    }
    error = {**empty, "response": {"RESULT": {"CODE": "ERROR-500"}}}
    replies = [response([ride("a"), ride("b")], 4)]
    if scenario == "error":
        replies.append(error)
    else:
        probe = {
            "still_exists": response([ride("a"), ride("b")], 3),
            "bad_count": response([], 2),
            "probe_error": error,
        }[scenario]
        replies.extend([empty, probe])
    monkeypatch.setattr(trips, "fetch", lambda *_: replies.pop(0))
    with pytest.raises(SourceError):
        trips.rental_pages(HOUR)
    assert not replies


def test_midnight_overlap_and_backfill_schedule():
    midnight = HOUR.replace(hour=0, minute=2)

    def keys(at):
        return [key for key, _ in realtime.tasks("rental_history", at, None)]

    assert keys(midnight) == [
        "seoul/rental_history/2026-12-16/0000/20261216_00.json.gz",
        "seoul/rental_history/2026-12-16/0000/20261215_23.json.gz",
        "seoul/rental_history/2026-12-16/0000/20261215_22.json.gz",
    ]
    later = keys(midnight.replace(hour=4))
    assert len(set(later)) == 27
    assert later[3].endswith("backfill/20261215_00.json.gz")
    assert later[-1].endswith("backfill/20261215_23.json.gz")
    assert later[3:] == keys(HOUR)[3:]
    assert later[:3] != keys(midnight.replace(hour=4, minute=12))[:3]


def test_skip_stored_hours_and_retry_failed_page(tmp_path, monkeypatch):
    now = HOUR + timedelta(minutes=12)
    keys = [k for k, _ in trips.rental_tasks(now)]
    calls = []

    def read(url, open_url):
        calls.append(url)
        return response([ride()], 2 if len(calls) == 1 else 1)

    monkeypatch.setattr(trips, "fetch", read)
    summary = tmp_path / "summary.json"
    assert realtime.collect_plan(
        "rental_history",
        now,
        tmp_path,
        set(keys[1:]),
        list(trips.rental_tasks(now)),
        summary,
        sleep=lambda delay: None,
    )
    assert len(calls) == 2 and calls[0] == calls[1]
    report = json.loads(summary.read_text())
    assert report["retries"] == {keys[0]: 1}
    assert (
        report["recent_files"],
        report["recent_rows"],
        report["backfill_files"],
    ) == (3, 1, 24)
    with gzip.open(tmp_path / keys[0], "rt", encoding="utf8") as f:
        data = f.read()
    assert "private" not in data and "test/json" not in data
    assert json.loads(data)["pages"][0]["response"]["total"] == 1


def test_partial_failure_never_creates_empty_success_file(tmp_path, monkeypatch):
    now = HOUR.replace(hour=1)

    def read(url, open_url):
        if url.endswith("/01"):
            raise SourceError("network")
        return response([])

    monkeypatch.setattr(trips, "fetch", read)
    planned = list(trips.rental_tasks(now))
    assert not realtime.collect_plan(
        "rental_history", now, tmp_path, set(), planned, sleep=lambda delay: None
    )
    assert not (tmp_path / planned[0][0]).exists()
    report = json.loads(next((tmp_path / "metadata").rglob("*.json")).read_text())
    assert report["recent_files"] == 2 and report["recent_rows"] == 0
    assert report["failed"] == [{"key": planned[0][0], "error": "network"}]


def test_rental_history_requires_api_key_before_request(monkeypatch):
    monkeypatch.delenv("SEOUL_API_KEY")
    monkeypatch.setattr(trips, "fetch", lambda *args: pytest.fail("unexpected request"))
    with pytest.raises(SourceError, match="SEOUL_API_KEY"):
        trips.rental_pages(HOUR)


def test_rental_error_does_not_log_echoed_request(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SEOUL_API_KEY", "private-token")

    def echo_request(url, open_url):
        page = response([])
        page["response"] = {"RESULT": {"CODE": "ERROR-500 " + url, "MESSAGE": url}}
        return page

    monkeypatch.setattr(trips, "fetch", echo_request)
    planned = [next(trips.rental_tasks(HOUR))]
    assert not realtime.collect_plan(
        "rental_history", HOUR, tmp_path, set(), planned, sleep=lambda delay: None
    )
    report = next((tmp_path / "metadata").rglob("*.json")).read_text(encoding="utf8")
    captured = capsys.readouterr()
    assert "private-token" not in report + captured.out + captured.err
    assert json.loads(report)["failed"][0]["error"] == "tbCycleRentData 응답 코드 오류"


def test_rental_history_does_not_follow_redirects(monkeypatch):
    def redirect(url, open_url):
        assert url.startswith("http://openapi.seoul.go.kr:8088/")
        (handler,) = [
            h for h in open_url.__self__.handlers if isinstance(h, trips.NoRedirect)
        ]
        assert (
            handler.redirect_request(None, None, 302, "", {}, "http://example.org")
            is None
        )
        raise SourceError("HTTP 302")

    monkeypatch.setattr(trips, "fetch", redirect)
    with pytest.raises(SourceError, match="HTTP 302"):
        trips.rental_pages(HOUR)


def replace_snapshot(path, read, now):
    # 수집기 바깥에서 사용자가 파일을 교체한 상황을 재현한다.
    replacement = path.with_suffix(".replacement")
    realtime.save_snapshot(replacement, read, now, "seoul/rental_history")
    replacement.replace(path)


def backfill_plan():
    now = HOUR + timedelta(days=1)
    plan = [
        (key, read)
        for key, read in trips.rental_tasks(now)
        if key.endswith(f"/backfill/{HOUR:%Y%m%d_%H}.json.gz")
    ]
    assert len(plan) == 1
    return now, plan


@pytest.mark.parametrize("cross_page", [False, True])
def test_only_cross_page_duplicates_trigger_bounded_backfill(
    tmp_path, monkeypatch, cross_page
):
    from ai_backend.collection import rental_backfill as rb

    now, plan = backfill_plan()
    base, first, second = rb.variants(plan[0][0])
    monkeypatch.setattr(trips, "PAGE_SIZE", 2)
    starts = []

    def read(url, _):
        start = int(url.split("/tbCycleRentData/")[1].split("/")[0])
        starts.append(start)
        if start == 1:
            return response([ride("a"), ride("b")], 4)
        return response([ride("b" if cross_page else "d"), ride("d")], 4)

    monkeypatch.setattr(trips, "fetch", read)
    raw = tmp_path / "raw"
    for index in range(4):
        # 마커가 없는 새 상태 폴더에서도 압축 원본의 품질 정보로 같은 결정을 내려야 한다.
        summary = tmp_path / f"run-{index}.json"
        assert realtime.collect_plan(
            "rental_history",
            now,
            raw,
            set(),
            plan,
            summary,
            receipts=tmp_path / f"receipts-{index}",
        )
        info = json.loads(summary.read_bytes())
        quality = info["rental_quality"][base]
        assert quality["duplicate_rows"] == 1 and quality["total_changes"] == 0
        assert quality["cross_page_duplicates"] == int(cross_page)
        assert rb.needs_retry(quality) is cross_page
        expected = "partial" if cross_page else "reported"
        assert (base, expected) in set(rb.receipt_states(info))
    assert starts == [1, 3] * (3 if cross_page else 1)
    assert (raw / first).exists() is cross_page
    assert (raw / second).exists() is cross_page
    with gzip.open(raw / base, "rt", encoding="utf8") as stream:
        pages = json.load(stream)["pages"]
    assert [row["bike_id"] for page in pages for row in page["response"]["rows"]] == [
        "a",
        "b",
        "d",
    ]


@pytest.mark.parametrize("fixed", [False, True])
def test_partial_backfill_limited_and_immutable(tmp_path, monkeypatch, fixed):
    from ai_backend.collection.rental_backfill import lookup_keys, variants
    from ai_backend.preprocessing.rental_history_month import convert

    now, plan = backfill_plan()
    key = plan[0][0]
    attempts = list(variants(key))
    calls = []

    def read(*args):
        calls.append(1)
        other = (
            ride("b") if fixed and len(calls) > 1 else dict(ride("b"), RENT_ID="bad")
        )
        return response([ride(), other], at=now + timedelta(minutes=len(calls)))

    monkeypatch.setattr(trips, "fetch", read)
    root = tmp_path / "drive"
    for index in range(4):
        # 각 회차는 새 작업 폴더를 사용하며 Drive의 파일명만 조회한다.
        report = tmp_path / f"report-{index}.json"
        existing = {name for name in lookup_keys(key) if (root / name).is_file()}
        output = tmp_path / f"run-{index}"
        assert realtime.collect_plan(
            "rental_history", now, output, existing, plan, report
        )
        info = json.loads(report.read_bytes())
        assert info["backfill_files"] == 1 and info["recent_files"] == 0
        for folder in (output, tmp_path / f"run-{index}.receipts"):
            for item in folder.rglob("*"):
                if item.is_file():
                    dest = root / item.relative_to(folder)
                    assert not dest.exists()
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(item.read_bytes())
        if index == 0:
            original = (root / key).read_bytes()
    assert len(calls) == (2 if fixed else 3)
    assert (root / key).read_bytes() == original
    assert all((root / path).is_file() for path in attempts[: len(calls)])
    result = convert(root, "2026-12", tmp_path / "out")
    assert result["snapshots"] == len(calls)
    assert result["rent"]["samples"] == (2 if fixed else 1)


@pytest.mark.parametrize("stage", ["mkdir", "write", "publish"])
@pytest.mark.parametrize("attempt", [1, 2])
def test_snapshot_storage_failure_preserves_backfill_slot(
    tmp_path, monkeypatch, stage, attempt
):
    from pathlib import Path

    from ai_backend.collection import rental_backfill as rb
    from ai_backend.collection import rental_rollback

    now, plan = backfill_plan()
    raw = tmp_path / "raw"
    args = ("rental_history", now, raw, set(), plan)
    keys = list(rb.variants(plan[0][0]))
    key = keys[attempt]
    target = raw / key
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    for index in range(attempt):
        assert realtime.collect_plan(*args, tmp_path / f"partial-{index}.json")
    original = (raw / keys[0]).read_bytes()
    calls = []

    def healthy(*_):
        calls.append(1)
        return response([ride()])

    def deny_mkdir(path, *args, **kwargs):
        if path == target.parent:
            raise PermissionError("private directory")
        return mkdir(path, *args, **kwargs)

    def deny_write(path, mode, *args, **kwargs):
        if mode == "wt" and path.parent == target.parent:
            raise OSError("private disk")
        return gzip_open(path, mode, *args, **kwargs)

    def deny_publish(*_):
        raise PermissionError("private destination")

    monkeypatch.setattr(trips, "fetch", healthy)
    mkdir, gzip_open = Path.mkdir, gzip.open
    with monkeypatch.context() as patch:
        if stage == "mkdir":
            patch.setattr(Path, "mkdir", deny_mkdir)
        elif stage == "write":
            patch.setattr(gzip, "open", deny_write)
        else:
            method = "rename" if realtime.os.name == "nt" else "hardlink_to"
            patch.setattr(Path, method, deny_publish)
        for index in range(2):
            summary = tmp_path / f"failed-{index}.json"
            assert not realtime.collect_plan(*args, summary, sleep=lambda _: None)
            info = json.loads(summary.read_bytes())
            (failure,) = info["failed"]
            assert failure["key"] == key and failure["retry_incomplete"]
            assert "private" not in failure["error"]
            assert not info["written"] and not info["failed_versions"]
            assert (key, "failed") not in set(rb.receipt_states(info))
            assert not (tmp_path / "raw.receipts" / rb.marker(key, "failed")).exists()
            assert not target.exists() and not list(raw.rglob("*.tmp"))
    assert len(calls) == 2
    issues = rental_rollback.check(now.date(), output=raw)["issues"]
    (pending,) = [item for item in issues if item["status"] == "pending"]
    assert pending["next_key"] == key and pending["remaining"] == 3 - attempt
    assert realtime.collect_plan(*args, tmp_path / "recovered.json")
    assert target.is_file() and (raw / keys[0]).read_bytes() == original
    assert len(calls) == 3


@pytest.mark.parametrize("error", [SourceError, OSError])
def test_failed_backfill_rechecks_are_bounded(tmp_path, monkeypatch, error):
    now, plan = backfill_plan()
    calls = []

    def read(*args):
        calls.append(1)
        if len(calls) == 1:
            return response([ride(), dict(ride("b"), RENT_ID="bad")])
        raise error("timeout")

    monkeypatch.setattr(trips, "fetch", read)
    results = [
        realtime.collect_plan(
            "rental_history", now, tmp_path, set(), plan, sleep=lambda _: None
        )
        for _ in range(4)
    ]
    assert results == [True, False, False, True]
    assert len(calls) == 1 + 2 * 3
    assert (tmp_path / plan[0][0]).is_file()


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    ("stored", "requested", "covered"),
    [
        ((), 0, 0),  # 상태 파일만으로는 확보되지 않는다.
        ((0,), 1, 1),
        ((0, 1), 2, 1),  # 같은 대여 시간대의 원본과 보완본
        ((1,), 0, 1),  # 원본이 없어도 보완본은 남아 있다.
    ],
)
def test_backfill_coverage_independent_of_retry_outcome(
    tmp_path, monkeypatch, stored, requested, covered, deferred
):
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    keys = list(variants(plan[0][0]))
    existing = {keys[i] for i in stored}
    existing.update(marker(key, "partial") for key in keys)
    # 다른 시간대에 있는 파일은 이번 계획에 포함되지 않는다.
    existing.add(keys[0].replace("_22.json.gz", "_21.json.gz"))

    def fail(*args):
        if deferred:
            pytest.fail("미시도 요청이 실행됨")
        raise SourceError("timeout")

    monkeypatch.setattr(trips, "fetch", fail)
    summary = tmp_path / "summary.json"
    assert not realtime.collect_plan(
        "rental_history",
        now,
        tmp_path,
        existing,
        plan,
        summary,
        sleep=lambda _: None,
        until=0 if deferred else None,
    )
    result = json.loads(summary.read_bytes())
    assert result["backfill_files"] == covered
    assert result["backfill_rows"] == result["written"] == 0
    assert result["deferred"] == ([keys[requested]] if deferred else [])
    assert result["failed"] == (
        [] if deferred else [{"key": keys[requested], "error": "timeout"}]
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_local_warning_waits_for_saved_summary(tmp_path, monkeypatch, explicit):
    from ai_backend.collection.rental_backfill import marker

    plan = [next(trips.rental_tasks(HOUR))]
    key = plan[0][0]
    raw = tmp_path / "raw"
    receipts = tmp_path / ("custom" if explicit else "raw.receipts")
    kwargs = {"receipts": receipts} if explicit else {}
    args = ("rental_history", HOUR, raw, set(), plan)
    monkeypatch.setattr(
        trips, "fetch", lambda *_: response([ride(), dict(ride("b"), RENT_ID="bad")])
    )
    # 부모 폴더가 없어 요약 저장에 실패해도 이미 저장한 원본은 남는다.
    with pytest.raises(FileNotFoundError):
        realtime.collect_plan(*args, tmp_path / "missing" / "summary.json", **kwargs)
    original = (raw / key).read_bytes()
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("stored"))
    assert realtime.collect_plan(*args, **kwargs)
    assert not receipts.exists()
    assert not (raw / "metadata" / "rental_history").exists()

    summary = tmp_path / "summary.json"
    assert realtime.collect_plan(*args, summary, **kwargs)
    result = json.loads(summary.read_bytes())
    assert result["quality_restored"] == [key]
    assert result["invalid_rows"] == 1
    assert (receipts / marker(key, "reported")).is_file()
    assert not (raw / "metadata" / "rental_history").exists()
    saved = summary.read_bytes()
    with pytest.raises(FileExistsError, match="--summary"):
        realtime.collect_plan(*args, summary, **kwargs)
    assert summary.read_bytes() == saved
    retry = tmp_path / "retry.json"
    assert realtime.collect_plan(*args, retry, **kwargs)
    assert json.loads(retry.read_bytes())["quality_restored"] == []
    assert (raw / key).read_bytes() == original


def test_existing_summary_stops_before_rental_request(tmp_path, monkeypatch):
    plan = [next(trips.rental_tasks(HOUR))]
    summary = tmp_path / "summary.json"
    summary.write_bytes(b'{"invalid_rows": 3}')
    raw = tmp_path / "raw"
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("unexpected request"))
    with pytest.raises(FileExistsError, match="--summary"):
        realtime.collect_plan("rental_history", HOUR, raw, set(), plan, summary)
    assert not raw.exists()
    assert json.loads(summary.read_bytes()) == {"invalid_rows": 3}


@pytest.mark.parametrize("denied", ["parent", "local", "metadata"])
def test_receipt_permission_before_fetch_and_alternate_path(tmp_path, monkeypatch, denied):
    from pathlib import Path

    from ai_backend.collection import rental_backfill as rb

    plan = [next(trips.rental_tasks(HOUR))]
    key = plan[0][0]
    raw = tmp_path / "raw"
    raw.mkdir()
    receipts = tmp_path / "raw.receipts"
    summary = tmp_path / "summary.json"
    args = ("rental_history", HOUR, raw, set(), plan, summary)
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("unexpected request"))

    def reject(*args, **kwargs):
        assert Path(kwargs["dir"]) == blocked
        raise PermissionError("read only")

    with monkeypatch.context() as patch:
        if denied == "parent":
            blocked = tmp_path
            patch.setattr(rb, "TemporaryDirectory", reject)
        else:
            blocked = receipts / ".local" if denied == "local" else (
                receipts / rb.marker(key, "reported")
            ).parent
            blocked.mkdir(parents=True)
            probe = rb.NamedTemporaryFile

            def check_file(*args, **kwargs):
                if Path(kwargs["dir"]) == blocked:
                    reject(*args, **kwargs)
                return probe(*args, **kwargs)

            patch.setattr(rb, "NamedTemporaryFile", check_file)
        with pytest.raises(rb.ReceiptWriteError, match="--receipts"):
            realtime.collect_plan(*args)
    assert not summary.exists() and not list(raw.iterdir())
    assert not any(p.is_file() for p in receipts.rglob("*"))

    alternate = tmp_path / "writable"
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args, receipts=alternate)
    assert (alternate / rb.marker(key, "reported")).is_file()


def test_retry_without_summary_still_checks_receipt_directory(tmp_path, monkeypatch):
    from ai_backend.collection import rental_backfill as rb

    now, plan = backfill_plan()
    args = ("rental_history", now, tmp_path / "raw", set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args)
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("unexpected retry"))
    blocked = tmp_path / "blocked"
    blocked.touch()
    with pytest.raises(rb.ReceiptWriteError, match="--receipts"):
        realtime.collect_plan(*args, receipts=blocked)


def test_rental_summary_created_during_collection_is_preserved(tmp_path, monkeypatch):
    plan = [next(trips.rental_tasks(HOUR))]
    summary = tmp_path / "summary.json"
    args = ("rental_history", HOUR, tmp_path / "raw", set(), plan)

    def competing_run(*_):
        summary.write_bytes(b'{"duplicate_rows": 2}')
        return response([ride(), dict(ride("b"), RENT_ID="bad")])

    monkeypatch.setattr(trips, "fetch", competing_run)
    with pytest.raises(FileExistsError):
        realtime.collect_plan(*args, summary)
    assert json.loads(summary.read_bytes()) == {"duplicate_rows": 2}
    assert not (tmp_path / "raw.receipts").exists()
    retry = tmp_path / "retry.json"
    assert realtime.collect_plan(*args, retry)
    assert json.loads(retry.read_bytes())["invalid_rows"] == 1


@pytest.mark.parametrize("name", [".", "nested"])
def test_receipts_cannot_be_staged_inside_raw(tmp_path, name):
    raw = tmp_path / "raw"
    with pytest.raises(ValueError, match="--receipts"):
        realtime.collect_plan(
            "rental_history", HOUR, raw, set(), [], receipts=raw / name
        )
    assert not raw.exists()


def test_restore_existing_warning_after_report_failure(tmp_path, monkeypatch):
    from ai_backend.collection.public_status import public_run
    from ai_backend.collection.rental_backfill import marker, unreported

    plan = [next(trips.rental_tasks(HOUR))]
    key = plan[0][0]
    monkeypatch.setattr(
        trips,
        "fetch",
        lambda *_: response([ride(), ride(), dict(ride(), RENT_ID="bad")]),
    )
    prior = tmp_path / "prior"
    assert realtime.collect_plan(
        "rental_history", HOUR, prior, set(), plan, receipts=tmp_path / "lost"
    )
    original = (prior / key).read_bytes()
    existing = {key, "unrelated.json.gz"}
    assert list(unreported(plan, existing)) == [key]
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("stored"))
    summary = tmp_path / "summary.json"
    receipts = tmp_path / "receipts"
    assert realtime.collect_plan(
        "rental_history",
        HOUR,
        tmp_path / "raw",
        existing,
        plan,
        summary,
        prior=prior,
        receipts=receipts,
    )
    result = json.loads(summary.read_bytes())
    assert result["written"] == result["recent_rows"] == 0
    assert result["quality_restored"] == [key]
    assert result["rental_quality"][key]["rejected_by_reason"] == {"rent_station": 1}
    public = public_run(
        {"started_at": HOUR.isoformat(), "run": "123-1", "collection_summary": result},
        "rental_history",
        HOUR.date(),
    )
    assert (
        public["collection_summary"]["invalid_rows"]
        == public["collection_summary"]["duplicate_rows"]
        == 1
    )
    assert key not in json.dumps(public)
    assert (prior / key).read_bytes() == original and not (
        tmp_path / "raw" / key
    ).exists()
    assert (receipts / marker(key, "reported")).is_file()
    existing.add(marker(key, "reported"))
    assert not list(unreported(plan, existing))
    retry = tmp_path / "retry.json"
    assert realtime.collect_plan(
        "rental_history", HOUR, tmp_path / "new", existing, plan, retry, prior=prior
    )
    assert json.loads(retry.read_bytes())["duplicate_rows"] == 0
    assert json.loads(summary.read_bytes())["duplicate_rows"] == 1


@pytest.mark.parametrize("with_prior", [False, True])
def test_remote_listing_without_copy_keeps_coverage_and_reports_unknown_quality(
    tmp_path, monkeypatch, with_prior
):
    from ai_backend.collection.public_status import public_run
    from ai_backend.collection.rental_backfill import marker

    plan = list(trips.rental_tasks(HOUR))[:2]
    unknown, reported = (key for key, _ in plan)
    existing = {unknown, reported, marker(reported, "reported"), "unrelated.json.gz"}
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("already collected"))
    summary = tmp_path / "summary.json"
    assert realtime.collect_plan(
        "rental_history", HOUR, tmp_path / "raw", existing, plan, summary,
        prior=tmp_path / "missing" if with_prior else None,
    )
    info = json.loads(summary.read_bytes())
    assert info["quality_unavailable"] == [unknown]
    assert info["recent_files"] == 2 and info["written"] == 0
    assert not info["quality_restored"] and not info["rental_quality"]
    public = public_run(
        {"started_at": HOUR.isoformat(), "run": "123-1", "collection_summary": info},
        "rental_history",
        HOUR.date(),
    )
    assert public["collection_summary"]["quality_unavailable"] == 1
    assert unknown not in json.dumps(public)
    assert not (tmp_path / "raw.receipts").exists()


def test_partial_prior_download_restores_available_quality_and_collects_new_hour(
    tmp_path, monkeypatch
):
    from ai_backend.collection.rental_backfill import marker, unreported

    plan = list(trips.rental_tasks(HOUR))[:3]
    downloaded, missing, fresh = [key for key, _ in plan]
    prior = tmp_path / "prior"
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), ride()]))
    assert realtime.collect_plan(
        "rental_history", HOUR, prior, set(), plan[:1], receipts=tmp_path / "lost"
    )

    # Drive에는 두 파일이 있지만 제한 시간 안에 첫 번째 파일만 내려받았다.
    existing = {downloaded, missing}
    receipts = tmp_path / "receipts"
    summary = tmp_path / "report.json"
    raw = tmp_path / "raw"
    monkeypatch.setattr(trips, "fetch", lambda *_: response([]))
    assert realtime.collect_plan(
        "rental_history",
        HOUR,
        raw,
        existing,
        plan,
        summary,
        prior=prior,
        receipts=receipts,
    )
    result = json.loads(summary.read_bytes())
    assert result["quality_restored"] == [downloaded]
    assert result["quality_unavailable"] == [missing]
    assert result["duplicate_rows"] == result["written"] == 1
    assert (raw / fresh).is_file()
    assert not (raw / missing).exists()
    assert (receipts / marker(downloaded, "reported")).is_file()
    assert not (receipts / marker(missing, "reported")).exists()
    assert list(unreported(plan, existing | {marker(downloaded, "reported")})) == [
        missing
    ]


def test_recovered_partial_triggers_separate_backfill(tmp_path, monkeypatch):
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    key = plan[0][0]
    monkeypatch.setattr(
        trips, "fetch", lambda *_: response([ride(), dict(ride("b"), RENT_ID="bad")])
    )
    prior = tmp_path / "prior"
    assert realtime.collect_plan(
        "rental_history", now, prior, set(), plan, receipts=tmp_path / "lost"
    )
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), ride("b")]))
    summary = tmp_path / "summary.json"
    out = tmp_path / "raw"
    assert realtime.collect_plan(
        "rental_history", now, out, {key}, plan, summary, prior=prior
    )
    assert (tmp_path / "raw.receipts" / marker(key, "partial")).is_file()
    assert (out / list(variants(key))[1]).is_file()
    result = json.loads(summary.read_bytes())
    assert result["invalid_rows"] == result["backfill_files"] == result["written"] == 1
    assert result["backfill_rows"] == 2


@pytest.mark.parametrize("bad", ["corrupt", "legacy", "unexpected"])
def test_unavailable_quality_keeps_new_collection_and_omits_private_values(
    tmp_path, monkeypatch, bad
):
    from ai_backend.collection.rental_backfill import confirmed_receipts, marker

    plan = list(trips.rental_tasks(HOUR))[:2]
    key = plan[0][0]
    prior = tmp_path / "prior"
    path = prior / key
    path.parent.mkdir(parents=True)
    if bad == "corrupt":
        path.write_bytes(b"private")
    else:
        obj = {"rental_hour": HOUR.isoformat(), "total": 1}
        if bad == "unexpected":
            obj["quality"] = {
                "raw_rows": 2,
                "invalid_rows": 1,
                "duplicate_rows": 0,
                "return_conflicts": 0,
                "total_changes": 0,
                "rejected_by_reason": {"private": 1},
            }
        with gzip.open(path, "wt") as stream:
            json.dump({"schema_version": 1, "pages": [{"response": obj}]}, stream)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([]))
    summary = tmp_path / "report.json"
    receipts = tmp_path / "raw.receipts"
    with pytest.raises(FileNotFoundError):
        realtime.collect_plan(
            "rental_history",
            HOUR,
            tmp_path / "raw",
            {key},
            plan[:1],
            tmp_path / "missing" / "summary.json",
            prior=prior,
        )
    assert not receipts.exists()
    assert realtime.collect_plan(
        "rental_history", HOUR, tmp_path / "raw", {key}, plan, summary, prior=prior
    )
    report = json.loads(summary.read_bytes())
    assert report["quality_unavailable"] == [key] and report["written"] == 1
    expected = [marker(key, "reported")] if bad == "legacy" else []
    assert confirmed_receipts(receipts, report) == expected
    assert (receipts / marker(key, "reported")).exists() == (bad == "legacy")
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("duplicates", [0, 1])
def test_restored_return_conflicts_require_duplicates(
    tmp_path, monkeypatch, duplicates
):
    now, plan = backfill_plan()
    key = plan[0][0]
    prior = tmp_path / "prior"
    path = prior / key
    path.parent.mkdir(parents=True)
    quality = {
        "raw_rows": 1 + duplicates,
        "invalid_rows": 0,
        "duplicate_rows": duplicates,
        "return_conflicts": 1,
        "total_changes": 0,
        "rejected_by_reason": {},
    }
    obj = {"rental_hour": HOUR.isoformat(), "total": 1, "quality": quality}
    with gzip.open(path, "wt") as stream:
        json.dump({"schema_version": 1, "pages": [{"response": obj}]}, stream)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    summary = tmp_path / "summary.json"
    assert realtime.collect_plan(
        "rental_history", now, tmp_path / "raw", {key}, plan, summary, prior=prior
    )
    result = json.loads(summary.read_bytes())
    if duplicates:
        assert result["quality_restored"] == [key]
        assert result["return_conflicts"] == result["written"] == 1
    else:
        assert result["quality_unavailable"] == [key]
        assert result["return_conflicts"] == result["written"] == 0


@pytest.mark.parametrize("collision", [True, False])
def test_all_invalid_keeps_failure_report_on_summary_error(
    tmp_path, monkeypatch, capsys, collision
):
    plan = [next(trips.rental_tasks(HOUR))]
    summary = tmp_path / ("other.json" if collision else "missing/summary.json")

    def invalid(*_):
        if collision:
            summary.write_bytes(b"other")
        return response([None, dict(ride(), RENT_DT="bad")])

    monkeypatch.setattr(trips, "fetch", invalid)
    raw = tmp_path / "raw"
    with pytest.raises(
        realtime.RentalSummaryExists if collision else FileNotFoundError
    ):
        realtime.collect_plan(
            "rental_history", HOUR, raw, set(), plan, summary, sleep=lambda _: None
        )
    report = next((raw / "metadata/failures").rglob("*.json"))
    info = json.loads(report.read_bytes())
    assert json.loads(capsys.readouterr().out) == info
    assert info["invalid_rows"] == 2 and info["written"] == 0
    assert not (raw / plan[0][0]).exists() and not (tmp_path / "raw.receipts").exists()
    if collision:
        assert summary.read_bytes() == b"other"


@pytest.mark.parametrize("save_summary", [True, False])
def test_unwritable_failure_report_preserves_invalid_counts(
    tmp_path, monkeypatch, capsys, save_summary
):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "metadata").touch()  # 실패 보고서 폴더 생성만 막는다.
    summary = tmp_path / "run.json" if save_summary else None
    plan = list(trips.rental_tasks(HOUR))[:2]
    monkeypatch.setattr(
        trips, "fetch", lambda *_: response([None, dict(ride(), RENT_DT="bad")])
    )
    with pytest.raises(OSError):
        realtime.collect_plan(
            "rental_history", HOUR, raw, set(), plan, summary, sleep=lambda _: None
        )

    info = json.loads(capsys.readouterr().out)
    assert info["invalid_rows"] == 4 and info["written"] == 0
    assert len(info["failed"]) == 2
    if summary is not None:
        assert json.loads(summary.read_bytes()) == info
    assert not (tmp_path / "raw.receipts").exists()
    assert not list(raw.rglob("*.json.gz"))


@pytest.mark.parametrize("fail_on_close", [False, True])
def test_failed_summary_removes_own_partial_file(tmp_path, monkeypatch, fail_on_close):
    from pathlib import Path

    path = tmp_path / "summary.json"
    original = Path.open

    class BrokenStream:
        def __enter__(self):
            self.file = original(path, "x", encoding="utf8")
            return self

        def write(self, payload):
            self.file.write(payload[:1])
            if not fail_on_close:
                raise OSError("write failed")

        def __exit__(self, *_):
            self.file.close()
            if fail_on_close:
                raise OSError("close failed")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", lambda *_a, **_kw: BrokenStream())
        with pytest.raises(OSError, match="failed"):
            realtime._save_rental_summary(path, "{}")
    assert not path.exists()
    realtime._save_rental_summary(path, "{}")
    assert path.read_bytes() == b"{}"


def test_local_receipts_require_the_same_root_and_snapshot(tmp_path, monkeypatch):
    from ai_backend.collection.rental_backfill import confirmed_receipts, marker

    receipts = tmp_path / "shared"
    plan = [next(trips.rental_tasks(HOUR))]
    key = plan[0][0]
    a, b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))

    def run(output, name):
        summary = tmp_path / name
        assert realtime.collect_plan(
            "rental_history", HOUR, output, set(), plan, summary, receipts=receipts
        )
        return json.loads(summary.read_bytes())

    info = run(a, "first.json")
    assert confirmed_receipts(receipts, info) == [marker(key, "reported")]
    (b / key).parent.mkdir(parents=True)
    (b / key).write_bytes((a / key).read_bytes())
    assert run(b, "other-root.json")["quality_restored"] == [key]
    assert run(a, "same.json")["quality_restored"] == []

    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None, None]))
    replace_snapshot(a / key, plan[0][1], HOUR)
    replaced = run(a, "replaced.json")
    assert replaced["quality_restored"] == [key] and replaced["invalid_rows"] == 2
    assert run(a, "again.json")["quality_restored"] == []


@pytest.mark.parametrize(
    "mode", ["same", "no_summary", "replaced", "incomplete", "marker_denied"]
)
def test_report_write_error_keeps_only_spent_local_attempts(tmp_path, monkeypatch, mode):
    from ai_backend.collection import rental_backfill as rb

    now, plan = backfill_plan()
    base, first, second = rb.variants(plan[0][0])
    raw = tmp_path / "raw"
    receipts = tmp_path / "states"
    args = ("rental_history", now, raw, set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args, receipts=receipts)
    summary = None if mode == "no_summary" else tmp_path / "failed.json"

    def offline(*_):
        raise SourceError("offline")

    def deny_report(*_):
        raise PermissionError("report denied")

    with monkeypatch.context() as patch:
        patch.setattr(realtime, "_save_failure_report", deny_report)
        patch.setattr(trips, "fetch", offline)
        if mode == "incomplete":
            patch.delenv("SEOUL_API_KEY")
        if mode == "marker_denied":
            patch.setattr(rb, "write_local_marker", deny_report)
        with pytest.raises(PermissionError, match="report denied") as error:
            realtime.collect_plan(
                *args, summary, receipts=receipts, sleep=lambda _: None
            )
    if mode == "marker_denied":
        assert first in error.value.__notes__[0]
    if summary is not None:
        info = json.loads(summary.read_bytes())
        assert info["failed"][0]["key"] == first
        assert (first in info["failed_versions"]) == (mode != "incomplete")
    # 보고서 없이 공유용 상태를 게시하거나 원본 품질을 확인 처리하지 않는다.
    assert not list(receipts.rglob("*.json"))
    if mode == "replaced":
        monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None, None]))
        replace_snapshot(raw / base, plan[0][1], now)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    retry = tmp_path / "next.json"
    assert realtime.collect_plan(*args, retry, receipts=receipts)
    expected = second if mode in {"same", "no_summary"} else first
    assert (raw / expected).is_file()
    assert json.loads(retry.read_bytes())["quality_restored"] == [base]


def test_summary_collision_keeps_local_marker_failure_on_stderr(tmp_path, monkeypatch, capsys):
    from ai_backend.collection import rental_backfill as rb

    now, plan = backfill_plan()
    base, first, _ = rb.variants(plan[0][0])
    summary = tmp_path / "summary.json"

    def offline(*_):
        raise SourceError("offline")

    def deny_report(*_):
        # 수집 시작 시에는 없던 요약을 다른 실행이 먼저 저장했다.
        summary.write_text("existing", encoding="utf8")
        raise PermissionError("report denied")

    def deny_marker(*_):
        raise PermissionError("marker denied")

    monkeypatch.setattr(trips, "fetch", offline)
    monkeypatch.setattr(realtime, "_save_failure_report", deny_report)
    monkeypatch.setattr(rb, "write_local_marker", deny_marker)
    with pytest.raises(realtime.RentalSummaryExists, match="새 파일명"):
        realtime.collect_plan(
            "rental_history", now, tmp_path / "raw", {base, rb.marker(base, "partial")},
            plan, summary, sleep=lambda _: None,
        )
    captured = capsys.readouterr()
    assert first in captured.err and "보완 횟수도 저장하지 못했습니다" in captured.err
    assert first in json.loads(captured.out)["failed_versions"]
    assert summary.read_text(encoding="utf8") == "existing"


@pytest.mark.parametrize("stop_after", ["report", "summary"])
def test_failed_slot_recovered_after_report_before_marker(tmp_path, monkeypatch, stop_after):
    from ai_backend.collection import rental_backfill

    now, plan = backfill_plan()
    raw = tmp_path / "raw"
    args = ("rental_history", now, raw, set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args)

    def fail(*_):
        raise SourceError("offline")

    summary = tmp_path / "first.json" if stop_after == "summary" else None
    save_summary = realtime._save_rental_summary

    def interrupted(*params):
        if summary is not None:
            save_summary(*params)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(trips, "fetch", fail)
    with monkeypatch.context() as patch:
        if summary is None:
            patch.setattr(rental_backfill, "write_marker", interrupted)
        else:
            patch.setattr(realtime, "_save_rental_summary", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            realtime.collect_plan(*args, summary, sleep=lambda _: None)
    report = next((raw / "metadata/failures").rglob("*.json"))
    if summary is not None:
        assert summary.read_bytes() == report.read_bytes()
        assert json.loads(summary.read_bytes())["failed_versions"]
    assert "/backfill-1/" in json.loads(report.read_bytes())["failed"][0]["key"]
    report.with_name("broken.json").write_bytes(b"{")
    retry = tmp_path / "retry.json"
    assert not realtime.collect_plan(*args, retry, sleep=lambda _: None)
    assert "/backfill-2/" in json.loads(retry.read_bytes())["failed"][0]["key"]
    assert realtime.collect_plan(*args, sleep=lambda _: None)


def test_replacement_before_marker_does_not_acknowledge_other_snapshot(
    tmp_path, monkeypatch
):
    from ai_backend.collection import rental_backfill

    plan = [next(trips.rental_tasks(HOUR))]
    raw = tmp_path / "raw"
    args = ("rental_history", HOUR, raw, set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    write_marker = rental_backfill.write_marker

    def replace(*params):
        monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None, None]))
        replace_snapshot(raw / plan[0][0], plan[0][1], HOUR)
        write_marker(*params)

    with monkeypatch.context() as patch:
        patch.setattr(rental_backfill, "write_marker", replace)
        assert realtime.collect_plan(*args, tmp_path / "first.json")
    retry = tmp_path / "retry.json"
    assert realtime.collect_plan(*args, retry)
    assert json.loads(retry.read_bytes())["invalid_rows"] == 2


@pytest.mark.parametrize(("budget", "calls"), [(2, 1), (8, 2), (4, 1)])
def test_deadline_does_not_spend_backfill_slot(tmp_path, monkeypatch, budget, calls):
    from types import SimpleNamespace

    from ai_backend.collection import rental_backfill

    now, plan = backfill_plan()
    raw = tmp_path / "raw"
    args = ("rental_history", now, raw, set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args, tmp_path / "original.json")
    retry = list(rental_backfill.variants(plan[0][0]))[1]
    clock = 0
    requests = 0

    def wait(delay):
        nonlocal clock
        # 별도 사례로 대기 도중 회차 마감이 지난 상황도 재현한다.
        clock += delay if budget != 4 else budget

    def invalid(*_):
        nonlocal requests
        requests += 1
        return response([None, None])

    monkeypatch.setattr(realtime, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(trips, "fetch", invalid)
    for index in range(2):
        requests = 0
        summary = tmp_path / f"retry-{index}.json"
        assert not realtime.collect_plan(
            *args, summary, until=clock + budget, sleep=wait
        )
        assert requests == calls
        info = json.loads(summary.read_bytes())
        assert info["failed"][0]["key"] == retry
        assert info["failed"][0]["retry_incomplete"] is True
        assert info["invalid_rows"] == 2 and info["backfill_files"] == 1
        assert not info["deferred"] and not info["failed_versions"]
        assert not list(rental_backfill.receipt_states(info))
        assert not (
            tmp_path / "raw.receipts" / rental_backfill.marker(retry, "failed")
        ).exists()

    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    assert realtime.collect_plan(*args, tmp_path / "ok.json")
    assert (raw / retry).is_file()


def test_local_partial_ignores_remote_failures_but_keeps_own_failure(tmp_path, monkeypatch):
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    key, first, second = variants(plan[0][0])
    raw = tmp_path / "raw"
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan("rental_history", now, raw, set(), plan)
    remote = {key, marker(key, "partial"), marker(first, "failed"), marker(second, "failed")}
    args = ("rental_history", now, raw, remote, plan)

    def offline(*_):
        raise SourceError("offline")

    monkeypatch.setattr(trips, "fetch", offline)
    summary = tmp_path / "failed.json"
    assert not realtime.collect_plan(*args, summary, sleep=lambda _: None)
    assert json.loads(summary.read_bytes())["failed"][0]["key"] == first
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    assert realtime.collect_plan(*args)
    assert (raw / second).is_file() and not (raw / first).exists()


@pytest.mark.parametrize("replace_first", [True, False])
def test_final_retry_depends_on_first_partial_version(tmp_path, monkeypatch, replace_first):
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    key, first, second = variants(plan[0][0])
    raw = tmp_path / "raw"
    args = ("rental_history", now, raw, set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args, tmp_path / "base.json")
    assert realtime.collect_plan(*args, tmp_path / "first.json")

    def offline(*_):
        raise SourceError("offline")

    monkeypatch.setattr(trips, "fetch", offline)
    assert not realtime.collect_plan(*args, tmp_path / "last.json", sleep=lambda _: None)
    if replace_first:
        monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None, None]))
        replace_snapshot(raw / first, plan[0][1], now)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    remote = {key, first, marker(key, "partial"), marker(first, "partial"), marker(second, "failed")}
    assert realtime.collect_plan("rental_history", now, raw, remote, plan)
    assert (raw / second).exists() == replace_first


@pytest.mark.parametrize("api_key", [None, "   "])
def test_missing_api_key_does_not_spend_backfill_attempt(tmp_path, monkeypatch, api_key):
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    _, first, _ = variants(plan[0][0])
    raw = tmp_path / "raw"
    args = ("rental_history", now, raw, set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args, tmp_path / "original.json")
    if api_key is None:
        monkeypatch.delenv("SEOUL_API_KEY")
    else:
        monkeypatch.setenv("SEOUL_API_KEY", api_key)
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("unexpected HTTP request"))
    for i in range(2):
        summary = tmp_path / f"error-{i}.json"
        assert not realtime.collect_plan(*args, summary, sleep=lambda _: pytest.fail("retry"))
        info = json.loads(summary.read_bytes())
        assert info["failed"][0]["key"] == first
        assert info["failed"][0]["retry_incomplete"] is True
        assert "SEOUL_API_KEY" in info["failed"][0]["error"]
        assert not info["retries"] and not info["failed_versions"]
        assert not (tmp_path / "raw.receipts" / marker(first, "failed")).exists()
    monkeypatch.setenv("SEOUL_API_KEY", "test")
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    assert realtime.collect_plan(*args, tmp_path / "restored.json")
    assert (raw / first).is_file()


@pytest.mark.parametrize(
    ("finish", "incomplete"), [(19, False), (20, True), (21, True), (19.5, True)]
)
def test_final_backfill_retry_deadline(tmp_path, monkeypatch, finish, incomplete):
    from types import SimpleNamespace

    from ai_backend.collection import sources
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    _, first, second = variants(plan[0][0])
    raw = tmp_path / "raw"
    args = ("rental_history", now, raw, set(), plan)
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan(*args, tmp_path / "original.json")
    clock = calls = 0

    def timeout(*_):
        nonlocal calls, clock
        calls += 1
        if calls == 3:
            clock = finish
            if finish == 19.5:
                # 남은 0.5초로는 내부 HTTP 재시도 대기 1초를 채울 수 없다.
                return sources.fetch("unused")
        raise TimeoutError

    def read_timeout(*_):
        raise TimeoutError

    monkeypatch.setattr(sources, "_read_json", read_timeout)
    monkeypatch.setattr(sources, "remaining_seconds", lambda: 20 - clock)
    monkeypatch.setattr(realtime, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(trips, "fetch", timeout)
    summary = tmp_path / "failed.json"
    assert not realtime.collect_plan(*args, summary, until=20, sleep=lambda _: None)
    assert calls == 3
    info = json.loads(summary.read_bytes())
    assert info["failed"][0]["error"] == "TimeoutError"
    assert info["failed"][0].get("retry_incomplete", False) is incomplete
    assert bool(info["failed_versions"]) is not incomplete
    assert (tmp_path / "raw.receipts" / marker(first, "failed")).exists() is not incomplete

    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    assert realtime.collect_plan(*args, tmp_path / "ok.json")
    assert (raw / (first if incomplete else second)).is_file()


@pytest.mark.parametrize("backfill", [False, True])
def test_slow_partial_snapshot_cannot_replace_concurrent_winner(tmp_path, monkeypatch, backfill):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    raw = tmp_path / "raw"
    args = ("rental_history", now, raw, set())
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    if backfill:
        assert realtime.collect_plan(*args, plan, tmp_path / "initial.json")
        _, destination, _ = variants(plan[0][0])
    else:
        plan = [next(trips.rental_tasks(HOUR))]
        destination = plan[0][0]
    key, read = plan[0]
    partial = read()
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), ride("bike-2")]))
    ready, release = Event(), Event()

    def slow():
        ready.set()
        assert release.wait(15)
        return partial

    late = tmp_path / "late.json"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(realtime.collect_plan, *args, [(key, slow)], late)
        try:
            assert ready.wait(10)
            assert realtime.collect_plan(*args, plan, tmp_path / "first.json")
            winner = (raw / destination).read_bytes()
        finally:
            release.set()
        assert future.result()

    assert (raw / destination).read_bytes() == winner
    assert json.loads(gzip.decompress(winner))["pages"][0]["response"]["total"] == 2
    summary = json.loads(late.read_bytes())
    assert summary["written"] == 0 and summary["skipped"] == 1
    assert not summary["failed"] and not summary["retries"]
    assert not summary["rental_quality"] and not summary["invalid_rows"]
    assert summary["backfill_files" if backfill else "recent_files"] == 1
    assert summary["backfill_rows"] == summary["recent_rows"] == 0
    assert not (tmp_path / "raw.receipts" / marker(destination, "partial")).exists()
    assert not list(raw.rglob("*.tmp"))


@pytest.mark.parametrize("recovery", ["marker", "report", "replace_base", "local_first"])
def test_remote_partial_keeps_local_final_failure(tmp_path, monkeypatch, recovery):
    from ai_backend.collection import rental_backfill

    now, plan = backfill_plan()
    key, first, second = rental_backfill.variants(plan[0][0])
    raw = tmp_path / "raw"
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
    assert realtime.collect_plan("rental_history", now, raw, set(), plan, tmp_path / "base.json")
    remote = {first, rental_backfill.marker(first, "partial")}
    args = ("rental_history", now, raw, remote, plan)
    calls = []

    def offline(*_):
        calls.append(1)
        raise SourceError("offline")

    monkeypatch.setattr(trips, "fetch", offline)
    failed = tmp_path / "failed.json"
    assert not realtime.collect_plan(*args, failed, sleep=lambda _: None)
    assert len(calls) == 3
    info = json.loads(failed.read_bytes())
    assert info["failed"][0]["key"] == second
    digest = info["failed_versions"][second]
    name = rental_backfill.marker(second, "failed")
    marker = rental_backfill.local_marker(tmp_path / "raw.receipts", raw, name, digest)
    assert marker.is_file()
    remote.add(name)

    def recovered(*_):
        calls.append(1)
        return response([ride(), None, None])

    if recovery == "report":
        marker.unlink()  # 실패 보고서만으로도 같은 판본의 소진 횟수를 복원한다.
    elif recovery == "marker":
        next((raw / "metadata/failures").rglob("*.json")).unlink()
    elif recovery == "replace_base":
        monkeypatch.setattr(trips, "fetch", recovered)
        replace_snapshot(raw / key, plan[0][1], now)
    else:
        monkeypatch.setattr(trips, "fetch", recovered)
        realtime.save_snapshot(raw / first, plan[0][1], now, "seoul/rental_history")

    calls.clear()
    monkeypatch.setattr(trips, "fetch", recovered)
    assert realtime.collect_plan(*args, tmp_path / "next.json")
    expected = recovery in ("replace_base", "local_first")
    assert len(calls) == int(expected)
    assert (raw / second).is_file() is expected


@pytest.mark.parametrize("first_from_copy", [False, True])
def test_new_actions_workspace_restores_remote_failures(tmp_path, monkeypatch, first_from_copy):
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    base, first, second = variants(plan[0][0])
    existing = {base, marker(base, "partial")}
    prior = tmp_path / "prior"
    if first_from_copy:
        existing.add(first)
        monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
        realtime.save_snapshot(prior / first, plan[0][1], now, "seoul/rental_history")

    def fail(*_):
        raise SourceError("offline")

    monkeypatch.setattr(trips, "fetch", fail)
    day = f"metadata/failures/rental_history/{now:%Y-%m-%d}"
    # 매번 새 작업 폴더를 만들고 Drive에는 실패 보고서만 게시된 중단을 재현한다.
    for index, expected in enumerate([second] if first_from_copy else [first, second]):
        raw = tmp_path / f"run-{index}"
        assert not realtime.collect_plan(
            "rental_history", now, raw, existing, plan, tmp_path / f"{index}.json",
            prior=prior, sleep=lambda _: None,
        )
        report, = (raw / day).glob("*.json")
        info = json.loads(report.read_bytes())
        assert set(info["failed_versions"]) == {expected}
        (prior / day).mkdir(parents=True, exist_ok=True)
        (prior / day / report.name).write_bytes(report.read_bytes())
    if first_from_copy:
        existing.add(marker(first, "partial"))
        (prior / first).unlink()  # 다음 회차에는 게시가 확인된 원본을 다시 받지 않는다.
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("spent attempt"))
    output = tmp_path / "next"
    assert realtime.collect_plan(
        "rental_history", now, output, existing, plan, tmp_path / "next.json", prior=prior
    )
    assert not (output / day).exists()


def test_new_actions_workspace_restores_only_run_report(tmp_path, monkeypatch):
    from ai_backend.collection import audit
    from ai_backend.collection.rental_backfill import marker, variants

    now, plan = backfill_plan()
    base, first, second = variants(plan[0][0])
    existing = {base, marker(base, "partial")}
    prior = tmp_path / "reports"
    for name in ("LOOKUP_STATUS", "UPLOAD_STATUS", "AUDIT_STATUS"):
        monkeypatch.setenv(name, "success")
    monkeypatch.setenv("COLLECT_STATUS", "failure")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")

    def deny_report(*_):
        raise PermissionError("report denied")

    def offline(*_):
        raise SourceError("offline")

    # 임시 작업 폴더는 매번 달라지고 감사 단계의 일반 실행 보고서만 Drive에 남는다.
    monkeypatch.setattr(realtime, "_save_failure_report", deny_report)
    monkeypatch.setattr(trips, "fetch", offline)
    for index, expected in enumerate((first, second)):
        summary = tmp_path / "collection-summary.json"
        with pytest.raises(PermissionError, match="report denied"):
            realtime.collect_plan(
                "rental_history", now, tmp_path / f"raw-{index}", existing, plan,
                summary, prior=prior, sleep=lambda _: None,
            )
        assert set(json.loads(summary.read_bytes())["failed_versions"]) == {expected}
        audit.record_run(prior, str(index), now, "rental_history")
        summary.unlink()
    monkeypatch.setattr(trips, "fetch", lambda *_: pytest.fail("spent attempt"))
    assert realtime.collect_plan(
        "rental_history", now, tmp_path / "next", existing, plan, prior=prior
    )


@pytest.mark.parametrize("source", ["failures", "runs"])
@pytest.mark.parametrize("invalid", ["other_day", "wrong_version", "incomplete", "local"])
def test_remote_failure_requires_same_day_version_and_exhaustion(tmp_path, monkeypatch, invalid, source):
    from ai_backend.collection import rental_backfill as rb

    now, plan = backfill_plan()
    base, first, second = rb.variants(plan[0][0])
    existing = {base, rb.marker(base, "partial")}
    versions = rb.failed_versions(plan, {}, existing, remote=existing)
    assert versions[first]
    prior = tmp_path / "prior"
    raw = tmp_path / "raw"
    if invalid == "local":
        monkeypatch.setattr(trips, "fetch", lambda *_: response([ride(), None]))
        realtime.save_snapshot(raw / base, plan[0][1], now, "seoul/rental_history")
    if invalid == "wrong_version":
        versions[first] = "wrong"
    day = now.date() - timedelta(days=int(invalid == "other_day"))
    folder = prior / "metadata" / source / "rental_history" / str(day)
    folder.mkdir(parents=True)
    (folder / "broken.json").write_text("{")
    report = {
        "kind": "rental_history",
        "failed_versions": versions,
        "failed": [{"key": first, "retry_incomplete": invalid == "incomplete"}],
    }
    if source == "runs":
        report["started_at"] = now.isoformat()
        report = {"kind": "rental_history", "collection_summary": report}
    (folder / "failure.json").write_text(json.dumps(report), encoding="utf8")
    monkeypatch.setattr(trips, "fetch", lambda *_: response([ride()]))
    assert realtime.collect_plan("rental_history", now, raw, existing, plan, prior=prior)
    assert (raw / first).is_file() and not (raw / second).exists()


def test_remote_partial_has_distinct_identity_from_missing_first_file():
    from ai_backend.collection.rental_backfill import failed_versions, marker, variants

    _, plan = backfill_plan()
    key, first, second = variants(plan[0][0])
    base = {key, marker(key, "partial")}
    versions = {key: "base-digest"}
    missing = failed_versions(plan, versions, base | {marker(first, "failed")})
    partial = failed_versions(plan, versions, base | {first, marker(first, "partial")})
    assert missing[second] == versions[key]
    assert partial[second] != missing[second]
