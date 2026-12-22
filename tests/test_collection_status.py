import asyncio
from datetime import date, datetime
from functools import partial

from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.collection.audit import coverage, inventory_slots, write_report
from ai_backend.collection.sources import KST
from ai_backend.collection.status import read_collection_day
from ai_backend.ui.dashboard import dashboard

DAY = date(2024, 1, 5)


def history(root):
    slots = inventory_slots(DAY)
    found = {key for region in slots.values() for key in region}
    found.remove(f"seoul/inventory/{DAY}/0420.json.gz")
    found.remove(f"daejeon/inventory/{DAY}/1740.json.gz")
    write_report(
        root,
        f"metadata/inventory_coverage/{DAY}/123-1.json",
        {
            "date_kst": str(DAY),
            "checked_at": "2024-01-06T00:20:00+09:00",
            "status": "checked",
            "regions": coverage(slots, found),
        },
    )
    for seq, event in enumerate(("schedule", "workflow_dispatch"), 1):
        write_report(
            root,
            f"metadata/runs/weather/{DAY}/{seq}-1.json",
            {
                "started_at": f"2024-01-05T0{seq}:52:00+09:00",
                "event": event,
                "run": f"{seq}-1",
                "collection": "success",
                "upload": "success",
            },
        )


def test_live_coverage_only_counts_due_slots(tmp_path):
    folder = tmp_path / "daejeon/inventory" / str(DAY)
    folder.mkdir(parents=True)
    (folder / "0000.json.gz").touch()
    (folder / "0010.json.gz").touch()
    now = datetime(2024, 1, 5, 0, 12, tzinfo=KST)
    status = read_collection_day(tmp_path, DAY, now)
    assert status.inventory["daejeon"].expected == 1
    assert status.inventory["daejeon"].last_slot == "00:00"
    assert status.inventory["seoul"].missing == ("00:00",)
    assert (
        not read_collection_day(tmp_path, DAY, now.replace(minute=2))
        .inventory["seoul"]
        .expected
    )


def test_newer_failed_audit_is_unknown(tmp_path):
    history(tmp_path)
    write_report(
        tmp_path,
        f"metadata/inventory_coverage/{DAY}/124-1.json",
        {
            "status": "lookup_failed",
            "checked_at": "2024-01-06T00:30:00+09:00",
        },
    )
    (tmp_path / f"metadata/runs/weather/{DAY}/partial.json").write_text("{")
    status = read_collection_day(tmp_path, DAY)
    assert not status.inventory
    assert status.inventory_source == "일일 점검의 Drive 조회 실패"
    assert status.unreadable == 1
    assert len(status.runs) == 2


def test_dashboard_all_regions_and_card_drilldown(tmp_path, monkeypatch):
    realtime = tmp_path / "realtime"
    history(realtime)
    drive = tmp_path / "bike-ai"
    (drive / "regions/daejeon").mkdir(parents=True)
    monkeypatch.setattr(
        "ai_backend.ui.collection_workspace.read_public_day",
        lambda day: (read_collection_day(realtime, day), datetime.now(KST)),
    )
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    page = partial(
        dashboard, drive, tmp_path / "datasets", tmp_path / "models", tmp_path / "jobs"
    )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/?tab=collection")
            await user.should_see("Drive 연결됨", retries=60)
            tabs = user.find(kind=ui.tab).elements
            ordered = [t.props["name"] for t in sorted(tabs, key=lambda t: t.id)]
            assert ordered[ordered.index("workflow") :][:4] == [
                "workflow",
                "collection",
                "rl",
                "simulation",
            ]
            await user.should_see(marker="inventory-seoul", retries=60)
            [regions] = user.find(kind=ui.select, content="지역").elements
            with user:
                regions.set_value("daejeon")
            [day] = user.find(kind=ui.input, content="조회 날짜 (KST)").elements
            with user:
                day.set_value(str(DAY))
            await user.should_see("서울 재고 · 누락 시간대", retries=60)
            await user.should_see("누락 구간 시작 시각 · 04:20")
            await user.should_see("02:52:00 · 외부·수동 호출 · 수집 성공 · 업로드 성공")
            user.find(marker="inventory-daejeon").click()
            await user.should_see("대전 재고 · 누락 시간대")
            await user.should_see("누락 구간 시작 시각 · 17:40")
            await user.should_not_see("누락 구간 시작 시각 · 04:20")
            [bar] = user.find(kind=ui.tabs).elements
            assert bar.value == "collection"

    asyncio.run(check())


def test_duplicate_drive_folders_combine_distinct_slots(tmp_path):
    for name, slots in {
        "seoul": ["0000", "0010"],
        "seoul (1)": ["0000", "0020"],
        "seoul (2)": ["0020"],
        "seoul backup": ["0030"],
        "daejeon (1)": ["0030"],
    }.items():
        folder = tmp_path / name / "inventory" / str(DAY)
        folder.mkdir(parents=True)
        for slot in slots:
            (folder / f"{slot}.json.gz").touch()
    result = read_collection_day(tmp_path, DAY, datetime(2024, 1, 5, 0, 34, tzinfo=KST))
    assert result.inventory["seoul"].missing == ("00:30",)
    assert result.inventory["daejeon"].missing == ("00:00", "00:10", "00:20")


def test_rental_status_counts_retries_once_and_distinguishes_missing_reports():
    from ai_backend.ui.collection_workspace import _rental_panel

    def entry(minute, files, upload="success"):
        return {
            "kind": "rental_history",
            "started_at": f"{DAY}T00:{minute:02}:00+09:00",
            "upload": upload,
            "collection_summary": {"recent_files": files, "recent_rows": 10},
        }

    async def check():
        records = [entry(2, 1), entry(5, 3), entry(12, 2), entry(22, 3, "failure")]
        page = partial(
            _rental_panel, records, DAY, datetime(2024, 1, 5, 0, 35, tzinfo=KST)
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("1/4회")
            await user.should_see("30행")
            await user.should_see("일부 시간대 누락 · 00:10")
            await user.should_see("수집 실패·업로드 미확인 · 00:20")
            await user.should_see("실행 기록 없음 · 00:30")

    asyncio.run(check())


def test_deferred_only_counts_as_partial_when_any_file_is_available():
    from ai_backend.ui.collection_workspace import _row

    summary = {"recent_files": 0, "failed": 0, "deferred": 2}
    record = {
        "kind": "rental_history",
        "collection": "failure",
        "collection_summary": summary,
    }
    assert _row(record)["collection"] == "실패"
    summary["skipped"] = 1
    assert _row(record)["collection"] == "부분 성공"


def test_rental_midnight_coverage_on_actual_collection_day():
    from ai_backend.ui.collection_workspace import _rental_panel

    record = {
        "kind": "rental_history",
        "started_at": "2024-01-04T23:59:00+09:00",
        "upload": "success",
        "collection_summary": {
            "started_at": "2024-01-05T00:02:00+09:00",
            "recent_files": 3,
            "recent_rows": 7,
        },
    }

    async def check():
        page = partial(
            _rental_panel, [record], DAY, datetime(2024, 1, 5, 0, 3, tzinfo=KST)
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("1/1회")
            await user.should_see("7행")

    asyncio.run(check())


def test_saved_files_show_quality_warnings():
    from ai_backend.ui.collection_workspace import _rental_panel, _row

    record = {
        "kind": "rental_history",
        "collection": "success",
        "upload": "success",
        "started_at": "2024-01-05T00:02:00+09:00",
        "collection_summary": {
            "recent_files": 3,
            "invalid_rows": 2,
            "duplicate_rows": 3,
            "total_changes": 1,
        },
    }
    record["collection_summary"]["quality_unavailable"] = 0
    detail = _row(record)
    assert detail["collection"] == "성공 · 품질 확인"
    assert "제외 2건 · 중복 3건 · 총건수 변동 1회" in detail["coverage"]
    record["collection_summary"]["quality_unavailable"] = 2
    assert "제외 2건" in _row(record)["coverage"]

    async def check():
        page = partial(
            _rental_panel, [record], DAY, datetime(2024, 1, 5, 0, 5, tzinfo=KST)
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("세 시간대 파일 확보")
            await user.should_see("제외·중복·총건수 변동 발생 · 00:00")
            await user.should_see("원본 품질 미확인 · 00:00")

    asyncio.run(check())


def test_legacy_quality_counts_do_not_imply_full_coverage():
    from ai_backend.ui.collection_workspace import _rental_panel, _row

    summary = {
        "recent_files": 3,
        "written": 3,
        "invalid_rows": 1,
        "duplicate_rows": 0,
        "return_conflicts": 0,
        "total_changes": 0,
    }
    record = {
        "kind": "rental_history",
        "collection": "success",
        "upload": "success",
        "started_at": "2024-01-05T00:02:00+09:00",
        "collection_summary": summary,
    }
    detail = _row(record)
    assert detail["collection"] == "성공 · 검증 범위 미상"
    assert "제외 1건" in detail["coverage"] and "검증 범위 미상" in detail["coverage"]

    async def check():
        page = partial(
            _rental_panel, [record], DAY, datetime(2024, 1, 5, 0, 5, tzinfo=KST)
        )
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("품질 검증 범위 미상 · 00:00")

    asyncio.run(check())
    for value in (None, -1, False, "0"):
        summary["quality_unavailable"] = value
        assert _row(record)["collection"] == "성공 · 검증 범위 미상"
    for value in (0, []):
        summary["quality_unavailable"] = value
        assert _row(record)["collection"] == "성공 · 품질 확인"
    del summary["quality_unavailable"]
    summary["failed"] = 1
    assert _row(record)["collection"] == "부분 성공"


def test_unavailable_quality_distinguished_from_zero_and_failure():
    from ai_backend.ui.collection_workspace import _row

    summary = {"recent_files": 3, "written": 3, "invalid_rows": 0}
    record = {"kind": "rental_history", "collection": "success", "collection_summary": summary}
    assert _row(record)["collection"] == "성공"
    for value in (0, [], 2, ["private/a", "private/b"]):
        summary["quality_unavailable"] = value
        detail = _row(record)
        assert detail["collection"] == ("성공 · 품질 미확인" if value else "성공")
        assert ("품질 미확인 2개" in detail["coverage"]) == bool(value)
        assert "private" not in detail["coverage"]
    summary["failed"] = 1
    assert _row(record)["collection"] == "부분 성공"
