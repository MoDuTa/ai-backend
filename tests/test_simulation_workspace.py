import asyncio
import json
from datetime import date
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.ui import simulation_workspace as workspace
from ai_backend.ui.regional_map import regional_map


@pytest.mark.parametrize(
    ("region", "rule", "learned"), [("seoul", "D", "F"), ("daejeon", "C", "E")]
)
def test_condition_panel_shows_date_and_request_sample_counts(
    region, rule, learned, monkeypatch, tmp_path
):
    from ai_backend.rebalancing.evaluation import condition_comparison
    from ai_backend.ui import policy_condition_results as results

    monkeypatch.setattr(results, "replay_options", lambda _: {"a": rule, "b": learned})
    monkeypatch.setattr(
        results,
        "replay_cases",
        lambda *_: (
            [
                {
                    "date": "2025-03-01",
                    "baseline": {"rental": 10, "rental_failed": 2},
                    "candidate": {"rental": 8, "rental_failed": 1},
                }
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        condition_comparison,
        "day_conditions",
        lambda drive, region, days: {day: ("holiday", "wet") for day in days},
    )

    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "A"

    def page():
        enter, _, reset = workspace.simulation_workspace(lambda: drive)
        enter(region)

        def switch_drive():
            nonlocal drive
            drive = tmp_path / "B"
            reset()
            enter(region)

        ui.button("Drive 변경", on_click=switch_drive)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [mode] = user.find(kind=ui.toggle).elements
            with user:
                mode.set_value("비교·판정")
            await user.should_see("조건별 정책 비교")
            [records] = user.find(
                kind=ui.select, content=f"{rule}·{learned} 하루 기록"
            ).elements
            with user:
                records.set_value(["a", "b"])
            user.find(kind=ui.button, content="조건별 비교").click()
            await user.should_see(
                "하루 첫 시도 표본을 정책별로 집계했습니다.", retries=30
            )
            [table] = user.find(kind=ui.table).elements
            row = next(item for item in table.rows if item["label"] == "공휴일")
            assert (row["days"], row["pairs"]) == (1, 1)
            assert row["baseline"] == "2 / 10 (20.00%)"
            assert row["candidate"] == "1 / 8 (12.50%)"
            assert row["difference"] == "-7.50%p"
            empty = next(item for item in table.rows if item["label"] == "일반 평일")
            assert empty["pairs"] == 0 and empty["points"] == empty["distance"] == "—"

            user.find(kind=ui.button, content="Drive 변경").click()
            await user.should_not_see("하루 첫 시도 표본을 정책별로 집계했습니다.")
            assert not table.visible and not table.rows
            # 표시만 지웠다면 방향 전환 시 이전 Drive의 rows가 다시 나타난다.
            [direction] = user.find(kind=ui.toggle, content="반납").elements
            with user:
                direction.set_value("return")
            assert not table.visible and not table.rows

    asyncio.run(check())


def test_regional_boundaries_and_backgrounds():
    seoul = regional_map("seoul")
    daejeon = regional_map("daejeon")
    assert seoul.bounds[0][0] > daejeon.bounds[1][0]
    for city, location in ((seoul, (37.566, 126.978)), (daejeon, (36.35, 127.38))):
        assert city.ring[0] == city.ring[-1]
        assert all(city.bounds[0][k] < location[k] < city.bounds[1][k] for k in (0, 1))
        assert all(
            city.bounds[0][k] <= point[k] <= city.bounds[1][k]
            for point in city.ring
            for k in (0, 1)
        )
    districts = json.loads(daejeon.geography)["features"]
    assert {f["properties"]["name"] for f in districts} == {
        "대덕구",
        "동구",
        "서구",
        "유성구",
        "중구",
    }
    assert all(
        daejeon.bounds[0][0] <= lat <= daejeon.bounds[1][0]
        and daejeon.bounds[0][1] <= lon <= daejeon.bounds[1][1]
        for district in districts
        for lon, lat in district["geometry"]["coordinates"][0]
    )
    assert json.loads(daejeon.roads) is None and json.loads(seoul.roads)["features"]
    with pytest.raises(ValueError, match="지원하지 않는 지역"):
        regional_map("unknown")


def test_stale_conditions_do_not_return_after_drive_round_trip(monkeypatch, tmp_path):
    from ai_backend.ui import policy_condition_results as results

    started, resume, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    drive = tmp_path / "A"

    async def delayed(*args):
        started.set()
        await resume.wait()
        finished.set()
        return [], ["이전 결과"]

    monkeypatch.setattr(results, "run", SimpleNamespace(io_bound=delayed))
    monkeypatch.setattr(results, "replay_options", lambda _: {})

    def page():
        refresh, clear = results.condition_workspace("seoul", lambda: drive)
        refresh({})

        def switch():
            nonlocal drive
            drive = tmp_path / ("B" if drive.name == "A" else "A")
            clear()

        ui.button("Drive 전환", on_click=switch)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="조건별 비교").click()
            await asyncio.wait_for(started.wait(), timeout=5)
            for _ in range(2):
                user.find(kind=ui.button, content="Drive 전환").click()
            assert drive == tmp_path / "A"
            resume.set()
            await asyncio.wait_for(finished.wait(), timeout=5)
            await user.should_not_see("비교에서 빠진 기록")
            await user.should_not_see("비교할 같은 날짜")

    asyncio.run(check())


@pytest.mark.parametrize("chunk_limit", [32, 1000])
def test_stored_comparison_limits_individual_browser_messages(monkeypatch, chunk_limit):
    import json
    import re
    from types import SimpleNamespace

    from ai_backend.ui import replay_compare

    monkeypatch.setattr(replay_compare, "REPLAY_CHUNK_SIZE", chunk_limit)
    calls = []

    async def ready():
        return None

    async def run_javascript(command, *, timeout):
        calls.append(command)
        return True

    monkeypatch.setattr(replay_compare.ui, "run_javascript", run_javascript)
    payload = {"trips": ["추정 경로" * 8]}
    asyncio.run(
        replay_compare._install_comparison_map(
            SimpleNamespace(id=1, initialized=ready),
            payload,
            "renderReplay",
            {"bike": "#58cdff"},
            "renderOperations",
            "renderRoads",
            fallback_label=SimpleNamespace(id=9),
        )
    )
    assert "(renderOperations),null,(renderRoads),getHtmlElement(9)" in calls[-1]
    if chunk_limit == 1000:
        assert len(calls) == 1 and '"trips"' in calls[0]
        return
    pieces = [
        json.loads(re.search(r"\.push\((.*)\); return", command)[1])
        for command in calls[:-1]
    ]
    assert len(pieces) > 1 and all(len(piece) <= chunk_limit for piece in pieces)
    assert json.loads("".join(pieces)) == payload
    assert "delete map.modutaReplayPayload" in calls[-1]


def test_comparison_explains_daily_settlement_and_selected_time_cost(monkeypatch):
    from ai_backend.ui import replay_compare

    monkeypatch.setattr(
        replay_compare,
        "saved_options",
        lambda _: ({"left": "기준", "right": "비교"}, 0),
    )
    monkeypatch.setattr(replay_compare, "_default_pair", lambda *_: ("left", "right"))
    monkeypatch.setattr(replay_compare, "history", lambda _: ([], 0))
    monkeypatch.setattr(replay_compare, "_totals", lambda *_: None)
    monkeypatch.setattr(replay_compare, "_breakdown", lambda *_: None)

    meta = [
        {"policy": {"kind": kind}, "scenario": "시연", "day": "2025-09-24", "seed": 1}
        for kind in ("rule", "learned")
    ]

    def comparison(*args, **kwargs):
        return {
            "warnings": [],
            "meta": meta,
            "maps": [
                {
                    "stations": [],
                    "trips": [],
                    "caption": side,
                    "comparison_frames": [],
                    "road_routes": [(1, "encoded")],
                    "road_covered": covered,
                    "road_uncached": 1,
                }
                for side, covered in (("기준", 2), ("비교", 3))
            ],
            "groups": [],
            "costs": [{"operating_krw": 550}, {"operating_krw": 475}],
        }

    async def initialized(_map):
        return True

    def javascript(_command, **kwargs):
        if "timeout" in kwargs:
            return initialized(None)
        return None

    monkeypatch.setattr(replay_compare, "compare_replays", comparison)
    monkeypatch.setattr(ui.leaflet, "initialized", initialized)
    monkeypatch.setattr(ui, "run_javascript", javascript)

    def page():
        mode = ui.toggle(["하루 재생", "비교·판정"], value="하루 재생").mark(
            "cost-comparison-mode"
        )
        replay_compare.comparison_workspace(
            mode, regional_map("seoul"), "renderReplay", {}
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [mode] = user.find(marker="cost-comparison-mode").elements
            with user:
                mode.set_value("비교·판정")
            user.find(kind=ui.button, content="두 지도 비교").click()
            await user.should_see("동시 재생 준비 완료")
            await user.should_see("선택 시각까지 누적 승인액과 차량 주행거리")
            await user.should_see(
                "하루 운영비 추정(종료 정산 포함) · 기준 550원 · 비교 475원 · 비교 − 기준 -75원"
            )
            await user.should_see("자정 이후 종료 정산은 하루 합계에 반영합니다.")
            await user.should_see("도로망 캐시 일치 2건 · 캐시 미일치 1건")
            await user.should_see("도로망 캐시 일치 3건 · 캐시 미일치 1건")

    asyncio.run(check())


def test_replay_reset_sends_clock_update_with_no_active_map(monkeypatch):
    from types import SimpleNamespace

    from ai_backend.ui import replay_playback

    labels = []
    commands = []
    clock = SimpleNamespace(id=7, set_text=labels.append)
    monkeypatch.setattr(replay_playback.ui, "run_javascript", commands.append)
    replay_playback.show_replay_frame((), clock, 0)

    assert labels == ["00:00"]
    assert len(commands) == 1 and "getHtmlElement(7)" in commands[0]
    assert "clock.textContent = '00:00'" in commands[0]


@pytest.mark.parametrize("delay_at", ["map_init", "browser_response", "region"])
def test_drive_change_during_replay(tmp_path, monkeypatch, delay_at):
    drive = tmp_path / "A"
    waiting, resume = asyncio.Event(), asyncio.Event()
    render_calls = []

    async def read_day(_replay, root, *_args, region):
        return {
            "region": region,
            "offers": [],
            "mapped_trips": 1,
            "excluded": 0,
            "snapshot_month": root.name,
            "snapshot_published_on": "2022-01-01",
            "road_routes": [(1, "encoded")],
            "road_covered": 1,
            "road_uncached": 1,
        }

    async def initialize(_map):
        if delay_at in ("map_init", "region") and not waiting.is_set():
            waiting.set()
            await resume.wait()

    def javascript(code, **kwargs):
        if "timeout" not in kwargs:
            return None
        render_calls.append(code)

        async def browser_response():
            if delay_at == "browser_response" and not waiting.is_set():
                waiting.set()
                await resume.wait()
            return True

        return browser_response()

    def page():
        enter, _, reset = workspace.simulation_workspace(lambda: drive)
        enter()

        def switch():
            nonlocal drive
            if delay_at == "region":
                enter("daejeon")
                return
            drive = tmp_path / "B"
            reset()
            enter()

        ui.button("전환", on_click=switch)
        ui.button("서울 복귀", on_click=lambda: enter("seoul"))

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            load = user.find(kind=ui.button, content="하루 불러오기")
            load.click()
            await asyncio.wait_for(waiting.wait(), timeout=5)
            user.find(kind=ui.button, content="전환").click()
            await user.should_not_see("대여 이력을 읽는 중", retries=5)
            resume.set()
            await asyncio.sleep(0)
            await user.should_not_see("재생 준비 완료")
            if delay_at == "region":
                await user.should_see(marker="map-daejeon")
                user.find(kind=ui.button, content="서울 복귀").click()
                await user.should_see(marker="map-seoul")
            [slider] = user.find(kind=ui.slider).elements
            assert not slider.enabled
            assert len(render_calls) == (1 if delay_at == "browser_response" else 0)
            load.click()
            await user.should_see("재생 준비 완료")
            await user.should_see(f"대여소 위치 기준 {drive.name}")
            await user.should_see("도로망 캐시 일치 1건 · 캐시 미일치 1건")
            assert slider.enabled

    monkeypatch.setattr(workspace.run, "io_bound", read_day)
    monkeypatch.setattr(ui.leaflet, "initialized", initialize)
    monkeypatch.setattr(workspace.ui, "run_javascript", javascript)
    asyncio.run(check())


@pytest.mark.parametrize(
    ("region", "tab", "expected"),
    [("seoul", "A~G 검증", "2025-07-11"), ("daejeon", "마일리지 검증", "2026-05-21")],
)
def test_default_day_is_a_registered_validation_day(
    tmp_path, monkeypatch, region, tab, expected
):
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation.periods import check_baseline_validation
    from ai_backend.rebalancing.version import DEVELOPMENT

    monkeypatch.chdir(tmp_path)
    split = load_registered_split(region)
    publish_date_split(tmp_path, split)

    def page():
        enter, _, _ = workspace.simulation_workspace(lambda: tmp_path)
        enter(region)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [mode] = user.find(kind=ui.toggle).elements
            with user:
                mode.set_value(tab)
            [field] = user.find(kind=ui.input, content="검증일 (KST)").elements
            assert field.value == expected
            day = date.fromisoformat(field.value)
            assert day in split.dates(DateRole.VALIDATION)
            assert (
                check_baseline_validation(tmp_path, region, day, DEVELOPMENT)
                == split.identity()
            )

    asyncio.run(check())


def test_offline_validation_playback_and_preset(monkeypatch):
    from ai_backend.ui import scenario_workspace as panel

    key = "1" * 32
    monkeypatch.setattr(panel, "saved_options", lambda region: ({key: "검증 기록"}, 0))

    def read(selected, region):
        assert region == "seoul"
        assert selected == key
        return {
            "region": region,
            "offers": [],
            "caption": "모의 결과 · 검증 기록",
            "trucks": {"t": [[0, 37.5, 127]]},
        }

    monkeypatch.setattr(workspace, "replay_validation", read)

    async def initialized(_map):
        pass

    def js(code, **kwargs):
        if "timeout" in kwargs:

            async def installed():
                assert '"trucks"' in code
                return True

            return installed()

    monkeypatch.setattr(ui.leaflet, "initialized", initialized)
    monkeypatch.setattr(workspace.ui, "run_javascript", js)

    def page():
        enter, _, _ = workspace.simulation_workspace(lambda: None)
        enter()

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [mode] = user.find(kind=ui.toggle).elements
            mode.set_value("A~G 검증")
            selects = {item.label: item for item in user.find(kind=ui.select).elements}
            assert selects["배차 전략"].value == ["R01", "R02"]
            selects["배차 전략"].set_value(["R02", "직접 설정"])
            selects["기본 시나리오"].set_value("C")
            selects = {item.label: item for item in user.find(kind=ui.select).elements}
            selects["기준 정책 배차 알고리즘"].set_value("R06")
            selects["기준 정책 배차 주기"].set_value("R5")
            await user.should_see("사용자 설정 (C 기반)")
            selects["기본 시나리오"].set_value("F")
            assert selects["예측기"].value == "model-c"
            assert not selects["FieldOps 배차"].enabled
            selects["예측기"].set_value("average")
            await user.should_see("사용자 설정 (F 기반)")
            user.find(kind=ui.button, content="검증 실행 및 저장").click()
            await user.should_see("새 검증에는 공유 Drive 연결이 필요합니다.")
            user.find(kind=ui.button, content="저장 결과 재생").click()
            await user.should_see("모의 결과 · 검증 기록")
            await user.should_see("보라색 트럭·동선")
            await user.should_see("일반 자전거 이동")
            await user.should_see("대여소 변경·우회")
            await user.should_see("다른 하루 불러오기")

    asyncio.run(check())


def test_t08_comparison_keeps_fixed_split_once():
    from ai_backend.rebalancing.fieldops.routing_settings import routing_settings
    from ai_backend.ui.routing_workspace import split_strategies

    presets = {key: routing_settings(key) for key in ("R02", "T08")}
    for mode in ("adaptive", "fixed", "both"):
        result = split_strategies(presets, mode)
        assert result["T08"] == presets["T08"]
        assert len(result) == (3 if mode == "both" else 2)


def test_routing_workspace_preview_run_and_details(tmp_path, monkeypatch):
    from datetime import date
    from threading import Lock

    from ai_backend.rebalancing.evaluation.routing_metrics import summarize
    from ai_backend.rebalancing.evaluation.validation import Settings
    from ai_backend.ui import routing_workspace as routing

    monkeypatch.chdir(tmp_path)
    cfg = Settings("C", date(2025, 7, 11), "average", 10)

    def simulate(drive, job, *args, **kwargs):
        assert drive == tmp_path and job.count == 2
        assert {cfg.split_mode for cfg in job.strategies.values()} == {
            "adaptive",
            "fixed",
        }
        return {
            "id": "local",
            "count": 2,
            "created": "today",
            "inputs": {"strategies": list(job.strategies), "samples": job.samples},
            "rows": [
                {
                    "day": "2025-07-11",
                    "strategy": key,
                    "repeat": 1,
                    "routing": summarize([]),
                }
                for key in job.strategies
            ],
        }

    monkeypatch.setattr(routing, "compare", simulate)

    def page():
        routing.routing_workspace(
            "seoul", lambda: tmp_path, lambda: (cfg, None, None), Lock()
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [strategies] = user.find(kind=ui.select, content="배차 전략").elements
            [split] = user.find(kind=ui.select, content="비교용 작업 분할").elements
            with user:
                strategies.set_value(["R02"])
                split.set_value("both")
            user.find(kind=ui.button, content="탐색 시간 예산").click()
            await user.should_see("탐색 한도 합계")
            user.find(kind=ui.button, content="배차 비교 실행").click()
            await user.should_see("비교 완료", retries=30)
            [table] = user.find(kind=ui.table).elements
            assert len(table.rows) == 2 and table.rows[0]["rent"] == "—"
            assert len(user.find(kind=ui.echart).elements) == 1

    asyncio.run(check())
