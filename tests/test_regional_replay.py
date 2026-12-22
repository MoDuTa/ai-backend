"""실자료 연결 전에도 등록한 지역의 입력만 사용해야 한다."""

import asyncio
from datetime import date

import pandas as pd
import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.preprocessing.station_transit_map import Snapshot
from ai_backend.rebalancing import regions
from ai_backend.simulation import DAY, EPOCH, policies, replay
from ai_backend.simulation.return_policy import PolicyTrace
from ai_backend.ui import replay_compare, scenario_workspace
from ai_backend.ui import simulation_workspace as workspace

WHEN = date(2025, 2, 12)


@pytest.fixture
def sources(tmp_path, monkeypatch):
    calls = []
    cache = tmp_path / "cache"
    monkeypatch.setattr(workspace, "CACHE", cache)

    def register(region, ids):
        def stations(drive, day):
            assert (drive, day) == (tmp_path, WHEN)
            points = pd.DataFrame(
                {
                    "station_name": ["가", "나"],
                    "latitude": [36.35, 36.36],
                    "longitude": [127.38, 127.39],
                },
                index=ids,
            )
            return Snapshot(day, day, None, points), points

        def trips(drive, day, folder, *, months=None):
            assert (drive, day) == (tmp_path, WHEN)
            calls.append((region, folder))
            start = (day - EPOCH).days * DAY
            return pd.DataFrame(
                [(1, start + 10, start + 30, *ids)],
                columns=["id", "start", "end", "origin", "destination"],
            )

        source = replay.ReplaySource(region, WHEN, stations, trips)
        monkeypatch.setitem(replay._SOURCES, region, source)

    register(SEOUL, [1, 2])
    register(DAEJEON, ["ST001", "ST002"])
    return calls


def test_same_date_separate_stations_trips_and_cache(tmp_path, sources):
    cache = tmp_path / "cache"
    for region, first in ((SEOUL, 1), (DAEJEON, "ST001")):
        day = replay.replay(tmp_path, WHEN, cache, region=region)
        assert day["region"] == region
        assert day["stations"][0][0] == first
        assert day["trips"] == [[10, 30, 0, 1]]
        assert day["snapshot_published_on"] == "미확인"
    assert sources == [(SEOUL, cache), (DAEJEON, cache / "regions/daejeon")]


def test_reject_wrong_region_or_drive_before_reading_trips(
    tmp_path, sources, monkeypatch
):
    cache = tmp_path / "cache"
    snapshot, points = replay.source_for(SEOUL).stations(tmp_path, WHEN)
    trace = PolicyTrace(
        replay.ReplayInputs(SEOUL, tmp_path.resolve(), WHEN, WHEN, snapshot, points)
    )
    for root, region in ((tmp_path, DAEJEON), (tmp_path / "other", SEOUL)):
        with pytest.raises(ValueError, match="지역과 Drive"):
            replay.replay(root, WHEN, cache, trace, region=region)
    with pytest.raises(ValueError, match="기간 비교"):
        policies.compare(tmp_path, WHEN, WHEN, cache, 500, 0.3, 300, region=DAEJEON)
    monkeypatch.setitem(replay._SOURCES, DAEJEON, replay.source_for(SEOUL))
    with pytest.raises(ValueError, match="등록된 운행"):
        replay.replay(tmp_path, WHEN, cache, region=DAEJEON)
    monkeypatch.delitem(replay._SOURCES, DAEJEON)
    with pytest.raises(ValueError, match="지원하지 않는 지역"):
        replay.replay(tmp_path, WHEN, cache, region=DAEJEON)
    assert not sources


@pytest.mark.parametrize("budget_only", [False, True])
def test_tashu_forecast_dispatch_and_offline_diagnostics(
    tmp_path, monkeypatch, budget_only
):
    monkeypatch.chdir(tmp_path)
    sample = {"active": 3, "slots": 4, "rate": 0.75, "inactive": {"missing_range": 1}}

    def saved(key, region):
        assert (key, region) == ("sample", DAEJEON)
        summary = {
            **sample,
            "by_center": {"1": sample},
            "intervals": [
                dict(
                    sample,
                    at="2026-05-06T00:00:00+09:00",
                    approved_points=100,
                    remaining=0,
                )
            ],
        }
        return (None if budget_only else summary), {
            "limit": 100,
            "closing_remaining": 0,
            "offer_unavailable_at": "2026-05-06T00:09:00+09:00",
        }

    monkeypatch.setattr(
        scenario_workspace, "saved_options", lambda region: ({"sample": "기록"}, 0)
    )
    monkeypatch.setattr(scenario_workspace, "read_diagnostics", saved)

    def page():
        enter, _, _ = workspace.simulation_workspace(lambda: None)
        enter(DAEJEON)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [mode] = user.find(kind=ui.toggle).elements
            mode.set_value("마일리지 검증")
            await user.should_see("대전 전역 · 모의 센터 1곳")
            [scenario] = user.find(kind=ui.select, content="기본 시나리오").elements
            [forecast] = user.find(kind=ui.select, content="예측기").elements
            [interval] = user.find(kind=ui.select, content="FieldOps 배차").elements
            assert set(scenario.options) == set("ABCE")
            for key in "ABCE":
                scenario.set_value(key)
                assert (
                    forecast.value == "average"
                    and "model-c" in forecast.options
                    and forecast.enabled
                )
                assert interval.value == (0 if key == "A" else 10)
                assert not interval.enabled
            user.find(kind=ui.button, content="적용률·예산 진단").click()
            await user.should_see("추가 지급 제안 중단 · 00:09:00")
            await user.should_see("일 예산 100P · 마감 잔액 0P")
            if budget_only:
                await user.should_see("이전 검증에는 적용률 기록이 없습니다.")
                await user.should_not_see("정책 적용 가능 75.0%")
            else:
                await user.should_see("정책 적용 가능 75.0%")
                await user.should_see("제외 사유 · 적정 재고 1")
            mode.set_value("비교·판정")
            await user.should_see("타슈 모의 실험")

    asyncio.run(check())


def test_daily_only_region_does_not_load_seoul_controls(tmp_path, sources, monkeypatch):
    monkeypatch.delitem(regions._REGIONS, DAEJEON)

    def page():
        enter, _, _ = workspace.simulation_workspace(lambda: tmp_path)
        enter(DAEJEON)

    async def initialized(_map):
        pass

    def javascript(code, **kwargs):
        if "timeout" in kwargs:

            async def installed():
                assert '"region":"daejeon"' in code and '"ST001"' in code
                return True

            return installed()

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see(marker="map-daejeon")
            await user.should_not_see("정책 비교 실행")
            await user.should_not_see("서울 하루 검증")
            user.find(kind=ui.button, content="하루 불러오기").click()
            await user.should_see("재생 준비 완료")
            await user.should_see("2025-02-12 · 실제 이력 · 운행 1건")

    monkeypatch.setattr(ui.leaflet, "initialized", initialized)
    monkeypatch.setattr(workspace.ui, "run_javascript", javascript)
    asyncio.run(check())
    assert sources == [(DAEJEON, tmp_path / "cache/regions/daejeon")]


def test_offline_daejeon_history_and_comparison_use_selected_region(
    sources, monkeypatch
):
    def unexpected():
        pytest.fail("저장 결과를 볼 때 새 검증 입력을 읽으면 안 됩니다.")

    area = regions.Region(DAEJEON, "대전", "test", 1, unexpected)
    monkeypatch.setitem(regions._REGIONS, DAEJEON, area)
    key = "a" * 32

    def options(region):
        assert region == DAEJEON
        return {key: "타슈 검증"}, 0

    def history(region):
        assert region == DAEJEON
        return [], 0

    def read(selected, region):
        assert selected == key and region == DAEJEON
        return {"region": region, "offers": [], "caption": "대전 오프라인 재생"}

    async def initialized(_map):
        pass

    def javascript(code, **kwargs):
        if "timeout" in kwargs:

            async def installed():
                assert '"region":"daejeon"' in code
                return True

            return installed()

    def page():
        enter, _, _ = workspace.simulation_workspace(lambda: None)
        enter(DAEJEON)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [mode] = user.find(kind=ui.toggle).elements
            mode.set_value("비교·판정")
            await user.should_see("하루 기록 1건 · 일괄 결과 0건")
            mode.set_value("A~G 검증")
            await user.should_see("대전 전역 · 모의 센터 1곳")
            user.find(kind=ui.button, content="저장 결과 재생").click()
            await user.should_see("대전 오프라인 재생")

    monkeypatch.setattr(scenario_workspace, "saved_options", options)
    monkeypatch.setattr(replay_compare, "saved_options", options)
    monkeypatch.setattr(replay_compare, "history", history)
    monkeypatch.setattr(workspace, "replay_validation", read)
    monkeypatch.setattr(ui.leaflet, "initialized", initialized)
    monkeypatch.setattr(workspace.ui, "run_javascript", javascript)
    asyncio.run(check())
    assert not sources
