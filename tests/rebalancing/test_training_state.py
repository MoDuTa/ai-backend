"""본 실험 관측을 실제 시민 후보, 손계산 합계, 정규화 통계와 대조한다."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ai_backend.rebalancing.city_value import CITY_COLUMNS
from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    InventoryRange,
    NetworkSnapshot,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.contracts.decision import RangePlan
from ai_backend.rebalancing.engine import ReturnLimit, ReturnOption, SimulationEngine
from ai_backend.rebalancing.engine.citizens import CitizenResponse
from ai_backend.rebalancing.observations import (
    MAIN_COLUMNS,
    SlotLayout,
    encode_observation,
    state_schema,
)
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 2, 12, tzinfo=timezone(timedelta(hours=9)))
BASE = StationState(
    "A", "west", 10, 0, True, Usage(2, None), Usage(7, 2), Usage(0, 0), 0, 0
)
BOUNDS = InventoryRange(2, 5, 8)
FORECAST = StationForecast(Demand(6, 2), Demand(0, 1), Demand(3, 0))


def engine(region="seoul"):
    snapshot = NetworkSnapshot(
        AT,
        (
            BASE,
            replace(BASE, station_no="B", inventory=15),
            replace(BASE, station_no="C", inventory=None),
            replace(BASE, station_no="D", inventory=0, pending_delivery=None),
            replace(BASE, station_no="E", inventory=2, center_id="east"),
            replace(BASE, station_no="F", inventory=4),
            replace(BASE, station_no="G", inventory=10, operating=False),
        ),
        (CenterState("east", 0, 0, 0, 0), CenterState("west", 0, 0, 0, 0)),
    )
    option = ReturnOption.from_meters
    # G는 미운영, F는 반경 밖이다. D와 E는 동률로 ID가 앞선 D가 세 번째다.
    offers = {
        "A": (
            option("G", 5),
            option("F", 301),
            option("E", 300),
            option("C", 100),
            option("B", 20),
            option("D", 300),
        )
    }
    offers.update({key: (option("A", 200),) for key in "BDEF"})
    return SimulationEngine(
        snapshot,
        [],
        predictor=FixedDemandPredictor(FORECAST),
        operating_ranges=lambda s: dict.fromkeys(s.by_station, BOUNDS),
        response=CitizenResponse(region=region),
        return_limit=ReturnLimit.UNLIMITED if region == "seoul" else ReturnLimit.RACKS,
        offer_options=offers,
    )


def row(city, key):
    i = city.layout.station_ids.index(key)
    return dict(zip(MAIN_COLUMNS, city.joined()[i], strict=True))


@pytest.mark.parametrize(("region", "returns"), [("seoul", 2), ("daejeon", 1)])
def test_directional_edges_availability_and_center_denominators(region, returns):
    obs = engine(region).observe()
    layout = SlotLayout(tuple("GFEDCBAx"), ("west", "east"))
    city = encode_observation(obs, layout=layout, state_width=77)
    assert city.joined().shape == (8, 77)
    assert not city.joined()[~city.active].any()
    assert city.inactive_reason[3] == "missing_work"
    a = row(city, "A")
    # A는 재고 0, D는 작업 미수신이지만 확인된 재고·범위·전망을 이웃 집계에 사용한다.
    np.testing.assert_allclose(
        list(a.values())[37:54],
        [
            4,
            20 / 300,
            1,
            returns,
            0.75,
            2,
            7,
            1,
            12,
            4,
            0,
            8,
            2,
            2,
            2,
            4,
            1,
        ],
    )
    np.testing.assert_allclose(list(a.values())[68:71], [4, 7, 4 / 5])
    assert row(city, "B")["reverse_predicted_return"] == (2 if region == "seoul" else 0)
    assert row(city, "E")["reverse_forecast_count"] == 0
    assert row(city, "E")["center_coverage"] == 1
    assert a["expected_inventory_30"] == pytest.approx(-0.4)
    assert row(city, "B")["inventory_ratio"] == 1.5
    np.testing.assert_allclose(
        list(a.values())[27:37], [0, 0, 7, 2, 0, 0, -0.5, 0, 1, 1]
    )
    assert city.recent_counts[6, 0] == 2
    assert city.active[6]
    assert state_schema(77)[0] == MAIN_COLUMNS
    assert len(set(MAIN_COLUMNS)) == 77


def city_values(obs, width=77):
    city = encode_observation(obs, state_width=width)
    return dict(zip(CITY_COLUMNS, city.city_stats, strict=True))


@pytest.mark.parametrize(
    ("region", "time"), [("seoul", (0, 0, 144)), ("daejeon", (1, 144, 144))]
)
def test_city_physical_counts_include_known_but_inactive_stations(region, time):
    obs = engine(region).observe()
    values = city_values(obs)
    assert city_values(obs, 56) == values
    # A·D는 고갈, D는 배치 현황 누락으로 행동 보류. C 재고 미확인, G 미운영.
    assert values == pytest.approx(
        {
            "active_count": 4,
            "operating_count": 6,
            "known_count": 5,
            "inventory_coverage": 5 / 6,
            "empty_ratio": 2 / 5,
            "range_count": 5,
            "range_coverage": 5 / 6,
            "shortage": 4,
            "surplus": 7,
            "forecast_count": 5,
            "empty_rental_demand": 12,
            "alternative_checked": 2,
            "no_alternative": 1,
            "alternative_unknown": 0,
            "bounded_centers": 2,
            "center_shortage_std": 2,
            "reported_centers": 2,
            "active_trucks": 0,
            "delivery_known": 5,
            "pending_delivery": 0,
            "pickup_known": 6,
            "pending_pickup": 0,
            "dispatch_open": time[0],
            "dispatch_steps_left": time[1],
            "episode_steps_left": time[2],
        }
    )
    # A의 유일한 이웃 재고가 미확인이면 '대체 불가'에 넣지 않는다.
    network = replace(
        obs.offer_network, options={"A": (ReturnOption.from_meters("C", 100),)}
    )
    uncertain = city_values(replace(obs, offer_network=network))
    assert uncertain["alternative_unknown"] == 1 and uncertain["no_alternative"] == 1
    assert uncertain["alternative_checked"] == 1
    no_centers = replace(
        obs,
        snapshot=replace(
            obs.snapshot,
            centers=tuple(CenterState(c.center_id) for c in obs.snapshot.centers),
        ),
    )
    missing = city_values(no_centers)
    assert missing["active_count"] == missing["reported_centers"] == 0
    assert missing["shortage"] == 4 and missing["known_count"] == 5


@pytest.mark.parametrize(
    ("hour", "minute", "steps"), [(7, 0, 90), (21, 50, 1), (22, 0, 0)]
)
def test_city_uses_remaining_kst_steps(hour, minute, steps):
    obs = engine().observe()
    city = city_values(
        replace(
            obs, snapshot=replace(obs.snapshot, at=AT.replace(hour=hour, minute=minute))
        )
    )
    assert city["dispatch_steps_left"] == steps
    assert city["episode_steps_left"] == 144 - hour * 6 - minute // 10


def test_graph_refresh_expiry_and_no_neighbor_fallback():
    obs = engine().observe()

    def read(obs):
        return encode_observation(obs, state_width=77)

    expired = replace(
        obs, range_plans={"B": RangePlan(AT - timedelta(hours=2), AT, 120, 0)}
    )
    a = row(read(expired), "A")
    assert (a["nearby_range_count"], a["nearby_surplus"], a["center_surplus"]) == (
        1,
        0,
        0,
    )
    assert a["nearby_forecast_count"] == 2
    # B 운영 종료 후 E가 선택된다. 재고만 바뀔 때와 달리 양방향 관계를 다시 계산한다.
    changed = replace(
        obs,
        snapshot=replace(
            obs.snapshot,
            stations=tuple(
                replace(s, operating=False) if s.station_no == "B" else s
                for s in obs.snapshot.stations
            ),
        ),
    )
    city = read(changed)
    assert row(city, "E")["reverse_forecast_count"] == 1
    assert row(city, "A")["reverse_forecast_count"] == 3
    assert row(city, "A")["nearest_station_distance"] == pytest.approx(100 / 300)
    isolated = read(replace(obs, offer_network=replace(obs.offer_network, options={})))
    assert not isolated.joined()[:, 37:54].any()
    with pytest.raises(ValueError, match="기준판"):
        read(replace(obs, offer_network=None))
    with pytest.raises(ValueError, match="좌표"):
        read(
            replace(
                obs,
                offer_network=replace(
                    obs.offer_network, missing_locations=frozenset({"A"})
                ),
            )
        )
    with pytest.raises(ValueError, match="77열"):
        encode_observation(obs, state_width=76)


def test_seoul_api_and_simulation_share_active_rows_and_cutoff():
    from ai_backend.api.full_plan import JointPolicy, _joint_decision
    from ai_backend.rebalancing.contracts import (
        Mileage,
        StationAction,
        TruckIntervention,
    )

    obs = engine().observe()
    obs = replace(obs, snapshot=replace(obs.snapshot, lead_minutes=2))
    expected = encode_observation(obs, state_width=77)

    class Model:
        width = 77

        def decide(self, view):
            assert view.snapshot.observation_cutoff == AT - timedelta(minutes=2)
            actual = encode_observation(view, state_width=77)
            np.testing.assert_array_equal(actual.joined(), expected.joined())
            return {
                k: StationAction(Mileage.NONE, TruckIntervention.NONE)
                for k, active in zip(
                    actual.layout.station_ids, actual.active, strict=True
                )
                if active
            }

    policy = JointPolicy(
        Model(),
        "F",
        {s.station_no: s.center_id for s in obs.snapshot.stations},
        offer_network=obs.offer_network,
    )
    assert set(_joint_decision(obs, policy).actions) == set("ABEF")


def test_valid_count_and_normalization_for_zero_stock_and_unknown_windows():
    pytest.importorskip("gymnasium")
    torch = pytest.importorskip("torch")
    from ai_backend.rebalancing.gym_env import RebalancingEnv
    from ai_backend.rebalancing.mileage_model import JointModel
    from ai_backend.rebalancing.mileage_training import _calibrate

    layout = SlotLayout.union([engine().snapshot])
    env = RebalancingEnv(
        [AT.date()], layout, lambda *_: engine(), state_width=77, max_steps=1
    )
    model = JointModel(layout, state_width=77)
    _calibrate(env, model, 17)
    with pytest.raises(ValueError, match="rental_10m"):
        model.check_training_coverage()
    count = dict(zip(MAIN_COLUMNS, model.valid_count.tolist(), strict=True))
    assert (
        count["inventory"] == 4
        and count["rental_10m"] == 0
        and count["return_60m"] == 4
    )
    assert count["reverse_predicted_rental"] == 2
    assert model.mean[0].item() == pytest.approx(np.log1p([0, 15, 2, 4]).mean())
    assert model.mean[33].item() == -0.5
    obs = engine().observe()
    isolated = encode_observation(
        replace(obs, offer_network=replace(obs.offer_network, options={})),
        state_width=77,
    )
    values = torch.from_numpy(isolated.joined())
    assert not model.normalize(values)[:, 41:49].any()
    assert not model.normalize(values)[~isolated.active.copy()].any()
    assert torch.isfinite(model.normalize(values)).all()
    with pytest.raises(ValueError, match="관측 열"):
        model.predict(encode_observation(obs))
