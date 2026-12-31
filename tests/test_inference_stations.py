"""Prediction의 지자체별 S3 기준판 선택과 서비스 ID 왕복 검사."""

import io
import json
from datetime import date, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter

from ai_backend.api.main import ServiceUnavailable
from ai_backend.api.prediction_input import PredictRequest
from ai_backend.api.prediction_output import checked_response
from ai_backend.inference.artifacts import Component
from ai_backend.inference.releases import Bundle, Release
from ai_backend.inference.station_mapping import infer_mapped
from ai_backend.inference.stations import StationStore, parse_table

SAMPLES = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)
HEADER = "stationId,stationNo,centerId,changedAt"
DAY = date(2027, 1, 9)


def at(stamp):
    return datetime.fromisoformat("2027-01-" + stamp + ":00+09:00")


def csv(number, tenant="001"):
    return (
        f"\ufeff{HEADER},tenantId,stationName\r\n"
        f'0007,{number},north,2027-01-07T01:00:00+09:00,{tenant},"시청, 1번"\r\n'
    ).encode()


def storage(*entries):
    client = Mock()
    files = {}
    pages = []
    for stamp, data in entries:
        key = f"stations/001/2027-01-{stamp[:2]}.csv"
        files[key] = data
        pages.append(
            {"Contents": [{"Key": key, "LastModified": at(stamp), "ETag": stamp}]}
        )
    client.get_paginator.return_value.paginate.return_value = pages

    def get(*, Bucket, Key, IfMatch):
        assert Bucket == "test" and IfMatch[:2] == Key[-6:-4]
        raw = files[Key]
        return {"Body": io.BytesIO(raw), "ContentLength": len(raw)}

    client.get_object.side_effect = get
    return client


def test_refresh_and_cutoff():
    store = StationStore("001")
    client = storage(("09T03:50", csv("00101")), ("07T03:00", csv("55")))
    store.refresh(client, "test", now=at("09T03:58"))
    client.get_paginator.return_value.paginate.assert_called_with(
        Bucket="test", Prefix="stations/001/"
    )
    before = store.select(at("09T03:50"))
    after = store.select(at("09T04:00"))
    assert before.day == date(2027, 1, 7)
    assert after.number("0007", "north", at("09T04:00")) == "101"
    assert after.rows["0007"].fields["stationName"] == "시청, 1번"
    assert store.select(at("09T00:00")) is before
    store.refresh(client, "test", now=at("09T10:00"))
    assert client.get_object.call_count == 2
    assert store.select(at("09T04:00")) is after
    # 미확인 마감일에 기존 번호로 잘못 추론하지 않는다.
    client.get_paginator.side_effect = OSError
    store.refresh(client, "test", now=at("10T04:00"))
    assert store.select(at("10T03:50")) is after
    with pytest.raises(ServiceUnavailable):
        store.select(at("10T04:00"))


def test_late_publication_and_failure_recovery():
    store = StationStore("001")
    old = ("07T03:00", csv("101"))
    store.refresh(storage(old, ("09T03:51", b"invalid")), "test", now=at("10T04:00"))
    assert store.select(at("09T04:00")).day == date(2027, 1, 7)
    with pytest.raises(ServiceUnavailable):
        store.select(at("10T04:00"))
    store.refresh(storage(old, ("09T03:51", csv("102"))), "test", now=at("10T04:01"))
    assert store.select(at("10T04:00")).day == DAY
    # 같은 날짜를 덮어쓴 사본으로 기존 회차를 재해석하지 않는다.
    store.refresh(storage(old, ("09T03:52", csv("999"))), "test", now=at("10T04:02"))
    assert store.select(at("10T04:00")).rows["0007"].number == "102"


@pytest.mark.parametrize(
    "raw",
    [
        csv("101", "002"),
        b"stationId,sourceStationId,centerId,changedAt",
        (HEADER + "\n").encode(),
        (HEADER + "\na,b,c").encode(),
        (HEADER + "\na,101,c,invalid").encode(),
        (HEADER + "\na,101,c,2027-01-09T03:00\na,102,d,2027-01-09T03:00").encode(),
    ],
)
def test_invalid_table(raw):
    with pytest.raises(ValueError):
        parse_table("001", DAY, raw)


def test_unavailable_points_are_not_guessed():
    data = [HEADER]
    for key, number, center in [
        ("a", "101", "c"),
        ("b", "0101", "c"),
        ("x", "ST0003", "c"),
        ("y", "", "c"),
        ("z", "10", ""),
        ("s", "11", "c"),
    ]:
        data.append(f"{key},{number},{center},2027-01-09T05:00:00+09:00")
    table = parse_table("001", DAY, "\n".join(data).encode())
    assert all(table.number(k, "c", at("09T05:00")) is None for k in "abxyz")
    assert table.number("s", "c", at("09T04:50")) is None
    assert table.number("s", "wrong", at("09T05:00")) is None
    assert table.number("s", "c", at("09T05:00")) == "11"


def bundle(region):
    ref = {"version": "v1", "sha256": "a" * 64}
    release = Release.model_validate(
        {
            "approved": True,
            "version": "v2",
            "validFrom": "2027-01-09T00:00:00+09:00",
            "validUntil": "2027-01-10T00:00:00+09:00",
            "centerMap": {"north": "C01"},
            "forecast": ref,
            "mileage": ref,
        }
    )
    policy = Component(
        release.mileage, {"spec": {"policy": {"center_ids": ["C01"]}}}, {}
    )
    return Bundle(region, release, Component(release.forecast, {}, {}), policy)


@pytest.mark.parametrize("kind", ["full", "targets"])
@pytest.mark.parametrize(
    ("tenant", "region", "number"),
    [("001", "seoul", "101"), ("002", "daejeon", "ST0003")],
)
def test_round_trip(kind, tenant, region, number):
    pair = SAMPLES[kind]

    def translate(body, station, center):
        raw = (
            json.dumps(body)
            .replace('"101"', json.dumps(station))
            .replace('"C01"', json.dumps(center))
        )
        return {**json.loads(raw), "tenantId": tenant}

    body = translate(pair["request"], "0007", "north")
    body["stations"].insert(0, {**body["stations"][0], "stationId": "missing"})
    request = TypeAdapter(PredictRequest).validate_python(body)
    table = parse_table(tenant, DAY, csv(number, tenant))

    def infer(mapped, models):
        assert models.stations is table
        assert [s.station_id for s in mapped.stations] == [number]
        assert mapped.stations[0].center_id == "C01"
        assert mapped.centers[0].stations[0].station_id == number
        if kind == "targets":
            assert mapped.centers[0].current_plan.stations[0].station_id == number
        return translate(pair["response"], number, "C01")

    answer = checked_response(
        request, infer_mapped(request, bundle(region), table, infer)
    )
    missing, ok = answer.stations
    assert (
        missing.station_id == "missing"
        and not missing.prediction_available
        and not missing.rl_available
    )
    assert ok.station_id == "0007" and ok.center_id == "north"
    assert answer.centers[0].stations[0].station_id == "0007"
    assert request.centers[0].stations[0].station_id == "0007"


def test_all_missing_or_wrong_tenant():
    request = TypeAdapter(PredictRequest).validate_python(SAMPLES["full"]["request"])
    infer = Mock()
    for table in (
        parse_table("001", DAY, csv("101")),
        parse_table("002", DAY, csv("ST0003", "002")),
    ):
        with pytest.raises(ServiceUnavailable):
            infer_mapped(request, bundle("seoul"), table, infer)
    infer.assert_not_called()


def test_no_inventory_is_not_mapping_failure():
    body = {**SAMPLES["full"]["request"], "stations": []}
    request = TypeAdapter(PredictRequest).validate_python(body)
    table = parse_table("001", DAY, csv("101"))
    infer = Mock()
    answer = checked_response(
        request, infer_mapped(request, bundle("seoul"), table, infer)
    )
    assert answer.stations == [] and answer.centers == []
    assert len(answer.policy_id) <= 40
    infer.assert_not_called()


def test_changed_center_requires_new_plan():
    pair = SAMPLES["targets"]
    raw = json.dumps(pair["request"]).replace('"C01"', '"north"')
    request = TypeAdapter(PredictRequest).validate_json(raw)
    # 기존 계획의 지점이 새 센터로 이관됨. 같이 들어온 정상 지점도 구판 계획으로 갱신하지 않는다.
    request.stations.append(
        request.stations[0].model_copy(update={"station_id": "102"})
    )
    table = parse_table(
        "001",
        DAY,
        (
            HEADER + "\n101,101,south,2027-01-09T03:00:00+09:00"
            "\n102,102,north,2027-01-09T03:00:00+09:00"
        ).encode(),
    )
    infer = Mock()
    with pytest.raises(ServiceUnavailable):
        infer_mapped(request, bundle("seoul"), table, infer)
    infer.assert_not_called()


def test_backfilled_older_day_never_replaces_newer_snapshot():
    client = storage(("09T03:00", csv("101")), ("07T03:00", csv("777")))
    client.get_paginator.return_value.paginate.return_value[1]["Contents"][0][
        "LastModified"
    ] = at("10T03:00")
    store = StationStore("001")
    store.refresh(client, "test", now=at("10T05:00"))
    assert store.select(at("10T04:00")).day == DAY
