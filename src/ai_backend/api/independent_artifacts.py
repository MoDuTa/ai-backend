"""A13 · 기동 시 검증하는 CPU 전용 지자체별 독립 정책 묶음.

서비스 수요 예측에는 마감 전 정적 피처와 요청 실적을 사용한다. 배차 규칙용
평균은 서비스 모델 C와 분리하고 서울 28열은 과거 평균의 앞 두 구간만 받는다.
"""

import csv
import io
import json
import re
from datetime import date, datetime
from hashlib import sha256
from typing import Annotated, Literal, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from pydantic import Field

from ai_backend.inference.artifacts import LIVE_FORMAT, Reference, restore_component
from ai_backend.inference.split_forecast import (
    TARGETS,
    BatchPredictor,
    EncodedLightGBM,
    LiveModel,
    row_index,
)
from ai_backend.rebalancing.adapters.base import return_options
from ai_backend.rebalancing.contracts import Demand, StationForecast, Usage
from ai_backend.rebalancing.contracts.independent import MileageStation, MileageView
from ai_backend.rebalancing.engine import ReturnLimit
from ai_backend.rebalancing.engine.citizens import OfferNetwork
from ai_backend.rebalancing.gym_env import policy_spec
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.mileage_model import MileageModel
from ai_backend.rebalancing.observations import HISTORY_WIDTH, SlotLayout
from ai_backend.rebalancing.policy_checkpoints import _restore_policy
from ai_backend.rebalancing.predictors import HistoricalAveragePredictor
from ai_backend.rebalancing.version import check_checkpoint

from .independent import IndependentRuntime
from .independent_input import LEAD, REGIONS, StationRef
from .prediction_input import Identifier, Kst, WireModel


class Reader(Protocol):
    def __call__(
        self, key: str, limit: int, *, version_id: str | None = None
    ) -> bytes: ...


Version = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
MIB = 1024 * 1024


class Ref(WireModel):
    version: Version
    sha256: Digest


class Stations(WireModel):
    day: date
    sha256: Digest
    version_id: Identifier | None = None


class Probe(WireModel):
    # 저장 전에 로컬에서 계산한 단일 대여소 결정과 비교한다.
    station_id: Identifier
    at: Kst
    expected: Literal["none", "rental_100", "rental_200", "return_100", "return_200"]


class Release(WireModel):
    format: Literal["independent-v1", "split-v2"]
    synthetic: bool = False
    approved: Literal[True]
    tenant_id: Identifier
    region: Literal["seoul", "daejeon"]
    version: Version
    stations: Stations
    average: Ref
    mileage: Ref
    probe: Probe
    calendars: dict[Annotated[str, Field(pattern=r"^[1-9][0-9]{3}$")], Ref] = Field(
        default_factory=dict, max_length=4
    )
    forecast: Ref | None = None
    truck: Literal["RULE"] | Ref = "RULE"
    center_map: dict[Identifier, Identifier] = Field(default_factory=dict)


def _verified(
    read: Reader, path: str, expected: str, limit: int, *, version_id=None
) -> bytes:
    body = read(path, limit, version_id=version_id) if version_id else read(path, limit)
    if len(body) > limit or sha256(body).hexdigest() != expected:
        raise ValueError("배포 파일 크기 또는 SHA-256이 일치하지 않습니다.")
    return body


def split_stations(table, cutoff: datetime, center_map, supported):
    """승인 모델에 연결되는 고유 공개 번호만 서비스 ID와 주변 대여소에 반영한다."""
    stations, locations = {}, {}
    unsupported = set()
    latest = None
    for service, item in table.rows.items():
        row = item.fields
        lat, lon = float(row["latitude"]), float(row["longitude"])
        changed = item.changed_at
        if (
            not -90 <= lat <= 90
            or not -180 <= lon <= 180
            or datetime.fromisoformat(row["changedAt"]).tzinfo is None
            or changed >= cutoff
            or changed.astimezone(cutoff.tzinfo).date() > table.day
        ):
            raise ValueError("대여소 기준판의 좌표·변경 시각을 확인하세요.")
        source = table.number(service, item.center, cutoff)
        if source is None or not item.center.strip():
            continue
        if source not in supported:
            unsupported.add(service)
            continue
        stations[service] = StationRef(
            source, center_map.get(item.center, item.center), int(row["capacity"])
        )
        locations[source] = (lat, lon)
        latest = max(latest, changed) if latest else changed
    if not stations:
        raise ValueError("모델에 연결할 수 있는 대여소가 없습니다.")
    limit = (
        ReturnLimit.UNLIMITED if REGIONS[table.tenant] == "seoul" else ReturnLimit.RACKS
    )
    network = OfferNetwork(return_options(locations, 300), limit)
    return stations, network, latest, frozenset(unsupported)


def _stations(read: Reader, release: Release, cutoff: datetime, supported):
    path = f"stations/{release.tenant_id}/{release.stations.day}.csv"
    data = _verified(
        read,
        path,
        release.stations.sha256,
        8 * MIB,
        version_id=release.stations.version_id,
    )
    if release.format == "split-v2":
        from ai_backend.inference.stations import parse_table

        table = parse_table(release.tenant_id, release.stations.day, data)
        return split_stations(table, cutoff, release.center_map, supported)
    table = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if not table.fieldnames or len(set(table.fieldnames)) != len(table.fieldnames):
        raise ValueError("대여소 기준판 열을 확인하세요.")
    stations, locations = {}, {}
    latest_change = None
    for row in table:
        service, source = (
            row["stationId"],
            row["stationNo"] if "stationNo" in row else row["sourceStationId"],
        )
        lat, lon = float(row["latitude"]), float(row["longitude"])
        changed = datetime.fromisoformat(row["changedAt"])
        if (
            row.get("tenantId", release.tenant_id) != release.tenant_id
            or service in stations
            or source in locations
            or not -90 <= lat <= 90
            or not -180 <= lon <= 180
            or changed.tzinfo is None
            or changed >= cutoff
            or changed.astimezone(release.probe.at.tzinfo).date() > release.stations.day
        ):
            raise ValueError("대여소 기준판의 소속·번호·좌표·시각을 확인하세요.")
        stations[service] = StationRef(
            source,
            release.center_map.get(row["centerId"], row["centerId"]),
            int(row["capacity"]),
        )
        if latest_change is None or changed > latest_change:
            latest_change = changed
        locations[source] = (lat, lon)
    limit = ReturnLimit.UNLIMITED if release.region == "seoul" else ReturnLimit.RACKS
    network = OfferNetwork(return_options(locations, 300), limit)
    return stations, network, latest_change, frozenset()


def probe_offer(model, region, ref, at):
    row = MileageStation(
        ref.source_id, ref.center_id, True, 1, ref.capacity, (Usage(0, 0),) * 3, ()
    )
    view = MileageView(region, at, at - LEAD, (row,))
    if model.width == HISTORY_WIDTH:
        from ai_backend.rebalancing.contracts.independent import HistoricalMileageView

        # 저장본 검산용 단일 지점에는 과거 평균을 주지 않는다. 실요청은 월별 표를 읽는다.
        view = HistoricalMileageView(
            view.region, view.at, view.cutoff, view.stations, ()
        )
    return model.offers(view)[ref.source_id].value


def verify_offer(model, release: Release, stations):
    probe = release.probe
    if probe_offer(
        model, release.region, stations[probe.station_id], probe.at
    ) != probe.expected:
        raise ValueError("배포 전 로컬 추론 결과와 다릅니다.")


def _calendar(read: Reader, release: Release) -> frozenset[date]:
    """운영 연도별 특일 API 원본을 확인한다. 부분 응답은 평일 판정에 쓸 수 없다."""
    days = set()
    for year, ref in release.calendars.items():
        path = f"models/{release.region}/calendar/{ref.version}/{year}.json"
        response = json.loads(_verified(read, path, ref.sha256, MIB))["response"]
        body = response["body"]
        rows = body["items"]["item"]
        if isinstance(rows, dict):
            rows = [rows]
        # 같은 날짜에 여러 기념일이 있어 중복 제거 전의 건수를 사용한다.
        size = str(body.get("numOfRows"))
        if (
            response["header"]["resultCode"] != "00"
            or not isinstance(rows, list)
            or str(body.get("pageNo")) != "1"
            or str(body.get("totalCount")) != str(len(rows))
            or not size.isdecimal()
            or int(size) < len(rows)
        ):
            raise ValueError(f"{year}년 공휴일 응답이 불완전합니다.")
        annual = set()
        for row in rows:
            raw = str(row["locdate"])
            if not re.fullmatch(year + r"[0-9]{4}", raw) or row["isHoliday"] not in (
                "Y",
                "N",
            ):
                raise ValueError(f"{year}년 공휴일 항목이 올바르지 않습니다.")
            day = date.fromisoformat(raw)
            if row["isHoliday"] == "Y":
                annual.add(day)
        if not annual:
            raise ValueError(f"{year}년 공휴일이 비어 있습니다.")
        days.update(annual)
    return frozenset(days)


def _restore_deployed_policy(read, root, manifest, model):
    """학습 통계와 정책 가중치만 CPU에 복원한다. 잘못된 자료형의 암묵적 변환을 막는다."""
    raw = _verified(read, root + "/policy.pt", manifest["sha256"]["policy.pt"], 8 * MIB)
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if (
        not isinstance(state, dict)
        or state.keys() != expected.keys()
        or any(
            not isinstance(value, torch.Tensor)
            or value.dtype != expected[key].dtype
            or value.shape != expected[key].shape
            or value.layout != torch.strided
            or value.device.type != "cpu"
            for key, value in state.items()
        )
    ):
        raise ValueError("PPO 가중치의 이름·자료형·크기가 정책 구조와 다릅니다.")
    _restore_policy(model, manifest, state)
    model.eval().requires_grad_(False)


def _mileage(read: Reader, release: Release):
    ref = release.mileage
    root = f"models/{release.region}/policy/mileage/{ref.version}"
    manifest = json.loads(
        _verified(read, root + "/manifest.json", ref.sha256, 16 * MIB)
    )
    split = release.format == "split-v2"
    check_checkpoint(manifest, release.region, "main")
    spec = manifest["spec"]
    policy = spec["policy"]
    width = len(policy["columns"])
    if policy["policy"] != "E0-A" or (width == HISTORY_WIDTH and not split):
        raise ValueError("서울 과거 평균 관측은 분리 API에서만 지원합니다.")
    layout = SlotLayout(tuple(policy["station_ids"]), tuple(policy["center_ids"]))
    if (
        manifest.get("local_only") is not False
        or type(manifest["steps"]) is not int
        or manifest["steps"] <= 0
        or policy_spec(layout, ActionSpace.MILEAGE, width) != policy
    ):
        raise ValueError("E0-A 본 실험과 대여소·관측·행동 판본이 다릅니다.")
    with torch.device("cpu"):
        model = MileageModel(
            layout,
            [date.fromisoformat(day) for day in spec["holidays"]],
            state_width=width,
        )
    _restore_deployed_policy(read, root, manifest, model)
    return model


class _Average:
    """같은 지자체의 전월까지로 만든 ISO 요일·10분 칸 평균을 하루씩 인덱싱한다."""

    def __init__(self, raw, release: Release, sources):
        table = pq.read_table(io.BytesIO(raw))
        metadata = table.schema.metadata or {}
        self.month = metadata[b"month"].decode()
        if (
            metadata[b"region"].decode() != release.region
            or not re.fullmatch("[0-9]{4}-(0[1-9]|1[0-2])", self.month)
            or date.fromisoformat(metadata[b"history_through"].decode())
            >= date.fromisoformat(self.month + "-01")
        ):
            raise ValueError("월별 과거 평균 산출 근거가 다릅니다.")
        # 서울 전역 280만 행을 파이썬 객체와 중복 검사 set에 동시에 보관하지 않는다.
        self.sources = sorted(sources)
        mapped = pc.index_in(table["sourceStationId"], value_set=pa.array(self.sources))
        if not table.num_rows or mapped.null_count:
            raise ValueError("미등록 지점이 있거나 월별 평균이 비었습니다.")
        day, slot = (table[key].to_numpy() for key in ("isoWeekday", "slot"))
        if (
            day.dtype.kind not in "iu"
            or slot.dtype.kind not in "iu"
            or day.min() < 1
            or day.max() > 7
            or slot.min() < 0
            or slot.max() >= 144
        ):
            raise ValueError("요일과 시간 칸을 확인하세요.")
        positions = (
            mapped.to_numpy() * 1008
            + (day.astype(np.int32) - 1) * 144
            + slot.astype(np.int32)
        )
        if np.bincount(positions).max() > 1:
            raise ValueError("지역·요일·시간별 평균 행이 중복됐습니다.")
        self.values = np.full((len(sources) * 1008, 2), np.nan)
        for col, name in enumerate(("rentals", "returns")):
            values = table[name].to_numpy()
            if not np.isfinite(values).all() or values.min() < 0:
                raise ValueError("대여·반납 평균을 확인하세요.")
            self.values[positions, col] = values
        self.values = self.values.reshape(len(sources), 1008, 2)
        self.today = None

    def coverage_at(self, at, *, full_plan: bool) -> set[str]:
        """실제 예측기와 같은 시작 칸부터 연속된 대여·반납 자료가 있는 원본 번호."""
        if at.strftime("%Y-%m") != self.month or (at - LEAD).month != at.month:
            return set()
        start = at.weekday() * 144 + at.hour * 6 + at.minute // 10
        slots = np.arange(start, start + (12 if full_plan else 6)) % 1008
        complete = np.isfinite(self.values[:, slots, :]).all(axis=(1, 2))
        return {self.sources[i] for i in np.flatnonzero(complete)}

    def ready_at(self, at):
        return bool(self.coverage_at(at, full_plan=at.hour % 2 == 0 and at.minute == 0))

    def _daily(self, day):
        start = day.weekday() * 144
        for key, series in zip(self.sources, self.values, strict=True):
            for index in range(start, start + 144 + 11):
                rental, returned = series[index % 1008]
                if not np.isnan(rental):
                    yield (
                        key,
                        (index // 144) % 7 + 1,
                        index % 144,
                        Demand(float(rental), float(returned)),
                    )

    def predict(self, snapshot, *, full_plan):
        day = snapshot.at.date()
        if day.strftime("%Y-%m") != self.month:
            return {}
        predictor = self.today
        if predictor is None or predictor.day != day:
            predictor = HistoricalAveragePredictor(day, self._daily(day))
            self.today = predictor
        return predictor.predict(snapshot, full_plan=full_plan)


class _Forecast:
    """회차별로 입력을 확인하고 선택한 모델에 대여소 배치를 전달한다."""

    predictor: BatchPredictor

    def __init__(self, read: Reader, release: Release, sources):
        ref = release.forecast
        root = f"models/{release.region}/forecast/{ref.version}"
        manifest = json.loads(
            _verified(read, root + "/manifest.json", ref.sha256, 16 * MIB)
        )
        columns = manifest["feature_columns"]
        live = manifest["format"] == LIVE_FORMAT
        if (
            manifest["region"] != release.region
            or manifest["format"]
            not in ("lightgbm-encoded-120m-v1", "lightgbm-live-120m-v2", LIVE_FORMAT)
            or (live and release.format != "split-v2")
            or (not live and manifest["run_id"] != ref.version)
            or not columns
            or len(columns) != len(set(columns))
            or manifest["local_only"] is not False
        ):
            raise ValueError("120분 모델 C의 지역·형식·공유 범위를 확인하세요.")
        files = manifest["sha256"]

        def checked(filename, limit):
            return _verified(read, root + "/" + filename, files[filename], limit)

        if live:
            if read(root + "/COMPLETE", 64) != ref.sha256.encode("ascii"):
                raise ValueError("승인한 모델 C 명세와 완료 표시가 다릅니다.")
            component = restore_component(
                read,
                root + "/",
                release.region,
                "forecast",
                Reference(version=ref.version, sha256=ref.sha256),
                manifest,
                split=True,
            )
        else:
            self.predictor = EncodedLightGBM(checked, columns)
        raw = checked("features.parquet", 256 * MIB)
        table = pq.read_table(io.BytesIO(raw))
        metadata = table.schema.metadata or {}
        if not live and (
            metadata.get(b"region") != release.region.encode()
            or metadata.get(b"run_id") != ref.version.encode()
        ):
            raise ValueError("인코딩 피처의 지역과 모델 판본이 다릅니다.")
        self.rows = row_index(table, sources)
        self.dynamic = None
        if live or manifest["format"] == "lightgbm-live-120m-v2":
            from ai_backend.inference.split_features import LiveColumns

            self.dynamic = LiveColumns(
                release.region, columns, manifest.get("neighbors", {}), table
            )
        if live:
            self.predictor = LiveModel(component, table, self.dynamic)
            # 정적 열은 Arrow로 공유하고, 동적 열을 채울 요청별 사본만 할당한다.
            self.data = np.broadcast_to(np.nan, (table.num_rows, len(columns)))
            return
        self.data = np.column_stack(
            [
                np.full(table.num_rows, np.nan)
                if self.dynamic and col in self.dynamic.selected
                else table[col].to_numpy()
                for col in columns
            ]
        ).astype(np.float64, copy=False)
        if np.isinf(self.data).any():
            raise ValueError("무한대 피처를 사용할 수 없습니다.")

    def coverage_at(self, at) -> set[str]:
        return set(self.rows.get(at, ()))

    def ready_at(self, at):
        return at in self.rows

    def predict(self, snapshot, *, full_plan):
        items = self.rows.get(snapshot.at, {})
        keys = [
            s.station_no
            for s in snapshot.stations
            if s.operating
            and s.inventory is not None
            and s.station_no in items
            and (self.dynamic is None or self.dynamic.matches(s, items[s.station_no]))
        ]
        if not keys:
            return {}
        # 정적 인코딩 행은 공유하되 요청마다 별도 사본에 이번 회차 실적을 쓴다.
        indices = [items[key] for key in keys]
        data = self.data[indices]
        if self.dynamic:
            self.dynamic.fill(snapshot, keys, items, data)
        values = self.predictor.predict(data, indices)
        if values.shape != (len(keys), len(TARGETS)):
            raise ValueError("모델 C의 대여·반납 출력 크기가 다릅니다.")
        output = {}
        for key, row in zip(keys, values, strict=True):
            nums = list(map(float, row))
            output[key] = StationForecast(
                Demand(*nums[:2]),
                Demand(*nums[2:4]),
                Demand(*nums[4:]) if full_plan else None,
            )
        return output


def _truck_policy(read, release):
    if release.truck == "RULE":
        return None
    from ai_backend.inference.split_truck import (
        LoadedTruckPolicy,
        check_deployment_campaign,
        truck_model,
        truck_spec,
    )

    ref = release.truck
    root = f"models/{release.region}/policy/truck/{ref.version}"
    manifest = json.loads(
        _verified(read, root + "/manifest.json", ref.sha256, 16 * MIB)
    )
    check_checkpoint(manifest, release.region, "main")
    policy = manifest["spec"]["policy"]
    layout = SlotLayout(tuple(policy["station_ids"]), tuple(policy["center_ids"]))
    if (
        policy != truck_spec(layout)
        # 운영 배차는 과거 평균 전용이다. 모델 C 회고 실험을 묵시적으로 전환하지 않는다.
        or manifest["spec"]["predictor_version"].startswith("model-c:")
        or manifest.get("local_only") is not False
        or type(manifest["steps"]) is not int
        or manifest["steps"] <= 0
        or not any(sum(r["actions"]) > r["forced_actions"] for r in manifest["updates"])
    ):
        raise ValueError("트럭 정책 판본·학습 이력·게시 조건을 확인하세요.")
    check_deployment_campaign(manifest["spec"])
    with torch.device("cpu"):
        model = truck_model(layout, _calendar(read, release))
    _restore_deployed_policy(read, root, manifest, model)
    interventions = model.interventions
    if release.region == "seoul":
        from ai_backend.inference.split_truck import scheduled_truck

        interventions = scheduled_truck(interventions, manifest["spec"])
    return LoadedTruckPolicy(layout, interventions)


def load_release(read: Reader, tenant: str, release: Release, *, slot: datetime):
    versions = {
        "MODEL_C": release.forecast.version if release.forecast else None,
        "E0-A": release.mileage.version,
        "T": release.truck.version if release.truck != "RULE" else None,
        "RULE": "fieldops-v1",
        "C": "forecast-five-level-v4",
    }
    if release.format == "split-v2" and any(
        v and len(v) > 40 for v in [release.version, *versions.values()]
    ):
        raise ValueError("분리 API 판본은 40자 이하여야 합니다.")
    if release.format != "split-v2" and (release.truck != "RULE" or release.center_map):
        raise ValueError("분리 계약 전용 설정입니다.")
    if len(set(release.center_map.values())) != len(release.center_map):
        raise ValueError("센터 대응은 일대일이어야 합니다.")
    if release.tenant_id != tenant or release.region != REGIONS[tenant]:
        raise ValueError("지자체와 추론 묶음이 다릅니다.")
    if release.stations.day > (slot - LEAD).date():
        raise ValueError("미래 대여소 기준판입니다.")
    mileage = _mileage(read, release)
    # 일별 매핑에서 빠진 지점의 과거 평균·예측 행도 승인된 모델 범위 안에서 검증한다.
    sources = set(mileage.layout.station_ids)
    stations, network, latest_change, unsupported = _stations(
        read, release, slot - LEAD, sources
    )
    if release.format != "split-v2":
        if not {s.source_id for s in stations.values()} <= sources or not {
            s.center_id for s in stations.values()
        } <= set(mileage.layout.center_ids):
            raise ValueError("E0-A 본 실험과 대여소·센터가 다릅니다.")
        sources = {ref.source_id for ref in stations.values()}
    # 승인 기준판의 시험 지점을 임의로 바꾸거나 검산을 생략하지 않는다.
    if release.probe.station_id not in stations:
        raise ValueError("승인 기준판의 검산 대여소를 매핑할 수 없습니다.")
    verify_offer(mileage, release, stations)
    # 검산은 학습 달력으로 재현하고 실제 요청에는 운영 달력을 적용한다.
    mileage.holidays = _calendar(read, release)
    average = _Average(
        _verified(
            read,
            f"models/{release.region}/forecast/{release.average.version}/average.parquet",
            release.average.sha256,
            128 * MIB,
        ),
        release,
        sources,
    )
    return IndependentRuntime(
        region=release.region,
        version=release.version,
        versions=versions,
        stations=stations,
        unsupported_station_ids=unsupported,
        station_day=release.stations.day,
        stations_changed_at=latest_change,
        mileage=mileage,
        center_map=release.center_map,
        truck=_truck_policy(read, release),
        calendar_years=frozenset(map(int, release.calendars)),
        offer_network=network,
        average=average,
        forecast=_Forecast(read, release, sources) if release.forecast else None,
    )
