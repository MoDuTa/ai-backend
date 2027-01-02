"""검증용 로컬 하루 기록. 재생에는 원본 Drive와 추론 라이브러리가 필요 없다."""

import gzip
import json
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from hashlib import file_digest, sha256

from ai_backend.features.publish_directory import publish_directory

from ..engine import EventKind, Outcome
from ..engine.citizens import PROFILES
from ..regions import SEOUL, get_region
from ..version import ENVIRONMENT_VERSION, execution_version
from .replay_metrics import ReplayMetrics

FILES = ("timeline.jsonl.gz", "report.json")


def root(region=SEOUL):
    return get_region(region).directory("replays")


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encode(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def publish(stage, manifest, report):
    (stage / "report.json").write_text(encode(report), encoding="utf-8")
    manifest["files"] = {name: checksum(stage / name) for name in FILES}
    raw = encode(manifest).encode()
    (stage / "manifest.json").write_bytes(raw)
    (stage / "COMPLETE").write_text(sha256(raw).hexdigest(), encoding="ascii")
    publish_directory(stage, root(manifest.get("region", SEOUL)) / manifest["id"])


def _event_version(current, recorded):
    """구판의 이미 끝난 사건만 확인한다. 체크포인트의 실행 계약은 완화하지 않는다."""
    if current.get("calendar") or not isinstance(recorded, dict):
        return current
    environment = recorded.get("environment_version")
    if (
        current.get("region") == "seoul"
        and current["policy"] in ("E0-A", "T")
        and environment == "seoul-independent-i02-v1"
    ):
        return {**current, "environment_version": environment}
    if (
        current.get("region") == "seoul"
        and current["policy"] in ("E0-A", "T")
        and environment == "independent-city-v1"
    ):
        # 이미 기록된 서울 단축 계획은 재생만 허용한다.
        prior = {**current, "environment_version": environment}
        if current["policy"] == "T":
            prior.update(
                observation_schema_version="truck-57-v1",
                mask_version="truck-dispatch-v2",
            )
        return prior
    if (
        current["policy"] in ("E", "F")
        and recorded.get("policy_version") == "shared-mlp-v2"
    ):
        # 구 가치망으로 끝낸 사건은 재생만 허용한다.
        current = {**current, "policy_version": "shared-mlp-v2"}
    if environment in ("city-day-v10", "city-day-v11"):
        # 서울 250% 또는 대전 100% 긴급 수거 기준의 결과는 화면에서만 복원한다.
        current = {**current, "environment_version": environment}
    if (
        environment in ("city-day-v10", "city-day-v11", ENVIRONMENT_VERSION)
        and current.get("purpose") == "main"
        and current["policy"] in ("E", "F")
        and recorded.get("observation_schema_version") == "station-center-56-v4"
    ):
        # 개편 16에서 저장한 본 실험 사건도 그대로 재생한다. 학습·추론에는 사용하지 않는다.
        return {
            **current,
            "observation_schema_version": "station-center-56-v4",
            "normalization_version": "training-log-valid-v4",
        }
    if environment in (
        "city-day-v5",
        "city-day-v6",
        "city-day-v7",
        "city-day-v8",
        "city-day-v9",
    ):
        # 42열로 계산한 완료 사건만 허용한다. 56열 체크포인트로 복구하지 않는다.
        previous = {**current, "environment_version": environment}
        if current["policy"] in ("E", "F"):
            previous.update(
                observation_schema_version="station-center-v3",
                normalization_version="training-calibration-v3",
                mask_version="active-target-v3",
            )
        if environment != "city-day-v9":
            previous["reward_version"] = (
                "city-interval-v3"
                if environment == "city-day-v8"
                else "city-interval-v2"
            )
        return previous
    if environment not in ("city-day-v1", "city-day-v2", "city-day-v3", "city-day-v4"):
        return current
    legacy = {
        **current,
        "environment_version": environment,
        "reward_version": "city-interval-v1",
    }
    kind = current["policy"]
    if kind in ("E", "F"):
        legacy.update(
            observation_schema_version="station-center-v2",
            normalization_version="training-calibration-v2",
            mask_version="active-target-budget-v2",
        )
    if environment in ("city-day-v3", "city-day-v4"):
        if kind == "rule":
            legacy["policy_version"] = "forecast-five-level-v3"
        return legacy
    if kind == "rule":
        legacy["policy_version"] = (
            "baseline-v1" if environment == "city-day-v1" else "forecast-safety-v2"
        )
    elif kind in ("E", "F"):
        offers = ["none", "rental_100", "return_100"]
        trucks = [None] if kind == "E" else [0, 50, 100]
        table = [[m, t] for m in offers for t in trucks]
        legacy.update(
            policy_version="shared-mlp-v1",
            action_schema_version="mileage-100-v1",
            mask_version="active-target-budget-v1",
            mileage_amount_options=offers,
            truck_intervention_options=trucks,
            action_table_sha256=sha256(encode(table).encode()).hexdigest(),
        )
        if (
            environment == "city-day-v1"
            and recorded.get("observation_schema_version") == "station-center-v1"
        ):
            legacy.update(
                observation_schema_version="station-center-v1",
                normalization_version="training-calibration-v1",
            )
    return legacy


def _stored_manifest(key, region):
    """저장 당시의 명세와 지역을 검사한다. 현행 정책으로 실행 가능한지는 따로 본다."""
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("저장된 실행 ID를 선택하세요.")
    folder = root(region) / key
    for name in (*FILES, "manifest.json", "COMPLETE"):
        path = folder / name
        if path.resolve() != path or not path.is_file():
            raise ValueError("재생 파일이 없거나 외부 경로입니다.")
    raw = (folder / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != (folder / "COMPLETE").read_text(encoding="ascii"):
        raise ValueError("재생 설정의 체크섬이 다릅니다.")
    meta = json.loads(raw)
    get_region(region).check(meta)
    if (
        type(meta.get("schema")) is not int
        or meta["schema"] not in (1, 2)
        or meta["local_only"] is not True
        or meta["id"] != key
        or set(meta["files"]) != set(FILES)
        or (
            meta.get("phase") == "demo"
            and (meta["schema"] != 2 or meta.get("purpose") != "development")
        )
    ):
        raise ValueError("재생 형식 또는 실행 ID가 다릅니다.")
    day = meta.get("day")
    if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
        raise ValueError("재생 날짜를 확인하세요.")
    # v1은 이미 계산된 사건과 승인액만 읽는다. 행동 ID를 현행 정책으로 다시 해석하지 않는다.
    if meta["schema"] == 1:
        if (
            "execution" in meta
            or "purpose" in meta
            or "execution" in meta.get("policy", {})
        ):
            raise ValueError("구판과 현재 재생 명세가 섞였습니다.")
        return meta
    stored = meta.get("execution")
    if (
        meta.get("region") != region
        or not isinstance(stored, dict)
        or stored.get("region") != region
        or stored.get("purpose") != meta.get("purpose")
        or stored.get("policy") != meta["policy"]["kind"]
        or (
            stored["policy"] in ("E", "F", "E0-A", "T")
            and meta["policy"].get("execution") != stored
        )
    ):
        raise ValueError("재생 명세의 지역 또는 실행 판본이 일치하지 않습니다.")
    return meta


def read_replay_day(key, region=SEOUL):
    """사용일 제외에는 현재 행동표나 정책 가중치가 필요하지 않다."""
    return _stored_manifest(key, region)["day"]


def read_manifest(key, region=SEOUL):
    meta = _stored_manifest(key, region)
    if meta["schema"] == 1:
        return meta
    forecast = meta["forecast"]
    kind = meta["policy"]["kind"]
    if meta.get("calendar"):
        from ..date_split import registered_identity

        split = registered_identity(region, meta.get("split"))
        if meta.get("protocol") == "tashu-comparison-v1":
            scenario = meta["scenario"]
            expected_kind = {
                "B": "none",
                "C": "rule",
                "E0-A": "E0-A",
                "T": "T",
                "T0": "T",
                "T+E0-A": "T",
            }.get(scenario)
            if (
                not expected_kind
                or kind != expected_kind
                or meta["policy"].get("execution") != meta["execution"]
                or scenario in ("T0", "T", "T+E0-A")
                and meta["policy"].get("mileage", {}).get("policy")
                != {"T0": "B", "T": "C", "T+E0-A": "E0-A"}[scenario]
            ):
                raise ValueError("재생 정책과 지급 상대가 다릅니다.")
        if date.fromisoformat(meta["day"]) not in split.comparison_days():
            raise ValueError("재생 날짜와 등록된 검증 주간이 다릅니다.")
    expected = execution_version(
        region,
        meta.get("purpose"),
        f"model-c:{forecast['model']}" if "model" in forecast else forecast["version"],
        kind,
        split=meta.get("split") if meta.get("calendar") else None,
        truck_comparison=bool(
            meta.get("truck_model") and meta.get("independent_batch")
        ),
        history=kind == "E0-A"
        and (meta.get("execution") or {}).get("observation_schema_version")
        == "seoul-mileage-28-v1",
    )
    if meta.get("calendar") != expected.get("calendar"):
        raise ValueError("재생 달력의 판본이 다릅니다.")
    expected = _event_version(expected, meta.get("execution"))
    if meta["execution"] != expected:
        raise ValueError("확인되지 않은 재생 판본입니다.")
    if (
        "dispatch" in meta
        and "preset" in meta["dispatch"]
        and meta.get("independent_batch")
    ):
        # #131은 프리셋과 실제 탐색 조건만 저장하고 정기 배차 간격은 10분으로 기록했다.
        from ..fieldops.routing_settings import DispatchSettings

        routes = meta["signature"]["routes"]
        choice = DispatchSettings.from_training_days({meta["day"]: meta["signature"]})
        if meta["dispatch"] != {
            "preset": choice.routing_preset,
            "cadence": choice.cadence.value,
            "routing": routes["routing"],
        }:
            raise ValueError("이전 지도 기록의 배차 조건이 다릅니다.")
    elif "dispatch" in meta:
        from ..fieldops.dispatch_checkpoint import verify_dispatch

        choice = verify_dispatch(meta["dispatch"], {meta["day"]: meta["signature"]})
        if choice is None or meta["ortools"] != meta["dispatch"]["ortools_version"]:
            raise ValueError("지도 기록의 배차 조건이 실행 설정과 다릅니다.")
        midpoint = meta["minutes"] == 5 and not meta.get("independent_batch")
        if choice.cadence.minutes != (10 if midpoint else meta["minutes"]):
            raise ValueError("지도 기록의 배차 주기가 실행 설정과 다릅니다.")
    return meta


def read_report(key, region=SEOUL):
    """지도 전체를 풀지 않고 검증 당시의 집계만 읽는다."""
    meta = read_manifest(key, region)
    raw = (root(region) / key / "report.json").read_bytes()
    if sha256(raw).hexdigest() != meta["files"]["report.json"]:
        raise ValueError("진단 보고서의 체크섬이 다릅니다.")
    return meta, json.loads(raw)


def read_diagnostics(key, region=SEOUL):
    _, report = read_report(key, region)
    return report.get("policy_diagnostics"), report["mileage"]["budget"]


def _response_label(meta):
    if meta.get("protocol") == "tashu-comparison-v1":
        from ..resource_scenario import response_label

        return response_label(
            meta["region"], meta["resources"]["behavior"], operating=True
        )
    intercept = meta["intercept"]
    if "citizen_response" in meta["signature"] and intercept in PROFILES:
        return PROFILES[intercept][0]
    return str(intercept)


def _return_label(meta):
    limit = meta["signature"].get("return_limit", "100%")
    return "반납 상한 없음" if limit == "unlimited" else f"반납 상한 {limit}"


def _purpose_label(meta):
    if meta["schema"] == 1:
        return "구판 사건 재생 전용"
    label = "본 실험" if meta["purpose"] == "main" else "개발"
    if meta.get("independent_batch"):
        if meta.get("protocol") == "tashu-comparison-v1":
            return f"{label} · {meta['condition']} · DJ {meta['dj']}대 · {meta['carry_mode']} · 일 한도 {'ON' if meta['daily_budget'] else 'OFF'}"
        if "resources" in meta:
            from ..resource_scenario import ResourceScenario

            return f"{label} · 자원 진단 · " + ResourceScenario.restore(
                meta["region"], meta["resources"]
            ).comparison_label(bool(meta.get("calendar")))
        return f"{label} · 독립형 {meta['condition']}"
    if meta["execution"]["environment_version"] != ENVIRONMENT_VERSION:
        return f"{label} · 구판 사건 재생 전용"
    return label


def saved_options(region=SEOUL):
    folder = root(region)
    options = {}
    errors = 0
    if folder.exists():
        for entry in folder.iterdir():
            if entry.name.startswith("."):
                continue
            try:
                meta = read_manifest(entry.name, region)
                routing = ""
                if config := meta.get("dispatch"):
                    routing = f" · {config.get('routing_preset', config.get('preset')) or '직접 설정'} · {config['cadence']}"
                options[entry.name] = (
                    f"{_purpose_label(meta)} · {meta['created']} · {meta['scenario']}{routing} · {meta['day']} · {_return_label(meta)} · 시드 {meta['seed']} · {entry.name[:8]}"
                )
            except (ValueError, OSError, TypeError, KeyError):
                errors += 1
    return dict(sorted(options.items(), key=lambda p: p[1], reverse=True)), errors


class Recorder:
    """10분 결과를 즉시 압축한다. 사람별 지급 원장과 대형 상태 객체는 보존하지 않는다."""

    def __init__(self, stream, data, fleet):
        self.stream = stream
        self.fleet = fleet
        self.cursor = 0
        self.start = data.initial.at
        self.rides = {t.trip_id: t for t in data.trips}
        self.stock = {s.station_no: s.inventory for s in data.initial.stations}
        self.write(
            {
                "stations": [
                    {
                        "id": s.station_no,
                        "location": data.locations.get(s.station_no),
                        "capacity": s.capacity,
                        "inventory": s.inventory,
                        "operating": s.operating,
                        "center": s.center_id,
                        "district": data.districts.get(s.station_no),
                    }
                    for s in data.initial.stations
                ],
                "carry": [
                    [
                        self.seconds(t.start),
                        self.seconds(t.end),
                        t.origin,
                        t.destination,
                    ]
                    for t in data.carry_in
                ],
                "trucks": self.positions(),
            }
        )

    def seconds(self, at):
        return (at - self.start).total_seconds()

    def positions(self):
        if not self.fleet:
            return {}
        return {k: t.position for k, t in self.fleet.trucks.items()}

    def write(self, row):
        self.stream.write(encode(row) + "\n")

    def __call__(self, step, *, policy_decisions=None):
        events = []
        rides = []
        for e in step.events:
            if self.stock[e.station_no] != e.before:
                raise RuntimeError("사건 직전 재고가 이전 기록과 다릅니다.")
            self.stock[e.station_no] = e.after
            events.append(
                {
                    "at": self.seconds(e.at),
                    "kind": e.kind.name,
                    "id": e.event_id,
                    "station": e.station_no,
                    "before": e.before,
                    "after": e.after,
                    "outcome": e.outcome,
                    "retry": e.retry,
                    "diverted": e.diverted,
                    "post_walk_m": e.post_walk_m,
                }
            )
            if e.kind is EventKind.RENTAL and e.outcome is Outcome.APPLIED:
                # 대여소 변경 후에도 주행 시간은 동일하다. 반납 우회는 별도 구간이다.
                trip = self.rides[e.event_id]
                rides.append(
                    [
                        self.seconds(e.at),
                        self.seconds(e.at + (trip.end - trip.start)),
                        e.station_no,
                        trip.destination,
                    ]
                )
        if any(s.inventory != self.stock[s.station_no] for s in step.snapshot.stations):
            raise RuntimeError("사건으로 복원한 재고가 시뮬레이션과 다릅니다.")
        vehicles = []
        if self.fleet:
            for v in self.fleet.events[self.cursor :]:
                vehicles.append(
                    {
                        "at": self.seconds(v.at),
                        "truck": v.truck_id,
                        "visit_id": v.visit_id,
                        "revision": v.revision,
                        "sequence": v.sequence,
                        "operation": v.operation,
                        "completed_quantity": int(
                            v.kind == Outcome.APPLIED and v.operation is not None
                        ),
                        "kind": v.kind,
                        "station": v.station_no,
                        "position": v.position,
                        "meters": v.meters,
                        "normal": v.normal,
                        "damaged": v.damaged,
                    }
                )
            self.cursor = len(self.fleet.events)
        self.write(
            {
                "until": self.seconds(step.snapshot.at),
                "distance_m": round(step.reward.seoul.distance_km * 1000),
                "events": events,
                "rides": rides,
                "vehicles": vehicles,
                "truck_decisions": [check.record() for check in step.dispatch_checks],
                **(
                    {"policy_decisions": policy_decisions}
                    if policy_decisions is not None
                    else {}
                ),
                "trucks": self.positions(),
                "payments": [
                    {
                        "at": self.seconds(p.at),
                        "id": p.trip_id,
                        "kind": p.kind.name,
                        "station": p.station_no,
                        "requested": p.requested,
                        "potential": p.potential,
                        "transaction_at": p.transaction_at.isoformat(),
                        "returned_at": p.returned_at.isoformat(),
                        "route": p.route,
                        "approved": p.approved,
                        "reason": p.reason,
                    }
                    for p in step.payments
                ],
                "opportunities": [
                    {
                        "id": o.trip_id,
                        "kind": o.kind.name,
                        "awareness_draw": o.awareness_draw,
                        "aware": o.aware,
                        "candidate": o.candidate,
                        "carry_in": o.carry_in,
                    }
                    for o in step.opportunities
                ],
                "choices": [
                    {
                        "at": self.seconds(c.at),
                        "id": c.trip_id,
                        "kind": c.kind.name,
                        "origin": c.original,
                        "destination": c.alternative.station_no,
                        "seconds": c.alternative.delay.total_seconds(),
                        "meters": c.alternative.meters,
                        "original_nominal": c.original_nominal,
                        "offered_nominal": c.offered_nominal,
                        "original_points": c.original_points,
                        "incremental_points": c.incremental_points,
                        "acceptance_draw": c.draw,
                        "accepted": c.accepted,
                        "retry": c.retry,
                        "probability": c.probability,
                        "offered": c.offered_points,
                    }
                    for c in step.choices
                ],
            }
        )


def replay(key, region=SEOUL):
    """검증된 파일에서만 Leaflet용 시간순 배열을 구성한다. 이동과 실제 성공 건수는 분리한다."""
    return read_replay(key, region, operations=region == SEOUL)[-1]


def read_replay(key, region=SEOUL, *, operations=False, comparison=False):
    """비교 화면에서도 같은 사본의 설정·지표·지점과 지도 자료를 함께 읽는다."""
    meta = read_manifest(key, region)
    label = get_region(region).label
    folder = root(region) / key
    for name in FILES:
        if checksum(folder / name) != meta["files"][name]:
            raise ValueError(f"저장 후 재생 파일이 변경됐습니다. {name}")
    report = json.loads((folder / "report.json").read_bytes())
    with gzip.open(folder / "timeline.jsonl.gz", "rt", encoding="utf-8") as stream:
        head = json.loads(stream.readline())
        metrics = ReplayMetrics(head["stations"]) if comparison else None
        stations = []
        changes = []
        index = {}
        operating = []
        rental_failures = []
        for s in head["stations"]:
            if s["location"] is None:
                continue
            index[s["id"]] = len(stations)
            stations.append(
                [
                    s["id"],
                    s["district"] or label,
                    *s["location"],
                    s["inventory"],
                    s["capacity"],
                ]
            )
            changes.append([])
            if operations:
                operating.append(s.get("operating") is not False)
        trucks = defaultdict(list)
        trips = []
        points = 0

        def leg(start, end, a, b, kind="ride"):
            if a in index and b in index:
                trips.append([start, end, index[a], index[b], kind])

        for ride in head["carry"]:
            leg(*ride)
        for k, pos in head["trucks"].items():
            trucks[k].append([0, *pos])
        audit = None
        frames = []
        if meta.get("protocol") == "tashu-comparison-v1":
            from .independent_decisions import DecisionAudit

            start = datetime.fromisoformat(report["operating_day"]["start"])
            if start.hour != 1 or start.date() != date.fromisoformat(meta["day"]):
                raise ValueError("운영일 재생 시작 시각이 다릅니다.")
            if meta["scenario"] != "B":
                audit = DecisionAudit(meta["scenario"])
                station_ids = {s["id"] for s in head["stations"]}
        count = 0
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["until"] != count * 600:
                raise ValueError("재생 구간이 누락되었습니다.")
            if audit:
                item = row.get("policy_decisions")
                at = start + timedelta(minutes=10 * (count - 1))
                if (
                    not item
                    or item["at"] != at.isoformat()
                    or item["cutoff"] != (at - timedelta(minutes=2)).isoformat()
                ):
                    raise ValueError("정책 결정과 관측 마감이 다릅니다.")
                audit.replay(at, item["stations"], station_ids)
                frames.append(item)
            if metrics is not None:
                metrics.step(row)
            for e in row["events"]:
                station = index.get(e["station"])
                if station is None:
                    continue
                if e["outcome"] == Outcome.APPLIED:
                    changes[station].append([e["at"], e["after"], e["kind"]])
                elif (
                    operations
                    and e["kind"] == EventKind.RENTAL.name
                    and e.get("retry") is False
                    and e["outcome"] in (Outcome.EMPTY, Outcome.CLOSED)
                ):
                    rental_failures.append([e["at"], station])
            # The recorder appends each ride in applied-rental event order.
            rentals = (
                e
                for e in row["events"]
                if e["kind"] == EventKind.RENTAL.name
                and e["outcome"] == Outcome.APPLIED
            )
            for ride in row["rides"]:
                event = next(rentals, {})
                changed = (
                    operations
                    and event.get("at") == ride[0]
                    and event.get("station") == ride[2]
                    and (event.get("diverted") or event.get("retry"))
                )
                leg(*ride, kind="rerouted" if changed else "ride")
            for choice in row["choices"]:
                if choice["accepted"]:
                    leg(
                        choice["at"],
                        choice["at"] + choice["seconds"],
                        choice["origin"],
                        choice["destination"],
                        "detour" if choice["kind"] == "RETURN" else "walk",
                    )
            for v in row["vehicles"]:
                trucks[v["truck"]].append([v["at"], *v["position"]])
            for k, pos in row["trucks"].items():
                trucks[k].append([row["until"], *pos])
            points += sum(p["approved"] for p in row["payments"])
    if audit and audit.summary() != report["policy_decisions"]:
        raise ValueError("재생 시점별 판단과 정책 적용률이 다릅니다.")
    if count != 144 or points != report["mileage"]["approved_points"]:
        raise ValueError("재생 시간 또는 지급 합계가 일치하지 않습니다.")
    policy = meta["policy"]
    forecast = meta["forecast"]
    model = (
        f"모델 C · {forecast['algorithm']} ({forecast['model'][-8:]})"
        if "model" in forecast
        else f"과거 평균 {forecast['version']}"
    )
    policy_label = (
        f" · {policy['run_id']} ({policy['steps']}단계)" if "run_id" in policy else ""
    )
    policy_label += f" · {_purpose_label(meta)}"
    dispatch = f"{meta['minutes']}분 배차" if meta["minutes"] else "트럭 없음"
    if config := meta.get("dispatch"):
        if "preset" in config:
            from ..fieldops.routing_settings import DispatchCadence

            dispatch = f"{DispatchCadence(config['cadence']).minutes}분 배차"
        dispatch = f"{config.get('routing_preset', config.get('preset')) or '직접 설정'} · {config['cadence']} · {dispatch}"
        if config["cadence"] == "R5":
            dispatch += " + 10분마다 긴급 점검"
        if config.get("routing", {}).get("split_mode") == "fixed":
            dispatch += " · 고정 5대 분할"
    if meta["minutes"]:
        rounds = report.get("dispatch_rounds")
        if rounds is None:
            dispatch += " · 배차 회차 미기록"
        else:
            dispatch += (
                f" · 정기 배차 {rounds.get('scheduled', 0):,}회"
                f" · 긴급 후보 {rounds.get('emergency', 0):,}회"
            )
    budget = report["mileage"].get("budget")
    budget_label = f"승인 {points:,}/{meta['budget']:,}P"
    if budget and budget.get("period") == "monthly":
        budget_label = f"당일 승인 {points:,}P · 월 예산 {meta['budget']:,}P"
    if budget:
        budget_label += f" · 잔액 {budget['closing_remaining']:,}P"
        if budget["offer_unavailable_at"]:
            budget_label += (
                f" · 지급 가능액 부족 {budget['offer_unavailable_at'][11:19]}"
            )
    if extra := report.get("settlement"):
        late_points = extra["reward"]["approved_points"]
        if (
            extra["minutes"] != meta["signature"].get("settlement_minutes")
            or points + late_points != report["mileage"]["episode_approved_points"]
            or points + late_points != report["reward"]["seoul"]["approved_points"]
        ):
            raise ValueError("정산 시한 또는 지급 합계가 일치하지 않습니다.")
        end = "01시" if meta.get("calendar") else "자정"
        budget_label += f" · {end} 후 정산 {late_points:,}P"
    capacity = meta.get("assumptions") or _return_label(meta)
    if "return_capacity" in report:
        capacity += f" · 거치대 초과 반납 {report['return_capacity']['accepted_above_racks']:,}건"
    return (
        meta,
        report,
        head["stations"],
        {
            "region": region,
            "stations": stations,
            "trips": trips,
            "changes": changes,
            "trucks": trucks,
            "offers": [],
            **(
                {"start_hour": 1, "decision_frames": frames}
                if meta.get("calendar")
                else {}
            ),
            **(
                {"comparison_frames": metrics.frames(report)}
                if metrics is not None
                else {}
            ),
            **(
                {
                    "operations": {
                        "operating": operating,
                        "rental_failures": rental_failures,
                    }
                }
                if operations
                else {}
            ),
            "caption": f"모의 결과 · {meta['day']} · {meta['scenario']} · {dispatch} · {capacity} · 지도 {len(stations):,}/{report['stations']:,}곳 · "
            f"초기화 {report['coverage']['initialized']:,}곳 · {budget_label} · "
            f"차량 {report['reward']['seoul']['distance_km']:,.1f}km · 시드 {meta['seed']} · 반응 {_response_label(meta)} · {model}{policy_label} · {key[:8]}",
        },
    )
