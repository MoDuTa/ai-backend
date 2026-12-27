"""배차 실험은 로컬에 보관하고 완료한 날짜·전략·반복 단위로 재개한다."""

import gzip
import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from hashlib import sha256
from uuid import uuid4

import ortools

from ai_backend.preprocessing.output_lock import output_lock

from ..date_split import DateRole, load_registered_split
from ..fieldops.routing_settings import RoutingSettings, routing_settings
from ..regions import get_region
from ..version import code_hash
from .holdout import check_unused
from .routing_day import RoutingTrial, run_trial
from .routing_metrics import replay, summarize
from .validation import Settings


class Stopped(Exception):
    pass


@dataclass(frozen=True)
class Comparison:
    start: Settings
    end: date
    strategies: dict[str, RoutingSettings]
    repeats: int = 1
    samples: int = 1  # 0은 하루 전체, 양수는 전체·부분 각각의 표본 상한

    def __post_init__(self):
        if (
            self.end < self.start.day
            or (self.end - self.start.day).days > 365
            or type(self.repeats) is not int
            or type(self.samples) is not int
            or len(self.strategies) < 2
            or not 1 <= self.repeats <= 30
            or not 0 <= self.samples <= 100
        ):
            raise ValueError(
                "기간, 배차 전략 2개 이상, 반복 1~30회, 표본 0~100개를 확인하세요."
            )
        if self.start.minutes != 10 or self.start.preset not in ("C", "D", "E", "F"):
            raise ValueError("C·D·E·F 중 10분 배차 시나리오를 선택하세요.")
        if self.start.preset_config[0] != self.start.predictor:
            raise ValueError("비교할 시나리오의 기본 예측기를 선택하세요.")
        split = load_registered_split(self.start.region)
        if self.start.purpose == "main" or self.start.preset in ("E", "F"):
            split.require_days(self.days, DateRole.VALIDATION)
        elif not set(self.days) <= set(
            split.dates(DateRole.TRAIN) + split.dates(DateRole.VALIDATION)
        ):
            raise ValueError(
                "등록된 개발·검증일만 사용하세요. 시험일·제외일은 사용할 수 없습니다."
            )

    @property
    def days(self):
        return [
            self.start.day + timedelta(days=i)
            for i in range((self.end - self.start.day).days + 1)
        ]

    @property
    def count(self):
        return len(self.days) * len(self.strategies) * self.repeats

    def search_budget(self):
        # 탐색 상한의 단순 합계다. 준비·검증 시간과 표본을 만드는 R02 하루는 별도다.
        centers = get_region(self.start.region).centers
        return (
            len(self.days)
            * self.repeats
            * sum(
                (cfg.full_ms + cfg.partial_ms) * self.samples
                if self.samples
                else centers * (12 * cfg.full_ms + 132 * cfg.partial_ms)
                for cfg in self.strategies.values()
            )
            / 1000
        )


def _path(region, key):
    if not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("배차 비교 ID 오류")
    return get_region(region).directory("routing") / key


def _save(path, raw):
    temporary = path.with_name(uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(raw)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _json(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        default=lambda x: x.isoformat(),
        sort_keys=True,
    ).encode()


def _local(folder, name):
    path = folder / name
    if path.resolve() != path:
        raise ValueError("외부 연결 경로는 사용할 수 없습니다.")
    return path


def read_result(region, key):
    path = _local(_path(region, key), "report.json")
    data = json.loads(path.read_bytes())
    if (
        not isinstance(data, dict)
        or data.pop("sha256", None) != sha256(_json(data)).hexdigest()
    ):
        raise ValueError("배차 비교 결과 체크섬이 다릅니다.")
    if (
        data["id"] != key
        or data["inputs"]["start"]["region"] != region
        or data["schema"] != 1
    ):
        raise ValueError("저장 결과의 지역·판본을 확인하세요.")
    return data


def saved_runs(region):
    folder = get_region(region).directory("routing")
    options = {}
    if folder.exists():
        for entry in folder.iterdir():
            try:
                run = read_result(region, entry.name)
                inputs = run["inputs"]
                options[entry.name] = (
                    f"{run['created']} · {inputs['start']['preset']} · {inputs['start']['day']} · {len(run['rows'])}/{run['count']} · {entry.name[:6]}"
                )
            except (OSError, KeyError, TypeError, ValueError):
                continue
    return dict(sorted(options.items(), key=lambda p: p[1], reverse=True))


def compare(
    drive, plan, model=None, checkpoint=None, *, resume=None, progress=print, stop=None
):
    region = plan.start.region
    check_unused(plan.days, region)
    key = resume or uuid4().hex
    folder = _path(region, key)
    folder.mkdir(parents=True, exist_ok=bool(resume))
    inputs = json.loads(
        _json(
            {
                **asdict(plan),
                "model": model[1] if model else None,
                "checkpoint": checkpoint,
                "code": code_hash(),
                "ortools": ortools.__version__,
                "split": load_registered_split(region).identity(),
            }
        )
    )

    def poll():
        if stop and stop.is_set():
            raise Stopped()

    with output_lock(_local(folder, "write.lock")):
        if resume:
            report = read_result(region, key)
            if report["inputs"] != inputs:
                raise ValueError(
                    "날짜·모델·코드 또는 비교 조건이 다릅니다. 기존 설정을 확인하세요."
                )
        else:
            report = {
                "id": key,
                "schema": 1,
                "created": datetime.now().isoformat(timespec="seconds"),
                "inputs": inputs,
                "count": plan.count,
                "sources": {},
                "rows": [],
            }

        def save():
            _save(
                folder / "report.json",
                _json({**report, "sha256": sha256(_json(report)).hexdigest()}),
            )

        save()
        done = {(r["day"], r["strategy"], r["repeat"]) for r in report["rows"]}
        try:
            for day in plan.days:
                stamp = day.isoformat()
                settings = replace(plan.start, day=day)

                def simulate(trial, settings=settings):
                    return run_trial(
                        drive,
                        settings,
                        trial,
                        model=model,
                        checkpoint=checkpoint,
                        progress=progress,
                    )

                poll()
                if plan.samples:
                    path = _local(folder, stamp + ".jsonl.gz")
                    if stamp not in report["sources"]:
                        raw = []
                        progress(f"{day} · R02 표본 생성")
                        source = simulate(
                            RoutingTrial(
                                routing_settings("R02"), raw.append, plan.samples, poll
                            )
                        )
                        if not raw:
                            raise ValueError(f"{day}에 배차할 작업이 없습니다.")
                        packed = gzip.compress("\n".join(raw).encode())
                        _save(path, packed)
                        report["sources"][stamp] = {
                            "sha256": sha256(packed).hexdigest(),
                            **{
                                k: source[k]
                                for k in (
                                    "signature",
                                    "forecast",
                                    "policy",
                                    "config",
                                    "captured",
                                )
                            },
                        }
                        save()
                    packed = path.read_bytes()
                    if sha256(packed).hexdigest() != report["sources"][stamp]["sha256"]:
                        raise ValueError("배차 표본이 변경됐습니다.")
                    raw = gzip.decompress(packed).decode().splitlines()
                for rep in range(1, plan.repeats + 1):
                    for name, cfg in plan.strategies.items():
                        if (stamp, name, rep) in done:
                            continue
                        poll()
                        progress(
                            f"{len(report['rows']) + 1}/{plan.count} · {day} · {name} · {rep}회차"
                        )
                        if plan.samples:
                            samples = []
                            for item in raw:
                                poll()
                                samples.append(replay(item, cfg))
                            source_cfg = RoutingSettings(
                                **report["sources"][stamp]["config"]
                            )
                            result = {
                                "samples": samples,
                                "routing": summarize(samples),
                                "config": asdict(cfg.with_operation(source_cfg)),
                            }
                        else:
                            result = simulate(RoutingTrial(cfg, poll=poll))
                            source = json.loads(
                                _json(
                                    {
                                        k: result.pop(k)
                                        for k in ("signature", "forecast", "policy")
                                    }
                                )
                            )
                            if report["sources"].setdefault(stamp, source) != source:
                                raise ValueError(
                                    "배차 외 입력이 변경되어 비교를 중지합니다."
                                )
                        report["rows"].append(
                            {"day": stamp, "repeat": rep, "strategy": name, **result}
                        )
                        save()
        except Stopped:
            progress("중단 · 완료된 비교 단위까지 저장했습니다.")
        return report
