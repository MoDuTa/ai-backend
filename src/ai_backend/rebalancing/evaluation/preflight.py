"""P65~67. 정책을 적용하기 전, 이미 읽은 하루 입력만으로 지역별 검사 기록을 남긴다."""

import json
import logging
from datetime import time, timedelta
from uuid import uuid4

from ..contracts.state import check_lead
from ..engine.cutoff import CutoffWindow, Opening, opening_issues
from ..predictors import HistoricalAveragePredictor
from ..regions import DAEJEON
from .periods import (
    KST,
    InsufficientInput,
    PeriodConflict,
    check_model_period,
    check_policy_dates,
)


def _ratio(count, total):
    return {"count": count, "total": total, "rate": count / total if total else None}


def coverage(data, region):
    stations = data.initial.stations
    known = {s.station_no for s in stations if s.inventory is not None}
    total = data.unmapped_local_trips
    judged = 0
    boundary = 0
    start = data.initial.at
    stop = start + timedelta(days=1)
    # 어댑터는 한 운행을 한 건으로 변환한다. 출발·도착 양쪽 미확인도 한 번만 센다.
    for trip in data.trips:
        if (
            not start <= trip.start < stop
            or trip.origin in data.external
            or trip.destination in data.external
        ):
            boundary += 1
            continue
        total += 1
        if trip.origin in known and trip.destination in known:
            judged += 1
    available = {
        "stations": _ratio(len(known), len(stations)),
        "trips": _ratio(judged, total),
    }
    return {
        "basis_month": data.basis_month,
        "measured": None if region == DAEJEON else available,
        "synthetic": available if region == DAEJEON else None,
        "unjudgeable": _ratio(total - judged, total),
        "unmapped": data.unmapped_local_trips,
        "carry_in": len(data.carry_in),
        "boundary": boundary,
        "excluded_trips": data.excluded,
        "missing_history_months": data.missing_history_months,
        "recent_quality": data.recent_quality,
        "previous_hour": _ratio(
            sum(
                s.recent_60m.rentals is not None and s.recent_60m.returns is not None
                for s in stations
            ),
            len(stations),
        ),
    }


def forecast_coverage(data, predictor, *, lead_minutes=0):
    ready = {
        s.station_no
        for s in data.initial.stations
        if s.operating and s.inventory is not None and s.capacity > 0
    }
    if isinstance(predictor, HistoricalAveragePredictor):
        short, full = predictor.covered_slots(ready, lead_minutes=lead_minutes)
    elif hasattr(predictor, "covered_slots"):
        short, full = predictor.covered_slots(ready)
    else:
        slots = getattr(predictor, "slots", None)
        if slots is None:
            # 별도 슬롯 정보가 없는 대역도 정책과 동일한 마감을 지킨다.
            visible = data.initial
            if lead_minutes:
                visible = CutoffWindow(visible, data.opening or Opening()).snapshot
            slots = [predictor.predict(visible, full_plan=True)] * 144
        short = sum(len(ready.intersection(slot)) for slot in slots)
        full = sum(
            slot[k].last_60m is not None
            for slot in slots[::12]
            for k in ready.intersection(slot)
        )
    return {
        "through_60m": _ratio(short, len(ready) * 144),
        "full_120m": _ratio(full, len(ready) * 12),
        "sha256": getattr(predictor, "profiles_sha256", None),
    }


class Preflight:
    """실패한 준비도 기록한다. 후보일을 자동 교체하거나 미검사일을 통과로 세지 않는다."""

    def __init__(
        self, area, days, phase, purpose, run_id, *, lead_minutes=0, historical=False
    ):
        if historical and (purpose != "main" or lead_minutes != 2):
            raise ValueError("과거 본 실험에는 2분 선행 마감이 필요합니다.")
        self.historical = historical
        self.published = False
        self.path = area.directory("preflight") / f"{uuid4().hex}.json"
        self.report = {
            "region": area.id,
            "phase": phase,
            "purpose": purpose,
            "run_id": run_id,
            "months": {},
        }
        self.set_lead(lead_minutes)
        self.current = None
        self.days = tuple(sorted(days))
        for day in self.days:
            key = day.isoformat()
            bucket = self.report["months"].setdefault(key[:7], {})
            bucket[key] = {"status": "pending"}

    def set_lead(self, minutes):
        """일괄 실험은 정책 판본 확인 후에 관측 시차를 알 수 있다."""
        check_lead(minutes)
        self.lead_minutes = minutes
        self.report["lead_minutes"] = minutes

    def __enter__(self):
        return self

    def policy(self, training_days, seeds, *, validation_days=()):
        """현재 PPO는 학습일 전체를 한 번씩 실행해 정규화 통계를 고정한다."""
        self.report["normalization_days"] = sorted(training_days)
        self.report["seeds"] = list(seeds)
        if self.report["phase"] == "test":
            check_policy_dates(training_days, validation_days, self.days)
        elif self.report["phase"] != "training":
            check_policy_dates(training_days, self.days)

    def model(
        self, metadata, first_day, label, *, independent=False, retrospective=False
    ):
        self.report["model_c"] = metadata
        if retrospective:
            self.report["model_period_mode"] = "retrospective-targets-v1"
        missing = check_model_period(
            metadata,
            first_day,
            label,
            independent=independent,
            retrospective=retrospective,
            lead_minutes=self.lead_minutes,
        )
        self.report["model_missing"] = missing
        if missing and self.report["purpose"] == "main":
            raise InsufficientInput("모델 C 근거 부족 · " + " · ".join(missing))

    def begin(self, day):
        key = day.isoformat()
        self.current = self.report["months"][key[:7]][key]
        self.current["status"] = "checking"
        self.current["day"] = key

    def load_day(self, inputs, drive, day, cache):
        from ..adapters.opening import with_opening

        data = inputs.load_day(drive, day, cache)
        self._check_start(data)
        return with_opening(
            data,
            drive,
            cache,
            self.report["region"],
            self.lead_minutes,
            self.historical,
        )

    def _check_start(self, data):
        from ..date_split import DAEJEON_CALENDAR

        at = data.initial.at.astimezone(KST)
        calendar = (self.report.get("date_split") or {}).get("calendar")
        if calendar:
            if (
                calendar != DAEJEON_CALENDAR
                or self.report["region"] != DAEJEON
                or data.region != DAEJEON
                or self.lead_minutes != 2
                or at.time() != time(1)
                or at.date().isoformat() != self.current["day"]
            ):
                raise PeriodConflict("대전 01시 초기 상태와 00:58 마감이 필요합니다.")
            if not data.initial.stations or any(
                s.inventory is None for s in data.initial.stations
            ):
                raise InsufficientInput("대전 01시 초기 재고 미확인")
        elif at.date().isoformat() != self.current["day"] or at.time() != time():
            raise PeriodConflict("초기 재고의 자정 기준일이 다릅니다.")
        return bool(calendar)

    def inspect(self, data, **predictors):
        row = self.current
        at = data.initial.at.astimezone(KST)
        operating = self._check_start(data)
        row.update(coverage(data, self.report["region"]))
        opening = data.opening or Opening(assumed_receipt=True)
        if operating:
            from ..adapters.opening import operating_opening

            opening = operating_opening(at, data.opening)
            visible = CutoffWindow(data.initial, opening).snapshot
            row["previous_hour"] = _ratio(
                sum(None not in s.recent_counts for s in visible.stations),
                len(visible.stations),
            )
        cutoff = at - timedelta(minutes=self.lead_minutes)
        row["observation"] = {
            "first_cutoff": cutoff.isoformat(),
            "first_window_start": (cutoff - timedelta(hours=1)).isoformat(),
            "mode": "development_zero_lead"
            if not self.lead_minutes
            else (
                "development_assumed_receipt"
                if opening.assumed_receipt
                else "timestamped"
            ),
            **opening.evidence(),
        }
        row["forecasts"] = {}
        missing = []
        if not self.lead_minutes and self.report["purpose"] == "main":
            missing.append(
                "적용 직전 관측은 개발 전용입니다. 본 실험은 2분 선행 관측이 필요합니다."
            )
        if operating:
            evidence = row["observation"]
            evidence["defer_first"] = not evidence["first_stock_count"]
            evidence["mode"] = (
                "defer_0058" if evidence["defer_first"] else "timestamped"
            )
        elif self.lead_minutes:
            missing.extend(
                opening_issues(row["observation"], cutoff, historical=self.historical)
            )
        for name, predictor in predictors.items():
            if getattr(predictor, "day", at.date()) != at.date():
                raise PeriodConflict("예측 자료의 기준일이 다릅니다.")
            if operating:
                from ..adapters.daejeon_average import OperatingAverage

                if not isinstance(predictor, OperatingAverage):
                    raise PeriodConflict(
                        "01시 운영일에는 대전 B v2 운영일 예측기가 필요합니다."
                    )
            forecast = forecast_coverage(
                data, predictor, lead_minutes=self.lead_minutes
            )
            if operating:
                forecast["profiles"] = dict(predictor.evidence)
                forecast["pending_month_slots"] = (
                    5 if (at + timedelta(days=1)).day == 1 else 0
                )
            row["forecasts"][name] = forecast
            meta = getattr(predictor, "metadata", {})
            if "inference" in meta:
                forecast.update(
                    inference=meta["inference"],
                    dynamic_columns=meta["dynamic_columns"],
                    external_columns=meta.get("external_columns", []),
                    relation_versions=meta["relation_versions"],
                )
            if "feature_period" in meta:
                if meta["feature_period"].get("lead_minutes", 0) != self.lead_minutes:
                    raise PeriodConflict("예측 피처와 정책의 관측 마감이 다릅니다.")
                forecast["period"] = meta["feature_period"]
                forecast["dataset_id"] = meta["dataset_id"]
                missing.extend(meta["feature_period"]["missing"])
            if not forecast["full_120m"]["count"]:
                if operating:
                    row["forecast_warning"] = f"{name} 전체 계획 보류"
                else:
                    missing.append(f"{name} 전체 계획 예측 없음")
        samples = row["measured"] or row["synthetic"]
        if not samples["trips"]["count"]:
            missing.append("양 끝 재고가 확인되는 당일 운행 없음")
        if not row["previous_hour"]["count"]:
            row["history_warning"] = "직전 60분 양방향 실적 완전 지점 없음"
        row["missing"] = missing
        if missing and self.report["purpose"] == "main":
            raise InsufficientInput(" · ".join(missing))
        row["status"] = (
            "warning"
            if missing
            or self.report.get("model_missing")
            or row["missing_history_months"]
            or row.get("history_warning")
            or row["observation"].get("defer_first")
            or row.get("forecast_warning")
            else "ready"
        )
        self.current = None
        return row

    def __exit__(self, exc_type, exc, tb):
        rows = [r for month in self.report["months"].values() for r in month.values()]
        if exc is not None and any(
            r["status"] in ("pending", "checking") for r in rows
        ):
            if isinstance(exc, PeriodConflict):
                status = "conflict"
            elif isinstance(exc, (InsufficientInput, FileNotFoundError)):
                status = "insufficient"
            else:
                status = "error"
            failure = {"status": status, "reason": str(exc)}
            self.report["failure"] = failure
            if self.current is not None:
                self.current.update(failure)
            if isinstance(exc, (PeriodConflict, InsufficientInput)):
                for day in exc.days:
                    key = day.isoformat()
                    row = self.report["months"].get(key[:7], {}).get(key)
                    if row is not None:
                        row.update(failure)
        self.report["dates"] = {}
        for month, days in self.report["months"].items():
            allowed = [
                key
                for key, row in days.items()
                if row["status"] in ("ready", "warning")
            ]
            self.report["dates"][month] = {
                "candidates": list(days),
                "allowed": allowed,
                "excluded": {
                    key: row["reason"] for key, row in days.items() if "reason" in row
                },
                "pending": [
                    key for key, row in days.items() if row["status"] == "pending"
                ],
            }
        try:
            self._write_report()
        except (OSError, TypeError, ValueError):
            if exc is None and not self.published:
                raise
            # 이미 게시한 결과를 실패로 뒤집거나 최초 검사 오류를 덮어쓰지 않는다.
            logging.getLogger(__name__).warning(
                "사전 검사 기록 저장 실패 · 실행 ID %s · 결과 게시 %s · %s",
                self.report["run_id"],
                self.published,
                self.path,
                exc_info=True,
            )

    def _write_report(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf8") as file:
            json.dump(self.report, file, ensure_ascii=False, indent=2)
