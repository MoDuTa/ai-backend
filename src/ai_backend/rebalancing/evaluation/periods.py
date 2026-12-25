"""수요 예측기와 정책의 학습·검증·최종 시험 날짜 경계."""

from collections.abc import Collection
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from ..contracts.state import check_lead
from ..date_split import DateRole

KST = timezone(timedelta(hours=9))


class PeriodConflict(ValueError):
    """이미 사용한 기간 또는 실제 마감을 넘긴 근거."""


class InsufficientInput(ValueError):
    """유출을 확인한 경우와 달리 표본 또는 시각 근거가 부족하다."""


def check_policy_dates(
    training_days: Collection[str],
    validation_days: Collection[date] = (),
    test_days: Collection[date] = (),
) -> None:
    training = {date.fromisoformat(day) for day in training_days}
    validation = set(validation_days)
    if len(validation) != len(validation_days) or len(set(test_days)) != len(test_days):
        raise PeriodConflict("검증일 또는 최종 시험일이 중복되었습니다.")
    overlap = training & validation
    if overlap:
        raise PeriodConflict(f"정책 학습일과 검증일이 겹칩니다. {min(overlap)}")
    prior = training | validation
    if test_days and prior and min(test_days) <= max(prior):
        raise PeriodConflict("최종 시험일은 모든 학습일과 검증일 이후여야 합니다.")


def check_policy_evaluation(
    drive: Path,
    region: str,
    spec: dict,
    *,
    validation_days: Collection[date] = (),
    test_days: Collection[date] = (),
) -> dict | None:
    """저장한 정책의 날짜표에서 검증·시험 날짜의 역할을 확인한다."""
    training_days = spec["inputs"]["days"]
    if not training_days:
        raise InsufficientInput("저장 정책에 학습일이 없습니다.")
    check_policy_dates(training_days, validation_days, test_days)
    if "date_split" not in spec:
        # 날짜표 도입 전에 저장된 정책은 당시 순차 검증 규칙을 유지한다.
        if validation_days and max(training_days) >= min(validation_days).isoformat():
            raise PeriodConflict(
                "이전 정책은 학습 마지막 날 이후에만 검증할 수 있습니다."
            )
        return None

    from ..date_split_sharing import verify_registered_split

    identity = spec["date_split"]
    if not isinstance(identity, dict) or identity.get("region") != region:
        raise PeriodConflict("저장 정책의 날짜표 지역 또는 판본이 올바르지 않습니다.")
    split = verify_registered_split(drive, region, identity["version"])
    if split.identity() != identity:
        raise PeriodConflict("공유 날짜표가 저장 정책의 판본 또는 내용과 다릅니다.")
    split.require_training_days(tuple(date.fromisoformat(day) for day in training_days))
    if validation_days:
        split.require_days(validation_days, DateRole.VALIDATION)
    if test_days:
        split.require_days(test_days, DateRole.TEST)
    return identity


def _at(value):
    if not isinstance(value, str) or len(value) <= 10:
        raise InsufficientInput("시각과 시간대가 필요합니다.")
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise InsufficientInput("시간대가 없는 시각입니다.")
    return stamp.astimezone(KST)


def check_target(
    prediction_at: datetime, split_end: datetime, minutes=120, *, inventory=False
):
    """거래 정답은 끝을 포함하지 않지만 재고 정답은 끝 시점 자체가 필요하다."""
    if minutes not in (30, 60, 120):
        raise ValueError("지원하지 않는 예측 구간입니다.")
    end = prediction_at + timedelta(minutes=minutes)
    if end > split_end or (inventory and end == split_end):
        raise PeriodConflict(f"{minutes}분 정답이 분할 경계 {split_end}에 걸립니다.")


def check_evidence(row, cutoff: datetime):
    """실적·발표·관계 생성 등 입력의 마지막 근거를 관측 마감과 대조한다."""
    event = _at(row.get("event_time"))
    source = row.get("source", "정답")
    estimated = row.get("quality_flag") == "estimated_zero"
    if event > cutoff:
        raise PeriodConflict(f"{source} 관측 시각이 {cutoff} 이후입니다.")
    if row.get("quality_flag") == "missing":
        raise InsufficientInput(f"{source} 결측")
    # 28일 전체를 요구하는 방법에만 최소 대기일을 적용한다. 지연 발표도 반영한다.
    if (
        estimated
        and row.get("estimation_method") == "future_28d"
        and event + timedelta(days=28) > cutoff
    ):
        raise PeriodConflict(f"{source} 추정 0건 확인 가능 시각이 {cutoff} 이후입니다.")
    if not row.get("available_at"):
        raise InsufficientInput(f"{source} 확인 가능 시각 누락")
    available = _at(row["available_at"])
    if available < event:
        raise ValueError(f"{source} 확인 가능 시각이 관측보다 빠릅니다.")
    if available > cutoff:
        raise PeriodConflict(
            f"{source} 확인 가능 시각 {available}이 {cutoff} 이후입니다."
        )


def check_model_period(
    model, first_day: date, purpose: str, *, independent=False, lead_minutes=0
):
    check_lead(lead_minutes)
    training = model.get("training_months") or ()
    validation = set(model.get("validation_months") or ())
    tuning = set(model.get("tuning_months") or ())
    selected = validation | tuning
    if not training or (independent and not selected):
        raise InsufficientInput(
            f"{purpose}에는 모델 C 학습 및 검증·튜닝 월 기록이 필요합니다."
        )
    refit = set(model.get("refit_months") or ())
    selection = set(model.get("feature_selection_months") or ())
    evidence = model.get("period_evidence") or {}
    generated = evidence.get("schema_version") == 1
    optuna_training = set(evidence.get("optuna_training_months") or ())
    months = set(training) | selected | refit | selection | optuna_training
    for month in months:
        if date.fromisoformat(f"{month}-01").isoformat()[:7] != month:
            raise ValueError("모델 C 월 기록은 YYYY-MM 형식이어야 합니다.")
    if first_day.isoformat()[:7] <= max(months):
        raise PeriodConflict(
            f"{purpose}은 모델 C 학습·검증·튜닝에 이미 사용한 마지막 월({max(months)}) 이후여야 합니다."
        )
    cutoff = datetime.combine(first_day, time(), KST) - timedelta(minutes=lead_minutes)
    available = _at(evidence["available_at"]) if evidence.get("available_at") else None
    if available and available > cutoff:
        raise PeriodConflict(f"{purpose} 시작 후에 사용 가능한 모델 C입니다.")
    if available is None and evidence.get("artifact_available_at"):
        completed = _at(evidence["artifact_available_at"])
        # 지금 만든 모델의 완료 기록은 과거 재현에서의 가용성을 증명하지 않는다.
        if completed <= cutoff:
            available = completed
    missing = []
    if available is None:
        missing.append("모델 사용 가능 시각")
    groups = {
        "training": (training, "학습"),
        "validation": (validation, "검증"),
        "optuna_training": (optuna_training, "Optuna 학습"),
        "optuna_validation": (tuning, "Optuna 검증"),
        "refit": (refit, "재학습"),
        "feature_selection": (selection, "피처 선정"),
    }
    if generated and tuning and not optuna_training:
        missing.append("120분 Optuna 학습 정답 경계")
    # 각 분할·정답 종류별 마지막 학습 표본과 가장 늦게 확인된 추정 근거를 검사한다.
    checked = set()
    for row in evidence.get("targets", []):
        at = _at(row["prediction_at"])
        boundary = _at(row["split_end"])
        month = at.strftime("%Y-%m")
        partition = row.get("partition") if generated else None
        if generated:
            if partition not in groups or month not in groups[partition][0]:
                raise PeriodConflict("모델 정답 월과 학습·선정 분할이 다릅니다.")
            if _at(row["target_end"]) != at + timedelta(minutes=row["minutes"]):
                raise ValueError("모델 정답 종료 시각과 예측 구간이 다릅니다.")
            boundary = min(boundary, cutoff)
        elif boundary > cutoff or month not in months:
            raise PeriodConflict("모델 정답 기간이 기록된 사용 범위를 벗어났습니다.")
        end_of_month = (at.replace(day=1) + timedelta(days=32)).replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        )
        # 마지막 사용 월 뒤의 임의로 넓은 split_end로 경계 침범을 숨기지 않는다.
        role_months = (
            (groups[partition][0],) if generated
            else (training, validation, tuning, refit, selection)
        )
        if any(group and month == max(group) for group in role_months):
            boundary = min(boundary, end_of_month)
        if available:
            boundary = min(boundary, available)
        if row["kind"] not in ("inventory", "transactions"):
            raise ValueError("잘못된 정답 종류입니다.")
        check_target(at, boundary, row["minutes"], inventory=row["kind"] == "inventory")
        if row["minutes"] == 120 and row["kind"] == "transactions":
            checked.add((partition, month))
        if row.get("include_estimated_zeros") and not row.get("estimated_zero"):
            missing.append("추정 0건 근거")
        if row.get("estimated_zero"):
            try:
                check_evidence(
                    {**row["estimated_zero"], "quality_flag": "estimated_zero"},
                    boundary,
                )
            except InsufficientInput as exc:
                missing.append(str(exc))
    required = groups if generated else {
        "training": (training, "학습"),
        "selection": (selected, "선정"),
        "refit": (refit, "재학습"),
        "feature_selection": (selection, "피처 선정"),
    }
    for partition, (group, name) in required.items():
        if group and (partition if generated else None, max(group)) not in checked:
            missing.append(f"120분 {name} 정답 경계")
    if not selected:
        missing.append("모델 검증·튜닝 월")
    return list(dict.fromkeys(missing))


def feature_period(manifest, day, columns, *, lead_minutes=0):
    """실제 선택 열에 필요한 월별 기준판과 회차별 발표 근거를 검사한다."""
    check_lead(lead_minutes)
    start = datetime.combine(day, time(), KST)
    lead = timedelta(minutes=lead_minutes)
    missing = []
    checks = {}
    columns = set(columns)
    for name, fields in (
        (
            "rental_profile",
            {"avg_rental_10min", "avg_return_10min", "commute_net_inflow"},
        ),
        ("usual_pf", {"pf_avg_rental_10min", "pf_avg_return_10min"}),
    ):
        if columns & fields:
            end = (manifest.get(name) or {}).get("end_exclusive")
            if not end:
                missing.append(name)
            elif datetime.combine(date.fromisoformat(end), time(), KST) > start - lead:
                raise PeriodConflict(f"{name} 이용량 마감이 첫 관측 이후입니다.")
            else:
                checks[name] = end
    required = set()
    if columns & {
        "temperature_c",
        "relative_humidity_pct",
        "precipitation_1h_mm",
        "wind_speed_ms",
        "precipitation_type",
    }:
        required.add("weather")
    if "sea_level_pressure_hpa" in columns:
        required.add("pressure")
    for name in ("sd", "od", "dc"):
        if any(col.startswith((name + "_", "nd_" + name + "_")) for col in columns):
            required.add(name)
    for name, lag in (
        ("weather", manifest.get("weather_lag_minutes")),
        ("pressure", (manifest.get("pressure_release") or {}).get("lag_minutes")),
    ):
        if name in required and lag is not None:
            if lag < lead_minutes:
                raise PeriodConflict(f"{name} 관측 지연이 마감보다 짧습니다.")
            checks[name + "_lag_minutes"] = lag
    # 한 행은 해당 회차·자료의 가장 늦은 근거다. 정적 관계만 하루 공통으로 허용한다.
    verified = {key: set() for key in required}
    for row in manifest.get("period_evidence", {}).get(day.isoformat(), []):
        source = row["source"]
        if source not in required:
            continue
        at = _at(row["decision_at"]) if row.get("decision_at") else start
        if at.date() != day or at.minute % 10 or at.second or at.microsecond:
            raise ValueError("입력 근거의 회차가 실행일과 다릅니다.")
        try:
            check_evidence(row, at - lead)
        except InsufficientInput as exc:
            missing.append(str(exc))
            continue
        if not row.get("decision_at") and source in ("sd", "od", "dc"):
            verified[source].update(range(144))
        elif row.get("decision_at"):
            verified[source].add(at.hour * 6 + at.minute // 10)
    for key, slots in sorted(verified.items()):
        checks[key] = len(slots)
        if len(slots) < 144:
            missing.append(f"{key} 확인 {len(slots)}/144")
    return {
        "lead_minutes": lead_minutes,
        "checks": checks,
        "missing": sorted(set(missing)),
    }
