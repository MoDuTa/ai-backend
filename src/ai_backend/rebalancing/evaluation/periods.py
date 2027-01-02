"""수요 예측기와 정책의 학습·검증·최종 시험 날짜 경계."""

from collections.abc import Collection
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from ai_backend.features.regions import SEOUL
from ai_backend.features.registry import (
    DAEJEON_PROFILE,
    GROUP_OUTPUT_COLUMNS,
    RL_SUPPLY,
)
from ai_backend.training.period_evidence import empty_target_month

from ..contracts.state import check_lead
from ..date_split import DateRole, DateSplit, load_registered_split
from ..version import DEVELOPMENT

PROFILE_COLUMNS = frozenset(
    column for group in DAEJEON_PROFILE for column in GROUP_OUTPUT_COLUMNS[group]
) | {"avg_rental_10min", "avg_return_10min", "commute_net_inflow"}

KST = timezone(timedelta(hours=9))


class PeriodConflict(ValueError):
    """이미 사용한 기간 또는 실제 마감을 넘긴 근거."""

    def __init__(self, message, *, days=()):
        super().__init__(message)
        self.days = tuple(days)


class InsufficientInput(ValueError):
    """유출을 확인한 경우와 달리 표본 또는 시각 근거가 부족하다."""

    def __init__(self, message, *, days=()):
        super().__init__(message)
        self.days = tuple(days)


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
        raise PeriodConflict(
            f"정책 학습일과 검증일이 겹칩니다. {min(overlap)}", days=sorted(overlap)
        )
    prior = training | validation
    if test_days and prior and min(test_days) <= max(prior):
        raise PeriodConflict(
            "최종 시험일은 모든 학습일과 검증일 이후여야 합니다.",
            days=[day for day in test_days if day <= max(prior)],
        )


def _check_role(split: DateSplit, days: Collection[date], role: DateRole) -> None:
    """사전 검사에서 역할을 어긴 날짜만 제외하고, 미검사일은 대기로 남긴다."""
    try:
        split.require_days(days, role)
    except ValueError as exc:
        invalid = set(days).difference(split.dates(role))
        raise PeriodConflict(str(exc), days=sorted(invalid)) from exc


def _exclude_registered_tests(split: DateSplit, days: Collection[date]) -> None:
    """공유 날짜표 없이 순차 검증할 때도 지역별 독립 시험일은 남겨 둔다."""
    reserved = sorted(set(days).intersection(split.dates(DateRole.TEST)))
    if reserved:
        raise PeriodConflict(
            f"{reserved[0]}은 등록된 최종 시험일이므로 검증에 사용할 수 없습니다.",
            days=reserved,
        )


def check_operating_dates(split: DateSplit, days, role: DateRole, *, missing=None):
    """시작일 역할 외에 실제 준비·운행·정산 자료와 다른 용도의 사용 이력을 확인한다."""
    _check_role(split, days, role)
    if not split.calendar:
        return
    if role == DateRole.VALIDATION and not set(days) <= set(split.comparison_days()):
        raise PeriodConflict("승인된 두 주 이외의 검증일입니다.", days=days)
    if role == DateRole.TEST:
        raise PeriodConflict(
            "대전 독립 시험은 미사용 기간과 종료 정산 근거 확정 전까지 봉인합니다."
        )
    conflicts = operating_conflicts(split, days, role, missing=missing)
    if conflicts:
        raise PeriodConflict(
            " / ".join(f"{d} · {why}" for d, why in sorted(conflicts.items())),
            days=sorted(conflicts),
        )


def operating_conflicts(split, days, role, *, missing=None):
    from .holdout import check_unused, exclusion_reasons

    used = exclusion_reasons(split.region, (), include_independent=True)
    allowed = (
        {"training", "정책 학습", "로컬 학습"}
        if role == DateRole.TRAIN
        else {"validation", "일괄 검증", "재생"}
    )
    # 전날 23:58의 과거 관측과 당일~익일의 실적·정산은 구분한다.
    touched = {d for day in days for d in split.usage_days(day)}
    check_unused(touched, split.region)
    conflicts = {}
    for start in days:
        for d in split.usage_days(start):
            reasons = set(used.get(str(d), ())) - allowed
            if reasons:
                conflicts[start] = f"{d} 사용 이력 · {', '.join(sorted(reasons))}"
        for d in (start - timedelta(days=1), start, start + timedelta(days=1)):
            if missing and d in missing:
                conflicts[start] = f"{d} 입력 미비 · {missing[d]}"
    return conflicts


def selection_dates(drive: Path, identity: dict, days, *, missing=None):
    """CAP·I00/I02·TRK가 공유할 대전 사전 실험 날짜와 판본 근거를 만든다."""
    from ..date_split_sharing import verify_registered_split
    from ..regions import DAEJEON

    if (
        not isinstance(identity, dict)
        or not identity.get("calendar")
        or not identity.get("version")
    ):
        raise PeriodConflict("사전 실험에 대전 01시 날짜표가 필요합니다.")
    split = verify_registered_split(drive, DAEJEON, identity["version"])
    if split.identity() != identity:
        raise PeriodConflict("사전 실험 날짜표 내용이 다릅니다.")
    days = tuple(days)
    check_operating_dates(split, days, DateRole.TRAIN, missing=missing)
    if (
        len(days) != 14
        or len({d.weekday() < 5 for d in days}) != 2
        or len({d.month in (1, 2) for d in days}) != 2
    ):
        raise PeriodConflict(
            "사전 실험은 동절기·비동절기·평일·주말을 포함한 14일이 필요합니다."
        )
    return {"split": split.identity(), "days": [str(d) for d in sorted(days)]}


def check_routing_days(
    split: DateSplit, days: Collection[date], purpose: str, policy: str
) -> None:
    """배차 비교 계획과 개별 실행에서 같은 등록일만 허용한다."""
    if split.calendar and purpose == DEVELOPMENT and policy == "rule":
        _check_role(split, days, DateRole.TRAIN)
        return
    if purpose != DEVELOPMENT or policy != "rule":
        _check_role(split, days, DateRole.VALIDATION)
        return
    invalid = set(days).difference(
        split.dates(DateRole.TRAIN), split.dates(DateRole.VALIDATION)
    )
    if invalid:
        raise PeriodConflict(
            "등록된 개발·검증일만 사용하세요. 시험일·제외일은 사용할 수 없습니다.",
            days=sorted(invalid),
        )


def check_baseline_validation(
    drive: Path,
    region: str,
    day: date,
    purpose: str,
    *,
    routing_rule: bool = False,
    split_version: str = "v001",
) -> dict | None:
    """규칙·미지급 정책에는 체크포인트가 없으므로 지역 기본 날짜표를 쓴다."""
    from ..date_split_sharing import ROOT, verify_registered_split

    registered = load_registered_split(region, split_version)
    if routing_rule:
        check_routing_days(registered, (day,), purpose, "rule")
    folder = drive / ROOT / region / registered.version
    if not registered.calendar and purpose == DEVELOPMENT and not folder.exists():
        # 날짜표를 게시하기 전의 자유 개발도 독립 시험일을 소모할 수 없다.
        _exclude_registered_tests(registered, (day,))
        return None
    split = verify_registered_split(drive, region, registered.version)
    if split.calendar:
        role = (
            DateRole.TRAIN
            if routing_rule and purpose == DEVELOPMENT
            else DateRole.VALIDATION
        )
        check_operating_dates(split, (day,), role)
    elif not routing_rule:
        _check_role(split, (day,), DateRole.VALIDATION)
    return split.identity()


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
        if (spec.get("execution") or {}).get("calendar"):
            raise PeriodConflict("신규 실행의 날짜표가 없습니다.")
        # 구판은 순차 검증만 허용한다. 시험일 확인 없이 예약·개봉하지 않는다.
        if test_days:
            raise PeriodConflict(
                "최종 시험에는 등록된 날짜표로 학습한 정책이 필요합니다.",
                days=test_days,
            )
        _exclude_registered_tests(load_registered_split(region), validation_days)
        last = date.fromisoformat(max(training_days))
        invalid = [day for day in validation_days if day <= last]
        if invalid:
            raise PeriodConflict(
                "이전 정책은 학습 마지막 날 이후에만 검증할 수 있습니다.", days=invalid
            )
        return None

    from ..date_split_sharing import verify_registered_split

    identity = spec["date_split"]
    if (
        not isinstance(identity, dict)
        or identity.get("region") != region
        or not isinstance(identity.get("version"), str)
    ):
        raise PeriodConflict("저장 정책의 날짜표 지역 또는 판본이 올바르지 않습니다.")
    split = verify_registered_split(drive, region, identity["version"])
    if split.identity() != identity:
        raise PeriodConflict("공유 날짜표가 저장 정책의 판본 또는 내용과 다릅니다.")
    if (spec.get("execution") or {}).get("calendar") != split.calendar:
        raise PeriodConflict("날짜표와 정책 달력이 다릅니다.")
    check_operating_dates(
        split, tuple(date.fromisoformat(day) for day in training_days), DateRole.TRAIN
    )
    if validation_days:
        check_operating_dates(split, validation_days, DateRole.VALIDATION)
    if test_days:
        check_operating_dates(split, test_days, DateRole.TEST)
    return identity


def _at(value, missing, label):
    """불완전한 시각은 기록하되, 같은 행의 다른 시각도 독립적으로 검사한다."""
    if isinstance(value, str) and len(value) > 10:
        try:
            stamp = datetime.fromisoformat(value)
        except ValueError:
            pass
        else:
            if stamp.tzinfo is not None:
                return stamp.astimezone(KST)
    missing.append(label)
    return None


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
    missing = []
    source = row.get("source", "정답")
    event = _at(row.get("event_time"), missing, f"{source} 관측 시각")
    available = _at(row.get("available_at"), missing, f"{source} 확인 가능 시각")
    if event and event > cutoff:
        raise PeriodConflict(f"{source} 관측 시각이 {cutoff} 이후입니다.")
    if available and available > cutoff:
        raise PeriodConflict(
            f"{source} 확인 가능 시각 {available}이 {cutoff} 이후입니다."
        )
    if (
        event
        and row.get("quality_flag") == "estimated_zero"
        and row.get("estimation_method") == "future_28d"
        and event + timedelta(days=28) > cutoff
    ):
        raise PeriodConflict(f"{source} 추정 0건 확인 가능 시각이 {cutoff} 이후입니다.")
    if event and available and available < event:
        raise ValueError(f"{source} 확인 가능 시각이 관측보다 빠릅니다.")
    if row.get("quality_flag") == "missing":
        missing.append(f"{source} 결측")
    if missing:
        raise InsufficientInput(" · ".join(missing))


def check_model_period(
    model,
    first_day: date,
    purpose: str,
    *,
    independent=False,
    lead_minutes=0,
    retrospective=False,
):
    check_lead(lead_minutes)
    training = model.get("training_months") or ()
    validation = set(model.get("validation_months") or ())
    tuning = set(model.get("tuning_months") or ())
    selected = validation | tuning
    copied = set(model.get("copied_validation_months") or ())
    if not copied <= tuning:
        raise PeriodConflict("복사한 검증 월이 모델 선정 기간에 없습니다.")
    optuna_validation = tuning - copied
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
    missing = []
    if evidence.get("available_at") is not None:
        available = _at(evidence["available_at"], missing, "모델 사용 가능 시각")
        if available and available > cutoff:
            raise PeriodConflict(f"{purpose} 시작 후에 사용 가능한 모델 C입니다.")
    elif retrospective and generated:
        # 회고 T는 파일 생성일 대신 아래 분할·정답·추정 근거의 마감을 적용한다.
        # 실제 발행 시각은 원본에 남긴다. 명시된 available_at은 위에서 계속 검사한다.
        available = None
    else:
        # 실제 완료 시각이 과거 평가일보다 늦으면 당시 사용 가능했다는 근거가 아니다.
        available = _at(
            evidence.get("artifact_available_at"), missing, "모델 사용 가능 시각"
        )
        if available and available > cutoff:
            available = None
            missing.append("모델 사용 가능 시각")
    groups = {
        "training": (training, "학습"),
        "validation": (validation, "검증"),
        "optuna_training": (optuna_training, "Optuna 학습"),
        "optuna_validation": (optuna_validation, "Optuna 검증"),
        "refit": (refit, "재학습"),
        "feature_selection": (selection, "피처 선정"),
    }
    if generated and optuna_validation and not optuna_training:
        missing.append("120분 Optuna 학습 정답 경계")
    if generated and optuna_training and not optuna_validation:
        missing.append("120분 Optuna 검증 정답 경계")
    if generated:
        from ai_backend.training.model_c_data import period_cutoffs

        # 자료 생성 때처럼 같은 분할의 연속된 월만 묶는다. 관측 마감과는 별개다.
        cutoffs = {
            key: period_cutoffs(tuple(group)) for key, (group, _) in groups.items()
        }
    # 각 분할·정답 종류별 마지막 학습 표본과 가장 늦게 확인된 추정 근거를 검사한다.
    checked = set()
    empty = set()
    for index, row in enumerate(evidence.get("targets", [])):
        empty_month = empty_target_month(row)
        if empty_month is not None:
            partition = row["partition"]
            if not generated or empty_month not in cutoffs.get(partition, {}):
                raise PeriodConflict("유효 정답이 없는 월이 학습·선정 분할과 다릅니다.")
            split = _at(row["split_end"], missing, f"targets[{index}].split_end")
            expected = datetime.combine(cutoffs[partition][empty_month], time.min, KST)
            key = (partition, empty_month)
            if split and split != expected:
                raise PeriodConflict(
                    f"{partition} {empty_month} 정답의 split_end가 분할 경계 {expected}와 다릅니다."
                )
            if key in empty:
                raise ValueError("유효 정답이 없는 같은 월의 근거가 중복되었습니다.")
            if split:
                empty.add(key)
            continue
        at = _at(row.get("prediction_at"), missing, f"targets[{index}].prediction_at")
        split = _at(row.get("split_end"), missing, f"targets[{index}].split_end")
        if split and split > cutoff and not generated:
            raise PeriodConflict("모델 정답 기간이 기록된 사용 범위를 벗어났습니다.")
        # 증빙이 빠져도 알려진 가장 늦은 마감으로 확정 가능한 침범을 검사한다.
        boundary = min(split or cutoff, available or cutoff, cutoff)
        partition = row.get("partition") if generated else None
        end = None
        if generated:
            if partition not in groups:
                raise PeriodConflict("모델 정답 월과 학습·선정 분할이 다릅니다.")
            end = _at(row.get("target_end"), missing, f"targets[{index}].target_end")
            if at and end and end != at + timedelta(minutes=row["minutes"]):
                raise ValueError("모델 정답 종료 시각과 예측 구간이 다릅니다.")
            if end and end > boundary:
                raise PeriodConflict("모델 정답 종료 시각이 분할 경계를 벗어났습니다.")
        if at:
            month = at.strftime("%Y-%m")
            if month not in months:
                raise PeriodConflict(
                    "모델 정답 기간이 기록된 사용 범위를 벗어났습니다."
                )
            if generated:
                if month not in cutoffs[partition]:
                    raise PeriodConflict("모델 정답 월과 학습·선정 분할이 다릅니다.")
                expected = datetime.combine(cutoffs[partition][month], time.min, KST)
                if split and split != expected:
                    raise PeriodConflict(
                        f"{partition} {month} 정답의 split_end가 분할 경계 {expected}와 다릅니다."
                    )
                boundary = min(boundary, expected)
            elif any(
                group and month == max(group)
                for group in (training, validation, tuning, refit, selection)
            ):
                next_month = (at.replace(day=1) + timedelta(days=32)).replace(
                    day=1, hour=0, minute=0, second=0, microsecond=0
                )
                boundary = min(boundary, next_month)
            if row["kind"] not in ("inventory", "transactions"):
                raise ValueError("잘못된 정답 종류입니다.")
            check_target(
                at, boundary, row["minutes"], inventory=row["kind"] == "inventory"
            )
            if (
                split
                and (not generated or end)
                and row["minutes"] == 120
                and row["kind"] == "transactions"
            ):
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
    # 구판에는 분할명이 없지만 검증과 튜닝 마지막 월은 각각 확인한다.
    required = (
        groups
        if generated
        else {
            "training": (training, "학습"),
            "validation": (validation, "검증"),
            "tuning": (tuning, "튜닝"),
            "refit": (refit, "재학습"),
            "feature_selection": (selection, "피처 선정"),
        }
    )
    if checked & empty:
        raise ValueError(
            "같은 월의 120분 정답 경계와 유효 정답 없음 근거가 충돌합니다."
        )
    verified = checked | empty
    for partition, (group, name) in required.items():
        if retrospective and generated:
            for month in sorted(group):
                if (partition, month) not in verified:
                    missing.append(f"120분 {name} 정답 경계 ({month})")
        elif group and (partition if generated else None, max(group)) not in verified:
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
            PROFILE_COLUMNS,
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
    # 외부 자료마다 실제 선택한 열의 발표 시각만 검사한다. 강수형태와 날씨는
    # 동일한 기상 관측 근거를 사용하며, 사용자 자료는 정의 ID로 구분한다.
    external = {
        key
        for key, role in RL_SUPPLY[manifest.get("region", SEOUL)].items()
        if role == "external" and columns.intersection(GROUP_OUTPUT_COLUMNS[key])
    }
    required = {"weather" if key == "precipitation" else key for key in external}
    required.update(
        key
        for key in manifest.get("custom_features", {})
        if any(name.startswith(key + "_") for name in columns)
    )
    # 승하차 평균은 적용 월 직전까지, S-DoT는 정제 당시 검증한 기준일까지다.
    if external & {"bus", "subway"} and manifest.get("transit_history_days"):
        month = date.fromisoformat(manifest["month"] + "-01")
        if datetime.combine(month, time(), KST) > start - lead:
            raise PeriodConflict("교통 이용량 마감이 첫 관측 이후입니다.")
        checks["transit_end_exclusive"] = month.isoformat()
    if "population_sdot" in external and (
        end := manifest.get("sdot_history_end_exclusive")
    ):
        if datetime.combine(date.fromisoformat(end), time(), KST) > start - lead:
            raise PeriodConflict("유동인구 마감이 첫 관측 이후입니다.")
        checks["sdot_end_exclusive"] = end
    if "events" in external and manifest.get("events_retrospective"):
        missing.append("문화행사 공개 시각 미확인 · 회고 자료")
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
        static = "decision_at" not in row and source in (
            "sd",
            "od",
            "dc",
            "bus",
            "subway",
            "events",
            "population_sdot",
        )
        at = (
            start
            if static
            else _at(row.get("decision_at"), missing, f"{source} decision_at")
        )
        if at and (at.date() != day or at.minute % 10 or at.second or at.microsecond):
            raise ValueError("입력 근거의 회차가 실행일과 다릅니다.")
        try:
            # 회차가 불명확해도 하루 마지막 회차보다 늦은 정보는 확실한 유출이다.
            check_evidence(row, (at or start.replace(hour=23, minute=50)) - lead)
        except InsufficientInput as exc:
            missing.append(str(exc))
            continue
        if static:
            verified[source].update(range(144))
        elif at:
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
