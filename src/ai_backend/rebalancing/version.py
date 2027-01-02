"""정책 저장과 검증 기록에서 공통으로 사용하는 계산 코드 판본."""

import json
import re
from hashlib import sha256
from pathlib import Path

CHECKPOINT_SCHEMA = 3
DEVELOPMENT = "development"
PURPOSES = (DEVELOPMENT, "main")

# 같은 크기의 텐서라도 의미가 바뀌면 해당 판본을 올린다. 코드 전체의 해시는 재개 시 별도 검사한다.
ENVIRONMENT_VERSION = "city-day-v12"
OBSERVATION_VERSION = "station-center-56-v4"
ACTION_VERSION = "mileage-100-200-v2"
MASK_VERSION = "active-target-shift-v4"
REWARD_VERSION = "city-interval-v4"
NORMALIZATION_VERSION = "training-log-valid-v4"


def check_purpose(purpose: str) -> None:
    if purpose not in PURPOSES:
        raise ValueError(
            "실행 용도는 development(개발) 또는 main(본 실험)이어야 합니다."
        )


def state_width_for(purpose: str, kind: str | None = None, *, history=False) -> int:
    check_purpose(purpose)
    if kind == "E0-A":
        return 28 if history else 24
    if kind == "T":
        return 57
    return 77 if purpose == "main" else 56


def predictor_hash(predictor: str) -> str:
    """모델 C 식별자에는 예측 설정과 실제 타깃별 모델 체크섬이 이미 들어 있다."""
    if not isinstance(predictor, str) or not predictor.strip():
        raise ValueError("예측기 판본이 필요합니다.")
    if predictor.startswith("model-c:"):
        match = re.fullmatch(r"model-c:model-([0-9a-f]{64})", predictor)
        if not match:
            raise ValueError("모델 C 예측기 해시를 확인하세요.")
        return match[1]
    # 과거 평균은 계산 방식만 고정한다. 날짜별 프로필은 inputs.days에서 대조한다.
    return sha256(predictor.encode()).hexdigest()


def execution_version(
    region: str,
    purpose: str,
    predictor: str,
    kind: str,
    *,
    history=False,
    truck_comparison=False,
) -> dict:
    """학습·재개·추론·하루 검증이 공유하는 의미 단위의 판본. Torch/Gym 없이 조회한다."""
    check_purpose(purpose)
    result = {
        "region": region,
        "purpose": purpose,
        "policy": kind,
        "forecast_model_version": predictor,
        "predictor_sha256": predictor_hash(predictor),
        "environment_version": ENVIRONMENT_VERSION,
        "reward_version": REWARD_VERSION,
    }
    if history and (kind != "E0-A" or region != "seoul"):
        raise ValueError("과거 평균 28열은 서울 E0-A 전용입니다.")
    if kind == "rule":
        return {**result, "policy_version": "forecast-five-level-v4"}
    if kind == "none":
        return {**result, "policy_version": "baseline-v1"}
    from .joint_policy import ActionSpace

    independent_city = (
        "seoul-independent-i02-mileage-v2"
        if region == "seoul"
        else "independent-city-v1"
    )
    if kind == "E0-A":
        if predictor.startswith("model-c:") and not truck_comparison:
            raise ValueError("E0-A는 배차용 과거 평균을 사용합니다.")
        original = execution_version(region, purpose, predictor, "E")
        return {
            **original,
            "policy": kind,
            "policy_version": "seoul-mileage-history-v1"
            if history
            else "independent-mileage-v2",
            "environment_version": independent_city,
            "observation_schema_version": "seoul-mileage-28-v1"
            if history
            else "mileage-24-v2",
            "normalization_version": "independent-valid-v1",
            "mask_version": "independent-station-only-v2",
            "dispatch": "regional-supply-v1",
        }
    space = ActionSpace(kind)
    if space is ActionSpace.TRUCK:
        options = [action.intervention.value for action in space.table]
        return {
            **result,
            "policy_version": "independent-truck-v1",
            **(
                {"model_period_mode": "retrospective-targets-v1"}
                if predictor.startswith("model-c:")
                else {}
            ),
            "environment_version": independent_city,
            "observation_schema_version": "seoul-truck-57-v2"
            if region == "seoul"
            else "truck-57-v1",
            "action_schema_version": "truck-intervention-v1",
            "normalization_version": "independent-valid-v1",
            "mask_version": "seoul-truck-dispatch-v3"
            if region == "seoul"
            else "truck-dispatch-v2",
            "reward_version": "truck-service-work-v1",
            "dispatch": "regional-supply-v1",
            "truck_intervention_options": options,
            "action_table_sha256": sha256(json.dumps(options).encode()).hexdigest(),
        }
    # E의 null은 규칙 배차 위임이다. F의 0%와 섞지 않는다.
    table = [
        [
            a.mileage.value,
            a.mileage.rental_points,
            a.mileage.return_points,
            a.intervention.value if a.intervention is not None else None,
        ]
        for a in space.table
    ]
    return {
        **result,
        "policy_version": "shared-mlp-city-v3",
        "observation_schema_version": "station-center-77-v1"
        if purpose == "main"
        else OBSERVATION_VERSION,
        "action_schema_version": ACTION_VERSION,
        "mask_version": MASK_VERSION,
        "normalization_version": "training-log-valid-77-v1"
        if purpose == "main"
        else NORMALIZATION_VERSION,
        "mileage_amount_options": list(dict.fromkeys(row[0] for row in table)),
        "truck_intervention_options": list(dict.fromkeys(row[-1] for row in table)),
        "action_table_sha256": sha256(
            json.dumps(table, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def check_checkpoint(record: dict, region: str, purpose: str | None = None) -> None:
    """목록 조회는 두 용도를 표시하되 자동 로드 경로에서는 호출자가 용도를 지정한다."""
    if type(record.get("schema")) is not int or record["schema"] not in (
        2,
        CHECKPOINT_SCHEMA,
    ):
        raise ValueError("지원하지 않는 체크포인트 판본입니다. 새 학습을 시작하세요.")
    spec = record["spec"]
    if spec.get("region") != region:
        raise ValueError("체크포인트 지역이 다릅니다.")
    if purpose is not None and purpose != spec.get("purpose"):
        raise ValueError("체크포인트 실행 용도(개발/본 실험)가 다릅니다.")
    kind = spec["policy"]["policy"]
    if kind not in ("E", "F", "E0-A", "T"):
        raise ValueError("지원하지 않는 정책입니다.")
    if kind == "T":
        from .truck_partner import MileageReference, rule_name, truck_rules

        # 서울 C0·C2·C3는 다른 지역의 지급 정책으로 해석하지 않는다.
        # 현재 배포된 지급 모델과는 독립적으로 체크포인트에 기록된 조건을 검증한다.
        MileageReference.parse(spec.get("mileage_partner"))
        rule = rule_name(spec["mileage_partner"])
        if rule not in truck_rules(region):
            raise ValueError("지역과 T 학습 상대 정책이 다릅니다.")
    history = kind == "E0-A" and spec["policy"].get("version") == 8
    if kind in ("E0-A", "T"):
        from .engine.mileage import TRAINING_BUDGET_MODE
        from .observations import E0A_COLUMNS, HISTORY_COLUMNS

        columns = (*E0A_COLUMNS, *HISTORY_COLUMNS) if history else E0A_COLUMNS

        evidence = spec.get("independent", {})
        if (
            spec["policy"].get("version") != (6 if kind == "T" else 8 if history else 7)
            or len(spec["policy"].get("columns", []))
            != state_width_for(spec["purpose"], kind, history=history)
            or (
                kind == "T"
                and (
                    spec["policy"].get("actions_per_station") != 3
                    or spec["experiment"].get("approved_points") != 0
                    or spec["rewards"].get("approved_points") != 0
                )
            )
            or any(
                not re.fullmatch("[0-9a-f]{64}", evidence.get(key, ""))
                for key in ("preflight_sha256", "input_sha256")
            )
            or evidence.get("region") != region
            or (
                kind == "E0-A"
                and (
                    evidence.get("budget_mode") != TRAINING_BUDGET_MODE
                    or spec["policy"].get("columns") != list(columns)
                    or spec["policy"].get("actions_per_station") != 5
                )
            )
            or spec["experiment"]["lead_minutes"] != 2
        ):
            raise ValueError(
                f"{kind} 체크포인트의 지역·관측 판본·기준선 기록을 확인하세요."
            )
    predictor = spec["predictor_version"]
    if "model_period_sha256" in spec:
        period = spec["model_period_sha256"]
        if (
            kind != "T"
            or not predictor.startswith("model-c:")
            or not isinstance(period, str)
            or not re.fullmatch(r"[0-9a-f]{64}", period)
        ):
            raise ValueError(
                "T 체크포인트의 모델 C 기간 근거 해시가 올바르지 않습니다."
            )
    expected = execution_version(
        region, spec.get("purpose"), predictor, kind, history=history
    )
    actual = spec.get("execution")
    legacy_truck = (
        region != "seoul"
        and kind == "T"
        and actual
        == {
            **expected,
            "mask_version": "truck-dispatch-v1",
        }
    )
    if actual != expected and not legacy_truck:
        raise ValueError("실행 판본 또는 행동 번호표가 현재 환경과 다릅니다.")
    inputs = spec.get("inputs")
    days = inputs.get("days") if isinstance(inputs, dict) else None
    if (
        not isinstance(days, dict)
        or not days
        or not all(isinstance(v, dict) for v in days.values())
    ):
        raise ValueError("체크포인트의 날짜별 학습 입력이 올바르지 않습니다.")
    # 구판 T는 매 회차에 배차하는 R1에서만 동일한 선택 통계를 보장한다.
    if legacy_truck and not all(
        isinstance(day.get("routes"), dict)
        and day["routes"].get("cadence", "R1") == "R1"
        for day in days.values()
    ):
        raise ValueError("구판 T 실행 판본은 모든 학습일이 R1 배차여야 합니다.")
    if record["schema"] == CHECKPOINT_SCHEMA:
        from .fieldops.dispatch_checkpoint import saved_dispatch

        if "dispatch" not in spec:
            raise ValueError("체크포인트의 배차 설정이 누락되었습니다.")
        saved_dispatch(spec)
    elif "dispatch" in spec:
        raise ValueError("체크포인트 판본과 배차 설정이 일치하지 않습니다.")
    for day in days.values():
        if kind == "T":
            if (rule == "C0") != ("seoul_campaign" in day):
                raise ValueError("T의 C0 지정 명단과 학습 상대가 다릅니다.")
            if predictor.startswith("model-c:") and (
                day.get("forecast_inference") != "dynamic-v1"
                or not day.get("profiles_sha256")
            ):
                raise ValueError("T 동적 모델 C의 일별 피처 판본이 없습니다.")
        model = day.get("forecast_model")
        if (model is not None or predictor.startswith("model-c:")) and (
            not model or predictor != f"model-c:{model}"
        ):
            raise ValueError("학습 입력과 모델 C 예측기 해시가 다릅니다.")


# 검증 화면·결과 계산 전용 파일만 제외한다. 공유하는 환경·원장·배차·입력은 계속 검사한다.
_EVALUATION_ONLY = frozenset(
    {
        "resume_compatibility.py",
        "evaluation/mileage_comparison.py",
        "evaluation/independent_comparison.py",
        "evaluation/independent_metrics.py",
        "evaluation/policy_analysis.py",
        "evaluation/seoul_episodes.py",
        "evaluation/economics.py",
        "evaluation/replay_comparison.py",
    }
)


def code_hash(*, training_only: bool = False) -> str:
    base = Path(__file__).parent
    digest = sha256()
    for path in sorted(base.rglob("*.py")):
        relative = path.relative_to(base).as_posix()
        if training_only and relative in _EVALUATION_ONLY:
            continue
        digest.update(relative.encode())
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()
