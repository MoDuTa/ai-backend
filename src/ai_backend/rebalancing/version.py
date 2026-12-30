"""정책 저장과 검증 기록에서 공통으로 사용하는 계산 코드 판본."""

import json
import re
from hashlib import sha256
from pathlib import Path

CHECKPOINT_SCHEMA = 2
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


def state_width_for(purpose: str, kind: str | None = None) -> int:
    check_purpose(purpose)
    if kind == "E0-A":
        return 26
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
    region: str, purpose: str, predictor: str, kind: str, *, split=False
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
    if kind == "rule":
        return {**result, "policy_version": "forecast-five-level-v4"}
    if kind == "none":
        return {**result, "policy_version": "baseline-v1"}
    from .joint_policy import ActionSpace

    if kind == "E0-A":
        if predictor.startswith("model-c:"):
            raise ValueError("E0-A는 배차용 과거 평균을 사용합니다.")
        original = execution_version(region, purpose, predictor, "E")
        return {
            **original,
            "policy": kind,
            "policy_version": "independent-mileage-v2"
            if split
            else "independent-mileage-v1",
            "environment_version": "independent-city-v1",
            "observation_schema_version": "mileage-24-v2" if split else "mileage-26-v1",
            "normalization_version": "independent-valid-v1",
            "mask_version": "independent-station-only-v2"
            if split
            else "independent-active-v1",
            "dispatch": "regional-supply-v1",
        }
    if kind == "T" and split:
        if predictor.startswith("model-c:"):
            raise ValueError("T는 배차용 과거 평균을 사용합니다.")
        options = [0, 50, 100]
        return {
            **result,
            "policy_version": "independent-truck-v1",
            "environment_version": "independent-city-v1",
            "observation_schema_version": "truck-57-v1",
            "action_schema_version": "truck-intervention-v1",
            "normalization_version": "independent-valid-v1",
            "mask_version": "truck-dispatch-v1",
            "reward_version": "truck-service-work-v1",
            "dispatch": "regional-supply-v1",
            "truck_intervention_options": options,
            "action_table_sha256": sha256(json.dumps(options).encode()).hexdigest(),
        }
    space = ActionSpace(kind)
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


def check_checkpoint(
    record: dict, region: str, purpose: str | None = None, *, split=False
) -> None:
    """목록 조회는 두 용도를 표시하되 자동 로드 경로에서는 호출자가 용도를 지정한다."""
    if type(record.get("schema")) is not int or record["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError("지원하지 않는 체크포인트 판본입니다. 새 학습을 시작하세요.")
    spec = record["spec"]
    if spec.get("region") != region:
        raise ValueError("체크포인트 지역이 다릅니다.")
    if purpose is not None and purpose != spec.get("purpose"):
        raise ValueError("체크포인트 실행 용도(개발/본 실험)가 다릅니다.")
    kind = spec["policy"]["policy"]
    if kind not in ("E", "F", "E0-A") and not (split and kind == "T"):
        raise ValueError("지원하지 않는 정책입니다.")
    if kind == "T":
        from .truck_partner import MileageReference

        MileageReference.parse(spec.get("mileage_partner"))
        if (
            spec["experiment"].get("approved_points") != 0
            or spec["rewards"].get("approved_points") != 0
        ):
            raise ValueError("트럭 전용 보상 설정이 아닙니다.")
    if kind in ("E0-A", "T"):
        evidence = spec.get("independent", {})
        if (
            spec["policy"].get("version") != (6 if kind == "T" else 7 if split else 5)
            or len(spec["policy"].get("columns", []))
            != (57 if kind == "T" else 24 if split else 26)
            or (
                split
                and kind == "E0-A"
                and evidence.get("budget_mode") != "uncapped-training"
            )
            or any(
                not re.fullmatch("[0-9a-f]{64}", evidence.get(key, ""))
                for key in ("preflight_sha256", "input_sha256")
            )
            or evidence.get("region") != region
            or spec["experiment"]["lead_minutes"] != 2
        ):
            raise ValueError(
                "E0-A 체크포인트의 지역·관측 판본·기준선 기록을 확인하세요."
            )
    predictor = spec["predictor_version"]
    expected = execution_version(
        region, spec.get("purpose"), predictor, kind, split=split
    )
    if spec.get("execution") != expected:
        raise ValueError("실행 판본 또는 행동 번호표가 현재 환경과 다릅니다.")
    days = spec["inputs"]["days"]
    if (
        not isinstance(days, dict)
        or not days
        or not all(isinstance(v, dict) for v in days.values())
    ):
        raise ValueError("체크포인트의 날짜별 학습 입력이 올바르지 않습니다.")
    for day in days.values():
        model = day.get("forecast_model")
        if (model is not None or predictor.startswith("model-c:")) and (
            not model or predictor != f"model-c:{model}"
        ):
            raise ValueError("학습 입력과 모델 C 예측기 해시가 다릅니다.")


def code_hash() -> str:
    base = Path(__file__).parent
    digest = sha256()
    for path in sorted(base.rglob("*.py")):
        digest.update(path.relative_to(base).as_posix().encode())
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()
