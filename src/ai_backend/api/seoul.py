"""로컬 검증용 서울 API. 시작 시 과거 평균 또는 모델 C와 선택한 F를 준비한다."""

import argparse
import json
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .full_plan import JointPolicy, PredictionService, TenantModels
from .main import create_app


def _check_forecast_contract(spec, predictor_version, forecast):
    """서울 API는 현재 기준 시각의 스냅샷과 하루 고정 예측만 제공한다."""

    def check_cutoff(minutes):
        if type(minutes) is not int or minutes != 0:
            raise ValueError(
                "정책 F 학습의 관측 마감이 서울 API의 0분 선행 조건과 다릅니다."
            )

    check_cutoff(spec.get("experiment", {}).get("lead_minutes", 0))
    days = spec["inputs"]["days"].values()
    for row in days:
        check_cutoff(row.get("lead_minutes"))
    if not predictor_version.startswith("model-c:"):
        return

    from ai_backend.rebalancing.evaluation.supervised import DailyForecast

    if getattr(forecast, "inference_mode", None) != DailyForecast.inference_mode:
        raise ValueError("서울 API에는 모델 C의 고정 예측이 필요합니다.")
    check_cutoff(forecast.metadata.get("feature_period", {}).get("lead_minutes", 0))
    for row in days:
        # 이전 체크포인트는 실제 예측기 클래스 이름으로 고정 경로를 확인한다.
        if (
            row.get("predictor") != DailyForecast.__qualname__
            or row.get("forecast_inference", DailyForecast.inference_mode)
            != forecast.inference_mode
        ):
            raise ValueError(
                "정책 F 학습과 서울 API의 모델 C 예측 방식이 다릅니다. 동적 예측 정책은 고정 예측으로 실행할 수 없습니다."
            )


def _load_joint(drive, day, run_id, validated, predictor_version, forecast, purpose):
    import torch

    from ai_backend.rebalancing.adapters.seoul import _basis, return_options
    from ai_backend.rebalancing.engine.citizens import OfferNetwork
    from ai_backend.rebalancing.engine.network import ReturnLimit
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy

    torch.set_num_threads(2)
    model, record = load_recorded_policy(run_id, purpose=purpose)
    spec = record["spec"]
    if spec["policy"]["policy"] != "F":
        raise ValueError("마일리지와 트럭 행동을 모두 제공하는 모델 F가 필요합니다.")
    # API 응답의 날짜·피처 체크섬과 학습 당시의 예측기 식별자는 범위가 다르다.
    trained = spec.get("predictor_version")
    if trained != predictor_version:
        raise ValueError(
            "정책 F 학습에 사용한 동일한 모델 C 또는 과거 평균 예측기 판본을 선택하세요."
        )
    _check_forecast_contract(spec, predictor_version, forecast)
    if max(spec["inputs"]["days"]) >= day.isoformat():
        raise ValueError("정책 학습일 이후의 검증일을 지정하세요.")
    if (
        not isinstance(validated, dict)
        or not validated
        or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in validated.items()
        )
    ):
        raise ValueError("검증한 서울 대여소 ID와 센터 ID의 문자열 매핑이 필요합니다.")
    if validated.keys() - set(model.layout.station_ids) or set(
        validated.values()
    ) - set(model.layout.center_ids):
        raise ValueError("모델 F의 학습 슬롯 밖에 있는 지점이나 센터입니다.")

    # 학습 입력과 같은 기준판·300m 거리 순서로 이웃을 정한다.
    month, points = _basis(drive, day)
    locations = {
        key: (row.latitude, row.longitude)
        for key, row in points.iterrows()
        if key in validated and 0 < row.latitude <= 90 and 0 < row.longitude <= 180
    }
    if purpose == "main" and validated.keys() - locations.keys():
        raise ValueError("77열 정책의 검증 대여소 좌표가 기준판에 없습니다.")
    options = return_options(locations, 300)
    neighbors = {
        key: tuple(o.station_no for o in group) for key, group in options.items()
    }
    version = f"{run_id}/{record['steps']}/{record['sha256']['policy.pt']}/{month}"
    return JointPolicy(
        model,
        version,
        {key: validated[key] for key in locations},
        neighbors,
        OfferNetwork(options, ReturnLimit.UNLIMITED),
    )


def _load_forecast(drive, day, predictor, model_c):
    # 이전 --model-c 명령은 그대로 허용한다. 모형 로딩 실패를 다른 예측값으로 숨기지 않는다.
    if predictor == "average":
        if model_c is not None:
            raise ValueError("과거 평균과 --model-c를 함께 지정할 수 없습니다.")
        from ai_backend.rebalancing.adapters.seoul_average import (
            AVERAGE_VERSION,
            load_seoul_average,
        )

        average = load_seoul_average(drive, day)
        return (
            average,
            f"{AVERAGE_VERSION}/{day}/{average.profiles_sha256}",
            AVERAGE_VERSION,
        )
    if predictor not in (None, "model-c"):
        raise ValueError("예측기는 average 또는 model-c를 선택하세요.")
    if model_c is None:
        raise ValueError(
            "--predictor average 또는 120분 모델 경로 --model-c를 지정하세요."
        )
    from ai_backend.features.dataset_catalog import shared_training_dir
    from ai_backend.rebalancing.evaluation.supervised import ModelCSource

    with TemporaryDirectory() as scratch:
        source = ModelCSource(
            model_c, shared_training_dir(drive), Path(scratch), (day,)
        )
        forecast = source(day, allow_recovery=True)
    meta = forecast.metadata
    return forecast, f"{meta['model']}/{meta['sha256']}", f"model-c:{meta['model']}"


def seoul_app(
    *,
    drive: Path,
    day: date,
    tenant_id: str,
    predictor: str | None = None,
    model_c: Path | None = None,
    policy_f: str | None = None,
    purpose: str = "development",
    validated_centers: dict[str, str] | None = None,
):
    """운영 모델을 자동 선택하지 않는다. 검증 지점 지정 없이 실행하면 예측과 기준만 제공한다."""
    if not tenant_id or tenant_id.strip() != tenant_id:
        raise ValueError("서울 지자체 ID가 필요합니다.")
    if (policy_f is None) != (validated_centers is None):
        raise ValueError("모델 F 실행 ID와 검증된 센터 매핑을 함께 지정하세요.")
    forecast, version, predictor_version = _load_forecast(
        drive, day, predictor, model_c
    )
    joint = (
        _load_joint(
            drive,
            day,
            policy_f,
            validated_centers,
            predictor_version,
            forecast,
            purpose,
        )
        if policy_f is not None
        else None
    )
    models = TenantModels("seoul", forecast, version, joint, day)
    return create_app(PredictionService({tenant_id: models}))


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT")
    )
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--predictor",
        choices=("average", "model-c"),
        help="과거 평균 또는 지도학습 모델 C",
    )
    parser.add_argument(
        "--model-c",
        type=Path,
        help="120분 모델 경로. 단독 지정해도 모델 C를 사용합니다.",
    )
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--policy-f")
    parser.add_argument(
        "--purpose", choices=("development", "main"), default="development"
    )
    parser.add_argument(
        "--validated-centers", type=Path, help="서울 대여소 ID → 센터 ID JSON"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    if not args.drive_root:
        parser.error("--drive-root 또는 MODUTA_DRIVE_ROOT가 필요합니다.")
    try:
        mapping = (
            json.loads(args.validated_centers.read_bytes())
            if args.validated_centers
            else None
        )
        app = seoul_app(
            drive=args.drive_root,
            day=args.day,
            predictor=args.predictor,
            model_c=args.model_c,
            tenant_id=args.tenant_id,
            policy_f=args.policy_f,
            purpose=args.purpose,
            validated_centers=mapping,
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
