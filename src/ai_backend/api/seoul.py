"""로컬 검증용 서울 API. 지정일의 모델 C 피처와 선택한 F를 시작 시 한 번만 읽는다."""

import argparse
import json
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .full_plan import JointPolicy, PredictionService, TenantModels
from .main import create_app


def _load_joint(drive, day, run_id, validated):
    import torch

    from ai_backend.rebalancing.adapters.seoul import _basis, return_options
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy

    torch.set_num_threads(2)
    model, record = load_recorded_policy(run_id)
    spec = record["spec"]
    if spec["policy"]["policy"] != "F":
        raise ValueError("마일리지와 트럭 행동을 모두 제공하는 모델 F가 필요합니다.")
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
    options = return_options(locations, 300)
    neighbors = {
        key: tuple(o.station_no for o in group) for key, group in options.items()
    }
    version = f"{run_id}/{record['steps']}/{record['sha256']['policy.pt']}/{month}"
    return JointPolicy(
        model, version, {key: validated[key] for key in locations}, neighbors
    )


def seoul_app(
    *,
    drive: Path,
    day: date,
    model_c: Path,
    tenant_id: str,
    policy_f: str | None = None,
    validated_centers: dict[str, str] | None = None,
):
    """운영 모델을 자동 선택하지 않는다. 검증 지점 지정 없이 실행하면 예측과 기준만 제공한다."""
    from ai_backend.rebalancing.evaluation.supervised import ModelCSource

    if not tenant_id or tenant_id.strip() != tenant_id:
        raise ValueError("서울 지자체 ID가 필요합니다.")
    if (policy_f is None) != (validated_centers is None):
        raise ValueError("모델 F 실행 ID와 검증된 센터 매핑을 함께 지정하세요.")
    joint = (
        _load_joint(drive, day, policy_f, validated_centers)
        if policy_f is not None
        else None
    )
    with TemporaryDirectory() as scratch:
        source = ModelCSource(model_c, drive / "training_sets", Path(scratch), (day,))
        predictor = source(day, allow_recovery=True)
    meta = predictor.metadata
    models = TenantModels(
        "seoul", predictor, f"{meta['model']}/{meta['sha256']}", joint, day
    )
    return create_app(PredictionService({tenant_id: models}))


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT")
    )
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    parser.add_argument("--model-c", type=Path, required=True)
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--policy-f")
    parser.add_argument(
        "--validated-centers", type=Path, help="서울 대여소 ID → 센터 ID JSON"
    )
    parser.add_argument("--port", type=int, default=8000)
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
            model_c=args.model_c,
            tenant_id=args.tenant_id,
            policy_f=args.policy_f,
            validated_centers=mapping,
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
