"""서울 독립 정책의 무지급 대비 추가 효과. 원본 판정·모델은 수정하지 않는다."""

import argparse
import json
from pathlib import Path

from .independent_comparison import read_batch, validation_days
from .independent_metrics import MATRIX_POLICIES, POLICIES, aggregate_days
from .p68 import Criteria
from .policy_analysis import PAIRS, _compare


def efficiency(base, candidate, comparison, criteria):
    # 서비스 지표는 공통 요청, 운영량은 실제 모의 운영 전체를 대상으로 한다.
    effect = {
        "avoided_rental_failures": base["rental_failures"]
        - candidate["rental_failures"],
        "avoided_return_failures": base["return_failures"]
        - candidate["return_failures"],
        "avoided_abandonments": base["abandonments"] - candidate["abandonments"],
        "saved_km": comparison["km_saved"],
    }
    points = comparison["approved_delta"]
    screen = comparison["screen"]
    gains = []
    for metric, required in (
        ("rental_failures", criteria.rental_reduction),
        ("distance_m", criteria.cost_reduction),
        ("approved_points", criteria.cost_reduction),
    ):
        if (
            base[metric] > candidate[metric]
            and (base[metric] - candidate[metric]) / base[metric] >= required
        ):
            gains.append(metric)
    return {
        **effect,
        **{
            "points_per_" + name: points / count
            if count > 0 and screen != "보류"
            else None
            for name, count in effect.items()
        },
        "improved_metrics": gains if screen == "허용 범위" else [],
        "incremental_effect": screen
        if screen != "허용 범위"
        else ("개선 지표 있음" if gains else "추가 효과 미확인"),
    }


def comparisons(batch):
    if batch["region"] != "seoul" or batch["phase"] != "validation":
        raise ValueError("서울 검증 기록만 비교할 수 있습니다.")
    expected = [(d.isoformat(), batch["seed"]) for d in validation_days("seoul")]
    criteria = Criteria(**batch["criteria"])
    matrix = "matrix" in batch
    names = MATRIX_POLICIES if matrix else POLICIES
    result = []
    for label in batch["matrix"] if matrix else ("baseline",):
        rows = [row for row in batch["rows"] if row["condition"] == label]
        metrics = aggregate_days(
            rows, expected=expected, policies=names, criteria=criteria
        )["metrics"]
        ordered = {
            p: sorted(
                (row for row in rows if row["policy"] == p), key=lambda x: x["day"]
            )
            for p in names
        }
        for base, candidate in PAIRS:
            if base not in names or candidate not in names:
                continue
            a, b = metrics[base], metrics[candidate]

            # 3정책의 기존 P68은 전체 요청, 6정책은 공통 요청의 이동 시간을 검사한다.
            pair = _compare(
                a,
                b,
                ordered[base],
                ordered[candidate],
                criteria,
                expected,
                full_movement=not matrix,
            )
            pair["movement_basis"] = "common" if matrix else "full"
            result.append({**pair, **efficiency(a, b, pair, criteria)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_id")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    batch = read_batch("seoul", args.batch_id)
    data = {"batch_id": args.batch_id, "pairs": comparisons(batch)}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
