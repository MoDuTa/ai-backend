"""서울 독립 정책의 무지급 대비 추가 효과. 원본 판정·모델은 수정하지 않는다."""

import argparse
import json
from pathlib import Path
from statistics import fmean, stdev

from .independent_comparison import STARTS, read_batch, validation_days
from .independent_metrics import MATRIX_POLICIES, POLICIES, aggregate_days
from .p68 import Criteria
from .policy_analysis import PAIRS, _compare
from .recording import read_manifest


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
            daily = []
            for x, y in zip(ordered[base], ordered[candidate], strict=True):
                daily.append(
                    {
                        "day": x["day"],
                        **{
                            k + "_pp": 100 * (y[n] - x[n]) / x[den] if x[den] else None
                            for k, n, den in RATES
                        },
                    }
                )
            pair["daily"] = daily
            pair["daily_spread"] = {
                k: spread([row[k] for row in daily]) for k in daily[0] if k != "day"
            }
            result.append({**pair, **efficiency(a, b, pair, criteria)})
    return result


RATES = (
    ("rental_rate", "rental_failures", "rental_attempts"),
    ("return_rate", "return_failures", "return_attempts"),
    ("abandonment_rate", "abandonments", "requests"),
)


def spread(values):
    values = [x for x in values if x is not None]
    return {
        "n": len(values),
        "mean": fmean(values) if values else None,
        "min": min(values, default=None),
        "max": max(values, default=None),
        "sample_sd": stdev(values) if len(values) > 1 else None,
    }


def _inputs(batch):
    # 주간 첫날의 이월 운행은 원본에서 오고, 이후에는 전날 모의 실행에 따라 바뀐다.
    starts = {day.isoformat() for day in STARTS["seoul"]}
    keys = (
        "schema",
        "purpose",
        "split",
        "criteria",
        "experiment",
        "fixed",
        "minutes",
        "dispatch",
        "code_sha256",
        "input_version",
        "forecast",
        "mapping_version",
        "opening_mode",
        "resources",
        "matrix",
        "model_id",
        "model_steps",
        "policy_sha256",
        "truck_model",
        "preflight_sha256",
        "training_seed",
    )
    config = {key: batch.get(key) for key in keys}
    days = {}
    for row in batch["rows"]:
        if row["policy"] != "B":
            continue
        sig = read_manifest(row["replay_id"], "seoul")["signature"]
        ignored = {"citizen_seed", "ledger_sha256", "walks_sha256"}
        if row["day"] not in starts:
            ignored.add("carry_in_sha256")
        elif not sig.get("carry_in_sha256"):
            raise ValueError(
                "검증 주간 첫날의 이월 운행 입력 자료를 확인할 수 없습니다."
            )
        days[row["condition"], row["day"]] = {
            k: v for k, v in sig.items() if k not in ignored
        }
    return config, days


def repeated(batches):
    if not batches:
        raise ValueError("비교 ID가 필요합니다.")
    runs = []
    seeds = set()
    reference = None
    for batch in batches:
        seed = batch["seed"]
        if seed != batch.get("evaluation_seed", seed) or seed in seeds:
            raise ValueError("평가 시드가 다르거나 반복 등록되었습니다.")
        seeds.add(seed)
        pairs = comparisons(batch)
        if len(batches) > 1:
            inputs = _inputs(batch)
            if reference is not None and reference != inputs:
                raise ValueError("고정 모델·입력 자료·평가 조건이 다릅니다.")
            reference = inputs
        runs.append(
            {
                "batch_id": batch["batch_id"],
                "training_seed": batch.get("training_seed", seed),
                "evaluation_seed": seed,
                "pairs": pairs,
            }
        )
    summary = []
    for group in zip(*(run["pairs"] for run in runs), strict=True):
        key = {k: group[0][k] for k in ("condition", "base", "policy")}
        if any(any(p[k] != v for k, v in key.items()) for p in group):
            raise ValueError("비교 순서 또는 편성이 다릅니다.")
        rates = [name + "_pp" for name, _, _ in RATES]
        summary.append(
            {
                **key,
                "held": sum(p["screen"] == "보류" for p in group),
                "spread": {
                    k: spread([p[k] for p in group])
                    for k in (*rates, "approved_delta", "km_saved")
                },
                "centers": {
                    c: {
                        k: spread([p["centers"].get(c, {}).get(k) for p in group])
                        for k in rates
                    }
                    for c in sorted(set().union(*(p["centers"] for p in group)))
                },
            }
        )
    return {
        "region": "seoul",
        "model_id": batches[0]["model_id"],
        "runs": runs,
        "by_evaluation_seed": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_id", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = repeated([read_batch("seoul", key) for key in args.batch_id])
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
