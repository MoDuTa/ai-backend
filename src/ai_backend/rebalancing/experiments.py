"""지역별 A~G 실험. 최종 시험일은 후보 선택에 사용하지 않는다."""

import argparse
import json
import os
from dataclasses import asdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ai_backend.features.publish_directory import publish_directory

from .engine.mileage import experiment_limits
from .evaluation.comparison import compare, summarize_case
from .evaluation.condition_comparison import batch_case
from .evaluation.input_versions import (
    check_feature_periods,
    checked_predictions,
    freeze_inputs,
    same_input_versions,
)
from .evaluation.periods import (
    PeriodConflict,
    check_model_period,
    check_policy_dates,
    check_policy_evaluation,
)
from .evaluation.preflight import Preflight
from .evaluation.scenarios import run_cases
from .evaluation.supervised import ModelCSource, digest
from .experiment_settings import Experiment
from .regions import SEOUL, get_region
from .version import DEVELOPMENT, PURPOSES, check_purpose, code_hash


def _check_pair(e, f, days):
    left, right = e["spec"], f["spec"]
    if left.get("purpose") != right.get("purpose"):
        raise ValueError("E·F 실행 용도가 다릅니다.")
    if Experiment(**left.get("experiment", {})) != Experiment(
        **right.get("experiment", {})
    ):
        raise ValueError("E·F 트럭 조건 또는 보상 가중치가 다릅니다.")
    if left["policy"]["policy"] != "E" or right["policy"]["policy"] != "F":
        raise ValueError("마일리지 E와 공동 정책 F 순서로 선택하세요.")
    for key in (
        "seed",
        "inputs",
        "input_version",
        "mapping_version",
        "predictor_version",
        "holidays",
        "rewards",
        "code_sha256",
    ):
        if left[key] != right[key]:
            raise ValueError(f"E·F 학습 조건이 다릅니다. {key}")
    if left.get("date_split") != right.get("date_split"):
        raise ValueError("E·F의 학습 날짜표 판본이 다릅니다.")
    check_policy_dates(left["inputs"]["days"], days)
    if e["steps"] != f["steps"] or any(
        left["policy"][k] != right["policy"][k] for k in ("station_ids", "center_ids")
    ):
        raise ValueError("E·F 학습 단계 또는 대여소·센터 구성이 다릅니다.")


def _policies(ids_e, ids_f, days, *, region, purpose, frozen=None):
    from .policy_checkpoints import load_recorded_policy

    if not ids_e or len(ids_e) != len(ids_f):
        raise ValueError("각 학습 시드에 E·F 실행 ID를 하나씩 지정하세요.")
    pairs = {}
    records = {}
    reference = None
    for a, b in zip(ids_e, ids_f, strict=True):
        e, left = load_recorded_policy(
            a, step=frozen[a] if frozen else None, region=region, purpose=purpose
        )
        f, right = load_recorded_policy(
            b, step=frozen[b] if frozen else None, region=region, purpose=purpose
        )
        _check_pair(left, right, days)
        spec = left["spec"]
        seed = spec["seed"]
        if seed in pairs:
            raise ValueError("중복된 학습 시드입니다.")
        identity = (
            spec.get("experiment", {}),
            spec["inputs"],
            spec.get("date_split"),
            spec["holidays"],
            spec["code_sha256"],
            left["steps"],
        )
        if reference is not None and reference != identity:
            raise ValueError("학습 시드별 입력·코드 또는 학습 단계가 다릅니다.")
        reference = identity
        pairs[seed] = (e, f)
        records[seed] = {
            name: {
                k: record[k]
                for k in ("run_id", "steps", "spec", "normalization", "sha256")
            }
            for name, record in (("E", left), ("F", right))
        }
    return pairs, records


def _save(path, report):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False)
    return digest(path)


def run_batch(
    drive,
    model_c,
    days,
    seeds,
    ids_e,
    ids_f,
    budget,
    *,
    test_days=(),
    datasets=None,
    log=print,
    _trial=None,
    p68: Path | None = None,
    p68_checks: Path | None = None,
    region=SEOUL,
    purpose=DEVELOPMENT,
):
    """날짜별로 한 번 준비하고 모든 시드에 재사용한다. 중단된 실행은 게시하지 않는다."""
    if (
        not days
        or not seeds
        or len(set(days)) != len(days)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("중복 없는 검증일과 시민 시드가 필요합니다.")
    area = get_region(region)
    if area.mileage_only:
        raise ValueError("대전은 A~G 일괄 실험 대신 마일리지 하루 검증을 사용하세요.")
    inputs = area.inputs()
    if _trial and p68 is not None:
        raise ValueError("최종 시험은 검증에서 고정한 P68 기준을 사용합니다.")
    if _trial and _trial.region != region:
        raise ValueError("최종 시험 후보 지역이 다릅니다.")
    limits = experiment_limits(budget)
    from .evaluation.holdout import check_unused, record_usage

    pinned = {} if _trial is None else {"frozen": _trial.steps}
    if _trial:
        purpose = _trial.entry.get("purpose", DEVELOPMENT)
    check_purpose(purpose)
    validation_days = (
        tuple(date.fromisoformat(d) for d in _trial.entry["validation_dates"])
        if _trial
        else days
    )
    root = area.directory("experiments")
    root.mkdir(parents=True, exist_ok=True)
    output = root / (_trial.output if _trial else uuid4().hex)
    rows = []
    files = {}
    with (
        TemporaryDirectory(dir=root, prefix=".pending-") as tmp,
        Preflight(
            area,
            days,
            "test" if _trial else "batch",
            purpose,
            output.name,
        ) as audit,
    ):
        if test_days and max(days) >= min(test_days):
            raise PeriodConflict(
                "최종 시험일은 검증일 이후로 분리하세요.",
                days=[d for d in days if d >= min(test_days)],
            )
        check_unused(days, region)
        pairs, records = _policies(
            ids_e, ids_f, validation_days, region=region, purpose=purpose, **pinned
        )
        spec = next(iter(records.values()))["E"]["spec"]
        date_split = check_policy_evaluation(
            drive,
            region,
            spec,
            validation_days=validation_days,
            test_days=days if _trial else test_days,
        )
        if _trial and _trial.entry.get("date_split") != date_split:
            raise PeriodConflict("최종 시험의 날짜표가 검증 당시 판본과 다릅니다.")
        experiment = Experiment(**spec.get("experiment", {}))
        audit.set_lead(experiment.lead_minutes)
        training = spec["inputs"]["days"]
        # 이전 일괄 기록은 학습 날짜 목록만 저장했고 시민 반응은 기본값이었다.
        intercept = (
            next(iter(training.values())).get("citizen_intercept", -1.5)
            if isinstance(training, dict)
            else -1.5
        )
        code_digest = code_hash()
        training_start = min(training)
        stage = Path(tmp) / "result"
        audit.policy(training, seeds, validation_days=validation_days if _trial else ())
        audit.report["training_seeds"] = list(pairs)
        stage.mkdir()
        datasets = datasets or inputs.datasets(drive)
        source = ModelCSource(
            model_c,
            datasets,
            Path(tmp),
            days,
            region=area.id,
            lead_minutes=experiment.lead_minutes,
            dynamic=True,
            drive=drive,
        )
        for pair in records.values():
            trained = pair["E"]["spec"].get("predictor_version", "")
            if trained and trained != "model-c:" + source.metadata["model"]:
                raise ValueError("정책 학습에 사용한 동일한 모델 C를 선택하세요.")
        if max(source.metadata["training_months"]) >= training_start[:7]:
            raise PeriodConflict(
                "모델 C는 정책 학습 첫날 이전 월까지만 학습해야 합니다."
            )
        audit.model(
            source.metadata,
            min(days),
            "최종 시험" if _trial else "정책 검증",
            independent=bool(_trial),
        )
        if test_days:
            check_model_period(
                source.metadata,
                min(test_days),
                "최종 시험",
                independent=True,
                lead_minutes=experiment.lead_minutes,
            )
        if any(
            pair["E"]["spec"].get("predictor_version", "").startswith("model-c:")
            for pair in records.values()
        ):
            check_model_period(
                source.metadata,
                date.fromisoformat(training_start),
                "정책 학습",
                lead_minutes=experiment.lead_minutes,
            )
        # 후보 정책을 실행하기 전에 한 번만 읽고 최종 시험에서는 검증 당시 판정표를 재사용한다.
        registration = _trial.entry.get("p68_registration") if _trial else None
        if registration is not None:
            # 최종 시험에는 과거 공통 확인값을 넘기지 않는다.
            registration = {k: v for k, v in registration.items() if k != "checks"}
        if p68 is not None:
            from .evaluation.p68 import register

            registration = register(
                p68,
                {
                    "purpose": purpose,
                    "experiment": asdict(experiment),
                    "budget": budget,
                    "intercept": intercept,
                    "code_sha256": code_digest,
                    "model": source.metadata["model"],
                },
                test_days,
            )
        evidence = None
        if p68_checks is not None:
            from .evaluation.p68 import read_checks

            # 잘못된 확인 파일 때문에 일회성 최종 시험 기회를 소진하지 않는다.
            evidence = read_checks(
                p68_checks,
                registration,
                validation_id=_trial.key if _trial else None,
                days=days,
                seeds=seeds,
                records=records,
            )
        if _trial:
            versions = freeze_inputs(drive, datasets, source, [*validation_days, *days])
            if not same_input_versions(_trial.entry["input_versions"], versions):
                raise ValueError(
                    "검증 때 고정한 입력 경로 또는 월별 피처·평소 이용량 판본이 다릅니다."
                )
            audit.report["reserved_missing"] = check_feature_periods(
                source, days, purpose, label="예약일"
            )
            _trial.claim(days, seeds, budget, records, source.metadata, code_digest)
        else:
            versions = freeze_inputs(drive, datasets, source, [*days, *test_days])
            audit.report["reserved_missing"] = check_feature_periods(
                source, test_days, purpose, label="예약일"
            )
            audit.report["validation_missing"] = check_feature_periods(
                source, days, purpose, label="검증일"
            )
            # 검증일과 예약일 모두 통과한 뒤 첫 관측 직전에 잠금을 재확인한다.
            record_usage(days, "batch", region)
        for day in sorted(days):
            audit.begin(day)
            data = audit.load_day(inputs, drive, day, area.directory("cache"))
            average, predictions = checked_predictions(
                inputs, drive, day, source, versions
            )
            audit.inspect(data, average=average, model_c=predictions)
            for training_seed, (e, f) in pairs.items():
                for seed in seeds:
                    case = run_cases(
                        data,
                        average,
                        predictions,
                        e,
                        f,
                        centers=area.centers,
                        experiment=experiment,
                        intercept=intercept,
                        seed=seed,
                        limits=limits,
                        log=log,
                    )
                    case["region"] = region
                    rows.append(summarize_case(case, training_seed))
                    filename = f"{day}_{training_seed}_{seed}.json"
                    files[filename] = _save(stage / filename, case)
                    del case
            del predictions
        summary = compare(
            rows, budget=budget, registration=registration, evidence=evidence
        )
        summary.update(
            schema=2,
            region=region,
            purpose=purpose,
            local_only=True,
            run_id=output.name,
            phase="final" if _trial else "validation",
            validation_dates=sorted(d.isoformat() for d in days) if not _trial else [],
            test_dates=sorted(d.isoformat() for d in days) if _trial else [],
            candidate=_trial.key if _trial else None,
            reserved_test_dates=sorted(d.isoformat() for d in test_days),
            policies=records,
            average_version=inputs.average_version,
            code_sha256=code_digest,
            rewards=experiment.weights,
            citizen_intercept=intercept,
            monthly_budget=budget,
            model_c=source.metadata,
            features=source.months,
            input_versions=versions,
            preflight=audit.report["months"],
            files=files,
        )
        if date_split is not None:
            summary["date_split"] = date_split
        if region == SEOUL and all("matched" in row for row in rows):
            summary["condition_cases"] = [
                batch_case(row["date"], row["matched"]["F-D"]["counts"], row["totals"])
                for row in rows
            ]
        if _trial:
            summary["decision"]["recommendation"] = (
                "고정 후보 최종 시험 결과 · 재선정 금지"
            )
        checksum = _save(stage / "summary.json", summary)
        (stage / "COMPLETE").write_text(checksum, encoding="ascii")
        publish_directory(stage, output)
        audit.published = True
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT")
    )
    parser.add_argument("--region", default=SEOUL)
    parser.add_argument("--purpose", choices=PURPOSES, default=DEVELOPMENT)
    parser.add_argument("--model-c", type=Path, required=True)
    parser.add_argument("--datasets", type=Path)
    parser.add_argument("--dates", type=date.fromisoformat, nargs="+", required=True)
    parser.add_argument("--test-days", type=date.fromisoformat, nargs="+", default=[])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--policy-e", nargs="+", required=True)
    parser.add_argument("--policy-f", nargs="+", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--p68", type=Path, help="검증용 규칙 D 기록 ID와 허용치 JSON")
    parser.add_argument(
        "--p68-checks", type=Path, help="검증일·후보별 P68 무결성 확인 JSON"
    )
    args = parser.parse_args()
    if not args.drive_root:
        parser.error("--drive-root 또는 MODUTA_DRIVE_ROOT가 필요합니다.")
    try:
        import torch

        torch.set_num_threads(2)
        path, report = run_batch(
            args.drive_root,
            args.model_c,
            args.dates,
            args.seeds,
            args.policy_e,
            args.policy_f,
            args.budget,
            test_days=args.test_days,
            p68=args.p68,
            p68_checks=args.p68_checks,
            datasets=args.datasets,
            region=args.region,
            purpose=args.purpose,
        )
    except ImportError as exc:
        parser.error(f"rl 선택 그룹을 설치하세요. {exc}")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print_summary(path, report)


def print_summary(path: Path, report: dict) -> None:
    """저장한 비교 결과를 P68 등록 여부와 관계없이 출력한다."""
    for name, metrics in report["metrics"].items():
        rates = [metrics[k + "_failure_rate"] for k in ("rental", "return")]
        print(
            name,
            metrics["failures"],
            "대여·반납 실패율",
            *("산출 불가" if v is None else f"{v:.3%}" for v in rates),
        )
    print(
        "E 대비 F",
        report["decision"]["verdict"],
        report["decision"]["recommendation"],
    )
    for pair, verdict in report.get("p68", {}).items():
        match = report["matched"][pair]
        print(
            pair,
            "공통 대여·반납",
            match["rental"]["count"],
            match["return"]["count"],
            "P68",
            verdict["verdict"],
        )
    print(path / "summary.json")


if __name__ == "__main__":
    main()
