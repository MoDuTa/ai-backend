"""120분 모델 C에 사용한 거래 정답의 실제 시간 경계."""

from datetime import datetime, time, timedelta, timezone

from ai_backend.training.model_c_data import parse_months, period_cutoffs

KST = timezone(timedelta(hours=9))
SCHEMA_VERSION = 1


def target_boundaries(db, staged, cutoffs, training, intervals, *, estimates):
    """기간 필터가 적용된 Parquet의 정답 열만 읽어 월별 마지막 표본을 확인한다."""
    columns = []
    for lo, hi in intervals:
        interval = f"{lo}_{hi}"
        valid = (
            f"target_rental_{interval} IS NOT NULL "
            f"OR target_return_{interval} IS NOT NULL"
        )
        columns.append(f"max(prediction_at_kst) FILTER (WHERE {valid})")
        if estimates == "seoul":
            columns.append(
                f"bool_or(last_estimate_{interval} IS NOT NULL) FILTER (WHERE {valid})"
            )
        elif estimates == "daejeon":
            columns.append(
                f"bool_or(estimated_slots_{interval} > 0) FILTER (WHERE {valid})"
            )
        else:
            columns.append("false")
    query = "SELECT " + ", ".join(columns) + " FROM read_parquet(?)"
    rows = []
    for month, path in staged.items():
        boundary = datetime.combine(cutoffs[month], time.min, KST)
        [observed] = db.execute(query, [str(path)]).fetchall()
        for (_, minutes), (last, estimated) in zip(
            intervals, zip(observed[::2], observed[1::2], strict=True), strict=True
        ):
            if last is None:
                if minutes == 120:
                    rows.append(
                        {
                            "partition": "training"
                            if month in training
                            else "validation",
                            "kind": "transactions",
                            "minutes": minutes,
                            "empty_month": month,
                            "split_end": boundary.isoformat(),
                        }
                    )
                continue
            start = (
                last.replace(tzinfo=KST)
                if last.tzinfo is None
                else last.astimezone(KST)
            )
            rows.append(
                {
                    "partition": "training" if month in training else "validation",
                    "kind": "transactions",
                    "minutes": minutes,
                    "prediction_at": start.isoformat(),
                    "target_end": (start + timedelta(minutes=minutes)).isoformat(),
                    "split_end": boundary.isoformat(),
                    **({"include_estimated_zeros": True} if estimated else {}),
                }
            )
    return rows


def empty_target_month(row):
    """120분 정답이 없었다는 증빙은 관측 시각을 임의로 채우지 않는다."""
    if "empty_month" not in row:
        return None
    month = row["empty_month"]
    if (
        row.keys() != {"partition", "kind", "minutes", "empty_month", "split_end"}
        or row["kind"] != "transactions"
        or type(row["minutes"]) is not int
        or row["minutes"] != 120
        or not isinstance(month, str)
        or parse_months([month]) != (month,)
    ):
        raise ValueError("유효한 120분 정답이 없는 월의 근거가 올바르지 않습니다.")
    return month


def optuna_period_evidence(study):
    """공유 Study 또는 복사한 설정에 실제로 남은 정답 근거만 전달한다."""
    if study.get("max_minutes") == 120 and "target_boundaries" in study:
        return {
            "training_months": study["training_months"],
            "validation_months": list(study["validation_months"]),
            "targets": study["target_boundaries"],
        }
    return None


def saved_optuna_evidence(manifest):
    """저장 모델을 다시 복사할 때도 최초 Study의 경계만 가져온다."""
    evidence = manifest.get("period_evidence") or {}
    if not evidence.get("optuna_training_months"):
        return optuna_period_evidence(manifest.get("tuning_origin") or {})
    return {
        "training_months": list(evidence["optuna_training_months"]),
        "targets": [
            {**row, "partition": row["partition"].removeprefix("optuna_")}
            for row in evidence["targets"]
            if row.get("partition") in ("optuna_training", "optuna_validation")
        ],
    }


def check_optuna_months(evidence, validation_months):
    """설정 파일에서 수정한 월과 원래 Study의 검증 월을 대조한다."""
    if evidence is None:
        return
    if not isinstance(evidence, dict) or "targets" not in evidence:
        raise ValueError("추천 설정의 Optuna 정답 근거에 targets가 필요합니다.")
    if "validation_months" not in evidence:
        # 구판의 일부 표본만으로 전체 검증 월을 추측하지 않는다. 행별 마감 검사는 유지한다.
        return
    recorded = parse_months(evidence["validation_months"])
    if set(recorded) != set(validation_months):
        raise ValueError(
            f"Optuna Study 검증 월({', '.join(recorded) or '없음'})과 "
            f"설정의 tuning_validation_months({', '.join(validation_months) or '없음'})가 다릅니다."
        )


def add_optuna_boundaries(boundaries, evidence, validation_months):
    """원래 Study의 학습과 검증을 최종 모델의 분할과 구별한다."""
    result = {"schema_version": SCHEMA_VERSION, "targets": list(boundaries)}
    if evidence is None:
        return result
    check_optuna_months(evidence, validation_months)
    error = "추천 설정의 Optuna 정답 경계가 올바르지 않습니다."
    try:
        training = parse_months(evidence["training_months"])
        if (
            not training
            or not validation_months
            or max(training) >= min(validation_months)
        ):
            raise ValueError
        splits = {"training": training, "validation": validation_months}
        cutoffs = {role: period_cutoffs(months) for role, months in splits.items()}
        intervals = (30, 60, 120)
        seen = set()
        for row in evidence["targets"]:
            partition = row["partition"]
            month = empty_target_month(row)
            cutoff = datetime.fromisoformat(row["split_end"])
            minutes = row["minutes"]
            if cutoff.utcoffset() is None:
                raise ValueError
            invalid_target = False
            if month is None:
                start, end = (
                    datetime.fromisoformat(row[key])
                    for key in ("prediction_at", "target_end")
                )
                if start.utcoffset() is None or end.utcoffset() is None:
                    raise ValueError
                month = start.astimezone(KST).strftime("%Y-%m")
                invalid_target = (
                    end != start + timedelta(minutes=minutes) or end > cutoff
                )
            key = (partition, month, minutes)
            expected = cutoffs[partition].get(month)
            if expected is None or cutoff != datetime.combine(expected, time.min, KST):
                if partition == "validation":
                    error = (
                        f"Optuna 검증 월 {month}의 정답 마감({cutoff.isoformat()})이 "
                        f"설정의 tuning_validation_months({', '.join(validation_months)})와 맞지 않습니다."
                    )
                raise ValueError
            if (
                row["kind"] != "transactions"
                or type(minutes) is not int
                or minutes not in intervals
                or invalid_target
                or key in seen
            ):
                raise ValueError
            seen.add(key)
            result["targets"].append({**row, "partition": f"optuna_{partition}"})
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(error) from exc
    result["optuna_training_months"] = list(training)
    return result
