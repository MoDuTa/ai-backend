"""공통 학습셋의 월별 품질 기록만 합산한다. 독립 테스트는 입력받지 않는다."""

from dataclasses import dataclass

from ai_backend.features.monthly_quality import read_report
from ai_backend.features.unified import read_coverage_snapshot
from ai_backend.training.feature_selection import SEOUL_WEATHER


@dataclass(frozen=True)
class Rate:
    valid: int
    rows: int
    missing: tuple[str, ...]
    partial: tuple[str, ...]
    missing_months: tuple[str, ...] = ()

    @property
    def label(self):
        return (
            f"{self.valid / self.rows:.1%} ({self.valid:,}/{self.rows:,})"
            if self.rows
            else "미확인"
        )


@dataclass(frozen=True)
class Coverage:
    training: Rate
    validation: Rate
    columns: dict[str, tuple[Rate, Rate]]

    @property
    def status(self):
        if not self.training.valid:
            return "학습 불가"
        if not self.validation.valid:
            return "검증 자료 없음"
        for name, pair in self.columns.items():
            if name != "holiday_name" and any(r.valid < r.rows for r in pair):
                return "일부 결측"
        return "사용 가능"


@dataclass(frozen=True)
class MonthQuality:
    month: str
    role: str
    policy: str
    rows: int
    missing_days: tuple[str, ...]
    groups: dict[str, int]
    targets: dict[str, int]


@dataclass(frozen=True)
class PeriodReport:
    groups: dict[str, Coverage]
    datasets: dict[str, str]
    monthly: tuple[MonthQuality, ...] = ()

    @property
    def automatic(self):
        return tuple(k for k, c in self.groups.items() if c.status == "사용 가능")

    @property
    def selectable(self):
        return tuple(k for k, c in self.groups.items() if c.training.valid)

    def check(self, groups):
        if blocked := set(groups) - set(self.selectable) - set(self.weather_options()):
            raise ValueError("학습 불가 · 유효값 없음 · " + ", ".join(sorted(blocked)))

    def weather_options(self, *, automatic=False):
        """공통 학습셋의 기존 열별 품질 기록을 사용해 서울의 세부 선택을 만든다."""
        return tuple(
            key for key, parts in SEOUL_WEATHER.items()
            if all(
                (group := self.groups.get(source)) is not None
                and (rates := group.columns.get(name)) is not None
                and (all(r.valid and r.valid == r.rows for r in rates) if automatic else rates[0].valid)
                for source, columns in parts.items() for name in columns
            )
        )

    def has_validation(self, key):
        if key in SEOUL_WEATHER:
            return all(
                self.groups[source].columns[name][1].valid
                for source, columns in SEOUL_WEATHER[key].items() for name in columns
            )
        return self.groups[key].validation.valid


def period_report(folder, training, validation, policy=None):
    from ai_backend.features import target_bundle
    bases = set()
    reports, datasets = {}, {}
    monthly = []
    if not training or not validation:
        raise ValueError("학습·검증 기간을 선택하세요.")
    for month in (*training, *validation):
        path = folder / month
        try:
            info = read_report(path / "manifest.json", preserve_io=True)
            info, quality = read_coverage_snapshot(path, info)
            schema = info["unified_schema"]
            reports[month] = quality
            selected = target_bundle.choose(info, policy)
            if target_bundle.is_bundle(info):
                (path / selected["target_file"]).stat()
                bases.add(selected["target_basis"])
            datasets[month] = selected["dataset_id"]
            target = quality
            if target_bundle.is_bundle(info):
                target = quality["target_files"][selected["target_file"]]
            monthly.append(MonthQuality(
                month, "학습" if month in training else "검증",
                selected.get("selected_policy") or "단일 정답",
                quality["feature_rows"], tuple(quality["missing_feature_days"]),
                {k: v["valid"] for k, v in quality["group_coverage"].items()},
                {k: v["count"] for k, v in target["target_coverage"].items()},
            ))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise ValueError(
                f"{month} 품질 미확인 · 월별 학습셋을 다시 검사하세요. {exc}"
            ) from exc

    if len(bases) > 1:
        raise ValueError("정답 기준이 다른 월은 함께 실행할 수 없습니다.")

    def rate(months, field, name):
        items = [reports[m][field][name] for m in months]
        return Rate(
            sum(i["valid"] for i in items),
            sum(reports[m]["feature_rows"] for m in months),
            tuple(d for i in items for d in i["missing_days"]),
            tuple(d for i in items for d in i["partial_days"]),
            tuple(m for m, i in zip(months, items, strict=True) if not i["valid"]),
        )

    def pair(field, name):
        return rate(training, field, name), rate(validation, field, name)

    return PeriodReport(
        {
            key: Coverage(
                *pair("group_coverage", key),
                {name: pair("column_coverage", name) for name in schema["groups"][key]},
            )
            for key in info["feature_groups"]
        },
        datasets,
        tuple(monthly),
    )


def check_target_samples(db, files, targets, groups, schema):
    """기간 경계를 가린 결합 결과에서 타깃별로 묶음의 유효값을 확인한다."""
    from ai_backend.training.model_c_data import identifier

    checks = []
    for key in groups:
        if parts := SEOUL_WEATHER.get(key):
            predicate = " AND ".join(
                f"{identifier(n)} IS NOT NULL" for names in parts.values() for n in names
            )
        else:
            predicate = " OR ".join(f"{identifier(n)} IS NOT NULL" for n in schema["groups"][key])
        for target in targets:
            checks.append(
                (
                    key,
                    target,
                    f"count(*) FILTER (WHERE {identifier(target)} IS NOT NULL AND ({predicate}))",
                )
            )
    if checks:
        query = "SELECT " + ", ".join(c[2] for c in checks) + " FROM read_parquet(?)"
        counts = db.execute(query, [files]).fetchall()[0]
        empty = [
            f"{target} · {key}"
            for (key, target, _), count in zip(checks, counts, strict=True)
            if not count
        ]
        if empty:
            raise ValueError(
                "유효 정답과 연결된 학습 피처가 없습니다. " + ", ".join(empty)
            )
