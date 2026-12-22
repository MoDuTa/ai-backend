"""서울 Q04 재채점. 같은 키에서 모든 모델과 두 기준 모델을 나란히 평가한다."""

from collections import defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import duckdb
import numpy as np

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum, code_version, file_versions
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.monthly_quality import read_report
from ai_backend.features.profile_versions import (
    LEGACY_ESTIMATED_SUFFIX,
    LEGACY_ESTIMATED_TARGET_BASIS,
)
from ai_backend.features.sharing_policy import input_local_only, run_local_only
from ai_backend.local_job import local_job
from ai_backend.scratch import scratch_root
from ai_backend.training.evaluate_model_c import (
    evaluation_months,
    restore_target,
    snapshot_model,
)
from ai_backend.training.inventory_benchmarks import StockErrors
from ai_backend.training.model_c_data import feature_columns
from ai_backend.training.model_c_metrics import cache_predictions
from ai_backend.training.q04 import HORIZON, KEYS, PERIODS, dump, verify
from ai_backend.training.run_history import Operator


class Scores:
    """전체 표본 수, 모델별 예측 가능 수, 같은 문제를 푼 행에서의 오차를 각각 남긴다."""

    def __init__(self, methods=()):
        self.count = 0
        self.available = defaultdict(int, dict.fromkeys(methods, 0))
        self.errors = defaultdict(StockErrors)

    def add(self, actual, estimates):
        observed = np.isfinite(actual)
        self.count += int(observed.sum())
        common = observed.copy()
        for name, estimate in estimates.items():
            valid = np.isfinite(estimate)
            self.available[name] += int((observed & valid).sum())
            common &= valid
        for name, estimate in estimates.items():
            self.errors[name].add(estimate[common] - actual[common])

    def merge(self, other):
        self.count += other.count
        for name, n in other.available.items():
            self.available[name] += n
            self.errors[name].merge(other.errors[name])

    def report(self):
        return {
            "eligible": self.count,
            "methods": {
                name: {
                    "predicted": n,
                    "missing": self.count - n,
                    "coverage_pct": 100 * n / self.count if self.count else None,
                    **self.errors[name].report(),
                }
                for name, n in self.available.items()
            },
        }


def accumulate(scores, batch, names):
    def array(k):
        return batch.column(k).to_numpy(zero_copy_only=False).astype(float, copy=False)

    # 누적량은 해당 방향의 모든 하위 구간이 있어야 한다. 결측은 덧셈에서 그대로 전파된다.
    actual = {k: array("target_" + k) for k in HORIZON.targets}
    predicted = {
        name: {k: array(f"{name}_{k}") for k in HORIZON.targets} for name in names
    }
    for k in HORIZON.targets:
        scores[k].add(actual[k], {name: p[k] for name, p in predicted.items()})
    current = array("current_stock")
    hour = array("start_hour")
    usage = batch.column("usage_group").to_numpy(zero_copy_only=False)
    for minutes in (60, 120):
        totals = {}
        for direction in ("rental", "return"):
            parts = [
                f"{direction}_{a}_{b}" for a, b in HORIZON.intervals if b <= minutes
            ]
            totals[direction] = {
                name: sum(p[k] for k in parts) for name, p in predicted.items()
            }
            scores[f"{direction}_0_{minutes}"].add(
                sum(actual[k] for k in parts), totals[direction]
            )
        stock = array(f"actual_{minutes}")
        estimates = {
            "B01": current,
            **{
                name: np.maximum(
                    current + totals["return"][name] - totals["rental"][name], 0
                )
                for name in names
            },
        }
        scores[f"inventory_{minutes}"].add(stock, estimates)
        net = array(f"net_{minutes}")
        scores[f"inventory_common_{minutes}"].add(
            np.where(np.isfinite(net), stock, np.nan),
            {**estimates, "B02": np.maximum(current + net, 0)},
        )
        for key, (lo, hi) in PERIODS.items():
            scores[f"inventory_{minutes}_{key}"].add(
                np.where((hour >= lo) & (hour < hi), stock, np.nan), estimates
            )
        for group in ("low", "normal", "high", "unknown"):
            scores[f"inventory_{minutes}_{group}"].add(
                np.where(usage == group, stock, np.nan), estimates
            )


def score_keys(db, keys, predictions):
    """피처가 없던 행도 분모에 유지한다. 중복으로 점수에 가중치가 생기면 중단한다."""
    projections = []
    joins = []
    names = []
    for i, path in enumerate(predictions):
        name = f"M{i + 1}"
        # 같은 키가 여러 모델에 중복되면 JOIN 결과가 곱으로 늘어난다.
        if db.execute(
            f"SELECT 1 FROM read_parquet(?) GROUP BY {KEYS} HAVING count(*) > 1 LIMIT 1",
            [str(path)],
        ).fetchone():
            raise ValueError(f"{name} 평가 모델의 대여소·시각 키가 중복됩니다.")
        names.append(name)
        projections.extend(f"{name}.{key} AS {name}_{key}" for key in HORIZON.targets)
        joins.append(
            f"LEFT JOIN (SELECT * FROM read_parquet(?) WHERE station_no BETWEEN ? AND ?) {name} USING ({KEYS})"
        )
    scores = defaultdict(Scores)
    # 한 달에 천만 행 이상인 예측을 여러 개 합치므로 한 번에 읽을 대여소 수를 제한한다.
    selection = " OR ".join(("inventory_60", "inventory_120", *HORIZON.targets))
    stations = db.execute(
        f"""
        SELECT station_no,count(*) FROM read_parquet(?) WHERE {selection}
        GROUP BY station_no ORDER BY station_no""",
        [str(keys)],
    ).fetchall()
    size = max(1, 320 // len(names))
    for i in range(0, len(stations), size):
        group = stations[i : i + size]
        lo, hi = group[0][0], group[-1][0]
        rows = db.sql(
            f"""
            SELECT k.*,hour(k.prediction_at_kst) start_hour, {",".join(projections)}
            FROM (SELECT * FROM read_parquet(?) WHERE ({selection})
                AND station_no BETWEEN ? AND ?) k
            {" ".join(joins)}
        """,
            params=[v for p in (keys, *predictions) for v in (str(p), lo, hi)],
        )
        seen = 0
        for batch in rows.to_arrow_reader(65536):
            seen += batch.num_rows
            accumulate(scores, batch, names)
        # LEFT JOIN이므로 평가 키 수가 증가하는 유일한 경우는 중복 예측이다.
        if seen != sum(n for _, n in group):
            raise ValueError("평가 모델의 대여소·시각 키가 중복됩니다.")
    return scores


def _predict(db, model, source, folder, month):
    # 원본 피처만 사용한다. 추정 0건이나 모델 학습 당시의 정답은 채점에 쓰지 않는다.
    manifest = source.with_name("manifest.json")
    selected = model.training_features is not None
    inputs = (source, manifest) if selected else (source,)
    before = file_versions(inputs)
    info = read_report(manifest, preserve_io=True) if selected else {}
    model.check_features(feature_columns([source]), month, info)
    path, _ = cache_predictions(
        db, folder, source, None, partial(restore_target, db, model, 2), HORIZON.targets
    )
    digest = checksum(source)
    if file_versions(inputs) != before:
        raise ValueError("평가 중 입력 피처가 변경되었습니다.")
    return path, digest


def eligible_model(run) -> bool:
    """지역 필드 도입 전의 서울 모델도 동일한 기준으로 선택·채점한다."""
    return (
        run.horizon == HORIZON
        and run.manifest.get("region") in (None, "seoul")
        and run.manifest.get("target_basis") != LEGACY_ESTIMATED_TARGET_BASIS
        and not run.profile.endswith(LEGACY_ESTIMATED_SUFFIX)
    )


@local_job()
def evaluate_q04(
    folder: Path,
    runs,
    location: Path,
    *,
    operator: Operator | None = None,
    progress=print,
):
    meta = verify(folder)
    months = meta["months"]
    if not runs or len({r.identity for r in runs}) != len(runs):
        raise ValueError("서로 다른 모델을 선택하세요.")
    sources = output_profiles(location)
    operator = operator or Operator.configured()
    report = {
        "operator_id": operator.id,
        "operator_name": operator.name,
        "local_only": bool(meta.get("local_only")),
        "evaluation_id": "q04-" + uuid4().hex[:12],
        "set_id": meta["id"],
        "created_at": datetime.now().astimezone().isoformat(),
        "code": code_version(),
        "models": {},
        "monthly": {},
        "missing_reason": "선택한 피처 키 누락 또는 유효한 예측값 없음",
    }
    combined = defaultdict(Scores)
    with TemporaryDirectory(dir=scratch_root()) as temp:
        scratch = Path(temp)
        models = []
        for i, run in enumerate(runs):
            if not eligible_model(run):
                raise ValueError(
                    "서울 120분 6모델을 선택하세요. 추정 0건 v1은 재학습이 필요합니다."
                )
            evaluation_months(
                run,
                months[0],
                months[-1],
                set(sources.get(run.profile, {})),
                "revalidation",
            )
            key = f"M{i + 1}"
            models.append(snapshot_model(run, scratch / key))
            if run_local_only(run.manifest) or run_local_only(models[-1].manifest):
                report["local_only"] = True
            report["models"][key] = {
                "run": run.version,
                "identity": run.identity,
                "label": run.label,
                "profile": run.profile,
                "target_basis": run.manifest.get("target_basis"),
                "training_months": run.training_months,
                **models[-1].feature_metadata,
                "feature_sha256": {},
            }
        for month in months:
            with (
                TemporaryDirectory(dir=scratch) as work,
                duckdb.connect(
                    config={
                        "threads": 2,
                        "memory_limit": duckdb_memory_limit(),
                        "temp_directory": str(Path(work) / "spill"),
                        "preserve_insertion_order": False,
                    }
                ) as db,
            ):
                predictions = []
                for i, model in enumerate(models):
                    key = f"M{i + 1}"
                    progress(f"{month} · {key} 대여·반납 예측")
                    dest = Path(work) / key
                    dest.mkdir()
                    source = sources[model.profile][month][0]
                    # 결과 공유 여부만 검사한다. 채점 정답은 항상 고정한 Q04에서 읽는다.
                    if not report["local_only"] and input_local_only(source.parent):
                        report["local_only"] = True
                    pred, digest = _predict(db, model, source, dest, month)
                    predictions.append(pred)
                    report["models"][key]["feature_sha256"][month] = digest
                    (dest / "input.parquet").unlink()
                progress(f"{month} · Q04 공통 표본 채점")
                scores = score_keys(db, folder / month / "keys.parquet", predictions)
                report["monthly"][month] = {k: v.report() for k, v in scores.items()}
                for k, value in scores.items():
                    combined[k].merge(value)
    if not any(score.count for score in combined.values()):
        raise ValueError("Q04 실측 평가 표본이 없습니다.")
    # 첫 달도 비어 있을 수 있으므로 전체 기간에서 지표별 비교 방법을 확인한다.
    for month, rows in report["monthly"].items():
        if not rows:
            report["monthly"][month] = {
                key: Scores(score.available).report() for key, score in combined.items()
            }
    report["overall"] = {k: v.report() for k, v in combined.items()}
    verify(folder)
    output = folder / "scores"
    output.mkdir(exist_ok=True)
    dest = output / (report["evaluation_id"] + ".json")
    tmp = dest.with_suffix(".tmp")
    dump(tmp, report)
    tmp.rename(dest)
    return report
