"""서울 워크플로우의 원본 정제. 대전은 별도 정제를 마친 입력을 사용한다."""

from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.data_versions import file_versions
from ai_backend.features.registry import (
    RECENT_INPUT_GROUPS,
    RECENT_USAGE,
    RENTAL_COUNTS,
    SDOT_FEATURE_FILE,
)
from ai_backend.preprocessing.recent_usage import build_recent_usage
from ai_backend.preprocessing.rental_10min import (
    csv_streams,
    input_files,
    publish,
    stage_counts,
    write_months,
)
from ai_backend.preprocessing.sdot import refresh_foot_traffic
from ai_backend.scratch import scratch_root
from ai_backend.storage.inputs import input_path


def aggregate_rental_month(drive: Path, month: str) -> None:
    first = date.fromisoformat(f"{month}-01")
    before = first - timedelta(days=1)
    root = input_path(drive, "raw/bike/seoul/rental_history")
    folders = [root / str(year) for year in sorted({before.year, first.year})]
    paths = input_files([folder for folder in folders if folder.is_dir()])
    # 직전 달 원본이 있는 경우 해당 달 대여분의 반납도 포함합니다.
    previous = before.isoformat()[:7]
    with closing(
        csv_streams(paths, months={previous}, require_months=False)
    ) as streams:
        with_previous = next(streams, None) is not None
    sources = {month, previous} if with_previous else {month}
    january = first if first.month == 1 and with_previous else None
    with TemporaryDirectory(prefix="workflow-rentals-", dir=scratch_root()) as scratch:
        work = Path(scratch)
        versions = file_versions(tuple(paths))
        months = stage_counts(
            paths, work, 250_000, month, month, january=january, source_months=sources
        )
        if month not in months:
            raise ValueError(f"{month} 원본에서 정제할 대여·반납 실적이 없습니다.")
        outputs = write_months(work, months)
        if file_versions(tuple(paths)) != versions:
            raise ValueError("대여·반납 집계 중 원본이 변경됐습니다.")
        publish(outputs, input_path(drive, RENTAL_COUNTS), False)


def prepare_seoul_inputs(
    drive: Path, month: str, features: tuple[str, ...], *, prepare_missing: bool
) -> list[str]:
    rental = input_path(drive, RENTAL_COUNTS) / f"{month}.parquet"
    sdot = input_path(drive, SDOT_FEATURE_FILE.format(month=month))
    created = []
    if not rental.exists() and prepare_missing:
        aggregate_rental_month(drive, month)
        created.append("10분 대여·반납")
    if (
        prepare_missing
        and set(features).intersection(RECENT_INPUT_GROUPS)
        and not input_path(drive, RECENT_USAGE.format(month=month)).exists()
    ):
        build_recent_usage(drive, month)
        created.append("직전 10·30·60분 대여·반납량")
    if "population_sdot" in features and refresh_foot_traffic(
        drive, month, sdot.parent.parent, prepare_missing=prepare_missing
    ):
        created.append("S-DoT")
    return created
