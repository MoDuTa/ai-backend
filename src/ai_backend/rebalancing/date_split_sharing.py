"""공유 Drive의 강화학습 날짜표를 게시·조회하고 저장소 판본과 대조한다."""

import argparse
import json
from datetime import UTC, date, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.core.settings import drive_root
from ai_backend.features.publish_directory import publish_directory
from ai_backend.storage.filesystem import FileStore

from .date_split import (
    DateRole,
    DateSplit,
    SplitDay,
    check_split_version,
    load_registered_split,
)
from .regions import DAEJEON, SEOUL, get_region

ROOT = Path("experiments/reinforcement")
PARQUET = "date_split.parquet"
MANIFEST = "manifest.json"
SCHEMA = pa.schema(
    [
        pa.field("region", pa.string(), nullable=False),
        pa.field("date", pa.date32(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("exclusion_reason", pa.string()),
    ]
)


def _directory(drive: Path, region: str, version: str) -> tuple[FileStore, Path]:
    get_region(region)
    check_split_version(version)
    if not drive.is_dir():
        raise FileNotFoundError(f"공유 Drive의 bike-ai 폴더를 확인하세요. {drive}")
    store = FileStore(drive)
    return store, store.child(ROOT / region / version)


def _rows(split: DateSplit) -> list[dict]:
    return [
        {
            "region": split.region,
            "date": row.day,
            "split": row.role.value,
            "exclusion_reason": row.exclusion_reason,
        }
        for row in split.days
    ]


def _summary(split: DateSplit) -> dict:
    base = {
        "schema_version": DateSplit.SCHEMA_VERSION,
        "region": split.region,
        "version": split.version,
        "first": split.first.isoformat(),
        "last": split.last.isoformat(),
        "counts": {role.value: len(split.dates(role)) for role in DateRole},
    }
    # 동일한 날짜와 역할은 Parquet 작성 환경에 관계없이 같은 식별자를 가진다.
    contents = json.dumps(
        {**base, "days": _rows(split)}, sort_keys=True, default=date.isoformat
    ).encode("utf-8")
    return {**base, "split_id": sha256(contents).hexdigest()}


def _read(store: FileStore, folder: Path, region: str, version: str) -> DateSplit:
    manifest = json.loads(store.checked(folder / MANIFEST).read_bytes())
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != DateSplit.SCHEMA_VERSION
        or manifest.get("region") != region
        or manifest.get("version") != version
    ):
        raise ValueError("공유 날짜표의 스키마·지역·판본이 요청과 다릅니다.")
    content = store.checked(folder / PARQUET).read_bytes()
    if sha256(content).hexdigest() != manifest.get("parquet_sha256"):
        raise ValueError("공유 날짜표의 Parquet 체크섬이 다릅니다.")
    table = pq.read_table(BytesIO(content))
    if not table.schema.equals(SCHEMA):
        raise ValueError("공유 날짜표의 Parquet 열이 명세와 다릅니다.")
    rows = table.to_pylist()
    if any(row["region"] != region for row in rows):
        raise ValueError("공유 날짜표에 다른 지역의 날짜가 있습니다.")
    split = DateSplit(
        region,
        version,
        date.fromisoformat(manifest["first"]),
        date.fromisoformat(manifest["last"]),
        tuple(
            SplitDay(row["date"], row["split"], row["exclusion_reason"]) for row in rows
        ),
    )
    if any(manifest.get(key) != value for key, value in _summary(split).items()):
        raise ValueError("공유 날짜표의 날짜 수 또는 내용 식별자가 다릅니다.")
    return split


def load_shared_split(drive: Path, region: str, version: str = "v001") -> DateSplit:
    """Drive의 두 파일을 대조하고 유효한 날짜표를 반환한다."""
    store, folder = _directory(drive, region, version)
    return _read(store, folder, region, version)


def _verify(split: DateSplit, expected: DateSplit) -> None:
    if split != expected:
        raise ValueError(
            f"같은 지역·판본의 날짜표 내용이 다릅니다. {expected.region} {expected.version}"
        )


def publish_date_split(drive: Path, split: DateSplit) -> Path:
    """완성한 판본을 게시하고 이미 같은 내용이 있으면 재사용한다."""
    store, destination = _directory(drive, split.region, split.version)
    if destination.exists():
        _verify(_read(store, destination, split.region, split.version), split)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".split-") as temporary:
        staged = store.checked(Path(temporary))
        table = pa.Table.from_pylist(_rows(split), schema=SCHEMA)
        payload = BytesIO()
        pq.write_table(table, payload)
        content = payload.getvalue()
        (staged / PARQUET).write_bytes(content)
        manifest = {
            **_summary(split),
            "parquet_sha256": sha256(content).hexdigest(),
            "published_at": datetime.now(UTC).isoformat(),
        }
        (staged / MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _verify(_read(store, staged, split.region, split.version), split)
        try:
            publish_directory(staged, destination)
        except OSError:
            if not destination.is_dir():
                raise
            _verify(load_shared_split(drive, split.region, split.version), split)
    return destination


def verify_registered_split(
    drive: Path, region: str, version: str = "v001"
) -> DateSplit:
    """같은 이름의 판본이라도 로컬 등록일과 내용이 다르면 거부한다."""
    expected = load_registered_split(region, version)
    shared = load_shared_split(drive, region, version)
    _verify(shared, expected)
    return shared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "show", "verify"))
    parser.add_argument("--region", choices=(SEOUL, DAEJEON), required=True)
    parser.add_argument("--version", default="v001")
    parser.add_argument("--drive-root", type=Path, help="공유 Drive의 bike-ai 경로")
    args = parser.parse_args()
    drive = drive_root(args.drive_root)
    if drive is None:
        parser.error("--drive-root 또는 MODUTA_DRIVE_ROOT가 필요합니다.")
    try:
        if args.action == "publish":
            publish_date_split(drive, load_registered_split(args.region, args.version))
        if args.action == "show":
            split = load_shared_split(drive, args.region, args.version)
        else:
            split = verify_registered_split(drive, args.region, args.version)
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        parser.error(str(exc))
    report = _summary(split)
    if args.action == "show":
        report["days"] = _rows(split)
    print(json.dumps(report, ensure_ascii=True, indent=2, default=date.isoformat))


if __name__ == "__main__":
    main()
