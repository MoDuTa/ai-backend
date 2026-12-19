"""서울 실시간 건별 스냅샷에서 대여 월별 거래와 최초 관측 지연을 계산한다."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.collection.audit import timestamp
from ai_backend.collection.rows import page_rows
from ai_backend.collection.sources import KST
from ai_backend.preprocessing.publication import (
    inspect_publication,
    publish_group,
    recover_publication,
)

LOCK = ".rental_history.lock"

STAMP = pa.timestamp("us", tz="Asia/Seoul")
SCHEMA = pa.schema(
    [
        ("bike_id", pa.string()),
        ("rent_station_no", pa.string()),
        ("rent_at", STAMP),
        ("return_station_no", pa.string()),
        ("return_at", STAMP),
        ("use_minutes", pa.int64()),
        ("use_distance", pa.float64()),
        ("collected_at", STAMP),
        ("rent_first_seen_at", STAMP),
        ("return_first_seen_at", STAMP),
        ("rent_delay_seconds", pa.float64()),
        ("return_delay_seconds", pa.float64()),
    ]
)


def _validate_month(month):
    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError("YYYY-MM을 지정하세요.")
    return datetime.strptime(month, "%Y-%m").date()


def recover(output: Path, month: str, *, expected: str) -> bool:
    _validate_month(month)
    folder = output / "seoul/rental_history"
    plan = inspect_publication(folder)
    if plan is None:
        return False
    if not plan.changes:
        raise ValueError(
            "월을 확인할 게시 기록이 없습니다. publication --inspect로 임시 폴더를 확인하세요."
        )
    if plan.changes.keys() != {Path(f"{month}.parquet"), Path(f"{month}.delays.json")}:
        raise ValueError("중단된 이전 게시와 같은 파일 목록의 월을 지정하세요.")
    # 월 검사 후 다른 게시로 바뀌어도 같은 월의 새 작업을 취소하지 않는다.
    if plan.token != expected:
        raise ValueError(
            "복구 대상이 일치하지 않습니다. publication --inspect로 다시 확인하세요."
        )
    return recover_publication(folder, expected=expected)


def _files(root, month):
    first = _validate_month(month)
    following = (first + timedelta(days=32)).replace(day=1)
    groups = defaultdict(list)
    # 대여일로 묶는다. 다음 달 1일의 중복 조회와 전날 보정까지 같은 달에 합친다.
    folder = root / "seoul/rental_history"
    for offset in range((following - first).days + 1):
        day = folder / str(first + timedelta(days=offset))
        for path in day.glob(f"*/{first:%Y%m}??_??.json.gz"):
            hour = datetime.strptime(path.name, "%Y%m%d_%H.json.gz").replace(tzinfo=KST)
            groups[hour].append(path)
    if not groups:
        raise ValueError(f"{month} 대여이력 원본이 없습니다.")
    return groups


def _read(path, hour):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        data = json.load(stream)
    if data["schema_version"] != 1 or not data["pages"]:
        raise ValueError(f"지원하지 않는 대여이력 스냅샷: {path}")
    total = data["pages"][0]["response"]["total"]
    seen = set()
    for page in data["pages"]:
        obj = page["response"]
        if obj["total"] != total or timestamp(obj["rental_hour"]) != hour:
            raise ValueError(f"대여 시각 또는 페이지 총건수 불일치: {path}")
        for row in page_rows("seoul/rental_history", page):
            rented = timestamp(row["rent_at"])
            returned = timestamp(row["return_at"]) if row["return_at"] else None
            received = row["collected_at"]
            first_rent = (
                timestamp(row.pop("rent_first_seen_at"))
                if "rent_first_seen_at" in row
                else received
            )
            key = row["bike_id"], rented, row["rent_station_no"]
            if (
                key in seen
                or not key[0]
                or not key[2]
                or not hour <= rented < hour + timedelta(hours=1)
                or received.tzinfo is None
                or not rented <= first_rent <= received
                or bool(returned) != bool(row["return_station_no"])
                or (returned and not rented <= returned <= received)
            ):
                raise ValueError(f"대여이력 중복 또는 값 오류: {path}")
            seen.add(key)
            yield key, {**row, "rent_at": rented, "return_at": returned}, first_rent
    if len(seen) != total:
        raise ValueError(f"대여이력 페이지 누락: {path}")


def _merge(paths, hour):
    # 한 대여 시간대만 메모리에 둔다. 파일 순서와 실제 응답 수신 순서는 다를 수 있다.
    rides = {}
    conflicts = set()
    for path in sorted(paths):
        for key, row, first_rent in _read(path, hour):
            received = row["collected_at"]
            old = rides.get(key)
            if old is None:
                rides[key] = {
                    **row,
                    "rent_first_seen_at": first_rent,
                    "return_first_seen_at": received if row["return_at"] else None,
                }
                continue
            old["rent_first_seen_at"] = min(old["rent_first_seen_at"], first_rent)
            if row["return_at"]:
                first = old["return_first_seen_at"]
                if first and (row["return_at"], row["return_station_no"]) != (
                    old["return_at"],
                    old["return_station_no"],
                ):
                    conflicts.add(key)
                old["return_first_seen_at"] = (
                    min(first, received) if first else received
                )
            # 확정 반납을 뒤늦게 도착한 미반납 행으로 덮어쓰지 않는다.
            if (bool(row["return_at"]), received) > (
                bool(old["return_at"]),
                old["collected_at"],
            ):
                old.update(row)
    # 회차 순서나 이후의 같은 응답에 관계없이 충돌한 거래의 대여만 인정한다.
    for key in conflicts:
        rides[key].update(
            return_at=None,
            return_station_no=None,
            return_first_seen_at=None,
            use_minutes=None,
            use_distance=None,
        )
    for row in rides.values():
        for event in ("rent", "return"):
            first = row[f"{event}_first_seen_at"]
            row[f"{event}_delay_seconds"] = (
                (first - row[f"{event}_at"]).total_seconds() if first else None
            )
    return list(rides.values()), len(conflicts)


def _delays(path):
    result = {}
    with duckdb.connect() as db:
        for event in ("rent", "return"):
            column = event + "_delay_seconds"
            count, median, p95, within = db.execute(
                f"""
                SELECT count({column}), median({column}), quantile_cont({column},0.95),
                       count(*) FILTER (WHERE {column} <= 600)
                FROM read_parquet(?)
            """,
                [str(path)],
            ).fetchone()
            result[event] = {
                "samples": count,
                "median_seconds": median,
                "p95_seconds": p95,
                "within_10min": within,
                "within_10min_pct": 100 * within / count if count else None,
            }
    return result


def convert(root: Path, month: str, output: Path, *, overwrite=False):
    groups = _files(root, month)
    destination = output / "seoul/rental_history"
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{month}.parquet"
        report = Path(tmp) / f"{month}.delays.json"
        return_conflicts = 0
        with pq.ParquetWriter(path, SCHEMA, compression="zstd") as writer:
            for hour, paths in sorted(groups.items()):
                records, conflicts = _merge(paths, hour)
                return_conflicts += conflicts
                if records:
                    writer.write_table(pa.Table.from_pylist(records, schema=SCHEMA))
        result = {
            "rental_month": month,
            "snapshots": sum(map(len, groups.values())),
            "rental_hours": len(groups),
            "return_conflicts": return_conflicts,
            **_delays(path),
        }
        result["pending_returns"] = (
            result["rent"]["samples"] - result["return"]["samples"]
        )
        report.write_text(json.dumps(result, indent=2), encoding="utf8")
        publish_group(
            {Path(p.name): p for p in (path, report)},
            destination,
            overwrite,
            LOCK,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="MoDuTa-Realtime 원본 루트")
    parser.add_argument(
        "--recover", metavar="YYYY-MM", help="해당 월의 중단된 게시만 복구"
    )
    parser.add_argument(
        "--expect", metavar="SHA256", help="publication --inspect에서 확인한 값"
    )
    parser.add_argument("month", nargs="?", help="대여 월 YYYY-MM (KST)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.recover is not None:
        if args.root is not None or args.month is not None or args.overwrite:
            parser.error("--recover는 --output, --expect와 함께 사용하세요.")
        if not args.expect:
            parser.error(
                "publication --inspect로 대상을 확인한 뒤 --expect를 지정하세요."
            )
        try:
            recovered = recover(args.output, args.recover, expected=args.expect)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps({"month": args.recover, "recovered": recovered}))
        return
    if args.expect is not None:
        parser.error("--expect는 --recover와 함께 사용하세요.")
    if args.root is None or args.month is None:
        parser.error("원본 경로와 대여 월을 지정하세요.")
    print(
        json.dumps(
            convert(args.root, args.month, args.output, overwrite=args.overwrite),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
