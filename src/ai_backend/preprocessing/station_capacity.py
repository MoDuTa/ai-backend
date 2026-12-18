"""서울 대여소 기준판의 LCD·QR 설치 수량을 월별 학습용 거치대 수로 정리합니다."""

import argparse
import csv
import re
from collections import defaultdict
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from openpyxl import load_workbook

from ai_backend.features.data_versions import file_versions
from ai_backend.features.registry import SOURCES, STATION_CAPACITY, STATION_SNAPSHOTS
from ai_backend.preprocessing.rental_10min import publish
from ai_backend.storage.inputs import input_path


def source_rows(path: Path) -> Iterator[tuple | list]:
    if path.suffix.lower() == ".csv":
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp949")
        yield from csv.reader(text.splitlines(keepends=True))
    else:
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            yield from book.active.values
        finally:
            book.close()


def rack_count(lcd: int | None, qr: int | None, mode: str) -> int | None:
    # 전환기에는 단일 방식인데도 두 열에 같은 수량이 기재된 대여소가 있습니다.
    if mode == "LCD":
        return lcd
    if mode == "QR":
        return qr
    # 혼합 방식은 한쪽 수량이 없으면 총량을 알 수 없습니다.
    if set(mode.split(",")) == {"LCD", "QR"} and lcd is not None and qr is not None:
        return lcd + qr
    return None


def read_capacity(path: Path) -> dict[str, tuple]:
    result = {}
    lcd_index = qr_index = mode_index = None
    for row in source_rows(path):
        if not row:
            continue
        number = str(row[0]).strip()
        if not number.isdecimal():
            labels = [re.sub(r"\s+", "", str(value)).upper() for value in row]
            if "LCD" in labels and "QR" in labels:
                lcd_index, qr_index = labels.index("LCD"), labels.index("QR")
            if "운영방식" in labels:
                mode_index = labels.index("운영방식")
            continue
        if lcd_index is None or qr_index is None or mode_index is None:
            raise ValueError(f"{path.name}의 LCD·QR·운영 방식 열을 확인하세요.")
        number = str(int(number))
        if number in result or len(row) <= max(lcd_index, qr_index, mode_index):
            raise ValueError(f"{path.name}의 대여소 {number} 중복 또는 열 누락")
        counts = []
        for index in (lcd_index, qr_index):
            value = "" if row[index] is None else str(row[index]).strip()
            if value and not value.isdecimal():
                raise ValueError(f"{path.name}의 대여소 {number} 수량 오류: {value}")
            counts.append(int(value) if value else None)
        mode = re.sub(r"\s+", "", str(row[mode_index] or "")).upper()
        lcd, qr = counts
        result[number] = (lcd, qr, mode, rack_count(lcd, qr, mode))
    return result


def build_capacity(drive: Path, *, overwrite: bool = False) -> Path:
    """격자 기준판의 원본 파일명으로 연결해 같은 기준월·게시일의 수량만 저장합니다."""
    snapshots = input_path(drive, STATION_SNAPSHOTS)
    raw = input_path(drive, Path(SOURCES["station_source"].pattern).parent)
    output = input_path(drive, STATION_CAPACITY)
    before = file_versions((snapshots,))
    groups = defaultdict(list)
    seen = set()
    with snapshots.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["source_file"]
            if Path(name).name != name or Path(name).suffix.lower() not in {
                ".xlsx",
                ".csv",
            }:
                raise ValueError(f"대여소 원본 파일명을 확인하세요: {name}")
            month = row["snapshot_month"]
            published = date.fromisoformat(row["portal_modified_date"])
            number = str(int(row["station_no"]))
            if (month, number) in seen:
                raise ValueError(f"중복 대여소: {month} / {number}")
            seen.add((month, number))
            groups[raw / name].append((month, published, number))
    if not groups:
        raise ValueError("대여소 기준판에 행이 없습니다.")

    versions = file_versions(tuple(groups))
    missing = 0
    with TemporaryDirectory(prefix="station-capacity-") as temp:
        staged = Path(temp) / output.name
        with staged.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "snapshot_month",
                    "portal_modified_date",
                    "station_no",
                    "lcd_count",
                    "qr_count",
                    "operation_mode",
                    "rack_count",
                    "source_file",
                ]
            )
            for path, stations in groups.items():
                counts = read_capacity(path)
                for month, published, number in stations:
                    if number not in counts:
                        raise ValueError(
                            f"{path.name}에서 대여소 {number}를 찾을 수 없습니다."
                        )
                    lcd, qr, mode, total = counts[number]
                    missing += total is None
                    writer.writerow(
                        [month, published, number, lcd, qr, mode, total, path.name]
                    )
        if (
            file_versions((snapshots,)) != before
            or file_versions(tuple(groups)) != versions
        ):
            raise ValueError("정제 중 대여소 원본이 변경됐습니다. 다시 실행하세요.")
        publish([staged], output.parent, overwrite, lock_name=".station_capacity.lock")
    print(f"기준판 {len(groups)}개 · {len(seen):,}행 · 거치대 수 결측 {missing:,}행")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument(
        "--overwrite", action="store_true", help="기존 거치대 정제본 교체"
    )
    args = parser.parse_args()
    try:
        build_capacity(args.drive_root, overwrite=args.overwrite)
    except (OSError, ValueError, KeyError, csv.Error, BadZipFile) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
