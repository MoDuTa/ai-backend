"""기상청 초단기실황 ZIP을 대전 대여소 격자별 시간 관측표로 변환합니다."""

import argparse
import calendar
import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.rental_10min import publish
from ai_backend.scratch import scratch_root

FIELDS = {
    "기온": "temperature_c",
    "강수": "precipitation_1h_mm",
    "습도": "relative_humidity_pct",
    "풍속": "wind_speed_ms",
    "강수형태": "precipitation_type",
}
HEADER = re.compile(
    r"format:\s*day\(UTC\),hour\(UTC\),value,day\(KST\),hour\(KST\)"
    r"\s+location:(\d+)_(\d+)\s+Start\s*:\s*(\d{6})01"
)
BLOCK = re.compile(r"Start\s*:\s*(\d{6})01")
GRID = ["nx", "ny"]
SOURCE = ["weather_nx", "weather_ny"]
KEY = [*GRID, "observed_at_kst"]


def clean(element: str, value: float) -> float:
    # 대전 원본의 요소별 결측 코드. 영하 1도와 무강수 0은 관측값이다.
    if value == (-50 if element == "기온" else -1):
        return math.nan
    if not math.isfinite(value) or (element != "기온" and value < 0):
        raise ValueError(f"잘못된 관측값 {element}={value}")
    if (element == "습도" and value > 100) or (
        element == "강수형태" and value not in range(8)
    ):
        raise ValueError(f"범위 밖 관측값 {element}={value}")
    return value


def ingest(raw: bytes, name: str, start: datetime, arrays: dict) -> dict:
    """월별 Start 블록의 UTC 일·시를 배열 위치로 바꾸고 KST 열과 대조한다."""
    element = Path(name).stem.split("_")[-3]
    column = FIELDS[element]
    cell = None
    last_day = offset = 0
    rows = duplicates = 0
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if match := HEADER.fullmatch(line):
            xy = int(match[1]), int(match[2])
            if cell is not None and cell != xy:
                raise ValueError(f"{name}: 도중에 격자가 변경됨")
            cell = xy
            values, seen = arrays[cell, column]
            month = match[3]
        elif cell is None:
            raise ValueError(f"{name}: 헤더 또는 UTC/KST 열 확인 필요")
        elif match := BLOCK.fullmatch(line):
            month = match[1]
        else:
            day, hour, token, kday, khour = line.split(",")
            day, hour = int(day), int(hour)
            # 포털의 KST 일자는 UTC 월말 밤에 32일 등으로 표기될 수 있다.
            if not (1 <= day <= last_day and hour in range(0, 2400, 100)):
                raise ValueError(f"{name}:{number} UTC 오류")
            rollover, expected = divmod(hour + 900, 2400)
            if (int(kday), int(khour)) != (day + rollover, expected):
                raise ValueError(f"{name}:{number} KST 불일치")
            i = offset + (day - 1) * 24 + hour // 100
            if not 0 <= i < len(values):
                raise ValueError(f"{name}:{number} 지정한 UTC 범위 밖")
            value = clean(element, float(token))
            # 중복 블록을 합치되 서로 다른 관측값을 임의로 선택하지 않는다.
            if seen[i]:
                if values[i] != value and not (
                    math.isnan(values[i]) and math.isnan(value)
                ):
                    raise ValueError(f"{name}:{number} 중복값 충돌")
                duplicates += 1
            values[i], seen[i] = value, True
            rows += 1
            continue
        first = datetime.strptime(month, "%Y%m")
        last_day = calendar.monthrange(first.year, first.month)[1]
        offset = (first - start) // timedelta(hours=1)
    if not rows:
        raise ValueError(f"{name}: 빈 파일")
    return {
        "member": name,
        "grid": cell,
        "field": column,
        "rows": rows,
        "duplicates": duplicates,
    }


def run(
    folder: Path,
    mapping: Path,
    output: Path,
    start: datetime,
    end: datetime,
    overwrite: bool = False,
):
    if (
        any(t.tzinfo or t.minute or t.second or t.microsecond for t in (start, end))
        or start >= end
    ):
        raise ValueError("UTC 시작·종료 정각을 확인하세요.")
    mapping_hash = checksum(mapping)
    cells = pd.read_csv(mapping, usecols=GRID + SOURCE, dtype="int32")
    if cells.empty or cells.duplicated(GRID).any():
        raise ValueError("격자 매핑이 비었거나 중복되었습니다.")
    sources = sorted(set(cells[SOURCE].itertuples(index=False, name=None)))
    cells["is_proxy"] = (cells.nx != cells.weather_nx) | (cells.ny != cells.weather_ny)
    hours = pd.date_range(start, end, freq="h", inclusive="left") + timedelta(hours=9)
    # seen을 별도로 두어 행 자체가 빠진 경우와 결측 코드가 있는 행을 구분한다.
    arrays = {
        (cell, field): (np.full(len(hours), np.nan), np.zeros(len(hours), dtype=bool))
        for cell in sources
        for field in FIELDS.values()
    }
    archives = sorted(folder.glob("[0-9][0-9][0-9][0-9]/*.zip"))
    if not archives:
        raise FileNotFoundError(f"{folder}/YYYY/*.zip")
    inputs = []
    for i, path in enumerate(archives, 1):
        print(f"[{i}/{len(archives)}] {path.name}", flush=True)
        digest = checksum(path)
        with ZipFile(path, metadata_encoding="cp949") as z:
            members = [
                ingest(z.read(info), info.filename, start, arrays)
                for info in z.infolist()
                if info.filename.lower().endswith(".csv")
            ]
        inputs.append(
            {
                "path": path.relative_to(folder).as_posix(),
                "sha256": digest,
                "members": members,
            }
        )
    panels = []
    for cell in sources:
        frame = pd.DataFrame(
            {"observed_at_kst": hours, "weather_nx": cell[0], "weather_ny": cell[1]}
        )
        for field in FIELDS.values():
            values, seen = arrays[cell, field]
            if not seen.all():
                raise ValueError(
                    f"{cell} {field} 누락 {hours[~seen][0]} KST 외 총 {(~seen).sum()}시간"
                )
            frame[field] = values
        panels.append(frame)
    direct = pd.concat(panels, ignore_index=True)
    direct["precipitation_type"] = direct["precipitation_type"].astype("UInt8")
    # 대체 격자는 같은 관측을 재사용한다. 통계는 복제 전·후를 구분한다.
    result = cells.merge(direct, on=SOURCE, how="inner").sort_values(KEY)
    if len(result) != len(hours) * len(cells) or result.duplicated(KEY).any():
        raise ValueError("대여소 격자 × 시각 키 검증 실패")
    report = {
        "provider": "기상청",
        "dataset": "초단기실황",
        "source_url": "https://data.kma.go.kr/data/rmt/rmtList.do?code=400&pgmNo=570",
        "utc_half_open": [str(start), str(end)],
        "kst_first": str(hours[0]),
        "kst_last": str(hours[-1]),
        "keys": KEY,
        "hours": len(hours),
        "source_grids": len(sources),
        "grids": len(cells),
        "mapping_sha256": mapping_hash,
        "mapping": cells.to_dict("records"),
        "script_sha256": checksum(Path(__file__)),
        "inputs": inputs,
        "duplicates": sum(m["duplicates"] for a in inputs for m in a["members"]),
        "source_nulls": direct[list(FIELDS.values())].isna().sum().to_dict(),
        "outputs": {},
    }
    with TemporaryDirectory(dir=scratch_root()) as tmp:
        work = Path(tmp)
        for year, frame in result.groupby(result.observed_at_kst.dt.year):
            path = work / f"{year}.parquet"
            frame.to_parquet(path, index=False, compression="zstd")
            report["outputs"][path.name] = {
                "rows": len(frame),
                "sha256": checksum(path),
                "nulls": frame[list(FIELDS.values())].isna().sum().to_dict(),
            }
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if checksum(mapping) != mapping_hash or any(
            checksum(folder / item["path"]) != item["sha256"] for item in inputs
        ):
            raise ValueError("처리 중 기상 ZIP 또는 격자 매핑이 변경되었습니다.")
        publish(
            [*sorted(work.glob("*.parquet")), manifest],
            output,
            overwrite,
            lock_name=".weather_hourly.lock",
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--start-utc", type=datetime.fromisoformat, default="2022-07-01"
    )
    parser.add_argument(
        "--end-utc",
        type=datetime.fromisoformat,
        default="2026-12-01",
        help="종료 시각 제외",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(
        args.folder,
        args.mapping,
        args.output_dir,
        args.start_utc,
        args.end_utc,
        args.overwrite,
    )
