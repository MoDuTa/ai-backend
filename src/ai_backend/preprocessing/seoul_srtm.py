"""서울 대여소 기준판별 좌표에서 NASA SRTMGL1 v003 고도(m)를 추출한다."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.rental_10min import publish
from ai_backend.storage.inputs import comparable_key, comparable_sources, input_path

PRODUCT = "SRTMGL1.003"
RAW = Path("raw/terrain/srtm") / PRODUCT
STATIONS = Path("processed/bike/seoul/station/station_weather_grid_snapshots.csv")
OUTPUT = Path("processed/bike/seoul/station_elevation/srtm")
TILES = {126: "N37E126", 127: "N37E127"}
KEYS = ["snapshot_month", "station_no"]
SIDE = 3601
NODATA = -32768


def read_tile(path: Path, tile: str) -> np.ndarray:
    """HGT는 북서쪽부터 시작하는 빅엔디언 부호 있는 16비트 정수 배열이다."""
    with ZipFile(path) as archive:
        member = archive.getinfo(f"{tile}.hgt")
        if member.file_size != SIDE * SIDE * 2:
            raise ValueError(f"{tile}: SRTMGL1 격자 크기 불일치")
        return np.frombuffer(archive.read(member), dtype=">i2").reshape(SIDE, SIDE)


def station_points(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["station_no"] = df.station_no.str.strip().str.lstrip("0")
    if (
        df.empty
        or df[KEYS].isna().any().any()
        or df.station_no.eq("").any()
        or df.duplicated(KEYS).any()
    ):
        raise ValueError("기준월과 대여소 번호의 누락 또는 중복")
    # 월별 학습셋의 station_query와 동일하게 기준판 전체의 최종 게시일을 쓴다.
    month = pd.to_datetime(df.snapshot_month, format="%Y-%m")
    published = pd.to_datetime(df.portal_modified_date, format="%Y-%m-%d")
    next_day = published.groupby(df.snapshot_month).transform("max") + pd.Timedelta(
        days=1
    )
    if next_day.isna().any():
        raise ValueError("게시일이 없는 대여소 기준판")
    df["available_from"] = month.where(month > next_day, next_day).dt.date
    for col in ("latitude", "longitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[
        ["snapshot_month", "available_from", "station_no", "latitude", "longitude"]
    ].copy()


def extract(
    points: pd.DataFrame, grids: dict[int, np.ndarray], *, tiles=TILES
) -> pd.DataFrame:
    df = points.copy()
    lat, lon = df.latitude, df.longitude
    valid = lat.between(-90, 90) & lon.between(-180, 180)
    df["elevation_m"] = pd.Series(index=df.index, dtype="Int16")
    df["source_tile"] = pd.Series(index=df.index, dtype="str")
    df["elevation_status"] = np.where(valid, "outside_coverage", "invalid_coordinate")
    for west, tile in tiles.items():
        # 북반구 타일 이름의 위도는 남쪽 경계다. 첫 행은 북쪽 경계에서 시작한다.
        south = int(tile[1:3])
        # 경도 127도 경계는 동쪽 타일에만 배정한다. 3601개 표본 사이 간격은 3600개다.
        mask = lat.between(south, south + 1, inclusive="left") & lon.between(
            west, west + 1, inclusive="left"
        )
        # 반 칸 경계의 부동소수점 오차를 제거한다. 동률이면 남쪽·동쪽 표본을 쓴다.
        rows = np.floor(((south + 1 - lat[mask]) * (SIDE - 1)).round(9) + 0.5).astype(
            int
        )
        cols = np.floor(((lon[mask] - west) * (SIDE - 1)).round(9) + 0.5).astype(int)
        heights = pd.Series(
            grids[west][rows, cols].astype("int16"), index=rows.index, dtype="Int16"
        )
        df.loc[mask, "source_tile"] = tile
        # 해발 0m와 음수는 유효값이다. 결측 표지만 NULL로 둔다.
        df.loc[mask, "elevation_m"] = heights.mask(heights == NODATA)
        df.loc[mask, "elevation_status"] = np.where(heights == NODATA, "nodata", "ok")
    return df


def build(root: Path) -> dict:
    return build_region(
        root,
        region="seoul",
        stations=input_path(root, STATIONS).relative_to(root),
        output=input_path(root, OUTPUT).relative_to(root),
        raw=input_path(root, RAW).relative_to(root),
        tiles=TILES,
        load_points=station_points,
        availability="max(snapshot month start, last publication date + 1 day), KST",
    )


def _same_seoul_report(path: Path, report: dict) -> bool:
    """이전한 서울 보고서의 경로만 비교용으로 변환하고 원본은 유지한다."""
    def normalized(data):
        return {
            **data,
            "inputs": comparable_sources(data["inputs"]),
            "raw_manifest": comparable_key(data["raw_manifest"]),
            "output": comparable_key(data["output"]),
        }

    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        return normalized(stored) == normalized(report)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def build_region(
    root: Path,
    *,
    region,
    stations,
    output,
    tiles,
    load_points,
    availability,
    extra_inputs=(),
    raw=RAW,
) -> dict:
    """지역별로 준비한 위치 표에 같은 SRTM 표본 추출·무결성 검사를 적용한다."""
    inputs = {
        path.as_posix(): checksum(root / path) for path in (stations, *extra_inputs)
    }
    grids, sources = {}, []
    for west, tile in tiles.items():
        name = f"{tile}.SRTMGL1.hgt"
        path = root / raw / f"{name}.zip"
        digest = checksum(path)
        inputs[(raw / path.name).as_posix()] = digest
        grids[west] = read_tile(path, tile)
        sources.append(
            {
                "file": path.name,
                "sha256": digest,
                "bytes": path.stat().st_size,
                "url": f"https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/{PRODUCT}/{name}/{path.name}",
                "member": f"{tile}.hgt",
                "nodata_count": int((grids[west] == NODATA).sum()),
            }
        )
    receipt = {
        "provider": "NASA LP DAAC",
        "product": PRODUCT,
        "doi": "https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003",
        "region": region,
        "requested_tiles": list(tiles.values()),
        "observation_month": "2000-02",
        "spacing_arcsec": 1,
        "nodata": NODATA,
        "files": sources,
    }
    df = extract(load_points(root / stations), grids, tiles=tiles)
    if any(checksum(root / path) != digest for path, digest in inputs.items()):
        raise ValueError("고도 추출 중 원본 또는 대여소 기준판이 바뀌었습니다.")
    if df.elevation_m.isna().all():
        raise ValueError("유효한 대여소 고도가 없습니다.")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        parquet = work / "station_elevation.parquet"
        df.to_parquet(parquet, index=False, compression="zstd")
        report = {
            "region": region,
            "product": PRODUCT,
            "raw_manifest": (raw / "manifest.json").as_posix(),
            "inputs": inputs,
            "output": (output / parquet.name).as_posix(),
            "sha256": checksum(parquet),
            "keys": KEYS,
            "unit": "m",
            "method": "nearest SRTMGL1 posting (WGS84)",
            "available_from": availability,
            "rows": len(df),
            "stations": int(df.station_no.nunique()),
            "duplicate_keys": int(df.duplicated(KEYS).sum()),
            "nulls": int(df.elevation_m.isna().sum()),
            "min_m": int(df.elevation_m.min()),
            "max_m": int(df.elevation_m.max()),
            "status_counts": df.elevation_status.value_counts().to_dict(),
            "tile_counts": df.source_tile.value_counts().to_dict(),
            "snapshots": [
                {
                    "month": month,
                    "available_from": group.available_from.iloc[0].isoformat(),
                    "rows": len(group),
                    "nulls": int(group.elevation_m.isna().sum()),
                }
                for month, group in df.groupby("snapshot_month")
            ],
        }
        # 동일한 결과는 재사용하고 변경된 파일은 자동으로 덮어쓰지 않는다.
        pending = []
        for folder, metadata, files in [
            (raw, receipt, []),
            (output, report, [parquet]),
        ]:
            manifest = work / folder / "manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            for file in [*files, manifest]:
                dest = root / folder / file.name
                if not dest.exists():
                    pending.append((file, dest.parent))
                elif checksum(dest) != checksum(file):
                    if (
                        region == "seoul" and folder == output and file == manifest
                        and _same_seoul_report(dest, report)
                    ):
                        continue
                    raise FileExistsError(f"기존 파일과 내용이 다릅니다: {dest}")
        for file, folder in pending:
            publish([file], folder, overwrite=False, lock_name=".srtm.lock")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    result = build(parser.parse_args().drive_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
