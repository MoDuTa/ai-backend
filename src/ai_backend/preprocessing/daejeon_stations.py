"""타슈 월별 위치·이용 근거와 공식 기준일별 대여소 목록을 분리해 보관한다."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.preprocessing.rental_10min import publish
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.scratch import scratch_root

KEY = ["snapshot_month", "station_no"]
DISTRICTS = {"동구", "중구", "서구", "대덕구", "유성구"}


def check_ids(table, keys):
    if (
        table.empty
        or table[keys].isna().any().any()
        or table.duplicated(keys).any()
        or not table.station_no.str.fullmatch(r"ST[0-9]+").all()
    ):
        raise ValueError(f"대여소 키 누락·중복 또는 ID 형식 오류: {keys}")


def official(city_csv: Path, nationwide: Path) -> pd.DataFrame:
    """기준일이 다른 두 목록은 월별 거래에 소급하지 않는다."""
    city = pd.read_csv(city_csv, encoding="cp949", dtype="string").rename(
        columns={
            "번호": "station_no",
            "대여소명": "station_name",
            "소재지": "district",
            "행정동": "town",
            "주소": "address",
        }
    )
    city["reference_date"] = pd.to_datetime(
        city_csv.stem.rsplit("_", 1)[-1], format="%Y%m%d"
    )
    city["source"] = "daejeon_15062798"
    pages = sorted(nationwide.glob("page_*.json.gz"))
    if not pages:
        raise FileNotFoundError("전국 API 대전 대여소 파일이 없습니다.")
    rows = []
    total = None
    for n, path in enumerate(pages, 1):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            response = json.load(f)
        body = response["body"]
        if total is None:
            total = int(body["totalCount"])
        if (
            response["header"]["resultCode"] != "K0"
            or int(body["pageNo"]) != n
            or int(body["totalCount"]) != total
        ):
            raise ValueError(f"전국 API 페이지 확인 필요: {path.name}")
        rows.extend(body["item"])
    if len(rows) != total or not rows:
        raise ValueError("전국 API 대전 대여소 건수 불일치")
    raw = pd.DataFrame(rows)
    if (
        not raw.lcgvmnInstCd.eq("3000000000").all()
        or raw.bcyclDataCrtrYmd.nunique() != 1
    ):
        raise ValueError("전국 API 지역 또는 기준일 불일치")
    # 도로명에 타 지역 주소가 섞여 있어 전국 자료에는 지번 주소만 사용한다.
    national = pd.DataFrame(
        {
            "source": "nationwide_15126639",
            "reference_date": pd.to_datetime(raw.bcyclDataCrtrYmd, format="%Y%m%d"),
            "station_no": raw.rntstnId,
            "station_name": raw.rntstnNm,
            "latitude": raw.lat.astype(float),
            "longitude": raw.lot.astype(float),
            "address": raw.lotnoAddr,
            "scheduled_open": raw.operBgngHrCn,
            "scheduled_close": raw.operEndHrCn,
            "scheduled_days_off": raw.rntstnOperDayoffDayCn,
        }
    )
    validate_coordinates(national)
    result = pd.concat([city, national], ignore_index=True)
    result["station_no"] = result.station_no.str.strip()
    check_ids(result, ["source", "reference_date", "station_no"])
    result["excluded_from_trips"] = result.station_no.isin(INTERNAL)
    result["rack_count"] = pd.Series(pd.NA, index=result.index, dtype="Int32")
    return result.sort_values(["reference_date", "station_no"])


def validate_coordinates(frame):
    if (
        not (frame.latitude.between(36, 36.7) & frame.longitude.between(127, 127.8))
        .fillna(False)
        .all()
    ):
        raise ValueError("대전 좌표 범위를 확인하세요.")


def activity(folder: Path, report: dict) -> pd.DataFrame:
    """이벤트가 있었던 버킷만 집계한다. 처음·마지막 기록은 개폐일이 아니다."""
    frames = []
    months = pd.period_range(*report["range"], freq="M").astype(str)
    if set(months) != set(report["outputs"]) or set(
        report["excluded_if_either_station"]
    ) != set(INTERNAL):
        raise ValueError("10분 실적 월 또는 제외 기준 불일치")
    with duckdb.connect(config={"threads": 2}) as db:
        for month in months:
            meta = report["outputs"][month]
            path = folder / f"{month}.parquet"
            if checksum(path) != meta["sha256"]:
                raise ValueError(f"{month} 실적 해시 불일치")
            frame = db.execute(
                """
                SELECT station_no, min(bucket_start_kst) first_event_bucket_kst,
                    max(bucket_start_kst) last_event_bucket_kst,
                    count(*) observed_buckets, count(distinct bucket_start_kst::date) observed_days,
                    sum(rental_count)::BIGINT monthly_rentals,
                    sum(return_count)::BIGINT monthly_returns
                FROM read_parquet(?) GROUP BY station_no
            """,
                [str(path)],
            ).fetchdf()
            if (
                frame.empty
                or frame.station_no.isin(INTERNAL).any()
                or frame.observed_buckets.sum() != meta["rows"]
                or frame.monthly_rentals.sum() != meta["rentals"]
                or frame.monthly_returns.sum() != meta["returns"]
                or not frame.first_event_bucket_kst.dt.strftime("%Y-%m").eq(month).all()
                or not frame.last_event_bucket_kst.dt.strftime("%Y-%m").eq(month).all()
            ):
                raise ValueError(f"{month} 실적 범위·수량 오류")
            frame["snapshot_month"] = month
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def monthly(locations, events, mapping):
    check_ids(locations, KEY)
    check_ids(events, KEY)
    validate_coordinates(locations)
    if not locations.snapshot_month.isin(events.snapshot_month.unique()).all():
        raise ValueError("위치표가 10분 실적 기간 밖입니다.")
    grid = ["nx", "ny", "weather_nx", "weather_ny"]
    if mapping[grid].isna().any().any():
        raise ValueError("격자 매핑 누락")
    loc = locations.merge(
        mapping[grid], on=["nx", "ny"], how="left", validate="many_to_one"
    )
    if loc[grid].isna().any().any():
        raise ValueError("위치표의 격자 매핑 누락")
    # 좌표가 없는 실적과, 제외 정책 등으로 실적이 없는 좌표를 모두 보존한다.
    data = loc.merge(events, on=KEY, how="outer", validate="one_to_one").sort_values(
        KEY
    )
    data["has_location"] = data.latitude.notna()
    data["has_events"] = data.observed_buckets.notna()
    data["excluded_from_trips"] = data.station_no.isin(INTERNAL)
    data["district_raw"] = data.district
    data["district"] = data.district.where(data.district.isin(DISTRICTS))
    for col in grid + [
        "observed_buckets",
        "observed_days",
        "monthly_rentals",
        "monthly_returns",
    ]:
        data[col] = data[col].astype("Int64")
    data["rack_count"] = pd.Series(pd.NA, index=data.index, dtype="Int32")
    data["month_end_exclusive_kst"] = pd.to_datetime(
        data.snapshot_month, format="%Y-%m"
    ) + pd.offsets.MonthBegin(1)

    # 비교 가능한 이전 관측과의 거리만 제공한다. 좌표 보정도 포함될 수 있다.
    valid = data.loc[data.has_location]
    prev = valid.groupby("station_no")[
        ["snapshot_month", "latitude", "longitude", "nx", "ny"]
    ].shift()
    data["previous_location_month"] = prev.snapshot_month
    lat = np.radians(valid.latitude)
    old = np.radians(prev.latitude)
    delta = np.radians(valid.longitude - prev.longitude)
    h = (
        np.sin((lat - old) / 2) ** 2
        + np.cos(lat) * np.cos(old) * np.sin(delta / 2) ** 2
    )
    data["distance_from_previous_m"] = 2 * 6371000 * np.arcsin(np.sqrt(h.clip(0, 1)))
    data["grid_changed"] = ((valid.nx != prev.nx) | (valid.ny != prev.ny)).astype(
        "boolean"
    )
    return data


def run(
    locations: Path,
    mapping: Path,
    trips: Path,
    city: Path,
    nationwide: Path,
    output: Path,
    overwrite=False,
):
    files = [
        locations,
        mapping,
        trips / "manifest.json",
        city,
        *sorted(nationwide.glob("page_*.json.gz")),
    ]
    inputs = {p.name: checksum(p) for p in files}
    report = json.loads((trips / "manifest.json").read_text(encoding="utf-8"))
    coords = pd.read_csv(
        locations,
        usecols=[*KEY, "station_name", "district", "latitude", "longitude", "nx", "ny"],
    )
    table = monthly(coords, activity(trips, report), pd.read_csv(mapping))
    refs = official(city, nationwide)
    if any(checksum(p) != inputs[p.name] for p in files):
        raise ValueError("정제 중 입력이 변경되었습니다.")
    audit = {
        "region": "daejeon",
        "range": report["range"],
        "keys": KEY,
        "reference_keys": ["source", "reference_date", "station_no"],
        "sources": [
            "https://www.data.go.kr/data/" + s
            for s in (
                "15062798/fileData.do",
                "15126639/openapi.do",
                "15137219/fileData.do",
            )
        ],
        "inputs": inputs,
        "script_sha256": checksum(Path(__file__)),
        "trip_checksums": {m: x["sha256"] for m, x in report["outputs"].items()},
        "citywide_no_rentals_12h_kst_half_open": report[
            "citywide_no_rentals_12h_kst_half_open"
        ],
        "excluded_ids": sorted(INTERNAL),
        "point_in_time_verified": False,
        "note": "월 전체 이력 기반. 월 중 예측에 사용 금지. 거래 미관측은 운영 중단이나 0건을 의미하지 않음. 거치대 수 미확인.",
        "missing_location_ids": sorted(
            table.loc[~table.has_location, "station_no"].unique()
        ),
        "outputs": {},
    }
    with TemporaryDirectory(dir=scratch_root()) as temp:
        work = Path(temp)
        for name, frame in [("monthly", table), ("reference", refs)]:
            path = work / f"{name}.parquet"
            frame.to_parquet(path, index=False, compression="zstd")
            audit["outputs"][f"{name}/{path.name}"] = {
                "sha256": checksum(path),
                "rows": len(frame),
                "stations": frame.station_no.nunique(),
                "nulls": frame.isna().sum().to_dict(),
            }
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # 월별 추정치와 공식 기준일 자료가 카탈로그에서 한 표로 섞이지 않게 한다.
        output.mkdir(parents=True, exist_ok=True)
        with output_lock(output / ".daejeon_stations.lock"):
            if any(
                checksum(trips / f"{month}.parquet") != digest
                for month, digest in audit["trip_checksums"].items()
            ) or any(checksum(p) != inputs[p.name] for p in files):
                raise ValueError(
                    "게시 전 대여소 기준판 입력 또는 월별 실적이 변경되었습니다."
                )
            paths = [*audit["outputs"], "manifest.json"]
            if not overwrite and any((output / key).exists() for key in paths):
                raise FileExistsError("기존 대여소 정제본이 있습니다.")
            for key in paths:
                dest = output / key
                publish(
                    [work / dest.name],
                    dest.parent,
                    overwrite,
                    lock_name=".publish.lock",
                )
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("locations", "mapping", "trips", "city", "nationwide", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    run(**vars(parser.parse_args()))
