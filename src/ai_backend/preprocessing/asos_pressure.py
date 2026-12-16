"""서울·대전 ASOS 시간별 해면기압을 지점별로 검증하고 연도별로 저장한다."""

import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.rental_10min import publish
from ai_backend.scratch import scratch_root

STATIONS = {"seoul": (108, "서울"), "daejeon": (133, "대전")}
TIME = "observed_at_kst"
PRESSURE = "sea_level_pressure_hpa"
FLAG = "sea_level_pressure_qc"
STATUS = "pressure_status"
COLUMNS = {
    "지점": "station_id",
    "지점명": "station_name",
    "일시": TIME,
    "해면기압(hPa)": PRESSURE,
    "해면기압 QC플래그": FLAG,
}


def read_observations(path: Path, *, region: str) -> pd.DataFrame:
    # 문자열로 읽어 공란과 숫자 0, 알 수 없는 코드의 차이를 보존한다.
    raw = pd.read_csv(path, encoding="cp949", dtype="string", keep_default_na=False)
    if raw.empty or not COLUMNS.keys() <= set(raw.columns):
        raise ValueError(f"{path.name}: ASOS 열 또는 행 누락")
    frame = raw[list(COLUMNS)].rename(columns=COLUMNS)
    station_id, station_name = STATIONS[region]
    if not (
        frame.station_id.eq(str(station_id)) & frame.station_name.eq(station_name)
    ).all():
        raise ValueError(f"{path.name}: {station_name} {station_id}번 외 지점 혼입")
    times = pd.to_datetime(frame[TIME], format="%Y-%m-%d %H:%M", errors="raise")
    if not (times.dt.year.eq(int(path.parent.name)) & times.dt.minute.eq(0)).all():
        raise ValueError(f"{path.name}: 관측 연도 또는 정각 불일치")
    frame[TIME] = times
    frame["station_id"] = station_id
    flag = frame[FLAG].str.strip()
    frame[FLAG] = flag.replace("", pd.NA)
    frame[STATUS] = flag.map(
        {"": "unflagged", "0": "normal", "1": "error", "9": "missing"}
    ).fillna("unknown_qc")

    # 코드 1·9와 미지원 코드는 숫자가 남아 있어도 피처값에서 제외한다.
    # 공란·정상 코드에도 결측 표기나 잘못된 수치가 섞일 수 있다.
    frame["raw_pressure"] = frame[PRESSURE].str.strip()
    values = pd.to_numeric(frame["raw_pressure"], errors="coerce").astype("float64")
    usable = flag.isin(["", "0"])
    plausible = values.between(900, 1100)
    frame.loc[usable & ~plausible, STATUS] = "invalid_value"
    frame[PRESSURE] = values.where(usable & plausible)
    return frame.drop(columns="station_name")


def run(
    folder: Path,
    output: Path,
    through: date | None = None,
    overwrite: bool = False,
    *,
    region: str,
):
    inputs = []
    frames = []
    for path in sorted(folder.glob("20??/OBS_ASOS_TIM_*.csv")):
        digest = checksum(path)
        frame = read_observations(path, region=region)
        if checksum(path) != digest:
            raise ValueError(f"처리 중 원본 변경: {path.name}")
        inputs.append(
            {
                "path": path.relative_to(folder).as_posix(),
                "sha256": digest,
                "rows": len(frame),
                "first_kst": str(frame[TIME].min()),
                "last_kst": str(frame[TIME].max()),
            }
        )
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"{folder}/YYYY/OBS_ASOS_TIM_*.csv")

    # 같은 기간을 보충 다운로드한 경우 값과 원본 QC가 같은 행만 합친다.
    data = pd.concat(frames, ignore_index=True).drop_duplicates().sort_values(TIME)
    duplicate = data[TIME].duplicated()
    if duplicate.any():
        raise ValueError(f"관측 시각 중복 충돌: {data.loc[duplicate, TIME].iloc[0]}")
    data = data.drop(columns="raw_pressure")
    first, last = data[TIME].iloc[0], data[TIME].iloc[-1]
    end = pd.Timestamp(through) + pd.Timedelta(hours=23) if through else last
    if end < last:
        raise ValueError("점검 종료일 이후에도 원본이 있습니다.")
    # 파일에 없는 시각을 임의의 관측값으로 채우지 않는다.
    absent = pd.date_range(first, end, freq="h").difference(data[TIME])
    report = {
        "provider": "기상청",
        "dataset": "ASOS 시간별 해면기압",
        "source_url": "https://data.kma.go.kr/data/grnd/selectAsosRltmList.do?pgmNo=36",
        "region": region,
        "keys": ["station_id", TIME],
        "station_id": STATIONS[region][0],
        "unit": "hPa",
        "first_kst": str(first),
        "last_kst": str(last),
        "checked_through_kst": str(end),
        "absent_hours_kst": list(map(str, absent)),
        "rows": len(data),
        "duplicates_removed": sum(item["rows"] for item in inputs) - len(data),
        "nulls": int(data[PRESSURE].isna().sum()),
        "qc_policy": "QC 0 또는 공란에서 900~1100 hPa 범위의 수치만 유지. 보간 없음.",
        "status_counts": data[STATUS].value_counts().to_dict(),
        "script_sha256": checksum(Path(__file__)),
        "inputs": inputs,
        "outputs": {},
    }
    with TemporaryDirectory(dir=scratch_root()) as tmp:
        work = Path(tmp)
        for year, part in data.groupby(data[TIME].dt.year):
            path = work / f"{year}.parquet"
            part.to_parquet(path, compression="zstd", index=False)
            report["outputs"][path.name] = {
                "sha256": checksum(path),
                "rows": len(part),
                "nulls": int(part[PRESSURE].isna().sum()),
                "status_counts": part[STATUS].value_counts().to_dict(),
            }
        manifest = work / "manifest.json"
        manifest.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish(
            [*sorted(work.glob("*.parquet")), manifest],
            output,
            overwrite,
            lock_name=".sea_level_pressure.lock",
        )
    return report


def main(region: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if region is None:
        parser.add_argument("--region", choices=STATIONS, required=True)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--through-date", type=date.fromisoformat, help="누락 점검 마지막 날짜(KST)"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(
        args.folder,
        args.output_dir,
        args.through_date,
        args.overwrite,
        region=region or args.region,
    )


if __name__ == "__main__":
    main()
