"""완료된 KST 하루의 원본을 실측 평가용으로 정제한다. 모델은 입력 명세만 읽는다."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.collection.rows import page_rows
from ai_backend.collection.sources import KST
from ai_backend.features import realtime_holdout as holdout
from ai_backend.features.data_versions import checksum
from ai_backend.local_job import local_job
from ai_backend.preprocessing.realtime_month import BIKE_SCHEMA, WEATHER_SCHEMA
from ai_backend.preprocessing.rental_history_month import _merge
from ai_backend.scratch import scratch_root
from ai_backend.storage.filesystem import FileStore
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.realtime_inventory import publish_inventory

# 이전 12월 제한 평가와 같은 입력 판본. 파일 경로는 학습 Drive 기준이다.
MODELS = {
    "seoul": "models/horizon-120m-v2/lightgbm/run-20261218-135932-cfbfb477",
    "daejeon": "regions/daejeon/models/horizon-120m-v2/v3/lightgbm/run-20261224-162358-7ddbc7f6",
}
DAY = timedelta(days=1)
FLOW_SCHEMA = pa.schema(
    [
        ("station_no", pa.string()),
        ("bucket_start_kst", pa.timestamp("us", tz="Asia/Seoul")),
        ("rental_count", pa.int64()),
        ("return_count", pa.int64()),
    ]
)


def completed_day(value=None):
    today = datetime.now(KST).date()
    day = date.fromisoformat(value) if value else today - DAY
    if day >= today:
        raise ValueError("한국 시간으로 종료된 날짜만 처리합니다.")
    return day


def model_folder(city, override=None):
    path = override or MODELS[city]
    prefix = "models/" if city == "seoul" else "regions/daejeon/models/"
    if not path.startswith(prefix) or not re.fullmatch(
        r"(?:regions/daejeon/)?models/(?:horizon-[0-9]+m(?:-v2)?/)?(?:v3/)?[a-z_]+/run-[a-zA-Z0-9_-]+",
        path,
    ):
        raise ValueError("지역별 모델 폴더의 상대 경로를 확인하세요.")
    return path


def _rows(path, source):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        payload = json.load(stream)
    if payload["schema_version"] != 1 or not payload["pages"]:
        raise ValueError(f"수집 원본 형식 오류 · {path.name}")
    for page in payload["pages"]:
        for row in page_rows(source, page):
            if row["collected_at"].tzinfo is None:
                raise ValueError("수신 시각에 시간대가 없습니다.")
            yield row


def inventory_day(raw, output, city, day, scratch):
    source = f"{city}/inventory"
    folder = raw / source
    # 23:50 회차가 23:53에 도착하면 다음 날 00:00의 첫 관측이 된다.
    prior = folder / str(day - DAY) / "2350.json.gz"
    paths = sorted((folder / str(day)).glob("*.json.gz"))
    if not paths:
        raise ValueError(f"{day} {city} 재고 원본이 없습니다.")
    file = scratch / source / f"{day:%Y-%m}.parquet"
    file.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(file, BIKE_SCHEMA, compression="zstd") as writer:
        for path in ([prior] if prior.is_file() else []) + paths:
            rows = list(_rows(path, source))
            if not rows or any(r["region"] != city for r in rows):
                raise ValueError(f"{city} 재고 응답 오류 · {path.name}")
            writer.write_table(pa.Table.from_pylist(rows, schema=BIKE_SCHEMA))
    return publish_inventory(file, output, city, day, day, include_midnight=True)


def observation_day(raw, day, target):
    """직전 시간 실황을 위해 전날 23시를 포함하고, 소급 수신 시각도 보존한다."""
    source = "weather/observation"
    folder = raw / source
    paths = sorted((folder / str(day - DAY) / "2300").glob("*.json.gz"))
    paths.extend(sorted((folder / str(day)).glob("*/*.json.gz")))
    rows = []
    hours = set()
    for path in paths:
        hour = datetime.strptime(
            path.parent.parent.name + path.parent.name, "%Y-%m-%d%H%M"
        ).replace(tzinfo=KST)
        for row in _rows(path, source):
            if (
                row["base_datetime"] != hour
                or path.name != f"{row['nx']}_{row['ny']}.json.gz"
            ):
                raise ValueError(f"실황 격자·기준시각 불일치 · {path.name}")
            if row["category"] in holdout.WEATHER:
                rows.append(row)
                if hour.date() == day:
                    hours.add(hour.hour)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=WEATHER_SCHEMA), target, compression="zstd"
    )
    return {
        "files": len(paths),
        "rows": len(rows),
        "missing_hours": sorted(set(range(24)) - hours),
    }


def rental_day(raw, day, target):
    """동일 거래의 반복 조회와 익일 보정을 합친 뒤 두 사건을 각 발생일에 집계한다."""
    groups = defaultdict(list)
    for received in (day - DAY, day, day + DAY):
        for path in (raw / "seoul/rental_history" / str(received)).glob("*/*.json.gz"):
            hour = datetime.strptime(path.name, "%Y%m%d_%H.json.gz").replace(tzinfo=KST)
            if day - DAY <= hour.date() <= day:
                groups[hour].append(path)
    counts = defaultdict(lambda: [0, 0])
    conflicts = 0
    for hour, paths in sorted(groups.items()):
        rides, issues = _merge(paths, hour)
        conflicts += issues
        for ride in rides:
            for index, event in enumerate(("rent", "return")):
                t = ride[event + "_at"]
                if t is None or t.date() != day:
                    continue
                bucket = t.replace(minute=t.minute // 10 * 10, second=0, microsecond=0)
                counts[ride[event + "_station_no"], bucket][index] += 1
    # 관측한 방향만 기록한다. 반대 방향의 실적이 없으면 미확인 상태를 보존한다.
    rows = [
        {
            "station_no": station,
            "bucket_start_kst": bucket,
            "rental_count": r or None,
            "return_count": b or None,
        }
        for (station, bucket), (r, b) in sorted(counts.items())
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=FLOW_SCHEMA), target, compression="zstd"
    )
    return {
        "rows": len(rows),
        "conflicts": conflicts,
        "missing_rental_hours": sorted(
            set(range(24)) - {h.hour for h in groups if h.date() == day}
        ),
        "rentals": sum(v[0] for v in counts.values()),
        "returns": sum(v[1] for v in counts.values()),
    }


def prepare_day(raw, reference, output, day, models=None):
    """출력은 비어 있는 실행 전용 폴더에 모은다. 공유는 모든 결과 검사 후 수행한다."""
    completed_day(day.isoformat())
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("빈 출력 폴더가 필요합니다.")
    models = models or MODELS
    if set(models) != set(MODELS):
        raise ValueError("서울·대전 모델 경로를 모두 지정하세요.")
    with local_job(), TemporaryDirectory(dir=scratch_root()) as temp:
        scratch = Path(temp)
        daily = output / "processed" / "daily" / str(day)
        daily.mkdir(parents=True)
        weather = daily / "observation_hourly.parquet"
        flow = daily / "seoul_rental_10min.parquet"
        quality = {
            "date": str(day),
            "weather": observation_day(raw, day, weather),
            "seoul_history": rental_day(raw, day, flow),
            "regions": {},
        }
        for city in MODELS:
            folder = FileStore(reference).child(model_folder(city, models[city]))
            model = read_model_run(folder, "공유 Drive")
            if model.region != city:
                raise ValueError("선택한 모델의 지역이 다릅니다.")
            stock = inventory_day(raw, output, city, day, scratch)
            features = holdout.publish_features(
                output,
                model,
                stock["id"],
                [],
                daily_weather=weather,
                reference=reference,
            )
            info = json.loads(
                features.with_name("manifest.json").read_text(encoding="utf8")
            )
            quality["regions"][city] = {
                "stock": stock["id"],
                "slots": stock["slots"],
                "missing_slots": 144 - stock["slots"],
                "features": info["id"],
                "rows": info["rows"],
                "reference_run": model.version,
                "unavailable_columns": info["unavailable_columns"],
                "null_counts": info["null_counts"],
            }
        quality["files"] = {p.name: checksum(p) for p in (weather, flow)}
        content = json.dumps(quality, sort_keys=True, indent=2)
        version = sha256(content.encode()).hexdigest()[:20]
        bundle = daily / version
        bundle.mkdir()
        for p in (weather, flow):
            p.rename(bundle / p.name)
        (bundle / "quality.json").write_text(content, encoding="utf8")
        return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--date")
    for city, default in MODELS.items():
        parser.add_argument("--" + city, default=default)
    args = parser.parse_args()
    result = prepare_day(
        args.raw,
        args.reference,
        args.output,
        completed_day(args.date),
        {c: getattr(args, c) for c in MODELS},
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
