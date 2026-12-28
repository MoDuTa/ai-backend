"""고정 모델 6개와 하루치 정적 열을 공유하되 정책별 전망은 매번 새로 계산한다."""

import json
from datetime import timedelta
from hashlib import sha256

import numpy as np
import pyarrow as pa

from ai_backend.training.model_c_metrics import nonnegative_estimates

from ..contracts import Demand, StationForecast
from .dynamic_features import (
    dynamic_columns,
    load_relations,
    simulated_values,
    station_key,
)
from .feature_supply import column_sources
from .periods import InsufficientInput, PeriodConflict


class DynamicForecast:
    inference_mode = "dynamic-v1"
    internal_120m = True

    def __init__(
        self, db, features, day, scorer, targets, columns, metadata, drive, manifest
    ):
        self.day = day
        self.scorer = scorer
        self.targets = targets
        self.columns = tuple(columns)
        region = metadata["region"]
        normalize = station_key(region)
        self.dynamic = dynamic_columns(region).intersection(columns)
        # 원본의 최근 실적과 이웃 합계는 읽지 않는다. 학습 때의 열 순서와 범주 인코딩은 유지한다.
        fields = ['"station_no"', '"prediction_at_kst"']
        for name in columns:
            if name != "station_no":
                fields.append(
                    f'NULL::FLOAT AS "{name}"' if name in self.dynamic else f'"{name}"'
                )
        rows = (
            db.sql(
                f"""
            WITH inputs AS (
                SELECT {", ".join(fields)} FROM read_parquet(?)
                WHERE prediction_at_kst >= ? AND prediction_at_kst < ?
            )
            SELECT {scorer.fields}, x.station_no::VARCHAR AS _key, x.prediction_at_kst AS _time
            FROM inputs x {scorer.joins}
            ORDER BY _time, _key
        """,
                params=[str(features), day, day + timedelta(days=1)],
            )
            .to_arrow_table()
            .combine_chunks()
        )
        if not len(rows):
            raise InsufficientInput(f"{day} 모델 C 입력이 없습니다.")
        if tuple(rows.column_names[:-2]) != self.columns or len(targets) != 6:
            raise ValueError("모델 C 피처 순서와 6개 구간별 모델을 확인하세요.")
        codes = rows["_key"].chunk(0).dictionary_encode()
        if codes.null_count:
            raise ValueError("모델 C 대여소 번호가 누락됐습니다.")
        index = {}
        normalized = [normalize(k) for k in codes.dictionary.to_pylist()]
        positions = np.array(
            [index.setdefault(k, len(index)) for k in normalized], dtype=np.int32
        )
        self.ids = positions[codes.indices.to_numpy()]
        stamps = rows["_time"].to_numpy().astype("datetime64[us]").astype(np.int64)
        if (stamps % 600_000_000).any():
            raise ValueError("모델 C 예측 시각은 10분 경계여야 합니다.")
        slots = stamps // 600_000_000 % 144
        self.bounds = np.searchsorted(slots, np.arange(145))
        for i in range(144):
            keys = self.ids[self.bounds[i] : self.bounds[i + 1]]
            if len(np.unique(keys)) != len(keys):
                raise ValueError("대여소·시각별 예측 입력이 중복되었습니다.")
        self.static = rows.select(
            [name for name in columns if name not in self.dynamic]
        )
        # 시뮬레이션에서 생성하는 열의 초기 결측과 외부 자료 하루 전체 누락을 구분한다.
        sources = column_sources(region)
        external = [
            name
            for name in self.static.column_names
            if sources.get(name, "external") == "external"
        ]
        missing = [
            name for name in external if self.static[name].null_count == len(rows)
        ]
        if missing:
            raise InsufficientInput(f"{day} 외부 피처 전체 결측 · {', '.join(missing)}")
        self.relations, versions, self.available = load_relations(
            db, drive, manifest, day, region, columns, index
        )
        self.numbers = tuple(index)
        self.metadata = {
            **metadata,
            "inference": self.inference_mode,
            "columns": list(self.columns),
            "dynamic_columns": sorted(self.dynamic),
            "external_columns": external,
            "relation_versions": versions,
        }
        self.profiles_sha256 = sha256(
            json.dumps(self.metadata, sort_keys=True).encode()
        ).hexdigest()

    def covered_slots(self, ready):
        # 사전 검사의 분모는 실행 중 거래 성패와 무관한 정적 입력 확보량이다.
        valid = np.array([k in ready for k in self.numbers])[self.ids]
        counts = np.diff(np.r_[0, valid.cumsum()][self.bounds])
        if (
            self.available
            and self.available.date() == self.day
            and self.metadata["feature_period"]["lead_minutes"]
        ):
            counts[0] = 0
        return int(counts.sum()), int(counts[::12].sum())

    def batch(self, snapshot):
        at = snapshot.at
        if (
            at.date() != self.day
            or snapshot.lead_minutes != self.metadata["feature_period"]["lead_minutes"]
        ):
            raise PeriodConflict("동적 피처의 실행일 또는 관측 마감이 다릅니다.")
        if self.available and snapshot.observation_cutoff < self.available:
            return (), None
        slot = at.hour * 6 + at.minute // 10
        start, stop = map(int, self.bounds[slot : slot + 2])
        if start == stop:
            return (), None
        ids = self.ids[start:stop]
        keys = [self.numbers[i] for i in ids]
        static = self.static.slice(start, stop - start)
        values = (
            simulated_values(snapshot, self.numbers, self.relations, self.dynamic)
            if self.dynamic
            else {}
        )
        arrays = [
            pa.array(values[name][ids], type=pa.float32(), from_pandas=True)
            if name in self.dynamic
            else static[name].chunk(0)
            for name in self.columns
        ]
        return keys, pa.RecordBatch.from_arrays(arrays, names=self.columns)

    def score(self, batch):
        return nonnegative_estimates(self.scorer, batch)

    def predict(self, snapshot, *, full_plan):
        keys, batch = self.batch(snapshot)
        if batch is None:
            return {}
        estimates = self.score(batch)
        predictions = zip(*(estimates[t].tolist() for t in self.targets), strict=True)
        return {
            key: StationForecast(Demand(a, b), Demand(c, d), Demand(e, f))
            for key, (a, b, c, d, e, f) in zip(keys, predictions, strict=True)
            if key in snapshot.by_station
        }
