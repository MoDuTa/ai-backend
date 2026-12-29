"""모의 거래만으로 모델 C의 최근 실적과 SD·OD·DC 이웃 입력을 만든다."""

from dataclasses import dataclass
from datetime import datetime, time
from hashlib import sha256
from io import BytesIO

import numpy as np
import pyarrow.parquet as pq

from ai_backend.features.registry import (
    CATALOG_SOURCES,
    GROUP_OUTPUT_COLUMNS,
    ND_GROUPS,
    NEIGHBOR_GROUPS,
    RECENT_GROUPS,
    STATION_SNAPSHOTS,
)
from ai_backend.storage.inputs import comparable_key, input_path

from ..regions import DAEJEON, SEOUL
from .periods import KST, InsufficientInput

WINDOWS = (10, 30, 60)
DIRECTIONS = ("rental", "return")


def dynamic_columns(region):
    groups = (*RECENT_GROUPS, *NEIGHBOR_GROUPS)
    if region == SEOUL:
        groups += ("recent_t4", *ND_GROUPS)
    return {column for group in groups for column in GROUP_OUTPUT_COLUMNS[group]}


def station_key(region):
    if region == DAEJEON:
        from ..adapters.daejeon_average import _station_key
    else:
        from ..adapters.seoul import _station_key
    return _station_key


@dataclass(frozen=True)
class Edges:
    """출발 지점과 이웃을 동일한 대여소 번호 배열의 행 번호로 변환해 둔다."""

    owner: np.ndarray
    neighbor: np.ndarray

    def aggregate(self, values):
        selected = values[self.neighbor]
        valid = ~np.isnan(selected)
        owners = self.owner[valid]
        counts = np.bincount(owners, minlength=len(values))
        sums = np.bincount(
            owners, weights=selected[valid], minlength=len(values)
        ).astype(float)
        sums[counts == 0] = np.nan
        return sums, counts


def load_relations(db, drive, manifest, day, region, columns, index):
    """월 학습셋이 사용한 매핑만 허용한다. 원본 경로는 등록된 자료 키에서 구성한다."""
    methods = [
        k
        for k in NEIGHBOR_GROUPS
        if any(c.startswith((k + "_", "nd_" + k + "_")) for c in columns)
    ]
    if not methods:
        return {}, {}, None
    if drive is None:
        raise InsufficientInput("이웃 피처에는 지역별 매핑이 있는 Drive가 필요합니다.")
    from ai_backend.features.monthly_inputs import STATION_SNAPSHOTS_SQL

    sources = {
        comparable_key(s["path"]): s["sha256"]
        for s in manifest.get("source_versions", [])
    }
    versions = {}

    def checked(key):
        if region == DAEJEON:
            corrected = key.replace(
                "/bike/mappings/", "/bike/station_rekey_v1/mappings/"
            )
            if corrected in sources:
                key = corrected
        if key not in sources:
            raise InsufficientInput(f"학습셋의 이웃 입력 판본이 없습니다. {key}")
        path = input_path(drive, key)
        contents = path.read_bytes()
        if sha256(contents).hexdigest() != sources[key]:
            raise ValueError(f"학습셋 생성 이후 이웃 입력이 변경됐습니다. {key}")
        versions[key] = sources[key]
        return contents

    month = day.strftime("%Y-%m")
    available = day.replace(day=1)
    normalize = station_key(region)
    result = {}
    for method in methods:
        basis = month
        seoul_sd = method == "sd" and region == SEOUL
        if seoul_sd:
            # 월중 기준판 교체도 월별 피처 SQL과 같은 공개일 규칙으로 판정한다.
            csv = db.read_csv(
                BytesIO(checked(STATION_SNAPSHOTS)), header=True, all_varchar=True
            )
            csv.create_view("rl_stations", replace=True)
            query = STATION_SNAPSHOTS_SQL.replace(
                "read_csv(?, header=true, all_varchar=true)", "rl_stations"
            )
            rows = db.execute(
                query
                + "SELECT snapshot_month, available_on FROM snapshots WHERE available_on<=? ORDER BY available_on DESC LIMIT 1",
                [day],
            ).fetchall()
            if not rows:
                raise InsufficientInput("SD 적용일 이전 기준판이 없습니다.")
            basis, published = rows[0]
            # SD만 쓰면 이전 달에 이미 공개된 기준판도 첫 회차에 쓸 수 있다.
            available = published if len(methods) == 1 else max(available, published)
        key = CATALOG_SOURCES[region]["station_neighbors_" + method].pattern.format(
            month=basis
        )
        table = pq.read_table(BytesIO(checked(key)))
        pairs = {
            direction: [] for direction in (DIRECTIONS if method == "dc" else ("both",))
        }
        seen = set()
        for row in table.filter(table["is_default"]).to_pylist():
            if seoul_sd:
                if row["snapshot_month"] != basis:
                    raise ValueError("SD 매핑 기준판이 다릅니다.")
                if row["available_from"] > day:
                    continue
                available = max(available, row["available_from"])
            elif row["apply_month"] != month:
                raise ValueError("이웃 매핑의 적용 월이 다릅니다.")
            direction = row["direction"] if method == "dc" else "both"
            owner, other = (
                normalize(row["station_no"]),
                normalize(row["neighbor_station_no"]),
            )
            pair = (direction, owner, other)
            if direction not in pairs or owner == other or pair in seen:
                raise ValueError("이웃 매핑의 방향·중복·자기 연결을 확인하세요.")
            seen.add(pair)
            if owner in index:
                pairs[direction].append(
                    (index[owner], index.setdefault(other, len(index)))
                )
        for direction, links in pairs.items():
            owner, neighbor = np.asarray(links, dtype=np.int32).reshape(-1, 2).T
            result[method, direction] = Edges(owner, neighbor)
    return result, versions, datetime.combine(available, time(), KST)


def recent_values(rows, recorded, *, history_by_station=None):
    # 완전한 창의 합계와 거래 발생 칸만 합산하는 T4의 의미가 서로 다르다.
    counts = np.asarray(
        [r.recent_counts if r else (None,) * 6 for r in rows], dtype=float
    )
    result = {
        f"{direction}_last_{minutes}m": counts[:, 2 * slot + side]
        for slot, minutes in enumerate(WINDOWS)
        for side, direction in enumerate(DIRECTIONS)
    }
    if recorded:
        history = np.full((len(rows), 6, 2), np.nan)
        for i, row in enumerate(rows):
            if row is not None:
                # 운영 요청의 누적 결측은 그대로 두고 T4에만 별도 구간 이력을 쓴다.
                values = (
                    history_by_station[row.station_no]
                    if history_by_station is not None
                    else row.usage_history or (row.recent_10m,)
                )
                for j, usage in enumerate(reversed(values)):
                    history[i, j] = usage.rentals, usage.returns
        active = (history > 0).any(axis=2)
        for minutes in WINDOWS:
            length = minutes // 10
            present = active[:, :length]
            result[f"recorded_slots_{minutes}m"] = present.sum(axis=1)
            for j, direction in enumerate(DIRECTIONS):
                selected = np.where(present, history[:, :length, j], np.nan)
                sums = np.nansum(selected, axis=1)
                sums[np.isnan(selected).all(axis=1)] = np.nan
                result[f"recorded_{direction}_last_{minutes}m"] = sums
    return result


def simulated_values(snapshot, numbers, relations, columns, *, history_by_station=None):
    rows = [snapshot.by_station.get(key) for key in numbers]
    values = recent_values(
        rows,
        any(c.startswith(("recorded_", "nd_")) for c in columns),
        history_by_station=history_by_station,
    )
    for (method, side), edges in relations.items():
        for nd in ("", "nd_"):
            group = nd + method
            if not any(c.startswith(group + "_") for c in columns):
                continue
            prefix = group if side == "both" else group + "_" + side
            if nd:
                values[prefix + "_mapped_neighbors"] = np.bincount(
                    edges.owner, minlength=len(rows)
                )
            for direction in DIRECTIONS if side == "both" else (side,):
                for minutes in WINDOWS:
                    source = (
                        "recorded_" if nd else ""
                    ) + f"{direction}_last_{minutes}m"
                    sums, active = edges.aggregate(values[source])
                    values[f"{group}_{direction}_sum_{minutes}m"] = sums
                    if nd and (side != "both" or direction == "rental"):
                        values[f"{prefix}_active_neighbors_{minutes}m"] = active
    return values
