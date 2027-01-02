"""타슈 기준판과 시설 규격의 연결 근거. 여기서 K를 선택하거나 대체하지 않는다."""

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from hashlib import sha256

DISTRICTS = ("동구", "중구", "서구", "유성구", "대덕구")
UNIT = re.compile(r"([1-9][0-9]*)\s*대용\s*[*×]\s*([1-9][0-9]*)")


@dataclass(frozen=True)
class Facility:
    model_station_id: str
    location: tuple[float, float]
    applies: date
    observed_at: datetime
    received_at: datetime
    name_cn: str


def _size(row, site, location, cutoff):
    if row is None:
        return None, "missing"
    if not site or site != row.model_station_id:
        return None, "identity"
    if not location or location != row.location:
        return None, "location"
    if row.applies != cutoff.date():
        return None, "date"
    if (
        not row.observed_at
        or not row.received_at
        or row.observed_at.tzinfo is None
        or row.received_at.tzinfo is None
        or not row.observed_at <= row.received_at < cutoff
    ):
        return None, "timing"
    spec = (row.name_cn or "").strip()
    if not spec or spec == "거치대 없음":
        return None, "no_rack" if spec else "blank"
    if spec.count("/") != 1:
        return None, "multiple_totals" if "/" in spec else "no_total"
    parts, total = spec.split("/")
    matches = [UNIT.fullmatch(piece.strip()) for piece in parts.split(",")]
    if not all(matches) or not re.fullmatch("[1-9][0-9]*", total.strip()):
        return None, "format"
    size = sum(int(m[1]) * int(m[2]) for m in matches)
    return (size, None) if size == int(total) else (None, "total_mismatch")


def facility_coverage(cutoff, locations, site_ids, districts, readings, requests):
    """정책 적용 전 (원 출발지, 예정 반납지) 쌍을 미연결분까지 포함해 집계한다."""
    if not locations or cutoff.utcoffset() != timedelta(hours=9):
        raise ValueError("대전 시설 대상과 KST 적용 마감을 확인하세요.")
    valid, rejected, evidence = {}, {}, {}
    unlinked = {"rental": Counter(), "return": Counter()}
    sites = Counter(site_ids.get(key) for key in locations)
    counts = {district: Counter() for district in (*DISTRICTS, "unknown", "all")}

    def count(key, kind):
        district = districts.get(key) if key in locations else None
        for group in ("all", district if district in DISTRICTS else "unknown"):
            counts[group][kind] += 1
            counts[group][kind + "_valid"] += int(key in valid)

    for key, location in locations.items():
        row = readings.get(key)
        size, reason = _size(row, site_ids.get(key), location, cutoff)
        if sites[site_ids.get(key)] > 1:
            reason = "identity"
        if reason:
            rejected[key] = reason
        else:
            valid[key] = size
        evidence[key] = [
            site_ids.get(key),
            location,
            districts.get(key),
            asdict(row) if row else None,
        ]
        count(key, "station")
    for origin, destination in requests:
        for key, direction in ((origin, "rental"), (destination, "return")):
            if key not in locations:
                unlinked[direction][key] += 1
            count(key, direction)

    def ratio(group, kind):
        total, n = group[kind], group[kind + "_valid"]
        return {"count": n, "total": total, "rate": n / total if total else None}

    return {
        "cutoff": cutoff.isoformat(),
        "evidence_sha256": sha256(
            json.dumps(evidence, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "sizes": valid,
        "rejected": rejected,
        "complete": not rejected and not any(unlinked.values()),
        "unlinked": unlinked,
        "coverage": {
            district: {k: ratio(group, k) for k in ("station", "rental", "return")}
            for district, group in counts.items()
        },
    }
