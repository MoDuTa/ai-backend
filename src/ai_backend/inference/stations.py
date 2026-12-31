"""Prediction이 변경일에 게시하는 지역별 대여소 전체 기준판."""

import csv
import io
import logging
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
from threading import Lock
from types import MappingProxyType

from ai_backend.api.main import ServiceUnavailable

from .artifacts import read_s3
from .auth import TENANT_REGIONS

LOG = logging.getLogger(__name__)
KST = timezone(timedelta(hours=9))
CUTOFF = time(3, 50)
APPLY = timedelta(hours=4)
MAX_BYTES = 16 * 1024**2
REQUIRED = {"stationId", "stationNo", "centerId", "changedAt"}


@dataclass(frozen=True)
class Station:
    number: str | None
    center: str
    changed_at: datetime
    fields: Mapping[str, str]


@dataclass(frozen=True)
class StationTable:
    tenant: str
    day: date
    digest: str
    rows: Mapping[str, Station]
    ambiguous: frozenset[str]

    def number(self, station_id: str, center: str, at: datetime) -> str | None:
        row = self.rows.get(station_id)
        if (
            row is None
            or row.center != center
            or not row.center
            or row.changed_at > at
            or row.number in self.ambiguous
        ):
            return None
        return row.number


def _number(region: str, raw: str) -> str | None:
    if region == "seoul":
        return (raw.lstrip("0") or None) if re.fullmatch("[0-9]+", raw) else None
    return raw if re.fullmatch("ST[0-9]+", raw) else None


def parse_table(tenant: str, day: date, raw: bytes) -> StationTable:
    region = TENANT_REGIONS[tenant]
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = next(reader, [])
    if not REQUIRED.issubset(columns) or len(set(columns)) != len(columns):
        raise ValueError("대여소 CSV의 필수 열과 중복 열을 확인하세요.")
    rows = {}
    counts = Counter()
    for values in reader:
        if not values:
            continue
        row = dict(zip(columns, values, strict=True))
        key = row["stationId"]
        if (
            not key
            or key != key.strip()
            or key in rows
            or row.get("tenantId", tenant) != tenant
        ):
            raise ValueError("대여소 CSV의 서비스 ID 또는 지역이 잘못되었습니다.")
        stamp = row["changedAt"]
        if not re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}", stamp):
            raise ValueError("대여소 변경 시각이 필요합니다.")
        changed = datetime.fromisoformat(stamp)
        if changed.tzinfo is None:
            changed = changed.replace(tzinfo=KST)
        number = _number(region, row["stationNo"].strip())
        if number:
            counts[number] += 1
        rows[key] = Station(number, row["centerId"], changed, MappingProxyType(row))
    if not rows:
        raise ValueError("빈 대여소 기준판입니다.")
    # 폐쇄 이력을 포함한 전체 사본이므로 중복된 공개 번호의 소유자를 추측하지 않는다.
    ambiguous = frozenset(n for n, count in counts.items() if count > 1)
    return StationTable(
        tenant, day, sha256(raw).hexdigest(), MappingProxyType(rows), ambiguous
    )


@dataclass(frozen=True, order=True)
class Publication:
    effective: date
    day: date
    etag: str


def _publications(client, bucket: str, tenant: str) -> list[Publication]:
    prefix = f"stations/{tenant}/"
    pages = client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    )
    files = []
    for page in pages:
        for item in page.get("Contents", []):
            match = re.fullmatch(
                prefix + r"([0-9]{4}-[0-9]{2}-[0-9]{2})\.csv", item["Key"]
            )
            if not match:
                continue
            day = date.fromisoformat(match[1])
            uploaded = item["LastModified"].astimezone(KST)
            first_day = uploaded.date() + timedelta(days=uploaded.time() > CUTOFF)
            files.append(Publication(max(day, first_day), day, item["ETag"]))
    return sorted(files)


class StationStore:
    """한 지역에서 변경일이 다른 기준판을 보관한다. 요청 중에는 S3를 읽지 않는다."""

    def __init__(self, tenant: str):
        self.tenant = tenant
        self._lock = Lock()
        self._known: dict[date, Publication] = {}
        self._tables: dict[Publication, StationTable | None] = {}
        self._through = date.min

    def refresh(self, client, bucket: str, *, now: datetime | None = None) -> None:
        # 목록 조회에 실패한 채 다음 날 04시를 넘기면 새 파일의 존재를 알 수 없다.
        started = (now or datetime.now(KST)).astimezone(KST)
        through = started.date() - timedelta(days=started.time() <= CUTOFF)
        try:
            files = _publications(client, bucket, self.tenant)
            if not files:
                raise ValueError("대여소 기준판이 없습니다.")
            updated = {f.day: f for f in files}
            if any(updated.get(day) != old for day, old in self._known.items()):
                raise ValueError("게시된 대여소 기준판이 교체되거나 삭제됐습니다.")
        except Exception as exc:  # noqa: BLE001 - S3 조회 실패 시 확인 완료한 날짜까지만 허용
            LOG.warning(
                "기준판 목록 조회 실패 tenant=%s error=%s",
                self.tenant,
                type(exc).__name__,
            )
            return
        # 뒤늦게 올라온 과거 파일이 더 최근 날짜의 전체 사본을 밀어내지 않는다.
        by_day = {}
        latest = date.min
        for item in files:
            if item.day > latest and item.effective <= through + timedelta(days=1):
                by_day[item.effective] = item
                latest = item.day
        tables = {}
        for file in list(by_day.values())[-3:]:
            table = self._tables.get(file)
            if table is None:
                try:
                    key = f"stations/{self.tenant}/{file.day.isoformat()}.csv"
                    raw = read_s3(client, bucket, key, MAX_BYTES, etag=file.etag)
                    table = parse_table(self.tenant, file.day, raw)
                    LOG.info(
                        "기준판 준비 tenant=%s day=%s sha256=%s",
                        self.tenant,
                        file.day,
                        table.digest,
                    )
                except Exception as exc:  # noqa: BLE001 - 손상된 날짜를 구판으로 대체하지 않는다
                    LOG.warning(
                        "기준판 로딩 실패 tenant=%s day=%s error=%s",
                        self.tenant,
                        file.day,
                        type(exc).__name__,
                    )
            tables[file] = table
        with self._lock:
            self._tables = tables
            self._known = updated
            self._through = through

    def select(self, base_time: datetime) -> StationTable:
        day = (base_time.astimezone(KST) - APPLY).date()
        with self._lock:
            if day <= self._through:
                for file, table in reversed(self._tables.items()):
                    if file.effective <= day:
                        if table is not None:
                            return table
                        break
        raise ServiceUnavailable
