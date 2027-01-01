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
from pathlib import Path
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


def station_number(region: str, raw: object) -> str | None:
    """기준판·모델 피처의 원본 번호를 지역별 조회 키로 변환한다."""
    if not isinstance(raw, str):
        return None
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
        number = station_number(region, row["stationNo"].strip())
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


def s3_updates(client, bucket: str):
    """분리 API에서 승인 기준판보다 최신인 전체 사본만 조건부로 읽는다."""

    def latest(tenant: str, through: date, baseline: date) -> StationTable | None:
        files = _publications(client, bucket, tenant)
        if any(f.day == baseline and f.effective > through for f in files):
            raise ValueError(
                "승인 기준판의 S3 게시 마감이 지나 다음 적용일을 기다립니다."
            )
        selected = max(
            (f for f in files if f.effective <= through and f.day > baseline),
            key=lambda f: f.day,
            default=None,
        )
        if selected is None:
            return None
        key = f"stations/{tenant}/{selected.day}.csv"
        data = read_s3(client, bucket, key, MAX_BYTES, etag=selected.etag)
        return parse_table(tenant, selected.day, data)

    return latest


def local_updates(root: Path, read):
    """시험 사본은 복사 시각과 무관하게 파일명 날짜의 마감까지 게시된 것으로 본다."""
    root = root.resolve(strict=True)

    def latest(tenant: str, through: date, baseline: date) -> StationTable | None:
        folder = (root / "stations" / tenant).resolve(strict=True)
        if not folder.is_relative_to(root):
            raise ValueError("로컬 기준판 폴더가 모델 루트를 벗어났습니다.")
        days = (
            date.fromisoformat(p.stem)
            for p in folder.glob("*.csv")
            if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\.csv", p.name)
        )
        day = max((d for d in days if baseline < d <= through), default=None)
        if day is None:
            return None
        return parse_table(tenant, day, read(f"stations/{tenant}/{day}.csv", MAX_BYTES))

    return latest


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
