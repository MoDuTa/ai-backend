"""같은 조건에서 완주·정산한 두 정책의 거리비와 승인 마일리지를 비교한다.

입력은 정수 m, M, 초 단위다. 승인 1M을 액면 1원으로 두고 사용률을 적용한다.
단가는 사후 계산에만 쓰며 비용이 유리해도 서비스 판정을 변경하지 않는다.
"""

import csv
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import StringIO

COST_VERSION = "mileage-distance-v1"
SEOUL_RATES = (200, 300, 379, 450)
type Sample = tuple[str, int, int]  # KST 운영일, 시민 시드, 반복 번호
type Number = int | float | Decimal


def _text(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _sample(day: str, seed: int, repeat: int) -> Sample:
    if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
        raise ValueError("비용 비교 날짜는 YYYY-MM-DD로 지정하세요.")
    if any(type(v) is not int or v < 0 for v in (seed, repeat)):
        raise ValueError("시드와 반복 번호는 0 이상 정수여야 합니다.")
    return day, seed, repeat


@dataclass(frozen=True, slots=True, kw_only=True)
class CostDay:
    """하루의 실주행(공차·복귀 포함)과 마감 후 실제 승인액.

    input_hash는 원본, 초기 재고, 배차·수요·예산 규칙과 블록 첫 원장을 포함한
    공통 입력의 SHA-256이다. 전날 정책에 따라 달라진 잔액은 여기에 넣지 않는다.
    source_hash는 각 정책의 개별 결과 파일에 대한 SHA-256이다. 집계 전에
    자정 이후 정산분의 중복과 원장 차액을 확인한 완주일만 settled로 표시한다.
    """

    region: str
    condition: str
    policy_id: str
    run_id: str
    day: str
    seed: int
    input_hash: str
    source_hash: str
    distance_m: int
    approved_points: int
    work_seconds: int
    settled: bool
    repeat: int = 0
    model_id: str | None = None

    def __post_init__(self):
        _sample(self.day, self.seed, self.repeat)
        if self.region not in ("seoul", "daejeon"):
            raise ValueError("비교 지역이 서울 또는 대전인지 확인하세요.")
        if not all(_text(v) for v in (self.condition, self.policy_id, self.run_id)):
            raise ValueError("조건과 정책·실행 ID를 지정하세요.")
        if self.model_id is not None and not _text(self.model_id):
            raise ValueError("모델 ID가 비어 있습니다.")
        for digest in (self.input_hash, self.source_hash):
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"{self.day} 입력과 결과의 SHA-256을 확인하세요.")
        for value in (self.distance_m, self.approved_points, self.work_seconds):
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{self.day} 거리(m)·승인액(M)·작업초는 0 이상 정수여야 합니다."
                )


def _index(records: Iterable[CostDay], expected: set[Sample]) -> dict[Sample, CostDay]:
    result = {}
    policies = set()
    for row in records:
        key = (row.day, row.seed, row.repeat)
        if key in result:
            raise ValueError(f"중복 비용 기록입니다. {key}")
        if row.settled is not True:
            raise ValueError(f"미완료 또는 미정산 기록입니다. {key}")
        result[key] = row
        policies.add((row.policy_id, row.model_id, row.region, row.condition))
    if missing := expected - result.keys():
        raise ValueError(f"비용 비교 대상이 누락됐습니다. {sorted(missing)}")
    if extra := result.keys() - expected:
        raise ValueError(f"비용 비교 대상에 없는 기록입니다. {sorted(extra)}")
    if len(policies) != 1:
        raise ValueError("한쪽에 다른 정책·모델·지역·조건이 섞였습니다.")
    return result


def _decimal(value: Number) -> Fraction:
    # 0.1과 같은 입력은 이진 부동소수의 근삿값을 판정에 사용하지 않는다.
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError("비용 가정은 숫자로 입력하세요.")
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError("비용 가정은 0 이상의 유한한 값이어야 합니다.")
    return Fraction(number)


def _number(value: Fraction | None) -> int | float | None:
    """정확한 유리수로 판정한 뒤에만 JSON 숫자로 내보낸다."""
    if value is None:
        return None
    return value.numerator if value.denominator == 1 else float(value)


def _rates(region, rates, source):
    if rates is None:
        if region == "daejeon":
            return [(None, "대전 승인 단가 미등록")]
        return [
            (Fraction(c), "서울 2025 결산 환산" if c == 379 else "서울 민감도 가정")
            for c in SEOUL_RATES
        ]
    prices = [_decimal(c) for c in rates]
    if not prices or len(prices) != len(set(prices)) or not _text(source):
        raise ValueError(
            "지역 단가 목록과 근거를 확인하세요. 단가 중복은 허용하지 않습니다."
        )
    return [(price, source) for price in prices]


def _threshold(distance: Fraction, extra: Fraction):
    if distance == 0:
        if extra == 0:
            return "전 구간", None, "거리와 승인 부담이 같아 모든 단가에서 동률"
        return "해당 없음", None, "거리 차이가 없어 승인 부담으로 결정"
    if distance * extra < 0:
        return (
            "해당 없음",
            None,
            "거리와 승인 부담이 같은 방향으로 변해 양의 분기점 없음",
        )
    kind = "최소" if distance > 0 else "최대"
    return kind, extra / distance, "분기점에서 동률"


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def compare_costs(
    baseline: Iterable[CostDay],
    candidate: Iterable[CostDay],
    *,
    expected: Iterable[Sample],
    service_result: str = "미판정",
    redemption_ratio: Number = 1,
    rates: Iterable[Number] | None = None,
    rate_source: str | None = None,
) -> list[dict]:
    """평가 전에 등록한 날짜·시드·반복 조합을 모두 대조하고 단가별로 한 행씩 반환한다.

    불완전한 쌍은 집계하지 않고 ValueError로 사유를 알린다. UI는 이때 공식
    합산을 보류한다. 단가·사용률을 변경해도 동일한 비교 ID를 유지한다.
    """
    samples = sorted(_sample(*key) for key in expected)
    keys = set(samples)
    if not keys or len(keys) != len(samples):
        raise ValueError("비어 있거나 중복된 평가 대상입니다.")
    if not _text(service_result):
        raise ValueError("서비스 판정을 명시하세요.")
    usage = _decimal(redemption_ratio)
    if usage > 1:
        raise ValueError("사용률은 0~1 범위입니다.")

    left, right = _index(baseline, keys), _index(candidate, keys)
    a, b = left[samples[0]], right[samples[0]]
    if (a.region, a.condition) != (b.region, b.condition):
        raise ValueError("두 정책의 지역 또는 운영 조건이 다릅니다.")

    # 반복을 먼저 평균해 같은 날짜의 모든 시드에 동일한 가중치를 준다.
    repeats = Counter((day, seed) for day, seed, _ in samples)
    seed_counts = Counter(day for day, seed in repeats)
    weights = {}
    sources = []
    identity = sha256(COST_VERSION.encode())
    for key in samples:
        x, y = left[key], right[key]
        if x.input_hash != y.input_hash:
            raise ValueError(f"두 정책의 공통 입력 판본이 다릅니다. {key}")
        day, seed, repeat = key
        weights[key] = Fraction(1, seed_counts[day] * repeats[day, seed])
        identity.update(_json([asdict(x), asdict(y)]).encode())
        sources.append(
            {
                "day": day,
                "seed": seed,
                "repeat": repeat,
                "input_hash": x.input_hash,
                "baseline_run": x.run_id,
                "candidate_run": y.run_id,
                "baseline_hash": x.source_hash,
                "candidate_hash": y.source_hash,
            }
        )

    summary = {
        "formula_version": COST_VERSION,
        "comparison_id": identity.hexdigest(),
        "baseline_id": a.policy_id,
        "candidate_id": b.policy_id,
        "baseline_model": a.model_id,
        "candidate_model": b.model_id,
        "region": a.region,
        "condition": a.condition,
        "days": len(seed_counts),
        "seeds": sorted({seed for _, seed in repeats}),
        "samples": len(samples),
        "sources": sources,
        "service_result": service_result,
        "redemption_ratio": _number(usage),
        "redemption_source": "승인 액면 전액 사용 가정"
        if usage == 1
        else "사용률 가정",
    }
    totals = {}
    for field, label in (
        ("distance_m", "m"),
        ("approved_points", "points"),
        ("work_seconds", "work_seconds"),
    ):
        for side, rows in (("baseline", left), ("candidate", right)):
            name = f"{side}_{label}"
            raw = {key: getattr(rows[key], field) for key in samples}
            summary[f"raw_{name}"] = sum(raw.values())
            totals[name] = sum(weights[key] * value for key, value in raw.items())
            summary[name] = _number(totals[name])
        base = totals[f"baseline_{label}"]
        delta = totals[f"candidate_{label}"] - base
        summary[f"{label}_change_ratio"] = _number(delta / base) if base else None

    distance = (totals["baseline_m"] - totals["candidate_m"]) / 1000
    extra = (totals["candidate_points"] - totals["baseline_points"]) * usage
    kind, threshold, reason = _threshold(distance, extra)
    summary.update(
        km_saved=_number(distance),
        extra_cost_krw=_number(extra),
        break_even_krw_per_km=_number(threshold),
        threshold_kind=kind,
    )
    result = []
    for price, source in _rates(a.region, rates, rate_source):
        saving = net = None
        verdict = "판정 보류"
        if price is not None:
            saving = price * distance
            net = saving - extra
            verdict = "유리" if net > 0 else "불리" if net < 0 else "동률"
        result.append(
            dict(
                **summary,
                rate_krw_per_km=_number(price),
                rate_source=source,
                vehicle_saving_krw=_number(saving),
                net_saving_krw=_number(net),
                cost_result=verdict,
                reason=reason if price is not None else f"{source} · {reason}",
            )
        )
    return result


def costs_json(rows: Iterable[dict]) -> str:
    """결과 원본을 UTF-8 JSON용 문자열로 변환한다."""
    return _json(list(rows))


def _csv_cell(value):
    if isinstance(value, list):
        return _json(value)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def costs_csv(rows: Iterable[dict]) -> str:
    """화면과 같은 비교 결과를 한 단가당 한 행으로 내보낸다."""
    records = list(rows)
    if not records:
        raise ValueError("내보낼 비교 결과가 없습니다.")
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(records[0]))
    writer.writeheader()
    for row in records:
        writer.writerow({k: _csv_cell(v) for k, v in row.items()})
    return output.getvalue()
