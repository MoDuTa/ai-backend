"""서울 C0 비교 전용. 기존 기준선의 분모와 채택 판정에는 관여하지 않는다."""

from collections import Counter
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from ..adapters.seoul_campaign import load_campaign
from ..engine.seoul_campaign import campaign_period
from .independent_metrics import SERVICE, _common_rows, _service


class WindowMeter:
    """지급은 해당 거래 시각, 차량과 재고는 10분 구간으로 귀속한다."""

    def __init__(self, campaigns, day):
        self.campaigns = campaigns
        self.today = campaigns[day]
        self.by_day = Counter()
        self.full = Counter()
        self.active = Counter()

    def record(self, result):
        at = result.snapshot.at - timedelta(minutes=10)
        terms = result.reward.seoul
        usage = {
            "slots": 1,
            "distance_m": round(1000 * terms.distance_km),
            "empty_minutes": terms.empty_minutes,
            "excess_minutes": terms.excess_minutes,
        }
        self.full.update(usage)
        if self.today.active(at):
            self.active.update(usage)
        self.payments(result.payments)

    def payments(self, items):
        for p in items:
            self.full["approved_points"] += p.approved
            day = p.transaction_at.date()
            source = self.campaigns.get(day)
            # 주간 마지막 날의 종료 정산도 전체 승인액에 보존한다.
            target = day if source else self.today.day
            self.by_day[target, "full"] += p.approved
            if source and source.active(p.transaction_at):
                self.by_day[target, "active"] += p.approved


KEYS = ("slots", "distance_m", "empty_minutes", "excess_minutes", "approved_points")


def summarize(rows):
    result = []
    for condition, policy in dict.fromkeys((r["condition"], r["policy"]) for r in rows):
        group = [
            r for r in rows if (r["condition"], r["policy"]) == (condition, policy)
        ]

        def totals(scope, group=group):
            data = [r[scope] for r in group]
            return {**_service(data), **{k: sum(d[k] for d in data) for k in KEYS}}

        result.append(
            {
                "condition": condition,
                "policy": policy,
                "full": totals("full"),
                "active": totals("active"),
            }
        )
    return result


class CampaignComparison:
    def __init__(self, drive, days, holidays, source):
        # 명단은 하루씩 확인하되 추정에 필요한 전년도 월 자료는 선정 구간마다 한 번만 읽는다.
        estimate = source == "estimate"
        if not estimate and not isinstance(source, Path):
            raise ValueError("C0는 전년 추정 또는 지정 명단 CSV를 선택하세요.")
        self.selection = "estimate" if estimate else "file"
        self.points = Counter()
        self.campaigns = {}
        cache = {}
        for day in days:
            period = campaign_period(day)
            if (
                estimate
                and period in cache
                and day.weekday() < 5
                and day not in holidays
            ):
                row = replace(cache[period], day=day)
            else:
                row = load_campaign(
                    drive,
                    day,
                    holidays,
                    path=None if estimate else source,
                    estimate=estimate,
                )
                if estimate and row.source != "inactive":
                    cache[period] = row
            self.campaigns[day] = row
        self.rows = []

    def meter(self, day):
        return WindowMeter(self.campaigns, day)

    def add(self, day, samples, meters):
        # 기존 peak는 정책 개입 전 대여·반납 원 시각의 07~09·17~19시 마스크다.
        for row in _common_rows(samples, tuple(meters)):
            key = row["policy"]
            condition, policy = key.rsplit(":", 1)
            meter = meters[key]
            if (
                meter.full["slots"] != 144
                or meter.full["approved_points"] != row["approved_points"]
            ):
                raise ValueError("서울 C0 비교 구간 또는 승인액 불일치")
            for (date, scope), points in meter.by_day.items():
                self.points[str(date), condition, policy, scope] += points
            active = row["peak"] if meter.active["slots"] else Counter()
            self.rows.append(
                {
                    "day": str(day),
                    "condition": condition,
                    "policy": policy,
                    "full": {
                        **{k: row[k] for k in SERVICE},
                        **{k: meter.full[k] for k in KEYS},
                    },
                    "active": {
                        **{k: active[k] for k in SERVICE},
                        **{k: meter.active[k] for k in KEYS},
                    },
                }
            )

    def report(self):
        # 심사가 다음 날 끝나도 승인액은 대여·반납 발생일의 해당 구간에 한 번만 포함한다.
        for row in self.rows:
            for scope in ("full", "active"):
                row[scope]["approved_points"] = self.points[
                    row["day"], row["condition"], row["policy"], scope
                ]
        return {
            "selection": self.selection,
            "schema": "seoul-c0-comparison-v1",
            "days": [c.signature() for c in self.campaigns.values()],
            "rows": self.rows,
            "summary": summarize(self.rows),
        }


def verify_comparison(batch):
    if "campaign" not in batch:
        return
    report = batch["campaign"]
    rows = report["rows"]
    days = {d["day"]: d for d in report["days"]}
    expected = set()
    for r in batch["rows"]:
        key = (r["day"], r.get("mode", r.get("condition")))
        expected.update(((*key, r["policy"]), (*key, "C0")))
    if (
        batch["region"] != "seoul"
        or report["schema"] != "seoul-c0-comparison-v1"
        or report["selection"] not in ("file", "estimate")
        or len(days) != len(report["days"])
        or set(days) != {key[0] for key in expected}
        or len(rows) != len(expected)
        or {(r["day"], r["condition"], r["policy"]) for r in rows} != expected
        or report["summary"] != summarize(rows)
    ):
        raise ValueError("서울 C0 비교 조건 또는 요약 불일치")
    for row in rows:
        active = row["active"]
        full = row["full"]
        slots = 0 if days[row["day"]]["source"] == "inactive" else 24
        if (
            full["slots"] != 144
            or active["slots"] != slots
            or any(not 0 <= active[k] <= full[k] for k in (*SERVICE, *KEYS))
            or (not slots and any(active.values()))
        ):
            raise ValueError("서울시 정책 활성 시간대 집계 불일치")
