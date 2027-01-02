"""01시 운영일의 실제 승인만 처리일별로 검산한다. 초기 준비분은 기초 잔액에만 있다."""

from calendar import monthrange
from datetime import date, timedelta


class CalendarBudget:
    def __init__(self, engine):
        self.rows = []
        self.seen = set()
        opening = engine.mileage_state
        self.initial_spent = (
            opening.city_day_opening_spent
            if opening.city_day_opening_spent is not None
            else opening.city_spent
            - sum(opening.daily.values())
            - opening.delayed_total()
        )
        self.begin(engine)

    def begin(self, engine):
        day = engine.snapshot.at.date().isoformat()
        if self.rows and self.rows[-1]["date"] == day:
            return
        monthly = engine.budget
        daily = engine.daily_budget
        self.rows.append(
            {
                "date": day,
                "limit": monthly.limit,
                "opening_remaining": monthly.remaining,
                "closing_remaining": monthly.remaining,
                "approved_points": 0,
                "restored_points": 0,
                "net_spent": 0,
                "rejections": {},
                "below_100_at": engine.snapshot.at.isoformat()
                if monthly.remaining < 100
                else None,
                "daily": None
                if daily is None
                else {
                    "limit": daily.limit,
                    "opening_remaining": daily.remaining,
                    "closing_remaining": daily.remaining,
                    "below_100_at": engine.snapshot.at.isoformat()
                    if daily.remaining < 100
                    else None,
                    "denied": 0,
                },
            }
        )

    def record(self, payments, closing):
        row = self.rows[-1]
        daily = row["daily"]
        for p in payments:
            key = (p.trip_id, p.kind)
            if key in self.seen or p.at.date().isoformat() != row["date"]:
                raise ValueError("승인 처리일 또는 거래 키가 중복됩니다.")
            self.seen.add(key)
            row["approved_points"] += p.approved
            row["net_spent"] = row["approved_points"] - row["restored_points"]
            row["closing_remaining"] -= p.approved
            if p.approved < p.requested:
                counts = row["rejections"]
                counts[p.reason] = counts.get(p.reason, 0) + 1
            if row["below_100_at"] is None and row["closing_remaining"] < 100:
                row["below_100_at"] = p.at.isoformat()
            if daily:
                daily["closing_remaining"] -= p.approved
                daily["denied"] += int(p.reason == "city_daily")
                if daily["below_100_at"] is None and daily["closing_remaining"] < 100:
                    daily["below_100_at"] = p.at.isoformat()
        if (
            closing is None
            or row["closing_remaining"] != closing.remaining
            or closing.limit != row["limit"]
        ):
            raise ValueError("처리일별 월 잔액과 승인액이 다릅니다.")

    def finish(self, engine, extra):
        row = self.rows[-1]
        if (
            row["daily"]
            and row["daily"]["closing_remaining"] != engine.daily_budget.remaining
        ):
            raise ValueError("처리일별 일 잔액과 승인액이 다릅니다.")
        return dict(
            **(
                {"daily": {"days": [r["daily"] for r in self.rows]}}
                if row["daily"]
                else {}
            ),
            calendar_days=self.rows,
            midnight_spent=self.initial_spent,
            settlement_approved=extra,
            remaining_after_settlement=engine.budget.remaining,
        )


def check_calendar_budget(budget, approved):
    first, second = budget["calendar_days"]
    start = date.fromisoformat(first["date"])
    if (
        second["date"] != (start + timedelta(days=1)).isoformat()
        or first["limit"] != budget["limit"]
        or first["opening_remaining"] != budget["opening_remaining"]
        or not 0 <= budget["settlement_approved"] <= second["approved_points"]
        or not 0
        <= budget["midnight_spent"]
        <= first["limit"] - first["opening_remaining"]
        or (first["daily"] is None) != (second["daily"] is None)
        or ("daily" in budget) != (first["daily"] is not None)
        or (
            "daily" in budget
            and budget["daily"] != {"days": [first["daily"], second["daily"]]}
        )
        or sum(row["approved_points"] for row in (first, second)) != approved
        or second["closing_remaining"] != budget["remaining_after_settlement"]
        or second["closing_remaining"] + budget["settlement_approved"]
        != budget["closing_remaining"]
    ):
        raise ValueError("운영일 승인 합계 또는 종료 정산 불일치")
    if second["date"][:7] == first["date"][:7]:
        if (
            first["limit"] != second["limit"]
            or first["closing_remaining"] != second["opening_remaining"]
        ):
            raise ValueError("자정 월 잔액 이월 불일치")
    elif second["opening_remaining"] != second["limit"]:
        raise ValueError("새 달 월 배정액 불일치")
    for row in (first, second):
        day = date.fromisoformat(row["date"])
        if (
            row["restored_points"] != 0
            or row["net_spent"] != row["approved_points"] - row["restored_points"]
            or (row["below_100_at"] is not None) != (row["closing_remaining"] < 100)
            or any(type(n) is not int or n <= 0 for n in row["rejections"].values())
            or row["approved_points"] < 0
            or not 0
            <= row["closing_remaining"]
            <= row["opening_remaining"]
            <= row["limit"]
            or row["opening_remaining"] - row["closing_remaining"] != row["net_spent"]
        ):
            raise ValueError("처리일별 월 예산 검산 오류")
        daily = row["daily"]
        if daily is not None:
            midnight = (
                row["limit"] - budget["midnight_spent"]
                if row is first
                else row["opening_remaining"]
            )
            limit = midnight // (monthrange(day.year, day.month)[1] - day.day + 1)
            if (
                daily["limit"] != limit
                or (daily["below_100_at"] is not None)
                != (daily["closing_remaining"] < 100)
                or daily["denied"] != row["rejections"].get("city_daily", 0)
                or not 0
                <= daily["closing_remaining"]
                <= daily["opening_remaining"]
                <= limit
                or limit - daily["opening_remaining"]
                != midnight - row["opening_remaining"]
                or daily["opening_remaining"] - daily["closing_remaining"]
                != row["approved_points"]
            ):
                raise ValueError("처리일별 일 한도 검산 오류")
