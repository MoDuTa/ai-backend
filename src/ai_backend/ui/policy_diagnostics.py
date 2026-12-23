"""서울·대전의 저장된 하루 검증 결과에서 정책 적용 조건과 예산을 확인한다."""

from datetime import datetime

from nicegui import ui

REASONS = {
    "closed": "미운영",
    "missing_inventory": "재고",
    "missing_center": "센터",
    "missing_forecast": "수요 예측",
    "missing_range": "적정 재고",
    "missing_usage": "최근 실적",
    "missing_work": "차량 작업",
}


def _rate(row):
    return "—" if row["rate"] is None else f"{row['rate']:.1%}"


def _missing(row):
    return (
        " · ".join(f"{REASONS.get(k, k)} {v:,}" for k, v in row["inactive"].items())
        or "없음"
    )


def show_diagnostics(summary, budget):
    if budget:
        at = budget["offer_unavailable_at"]
        end = (
            datetime.fromisoformat(at).strftime("%H:%M:%S") if at else "하루 동안 가능"
        )
        ui.label(
            f"시민 표시 중단 · {end}   |   {'월' if budget.get('period') == 'monthly' else '일'} 예산 {budget['limit']:,}P · 마감 잔액 {budget['closing_remaining']:,}P"
        )
    if not summary:
        ui.label("이전 검증에는 적용률 기록이 없습니다. 새 하루 검증에서 확인하세요.")
        return
    ui.label(
        f"정책 적용 가능 {_rate(summary)} · {summary['active']:,} / {summary['slots']:,}개 대여소·시각"
    ).classes("font-bold")
    ui.label(f"제외 사유 · {_missing(summary)}")
    ui.label(
        "강화학습에 필요한 입력이 갖춰진 비율입니다. 예산과 실제 지급 여부는 별도로 집계하며, 제외 사유는 첫 항목만 셉니다."
    ).classes("subtle")
    for label, rows, timeline in (
        ("센터", summary["by_center"].items(), False),
        ("시각", ((r["at"], r) for r in summary["intervals"]), True),
    ):
        columns = [label, "적용 가능", "비율", "제외 사유"]
        if timeline:
            columns.extend(["승인(P)", "마감 잔액(P)"])
        items = []
        for key, row in rows:
            values = [
                key,
                f"{row['active']:,} / {row['slots']:,}",
                _rate(row),
                _missing(row),
            ]
            if timeline:
                values.extend([row["approved_points"], row["remaining"]])
            items.append(dict(zip(columns, values, strict=True)))
        ui.table(
            columns=[
                {"name": k, "field": k, "label": k, "align": "left"} for k in columns
            ],
            rows=items,
            row_key=label,
            pagination=12,
        ).classes("w-full")
