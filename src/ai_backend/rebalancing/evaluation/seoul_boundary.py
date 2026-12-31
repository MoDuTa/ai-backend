"""서울의 자정 보존 오차와 독립일 초기화로 바뀐 수량을 분리한다."""

from dataclasses import asdict


def movement(before, after, *, reset=False, rollover=False, registered=0, retired=0):
    """하루 안에서는 누적 유출입 차이를, 날짜 경계에서는 기준판 변동만 반영한다."""
    boundary = reset or rollover or registered or retired
    delta = after.total - before.total
    flow = 0 if boundary else after.net_inflow - before.net_inflow
    residual = delta - flow - registered + retired
    if not reset and residual:
        raise ValueError(f"서울 자전거 수량 불일치 {residual:+d}대")
    return {
        "before": {**asdict(before), "total": before.total},
        "after": {**asdict(after), "total": after.total},
        "net_flow": flow,
        "registered": registered,
        "retired": retired,
        "reset_delta": residual if reset else 0,
        "error": 0 if reset else residual,
    }


def midnight_audit(initial, closing, settlement):
    balance = closing.balance
    if len(closing.riding) != balance.riding or len(closing.held) != balance.held:
        raise ValueError("서울 자정 운행·보류 건수 불일치")
    return {
        "day": movement(initial, balance),
        "midnight": closing.summary(),
        "unobserved": sum(s.inventory is None for s in closing.snapshot.stations),
        "settlement": movement(balance, settlement.final.balance)
        if settlement
        else None,
    }
