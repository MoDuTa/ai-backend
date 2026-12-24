"""첫 회차에 쓸 전날 거래를 두 지역의 사건 시각으로 읽는다. 시간별 재고는 보간하지 않는다."""

from dataclasses import replace
from datetime import timedelta

from ai_backend.simulation import DAY, EPOCH

from ..engine import EventKind, Opening, PriorTrade
from ..regions import DAEJEON, SEOUL


def with_opening(data, drive, cache, region, lead_minutes):
    if not lead_minutes or data.opening is not None:
        return data
    at = data.initial.at
    previous = at.date() - timedelta(days=1)
    if region == SEOUL:
        from .seoul import daily_trips

        # 같은 날짜의 대여·반납 한 쌍 중 시간 창에 들어오는 쪽만 아래에서 사용한다.
        rows = daily_trips(drive, previous, cache, months={})
    elif region == DAEJEON:
        from ai_backend.simulation.daejeon import daily_events

        rows = daily_events(drive, previous, cache)
    else:
        raise ValueError("첫 회차 실적을 지원하지 않는 지역입니다.")

    end = (at.date() - EPOCH).days * DAY
    trades = []
    for stamp, station, kind in (
        ("start", "origin", EventKind.RENTAL),
        ("end", "destination", EventKind.RETURN),
    ):
        mask = rows[stamp].between(end - 62 * 60, end, inclusive="left")
        for sec, key in rows.loc[mask, [stamp, station]].itertuples(
            index=False, name=None
        ):
            key = str(key)
            if key in data.initial.by_station:
                when = at + timedelta(seconds=int(sec) - end)
                trades.append(PriorTrade(key, kind, when, when))
    # 과거 자료에는 수신 시각이 없다. 빈 칸을 0건으로 확정하거나 자정 재고를 복제하지 않는다.
    return replace(data, opening=Opening(tuple(trades), assumed_receipt=True))
