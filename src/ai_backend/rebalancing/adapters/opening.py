"""첫 회차에 쓸 전날 거래를 두 지역의 사건 시각으로 읽는다. 시간별 재고는 보간하지 않는다."""

from dataclasses import replace
from datetime import time, timedelta

from ai_backend.simulation import DAY, EPOCH, MissingTripMonth

from ..engine import EventKind, Opening, PriorTrade
from ..engine.cutoff import LEAD
from ..regions import DAEJEON, SEOUL


def operating_opening(at, evidence: Opening | None) -> Opening:
    """01시 판단용 수신 근거만 전달한다. 운행 파일과 합성 재고로 소급하지 않는다."""
    if at.utcoffset() != timedelta(hours=9) or at.time() != time(1):
        raise ValueError("대전 첫 정책은 KST 01시입니다.")
    cutoff = at - LEAD
    if evidence is None or evidence.assumed_receipt:
        return Opening(observed_slots=frozenset())
    if evidence.observed_slots is not None and evidence.covered:
        raise ValueError("대전 수집 근거를 지점 또는 구간 중 하나로 지정하세요.")
    slots = evidence.observed_slots
    if slots is None:
        slots = frozenset((key, i) for key in evidence.covered for i in range(7))
    if evidence.observed_at != cutoff or evidence.received_at != cutoff:
        evidence = replace(
            evidence, stations=(), centers=(), observed_at=None, received_at=None
        )
    return replace(evidence, covered=frozenset(), observed_slots=slots)


def with_opening(data, drive, cache, region, lead_minutes, historical=False):
    if region == DAEJEON and data.initial.at.time() == time(1):
        if lead_minutes != 2:
            raise ValueError("대전 01시 판단은 00:58 마감이 필요합니다.")
        return replace(data, opening=operating_opening(data.initial.at, data.opening))
    if not lead_minutes or data.opening is not None:
        return data
    at = data.initial.at
    previous = at.date() - timedelta(days=1)
    try:
        rows = _previous_rows(drive, previous, cache, region)
    except MissingTripMonth:
        # 개발은 미확인으로 진행한다. 본 실험은 사전 검사에서 수신 근거를 요구한다.
        missing = set(data.missing_history_months) | {previous.strftime("%Y-%m")}
        return replace(
            data,
            opening=Opening(assumed_receipt=True),
            missing_history_months=tuple(sorted(missing)),
        )

    opening = _opening(at, data.initial.by_station, rows)
    if historical and opening.trades:
        opening = replace(opening, replay_cutoff=at - LEAD)
    return replace(data, opening=opening)


def _previous_rows(drive, previous, cache, region):
    if region == SEOUL:
        from .seoul import daily_trips

        # 같은 날짜의 대여·반납 한 쌍 중 시간 창에 들어오는 쪽만 아래에서 사용한다.
        return daily_trips(drive, previous, cache, months={})
    elif region == DAEJEON:
        from ai_backend.simulation.daejeon import daily_events

        return daily_events(drive, previous, cache)
    else:
        raise ValueError("첫 회차 실적을 지원하지 않는 지역입니다.")


def _opening(at, stations, rows):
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
            if key in stations:
                when = at + timedelta(seconds=int(sec) - end)
                trades.append(PriorTrade(key, kind, when, when))
    # 과거 자료에는 수신 시각이 없다. 빈 칸을 0건으로 확정하거나 자정 재고를 복제하지 않는다.
    return Opening(tuple(trades), assumed_receipt=True)
