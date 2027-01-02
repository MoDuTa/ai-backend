"""대전 독립 정책의 결정 시각 기록. 실제 승인·배차 결과와 구분한다."""

from collections import Counter, defaultdict

from ..contracts import Mileage, TruckIntervention
from ..observations import (
    center_features,
    inactive_reason,
    mileage_reason,
    truck_status,
)


def application(counts, *, peak=False):
    excluded = sum(counts.get(k, 0) for k in ("excluded", "delegated", "forced_zero"))
    success = sum(
        counts.get(k, 0)
        for k in ("voluntary_zero", "intervention", "offer", "no_offer")
    )
    n = sum(counts.values()) - excluded
    return {
        "success": success,
        "opportunities": n,
        "excluded": excluded,
        "missing": n - success,
        "rate": success / n if n else None,
        "status": ("pass" if 5 * success >= 4 * n else "hold")
        if n
        else "not_applicable"
        if peak and excluded
        else "hold",
    }


class DecisionAudit:
    """합친 StationAction의 빈 자리에 들어간 0을 자발적인 선택으로 세지 않는다."""

    def __init__(self, policy):
        self.truck = policy in ("T0", "T", "T+E0-A")
        self.mileage = (
            "E0-A"
            if policy in ("E0-A", "T+E0-A")
            else "C"
            if policy in ("T", "C")
            else None
        )
        self.counts = defaultdict(Counter)
        self.reasons = defaultdict(Counter)
        self.peaks = {band: defaultdict(Counter) for band in ("am", "pm")}
        self.peak_reasons = {band: defaultdict(Counter) for band in self.peaks}

    def record(self, plan):
        state = plan.decision.observation
        if not state.tashu_operating:
            raise ValueError("대전 운영일 전용 판단 기록입니다.")
        snapshot = state.snapshot
        centers = {c.center_id: c for c in snapshot.centers}
        ready = {
            k for k, c in centers.items() if center_features(c, snapshot) is not None
        }
        separate = plan.independent
        actions = plan.decision.actions
        rows = {}
        for s in snapshot.stations:
            key = s.station_no
            row = {}
            if self.mileage:
                offer = (
                    separate.offers.get(key)
                    if separate
                    else actions[key].mileage
                    if key in actions
                    else None
                )
                reason = mileage_reason(s, centers)
                if not s.operating:
                    mode = "excluded"
                elif offer is None:
                    mode = "deferred"
                    reason = reason or (
                        "policy_error"
                        if separate and separate.offer_error
                        else "missing_output"
                        if self.mileage == "E0-A"
                        else "missing_range_or_projection"
                    )
                else:
                    mode = "no_offer" if offer is Mileage.NONE else "offer"
                    reason = "rule" if self.mileage == "C" else "selected"
                row[self.mileage] = self._decision(self.mileage, mode, reason, offer)
            if self.truck:
                center = centers.get(s.center_id)
                mode, reason = truck_status(
                    state, s, inactive_reason(s, state, ready), center
                )
                action = separate.interventions.get(key) if separate else None
                if mode in ("forced_zero", "choice") and action is None:
                    mode, reason = (
                        "deferred",
                        "policy_error"
                        if separate and separate.truck_error
                        else "missing_output",
                    )
                elif mode == "choice":
                    mode = (
                        "voluntary_zero"
                        if action is TruckIntervention.NONE
                        else "intervention"
                    )
                elif (
                    mode == "forced_zero" and action is not TruckIntervention.NONE
                ) or (mode != "forced_zero" and action is not None):
                    raise ValueError("트럭 판단 사유와 개입률이 일치하지 않습니다.")
                row["T"] = self._decision("T", mode, reason, action)
                row["T"]["working"] = (
                    center.active_trucks if center and s.center_id in ready else None
                )
                row["T"]["rostered"] = (state.rostered_trucks or {}).get(s.center_id)
            if row:
                rows[key] = row
        self.observe(snapshot.at.hour, rows)
        return {
            "at": snapshot.at.isoformat(),
            "cutoff": snapshot.observation_cutoff.isoformat(),
            "stations": rows,
        }

    def _decision(self, component, mode, reason, value):
        return {
            "status": mode,
            "reason": reason,
            "action": value.value if value is not None else None,
        }

    def replay(self, at, rows, station_ids):
        """분모 집계 전에 정책 조합과 결정 당시의 지급·위임 의미를 복원한다."""
        from ..engine.operating import rental_allowed

        if set(rows) != station_ids:
            raise ValueError("재생 지점과 판단 지점이 다릅니다.")
        expected = {k for k in (self.mileage, "T" if self.truck else None) if k}
        for components in rows.values():
            if components.keys() != expected:
                raise ValueError("재생 정책의 구성 요소가 다릅니다.")
            for key, item in components.items():
                status = item["status"]
                action = item["action"]
                if (
                    status in ("excluded", "deferred")
                    or key == "T"
                    and status == "delegated"
                ):
                    if action is not None:
                        raise ValueError("보류·위임에 행동이 기록됐습니다.")
                    continue
                if key == "T":
                    if type(action) is not int or (
                        status,
                        item["reason"],
                        action,
                    ) not in {
                        ("forced_zero", "at_target", 0),
                        ("voluntary_zero", "eligible", 0),
                        ("intervention", "eligible", 50),
                        ("intervention", "eligible", 100),
                    }:
                        raise ValueError(
                            "재생의 트럭 개입률·강제·자발 사유가 다릅니다."
                        )
                else:
                    offer = Mileage(action)
                    if (
                        status != ("no_offer" if offer is Mileage.NONE else "offer")
                        or item["reason"] != ("rule" if key == "C" else "selected")
                        or offer.rental_points
                        and not rental_allowed(at)
                    ):
                        raise ValueError(
                            "재생의 정상 지급·장애 대체·계절 조건이 다릅니다."
                        )
        self.observe(at.hour, rows)

    def observe(self, hour, rows):
        band = "am" if 7 <= hour < 9 else "pm" if 17 <= hour < 19 else None
        for row in rows.values():
            for component, item in row.items():
                mode, reason = item["status"], item["reason"]
                self.counts[component][mode] += 1
                self.reasons[component][reason] += 1
                if band:
                    self.peaks[band][component][mode] += 1
                    self.peak_reasons[band][component][reason] += 1

    def summary(self):
        return {
            "version": "tashu-decisions-v1",
            "components": {
                key: {
                    "counts": dict(values),
                    "reasons": dict(self.reasons[key]),
                    "application": {
                        "day": application(values),
                        **{
                            band: {
                                **application(groups[key], peak=True),
                                "counts": dict(groups[key]),
                                "reasons": dict(self.peak_reasons[band][key]),
                            }
                            for band, groups in self.peaks.items()
                        },
                    },
                }
                for key, values in self.counts.items()
            },
        }
