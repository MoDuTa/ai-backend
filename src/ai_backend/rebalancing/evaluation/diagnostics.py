"""하루 검증에서 강화학습의 입력 충족률과 실제 예산 사용을 분리해 측정한다."""

from collections import Counter, defaultdict

from ..observations import center_features, inactive_reason
from .day import ratio


def _summary(counts):
    total = counts.total()
    return {
        "slots": total,
        "active": counts["active"],
        "rate": ratio(counts["active"], total),
        "inactive": {k: v for k, v in counts.items() if k != "active"},
    }


class PolicyDiagnostics:
    def __init__(self):
        self.total = Counter()
        self.centers = defaultdict(Counter)
        self.intervals = []

    def collect(self, step):
        obs = step.plan.decision.observation
        ready = {
            c.center_id for c in obs.snapshot.centers if None not in center_features(c)
        }
        counts = Counter()
        for station in obs.snapshot.stations:
            reason = inactive_reason(station, obs, ready) or "active"
            counts[reason] += 1
            self.centers[station.center_id or "unassigned"][reason] += 1
        self.total.update(counts)
        self.intervals.append(
            {
                "at": obs.snapshot.at.strftime("%H:%M"),
                "observation_cutoff": obs.snapshot.observation_cutoff.isoformat(),
                **_summary(counts),
                "approved_points": step.approved_points,
                "remaining": step.closing_budget.remaining
                if step.closing_budget
                else None,
                "can_offer": obs.budget.can_offer if obs.budget else None,
            }
        )

    def report(self):
        return {
            **_summary(self.total),
            "by_center": {k: _summary(c) for k, c in sorted(self.centers.items())},
            "intervals": self.intervals,
        }
