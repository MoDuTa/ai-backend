"""서울 독립형 평가 전용 진단. 정책 입력과 학습 보상은 유지한다."""

from collections import Counter, defaultdict
from math import fsum

from ..contracts import Mileage


def shares(terms, weights):
    losses = {key: terms[key] * weight for key, weight in weights.items()}
    total = fsum(losses.values())
    return {key: value / total if total else None for key, value in losses.items()}


def distribution(counts):
    offers = {m.value: counts[m.value] for m in Mileage}
    n = sum(offers.values())
    paid = n - offers["none"]
    return {
        "offers": offers,
        "decisions": n,
        "no_offer_rate": offers["none"] / n if n else None,
        "dominant_rate": max(offers.values()) / n if n else None,
        "opposite_offers": counts["opposite"],
        "opposite_rate": counts["opposite"] / paid if paid else None,
        "truck_actions": {str(i): counts[i] for i in (0, 50, 100)},
    }


class SeoulRewardAudit:
    def __init__(self):
        self.centers = defaultdict(Counter)

    def observe(self, step, actual):
        decision = step.plan.decision
        stations = decision.observation.snapshot.by_station
        split = step.plan.independent
        for key, action in decision.actions.items():
            s = stations[key]
            counts = self.centers[s.center_id]
            if action.intervention is not None:
                counts[action.intervention.value] += 1
            # 차량만 지정한 곳의 기본 NONE은 명시적 무지급 결정에서 제외한다.
            if split is not None and key not in split.offers:
                continue
            offer = action.mileage
            counts[offer.value] += 1
            if (offer.rental_points and s.inventory == 0) or (
                offer.return_points and s.capacity and s.inventory >= 2 * s.capacity
            ):
                counts["opposite"] += 1

    def summary(self, reward):
        total = Counter()
        centers = []
        for row in reward["by_center"]:
            counts = self.centers[row["center_id"]]
            total.update(counts)
            centers.append(
                {
                    "center_id": row["center_id"],
                    **distribution(counts),
                    "loss_share": shares(row, reward["weights"]),
                }
            )
        return {
            "actions": distribution(total),
            "centers": centers,
            "loss_share": shares(reward["seoul"], reward["weights"]),
        }
