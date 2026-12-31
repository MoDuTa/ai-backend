"""서울 독립형 평가 전용 진단. 정책 입력과 학습 보상은 유지한다."""

from collections import Counter, defaultdict
from math import fsum, isfinite

from ..contracts import Mileage
from ..engine.events import Outcome
from ..engine.rewards import REWARD_WEIGHTS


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

        self.exposure = Counter()
        self.paid = defaultdict(Counter)

    def observe(self, step, actual):
        self.payments(step.payments)
        self.decisions(step.plan)
        self.inventory(actual, step.snapshot.at, step.events)

    def payments(self, payments):
        for payment in payments:
            counts = self.paid[payment.kind.name.lower()]
            counts["approved_count"] += int(payment.approved > 0)
            counts["approved_points"] += payment.approved
            counts["diverted_points"] += (
                payment.approved if payment.route == "diverted" else 0
            )

    def execution(self, report):
        # 제안은 대여소·회차, 시민 반응은 거래, 승인은 정산 시점 기준이다.
        actions = report["seoul_reward"]["actions"]
        checks = report["dispatch"].get("fieldops_checks", {})
        result = {}
        for direction, amount in (
            ("rental", "rental_points"),
            ("return", "return_points"),
        ):
            citizens = report["citizens"][direction]
            paid = self.paid[direction]
            result[direction] = {
                "proposal_slots": sum(
                    actions["offers"][m.value] for m in Mileage if getattr(m, amount)
                ),
                **{
                    key: citizens[key]
                    for key in (
                        "offers",
                        "accepted",
                        "completed",
                        "failed",
                        "unknown",
                        "pending",
                    )
                },
                **{
                    key: paid[key]
                    for key in ("approved_count", "approved_points", "diverted_points")
                },
            }
        if (
            sum(r["approved_points"] for r in result.values())
            != report["mileage"]["episode_approved_points"]
        ):
            raise ValueError("정산 포함 방향별 승인 합계가 다릅니다.")
        result["truck"] = {
            "intervention_slots": actions["truck_actions"],
            **{
                direction: {
                    "requested_at_checks": checks.get("requested_" + direction, 0),
                    "newly_assigned": report["dispatch"].get("assigned_" + direction),
                    "completed": report["dispatch"][done],
                }
                for direction, done in (
                    ("pickup", "picked_up"),
                    ("delivery", "delivered"),
                )
            },
        }
        return result

    def inventory(self, actual, stop, events):
        # 마감 관측과 별개로 적용 구간의 시작 재고와 실제 사건 시각을 쓴다.
        last = {}
        for event in events:
            if event.outcome is Outcome.APPLIED and event.before != event.after:
                key = event.station_no
                station = actual.by_station[key]
                since, _ = last.get(key, (actual.at, station.inventory))
                self._add(station, event.before, (event.at - since).total_seconds())
                last[key] = (event.at, event.after)
        for station in actual.stations:
            since, stock = last.get(station.station_no, (actual.at, station.inventory))
            self._add(station, stock, (stop - since).total_seconds())

    def _add(self, station, stock, seconds):
        if seconds < 0:
            raise ValueError("재고 사건 시각이 서울 집계 구간과 맞지 않습니다.")
        cap = station.capacity
        if (
            not station.operating
            or station.inventory is None
            or not cap
            or stock < 2 * cap
        ):
            return
        self.exposure[2] += seconds
        self.exposure[3] += seconds * (stock >= 3 * cap)
        self.exposure[4] += seconds * (stock >= 4 * cap)
        self.exposure["excess"] += seconds * (stock - 2 * cap)

    def sensitivity(self, terms):
        minutes = {f"above_{k}00_minutes": self.exposure[k] / 60 for k in (2, 3, 4)}
        base = rescore(terms)["W4"]
        return {
            **minutes,
            "excess_bike_minutes": self.exposure["excess"] / 60,
            "with_severity": base
            - REWARD_WEIGHTS["excess_minutes"]
            * (self.exposure[3] + self.exposure[4])
            / 60,
            "with_retry": base
            - REWARD_WEIGHTS["detour_minutes"] * terms["retry_minutes"],
        }

    def decisions(self, plan):
        decision = plan.decision
        stations = decision.observation.snapshot.by_station
        split = plan.independent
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
            "sensitivity": self.sensitivity(reward["seoul"]),
            "centers": centers,
            "loss_share": shares(reward["seoul"], reward["weights"]),
        }


# 후보는 모두 같은 사건 기록에 적용한다. 점수의 절대 크기는 후보 간 비교하지 않는다.
POINT_WEIGHTS = {
    "W0": 0,
    "W0-A": 0.000005,
    "W0-B": 0.00001,
    "W1": 0.00002,
    "W2": 0.00005,
    "W3": 0.0001,
    "W4": 0.0002,
}
PROFILES = {
    name: {**REWARD_WEIGHTS, "approved_points": value}
    for name, value in POINT_WEIGHTS.items()
}
for name, point, distance, handling, travel in (
    ("cost_A", 0.0002, 0.07526, 0.04095, 0.02165),
    ("cost_B", 0.00002, 0.00753, 0.00410, 0.00216),
):
    PROFILES[name] = {
        **REWARD_WEIGHTS,
        "approved_points": point,
        "distance_km": distance,
        "handling_minutes": handling,
        "detour_minutes": travel,
    }


def rescore(terms):
    if any(not isfinite(terms[k]) or terms[k] < 0 for k in REWARD_WEIGHTS):
        raise ValueError("서울 보상 원항목은 유한한 음이 아닌 값이어야 합니다.")
    return {
        name: -fsum(terms[k] * v for k, v in weights.items())
        for name, weights in PROFILES.items()
    }


def crossing(base, candidate):
    """지급 비용만 조정할 때의 동점 계수. 음의 해와 평행선은 후보에서 제외한다."""
    extra = candidate["approved_points"] - base["approved_points"]
    if not extra:
        return None
    value = (rescore(candidate)["W0"] - rescore(base)["W0"]) / extra
    return value if value >= 0 else None


def replay_scores(key):
    from .recording import read_report

    meta, report = read_report(key, "seoul")
    if meta["region"] != "seoul" or report["balance_error"]:
        raise ValueError("서울 수량 보존이 확인된 평가만 재채점합니다.")
    return rescore(report["reward"]["seoul"])
