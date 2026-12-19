"""서울 전역 기준 정책. 두 정책 모두 트럭 개입률은 FieldOps 규칙에 맡긴다."""

from .contracts import Mileage, PolicyInput, StationAction


class NoMileage:
    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        return {
            s.station_no: StationAction(Mileage.NONE)
            for s in observation.snapshot.stations
            if s.operating and s.inventory is not None and s.capacity > 0
        }


class ForecastMileage:
    """유효한 30분 전망과 재고 기준이 모두 있을 때만 정책을 발행한다."""

    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        actions = {}
        for key, projection in observation.projections.items():
            station = observation.snapshot.by_station[key]
            bounds = observation.ranges.get(key)
            if (
                bounds is None
                or not station.operating
                or station.inventory is None
                or not station.capacity
            ):
                continue
            if observation.budget is not None and not observation.budget.can_offer:
                mileage = Mileage.NONE
            elif projection.after_30m < bounds.minimum:
                mileage = Mileage.RETURN_100
            elif projection.after_30m > bounds.maximum:
                mileage = Mileage.RENTAL_100
            else:
                mileage = Mileage.NONE
            actions[key] = StationAction(mileage)
        return actions
