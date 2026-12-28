"""Historical replay and mileage-policy experiments."""

from datetime import date

DAY = 86400
EPOCH = date(1970, 1, 1)


class MissingTripMonth(ValueError):
    """요청한 월이 수집 범위에 없다. 게시된 원본의 손상과 구분한다."""
