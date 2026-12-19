"""서울 월별 학습셋의 계산 정책과 공유 경로 버전. 원격 웹에서도 읽는다."""

GRID_GROUPS = ("weather", "precipitation")
WEATHER_POLICY = "seoul_hourly_repair_v2"
PRESSURE_FALLBACK = "previous_hour_v1"

# 같은 월에 과거 정책의 파일을 남겨 두기 위해 적용된 정책만 경로에 붙인다.
WEATHER_TAG = "wx" + WEATHER_POLICY.rsplit("_v", 1)[1]
PRESSURE_TAG = "pa" + PRESSURE_FALLBACK.rsplit("_v", 1)[1]
POLICY_LABELS = {
    WEATHER_TAG: "기상 보완 v" + WEATHER_TAG[2:],
    PRESSURE_TAG: "기압 보완 v" + PRESSURE_TAG[2:],
}


def policy_suffix(features: tuple[str, ...]) -> str:
    weather = f"-{WEATHER_TAG}" if set(GRID_GROUPS).intersection(features) else ""
    pressure = f"-{PRESSURE_TAG}" if "pressure" in features else ""
    return weather + pressure


# 원격 웹에서는 학습기와 DuckDB를 불러오지 않고도 기존 정답 기준을 판별해야 한다.
LEGACY_ESTIMATED_SUFFIX = "-estimated_zero_v1"
LEGACY_ESTIMATED_TARGET_BASIS = (
    "three consecutive recorded or confirmed/estimated zero buckets (seoul_rental_status_v1)"
)
LEGACY_NOTICE = "추정 0건 v1 학습셋은 사용할 수 없습니다. v2로 재생성한 뒤 새로 요청하세요."
