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
