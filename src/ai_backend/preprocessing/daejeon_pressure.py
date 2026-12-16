"""기존 대전 전용 CLI와 Python 호출을 공통 ASOS 정제 모듈에 연결한다."""

from functools import partial

from ai_backend.preprocessing import asos_pressure

read_observations = partial(asos_pressure.read_observations, region="daejeon")
run = partial(asos_pressure.run, region="daejeon")

if __name__ == "__main__":
    asos_pressure.main(region="daejeon")
