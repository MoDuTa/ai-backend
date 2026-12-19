"""월별 학습셋과 실행 이력이 완성된 뒤 최종 폴더 이름을 공개한다."""

from pathlib import Path
from time import sleep


def publish_directory(staged: Path, destination: Path) -> None:
    """Windows의 짧은 파일 잠금만 재시도한다. 기존 결과의 충돌 처리는 호출자가 맡는다."""
    for attempt in range(5):
        try:
            staged.rename(destination)
            return
        except PermissionError as exc:
            if (
                getattr(exc, "winerror", None) not in (5, 32, 33)
                or destination.exists()
                or attempt == 4
            ):
                raise
            sleep(0.05 * (attempt + 1))
