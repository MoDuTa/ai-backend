"""한 번의 순차 실행 안에서만 검증된 월별 결합 Parquet을 재사용한다."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.data_versions import checksum
from ai_backend.scratch import scratch_root


@dataclass(frozen=True)
class _Month:
    key: tuple
    digest: str
    counts: dict[str, int]


class QueueStaging:
    """메모리에는 경량 메타데이터만, 임시 디스크에는 한 분할의 파일만 유지한다."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.split: tuple | None = None
        self.months: dict[str, _Month] = {}
        self.busy = False
        self.closed = False

    def select(self, split: tuple) -> None:
        if self.split != split:
            for month in self.months:
                self.path(month).unlink(missing_ok=True)
            self.months.clear()
            self.split = split

    def path(self, month: str) -> Path:
        return self.folder / f"{month}.parquet"

    def discard(self, month: str) -> None:
        if month in self.months:
            self.path(month).unlink(missing_ok=True)
            del self.months[month]

    def lookup(self, month: str, key: tuple) -> dict[str, int] | None:
        item = self.months.get(month)
        if item is None:
            return None
        path = self.path(month)
        if (
            item.key == key
            and not path.is_symlink()
            and path.is_file()
            and checksum(path) == item.digest
        ):
            return item.counts.copy()
        # 기존 파일의 내용이나 정답 기준이 다르면 새 결합 전에 디스크 공간을 반환한다.
        self.discard(month)
        return None

    def remember(
        self, month: str, key: tuple, source: Path, counts: dict[str, int]
    ) -> Path:
        # 결합과 원본 변경 검사를 모두 통과한 파일만 복사 없이 넘긴다.
        item = _Month(key, checksum(source), counts.copy())
        target = self.path(month)
        source.replace(target)
        self.months[month] = item
        return target


_current: ContextVar[QueueStaging | None] = ContextVar("queue_staging", default=None)


@contextmanager
def queue_staging() -> Iterator[None]:
    """Prefect에 전달되는 실행 문맥에만 연결하고 실패·정지 때도 임시 폴더를 정리한다."""
    with TemporaryDirectory(prefix="moduta-queue-", dir=scratch_root()) as folder:
        cache = QueueStaging(Path(folder))
        token = _current.set(cache)
        try:
            yield
        finally:
            cache.closed = True
            _current.reset(token)


@contextmanager
def staging_for(split: tuple) -> Iterator[QueueStaging | None]:
    cache = _current.get()
    # 중첩 준비가 바깥 학습기의 입력 파일을 교체하지 않도록 한다.
    if cache is None or cache.closed or cache.busy:
        yield None
        return
    cache.busy = True
    try:
        cache.select(split)
        yield cache
    finally:
        cache.busy = False
