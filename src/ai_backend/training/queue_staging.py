"""한 번의 순차 실행 안에서만 검증된 월별 결합 Parquet을 재사용한다."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.data_versions import checksum
from ai_backend.scratch import scratch_root
from ai_backend.training.feature_selection import training_columns

FeaturePlan = Callable[[], tuple[str, ...] | None]


@dataclass(frozen=True)
class _Month:
    key: tuple
    columns: frozenset[str]
    digest: str
    counts: dict[str, int]


class QueueStaging:
    """메모리에는 경량 메타데이터만, 임시 디스크에는 한 분할의 파일만 유지한다."""

    def __init__(self, folder: Path, plan: FeaturePlan | None = None):
        self._plan = plan
        self._planned: tuple[str, ...] | None = ()
        self._pending = plan
        self.folder = folder
        self.split: tuple | None = None
        self.months: dict[str, _Month] = {}
        self.busy = False
        self.closed = False

    def select(self, split: tuple) -> None:
        # 대기 도중 새로 등록된 실험도 다음 캐시 미스에서 고려한다.
        self._pending = self._plan
        if self.split != split:
            for month in self.months:
                self.path(month).unlink(missing_ok=True)
            self.months.clear()
            self.split = split

    def projection(
        self,
        month: str,
        manifest: dict,
        available: tuple[str, ...],
        required: tuple[str, ...],
    ) -> tuple[str, ...]:
        """첫 결합 때만 대기 목록을 읽고 디스크에 담을 열을 정한다."""
        if required == available or self._plan is None:
            return required
        if self._pending is not None:
            self._planned = self._pending()
            self._pending = None
        if self._planned is None:
            return available
        if not self._planned:
            return required
        try:
            extra = training_columns(available, manifest, self._planned, month)
        except (KeyError, ValueError):
            # 뒤 실험용 피처가 없는 달도 현재 요청의 선택은 유효하다.
            return required
        keep = set(required).union(extra)
        return tuple(name for name in available if name in keep)

    def path(self, month: str) -> Path:
        return self.folder / f"{month}.parquet"

    def discard(self, month: str) -> None:
        if month in self.months:
            self.path(month).unlink(missing_ok=True)
            del self.months[month]

    def lookup(
        self, month: str, key: tuple, required: tuple[str, ...]
    ) -> dict[str, int] | None:
        item = self.months.get(month)
        if item is None:
            return None
        path = self.path(month)
        if (
            item.key == key
            and item.columns.issuperset(required)
            and not path.is_symlink()
            and path.is_file()
            and checksum(path) == item.digest
        ):
            return item.counts.copy()
        # 기존 파일의 내용이나 정답 기준이 다르면 새 결합 전에 디스크 공간을 반환한다.
        self.discard(month)
        return None

    def remember(
        self,
        month: str,
        key: tuple,
        source: Path,
        counts: dict[str, int],
        columns: tuple[str, ...],
    ) -> Path:
        # 결합과 원본 변경 검사를 모두 통과한 파일만 복사 없이 넘긴다.
        item = _Month(key, frozenset(columns), checksum(source), counts.copy())
        target = self.path(month)
        source.replace(target)
        self.months[month] = item
        return target


_current: ContextVar[QueueStaging | None] = ContextVar("queue_staging", default=None)


@contextmanager
def queue_staging(plan: FeaturePlan | None = None) -> Iterator[None]:
    """Prefect에 전달되는 실행 문맥에만 연결하고 실패·정지 때도 임시 폴더를 정리한다."""
    with TemporaryDirectory(prefix="moduta-queue-", dir=scratch_root()) as folder:
        cache = QueueStaging(Path(folder), plan)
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
