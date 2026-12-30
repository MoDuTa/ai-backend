"""Drive ZIP 읽기 중단 복구와 실행 범위로 한정한 타슈 원본 고정."""

import errno
import time
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.scratch import check_space, scratch_root

_batch = ContextVar("trip_archive_batch", default=None)
_RETRY = {errno.EINVAL, errno.EIO, errno.ETIMEDOUT, errno.EAGAIN, errno.ECONNRESET}


def replace_cache(staged, target):
    """Windows에서 다른 판독기가 막 닫은 캐시의 짧은 공유 잠금만 재시도한다."""
    for attempt in range(4):
        try:
            staged.replace(target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 3:
                raise
            time.sleep(0.05 * 2**attempt)


@contextmanager
def archive_batch():
    """반복하는 날짜와 자정 직전 입력에 한해 검증한 ZIP을 재사용한다."""
    with TemporaryDirectory(dir=scratch_root(), prefix="rides-") as folder:
        token = _batch.set((Path(folder), {}))
        try:
            yield
        finally:
            _batch.reset(token)


def _copy(source, target, version):
    # 스트리밍 파일에서 끊긴 경우에만 마지막으로 쓴 바이트부터 이어 읽는다.
    length = version[0][2]
    check_space(target.parent, length)
    digest = sha256()
    with target.open("xb") as out:
        for attempt in range(4):
            if file_versions((source,)) != version:
                raise ValueError("읽는 동안 타슈 운행 원본이 변경되었습니다.")
            try:
                with source.open("rb") as stream:
                    stream.seek(out.tell())
                    while out.tell() < length:
                        block = stream.read(min(1024**2, length - out.tell()))
                        if not block:
                            raise OSError(errno.EIO, "타슈 ZIP 읽기 조기 종료")
                        out.write(block)
                        digest.update(block)
                break
            except OSError as exc:
                if exc.errno not in _RETRY or attempt == 3:
                    raise
                time.sleep(2**attempt)
    return digest.hexdigest()


def verified_archive(archive, digest, month):
    batch = _batch.get()
    if batch is None:
        if checksum(archive) != digest:
            raise ValueError(f"{month} 타슈 운행 원본 체크섬 불일치")
        return archive
    folder, snapshots = batch
    version = file_versions((archive,))
    if archive not in snapshots:
        path = folder / f"{len(snapshots)}.zip"
        try:
            if _copy(archive, path, version) != digest:
                raise ValueError(f"{month} 타슈 운행 원본 체크섬 불일치")
            if file_versions((archive,)) != version:
                raise ValueError("읽는 동안 타슈 운행 원본이 변경되었습니다.")
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        snapshots[archive] = (version, digest, path)
    before, expected, local = snapshots[archive]
    if (before, expected) != (version, digest):
        raise ValueError("실행 중 타슈 운행 원본 또는 게시 명세가 변경되었습니다.")
    return local


def retry_month(read, *args):
    """서울은 전체 연도 ZIP을 복제하지 않고 중단된 월의 임시 파일만 다시 만든다."""
    for attempt in range(3):
        try:
            return read(*args)
        except (RuntimeError, OSError) as exc:
            cause = exc.__cause__ if isinstance(exc, RuntimeError) else exc
            if (
                not isinstance(cause, OSError)
                or cause.errno not in _RETRY
                or attempt == 2
            ):
                raise
            time.sleep(2**attempt)
