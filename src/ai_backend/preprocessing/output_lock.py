"""Hold a publication lock for the lifetime of an open file."""

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@contextmanager
def output_lock(path: Path) -> Iterator[None]:
    # Keep the file so every writer locks the same object. The OS releases
    # the lock when the handle closes, including after process termination.
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise FileExistsError(
                    f"다른 프로세스가 결과를 게시 중입니다: {path}"
                ) from exc
            raise
        yield
