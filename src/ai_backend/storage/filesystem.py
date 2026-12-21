"""Path checks for local files and Drive for desktop (including Windows junctions)."""

import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CheckedFile:
    """기간 조회용 파일의 경로와 판본을 고정한다. 열린 핸들은 캐시하지 않는다."""

    path: Path
    expected: Path
    version: tuple[int, int, int, int]
    changed_ns: int

    @staticmethod
    def _version(info):
        # Windows에서 stat과 fstat의 ctime 의미가 달라 핸들 비교에서는 제외한다.
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    @classmethod
    def capture(cls, path: Path, expected: Path) -> "CheckedFile":
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or path.resolve(strict=True) != expected:
            raise ValueError("탐색 도중 등록 자료의 실제 경로가 변경됐습니다.")
        return cls(path.absolute(), expected, cls._version(info), info.st_ctime_ns)

    @contextmanager
    def open(self):
        with self.path.open("rb") as stream:
            if self._version(os.fstat(stream.fileno())) != self.version:
                raise ValueError("검사한 자료와 열린 파일이 다릅니다.")
            if self.capture(self.path, self.expected) != self:
                raise ValueError("자료를 여는 동안 파일이 변경됐습니다.")
            yield stream
            if self.capture(self.path, self.expected) != self:
                raise ValueError("자료를 읽는 동안 파일이 변경됐습니다.")

    def read_text(self, *, encoding: str) -> str:
        with self.open() as stream:
            return stream.read().decode(encoding)


@dataclass(frozen=True)
class FileStore:
    root: Path

    def checked(
        self, path: Path, message: str = "저장소 하위 연결 경로를 확인하세요."
    ) -> Path:
        """Allow a mounted root, never a redirected child or a parent traversal."""
        try:
            relative = path.absolute().relative_to(self.root.absolute())
        except ValueError as exc:
            raise ValueError(message) from exc
        if ".." in relative.parts or path.resolve() != self.root.resolve() / relative:
            raise ValueError(message)
        return path

    def child(self, relative: str | Path) -> Path:
        key = Path(relative)
        if key.anchor or not key.parts or ".." in key.parts:
            raise ValueError("저장소 기준 상대 경로를 사용하세요.")
        return self.checked(self.root / key)
