"""단일 실행에서 준비한 날짜별 입력을 고정하고 현재 날짜만 메모리에 둔다."""

from contextlib import AbstractContextManager, ExitStack
from pickle import HIGHEST_PROTOCOL, Pickler, load
from tempfile import TemporaryFile

from .contracts import NetworkSnapshot
from .observations import SlotLayout


class _DayWriter(Pickler):
    def reducer_override(self, value):
        if isinstance(value, NetworkSnapshot):
            # 읽기 전용 인덱스는 초기 상태를 복원할 때 다시 만든다.
            return NetworkSnapshot, (
                value.at,
                value.stations,
                value.centers,
                value.lead_minutes,
            )
        return NotImplemented


class DayCache(AbstractContextManager):
    """외부 파일이나 경로를 받지 않는다. 이 실행이 만든 임시 핸들에서만 다시 읽는다."""

    def __init__(self, days):
        self._stack = ExitStack()
        self._file = (
            self._stack.enter_context(TemporaryFile("w+b"))  # noqa: SIM115 - ExitStack closes the handle
            if len(days) > 1
            else None
        )
        self._days = frozenset(days)
        self._offsets = {}
        self._stations = set()
        self._centers = set()
        self._current = self._value = None
        self.size = 0

    def add(self, day, data, forecast):
        if (
            day not in self._days
            or day in self._offsets
            or data.initial.at.date() != day
        ):
            raise ValueError("중복되거나 지정한 학습일과 다른 입력입니다.")
        self._stations.update(data.initial.by_station)
        self._centers.update(c.center_id for c in data.initial.centers)
        self._offsets[day] = self.size
        if self._file is None:
            self._current, self._value = day, (data, forecast)
        else:
            self._file.seek(self.size)
            _DayWriter(self._file, protocol=HIGHEST_PROTOCOL).dump((data, forecast))
            self.size = self._file.tell()

    @property
    def layout(self):
        if self._days != self._offsets.keys():
            raise ValueError("학습일 입력이 모두 준비되지 않았습니다.")
        return SlotLayout(tuple(sorted(self._stations)), tuple(sorted(self._centers)))

    def get(self, day):
        if day not in self._offsets:
            raise ValueError("준비되지 않은 학습일입니다.")
        if self._current != day:
            self._current = self._value = None
            self._file.seek(self._offsets[day])
            self._value = load(self._file)
            self._current = day
        return self._value

    def __exit__(self, *exc):
        self._current = self._value = None
        self._offsets.clear()
        self._stack.close()
