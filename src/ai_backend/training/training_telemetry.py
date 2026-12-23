"""실제 학습 1회의 단계별 자원 사용을 표본으로 기록한다."""

from shutil import disk_usage
from threading import Event, Lock, Thread
from time import monotonic

import psutil


def _sample(folder):
    try:
        process = psutil.Process()
        rss = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
    except (psutil.Error, OSError):
        rss = None
    try:
        free = disk_usage(folder).free
    except OSError:
        free = None
    return rss, free


class TrainingTelemetry:
    """원본이나 임시 폴더를 순회하지 않고 단계마다 최댓값만 보관한다."""

    def __init__(self, folder):
        self.folder = folder
        self.stop = Event()
        self.lock = Lock()
        self.thread = Thread(target=self._watch, daemon=True, name="training-resources")
        self.rows = []

    def __enter__(self):
        self.stage("prepare")
        try:
            self.thread.start()
        except RuntimeError:
            pass  # 스레드 생성이 어려운 환경에서는 단계 경계만 측정한다.
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()

    def _observe(self):
        rss, free = _sample(self.folder)
        row = self.rows[-1]
        if rss is not None:
            row["peak_rss_bytes"] = max(row["peak_rss_bytes"] or 0, rss)
        if free is not None:
            row["min_free_bytes"] = (
                min(row["min_free_bytes"], free)
                if row["min_free_bytes"] is not None
                else free
            )
        row["samples"] += 1

    def _watch(self):
        while not self.stop.wait(1):
            with self.lock:
                if not self.stop.is_set():
                    self._observe()

    def stage(self, name):
        with self.lock:
            if self.rows:
                self._close_stage()
            self.started = monotonic()
            self.rows.append(
                {
                    "stage": name,
                    "samples": 0,
                    "peak_rss_bytes": None,
                    "min_free_bytes": None,
                }
            )
            self._observe()

    def _close_stage(self):
        self._observe()
        self.rows[-1]["seconds"] = round(monotonic() - self.started, 3)

    def finish(self):
        self.stop.set()
        with self.lock:
            self._close_stage()
            return {"version": 1, "stages": self.rows}
