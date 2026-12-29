"""실제 학습 1회의 단계별 자원 사용을 표본으로 기록한다."""

from contextlib import contextmanager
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

    def __init__(self, folder, *, on_sample=None):
        self.on_sample = on_sample
        self.folder = folder
        self.stop = Event()
        self.lock = Lock()
        self.thread = Thread(target=self._watch, daemon=True, name="training-resources")
        self.rows = []
        self.current = None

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
        row = self.current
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
            # 진행 저장 중에는 자원 표본 잠금을 점유하지 않는다.
            if self.on_sample and not self.stop.is_set():
                self.on_sample()

    def peaks(self):
        with self.lock:
            rss = (r["peak_rss_bytes"] for r in self.rows)
            free = (r["min_free_bytes"] for r in self.rows)
            return (max((v for v in rss if v is not None), default=None),
                    min((v for v in free if v is not None), default=None))

    def stage(self, name):
        with self.lock:
            if self.rows:
                self._close_stage()
            self.started = monotonic()
            # 여러 체크포인트에서 같은 타깃을 시도해도 기존 시간과 최고 사용량을 보존한다.
            self.current = next((r for r in self.rows if r["stage"] == name), None)
            if self.current is None:
                self.current = {
                    "stage": name,
                    "seconds": 0.0,
                    "samples": 0,
                    "peak_rss_bytes": None,
                    "min_free_bytes": None,
                }
                self.rows.append(self.current)
            self._observe()

    def _close_stage(self):
        self._observe()
        self.current["seconds"] += monotonic() - self.started

    @contextmanager
    def restoring(self, target):
        self.stage(target)
        try:
            yield
        finally:
            self.stage("prepare")

    def finish(self, targets=()):
        self.stop.set()
        with self.lock:
            self._close_stage()
            # 복원 순서와 학습 순서가 달라도 기존 화면의 타깃 순서를 유지한다.
            if targets:
                order = ("prepare", *targets, "score", "verify")
                self.rows.sort(key=lambda row: order.index(row["stage"]))
            for row in self.rows:
                row["seconds"] = round(row["seconds"], 3)
            return {"version": 1, "stages": self.rows}
