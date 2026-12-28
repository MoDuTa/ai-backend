"""한 달의 저장·공유가 끝난 뒤에만 완료 수를 갱신한다."""
from dataclasses import dataclass, field
from statistics import median


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}분 {seconds:02d}초"


def size_mb(folder):
    try:
        return sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) / 2**20
    except OSError:
        return None


@dataclass
class GenerationProgress:
    months: tuple[str, ...]
    done: int = 0
    times: list[float] = field(default_factory=list)
    size: float | None = 0
    stopping: bool = False

    def finish(self, seconds, size, reused):
        self.done += 1
        if not reused:
            self.times.append(seconds)
        self.size = self.size + size if None not in (self.size, size) else None

    def summary(self, elapsed=0):
        total = len(self.months)
        size = f"{self.size:,.1f} MiB" if self.size is not None else "미확인"
        eta = "산정 중"
        if self.times:
            remaining = median(self.times[-5:]) * (total - self.done) - elapsed
            eta = duration(remaining) if remaining > 0 else "재산정 중"
        return (
            f"전체 {self.done}/{total}개월 ({self.done / total:.0%}) · "
            f"신규 {len(self.times)} · 재사용 {self.done - len(self.times)} · 누적 {size}"
            + (f" · 예상 잔여 {eta}" if self.done < total else "")
        )
