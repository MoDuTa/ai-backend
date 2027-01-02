"""독립 정책의 실행별 로컬 계측. 학습 설정·재개 판본·정책 입력에는 시간을 넣지 않는다."""

import json
import logging
from collections import defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from shutil import disk_usage
from statistics import median
from tempfile import NamedTemporaryFile, gettempdir
from threading import Event, Lock, Thread, local
from time import perf_counter, process_time, thread_time
from uuid import uuid4

import psutil

from .regions import SEOUL, get_region

_LOG = logging.getLogger(__name__)
_PERIOD = 0.25


def _summary(values):
    if not values:
        return None
    return {"count": len(values), "median": median(values), "max": max(values)}


def _estimates(samples, region):
    """B·C 진단과 온전한 E0-A 수집일이 모두 있을 때만 같은 장비의 대략적인 시간을 낸다."""
    b, c, policy = (
        samples.get(key) for key in ("baseline_B", "baseline_C", "collection_day")
    )
    if not b or not c or not policy:
        return None
    # 훈련 중 에피소드를 대용한다. PPO·저장 시간은 제외하며 실제 검증시간이 아니다.
    e = median(policy[1:] or policy)
    extra = 84 if region == SEOUL else 56
    return {
        "method": "same_run_B_C_preflight_and_E0A_rollout_proxy",
        "baseline_policy_days": 42,
        "baseline_seconds": 14 * (median(b) + median(c) + e),
        "extra_policy_days": extra,
        "extra_seconds": extra // 2 * (median(c) + e),
    }


class TrainingDiagnostics:
    """시작·갱신·종료 시 원자적으로 최신 상태를 남긴다. 재시도마다 별도 파일을 쓴다."""

    def __init__(self, request, *, queued_at=None):
        self.started = perf_counter()
        self.cpu = process_time()
        self.request = request
        region = get_region(request.region)
        region.run_path(request.run_id)
        self.path = (
            region.directory("preflight")
            / f"{request.run_id}.{uuid4().hex}.timings.json"
        )
        self.process = psutil.Process()
        self._stop = Event()
        self._thread = Thread(target=self._watch, daemon=True, name="rl-run-sampler")
        self._torch = None
        self._phases = {}
        self._measurement = local()
        self._measurement_lock = Lock()
        self._samples = defaultdict(list)
        self._partial = request.completed % 144
        self._collected = []
        self._parallel_steps = 0
        self._rss = 0
        self.info = {
            "version": "truck-timings-v1"
            if request.policy == "T"
            else "e0a-timings-v1",
            "local_only": True,
            "run_id": request.run_id,
            "region": request.region,
            "purpose": request.purpose,
            "policy": request.policy,
            "requested_device": request.device,
            "device": None,
            "device_label": None,
            "cpu_logical": psutil.cpu_count(),
            "torch_threads": None,
            "started_utc": datetime.now(UTC).isoformat(),
            "queue_wait_seconds": None
            if queued_at is None
            else max(0, self.started - queued_at),
            "days": [day.isoformat() for day in request.days],
            "seed": request.seed,
            "from_step": request.completed,
            "target_step": request.steps,
            "saved_step": request.completed,
            "collected_step": request.completed,
        }
        self._free = self._initial_free = self._disk_free()

    def _disk_free(self):
        try:
            return disk_usage(gettempdir()).free
        except OSError:
            self.info["sampling_incomplete"] = True
            return None

    def hardware(self, torch, device, label):
        self.info.update(
            device=device,
            device_label=label,
            torch=str(torch.__version__),
            torch_threads=torch.get_num_threads(),
        )
        if device == "cuda":
            try:
                torch.cuda.reset_peak_memory_stats(device)
            except (RuntimeError, OSError):
                self.info["vram_unavailable"] = True
            else:
                self._torch = torch

    def _sample(self):
        try:
            self._rss = max(self._rss, self.process.memory_info().rss)
        except (psutil.Error, OSError):
            self.info["sampling_incomplete"] = True
        free = self._disk_free()
        if free is not None:
            self._free = free if self._free is None else min(self._free, free)

    def _watch(self):
        while not self._stop.wait(_PERIOD):
            self._sample()

    def __enter__(self):
        self._sample()
        try:
            self._thread.start()
        except (RuntimeError, OSError):
            # 백그라운드 계측이 불가능해도 단계별 표본과 학습 결과는 남긴다.
            self._thread = None
            self.info["sampling_incomplete"] = True
        self.publish()
        return self

    def __exit__(self, kind, error, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if kind and not self.info.get("paused"):
            self.info["error_type"] = kind.__name__
        self.publish(
            "paused" if self.info.get("paused") else "failed" if kind else "completed"
        )

    @contextmanager
    def measure(self, stage):
        """같은 스레드의 하위 구간만 exclusive_seconds에서 뺀다.

        수집 스레드의 대기와 다른 스레드의 작업은 겹칠 수 있다.
        병렬 수집의 경과 시간은 parallel_rollout.wall_seconds로 확인한다.
        """
        stack = self._measurement.__dict__.setdefault("stack", [])
        stack.append(0.0)
        start = perf_counter()
        cpu = thread_time()
        completed = False
        try:
            yield
            completed = True
        except BaseException:
            with self._measurement_lock:
                self.info.setdefault("interrupted_stage", stage)
            raise
        finally:
            elapsed = perf_counter() - start
            child = stack.pop()
            if stack:
                stack[-1] += elapsed
            with self._measurement_lock:
                self._record_measure(
                    stage, elapsed, child, thread_time() - cpu, completed
                )

    def _record_measure(self, stage, elapsed, child, cpu, completed):
        stats = self._phases.setdefault(
            stage,
            {
                "calls": 0,
                "wall_seconds": 0.0,
                "exclusive_seconds": 0.0,
                "thread_cpu_seconds": 0.0,
            },
        )
        stats["calls"] += 1
        stats["wall_seconds"] += elapsed
        stats["exclusive_seconds"] += max(0.0, elapsed - child)
        stats["thread_cpu_seconds"] += cpu
        if stage in ("collect", "parallel_collect") and completed:
            self.info["collected_step"] += 1
            if stage == "parallel_collect":
                # 결과 대기 시간은 다른 환경의 실행과 겹친다. 단일 날짜 표본에 넣지 않는다.
                self._parallel_steps += 1
            elif self._partial:
                self._partial = (self._partial + 1) % 144
            else:
                self._collected.append(elapsed)
                if len(self._collected) == 144:
                    self._samples["collection_day"].append(sum(self._collected))
                    self._collected.clear()
        elif stage == "prepare_day" and completed:
            self._samples["prepare_day"].append(elapsed)
        elif stage in ("ppo_update", "checkpoint_save", "checkpoint_restore"):
            self._sample()

    def baseline_day(self, done, seconds):
        self._samples["baseline_B" if done % 2 else "baseline_C"].append(seconds)

    def publish(self, status="running"):
        """진단 기록 실패로 이미 저장한 모델을 실패 처리하거나 학습 예외를 가리지 않는다."""
        self._sample()
        peak = None
        if self._torch:
            try:
                peak = self._torch.cuda.max_memory_allocated("cuda")
            except (RuntimeError, OSError):
                self.info["vram_unavailable"] = True
        parallel_seconds = self._phases.get("parallel_rollout", {}).get(
            "wall_seconds", 0.0
        )
        try:
            record = {
                **self.info,
                "status": status,
                "elapsed_seconds": perf_counter() - self.started,
                "process_cpu_seconds": process_time() - self.cpu,
                "sample_interval_seconds": _PERIOD
                if self._thread is not None
                else None,
                "peak_sampled_process_rss_bytes": self._rss,
                "peak_torch_allocated_bytes": peak,
                "temp_free_start_bytes": self._initial_free,
                "temp_free_min_bytes": self._free,
                "phases": self._phases,
                "parallel_rollout_steps_per_second": (
                    self._parallel_steps / parallel_seconds
                    if self._parallel_steps and parallel_seconds > 0
                    else None
                ),
                "day_seconds": {
                    key: {"first": values[0], "repeated": _summary(values[1:])}
                    for key, values in self._samples.items()
                    if values
                },
                # T의 수집 시간을 E0-A 14일 비교 소요 시간으로 표시하지 않는다.
                "evaluation_estimate": _estimates(self._samples, self.request.region)
                if self.request.policy == "E0-A"
                else None,
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
                temp = Path(stream.name)
            try:
                temp.write_text(data, encoding="utf-8")
                temp.replace(self.path)
            finally:
                temp.unlink(missing_ok=True)
        except (OSError, RuntimeError, ValueError, TypeError):
            _LOG.exception("독립 정책 실행 계측을 기록하지 못했습니다.")
