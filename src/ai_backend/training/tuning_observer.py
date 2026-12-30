"""Measure sequential Optuna work without changing candidate or scoring settings."""

import logging
import sqlite3
import sys
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, replace
from datetime import UTC, datetime
from threading import RLock
from time import monotonic, sleep

from ai_backend.scratch import scratch_root
from ai_backend.training.training_telemetry import TrainingTelemetry
from ai_backend.training.tuning_progress import (
    TuningProgress,
    is_sqlite_busy,
    valid_stage_seconds,
)
from ai_backend.training.tuning_storage import load_local_study

logger = logging.getLogger(__name__)


_observer = ContextVar("tuning_observer", default=None)


def measure_tracking():
    observer = _observer.get()
    return observer.tracking() if observer else nullcontext()


def estimate_seconds(event, history, targets, bounds):
    """Bound remaining search work using only complete observations of this Study."""
    if not bounds or len(history) < 3 or event.stage in {"done", "error"}:
        return None, None
    current = event.ordinal is not None and event.ordinal > event.processed
    future = max(0, event.remaining - int(current))
    index = event.target_index or 1

    def estimate(limit, rounds):
        def cost(key):
            return limit(row["seconds"].get(key, 0) for row in history)

        validation = cost("validate")
        recording = cost("record") + cost("mlflow")
        seconds = future * (validation + recording)
        if current:
            if event.stage == "record":
                seconds += max(0, recording - event.stage_elapsed_s)
            elif event.stage == "validate":
                seconds += max(0, validation - event.stage_elapsed_s) + recording
            else:
                seconds += validation + recording
        for number, target in enumerate(targets, 1):
            matrix = limit(row["targets"][target].get("matrix", 0) for row in history)
            rate = limit(
                (
                    row["targets"][target]["fit"]
                    + row["targets"][target].get("monitor", 0)
                )
                / row.get("executed_rounds_by_target", {}).get(target, row["rounds"])
                for row in history
            )
            seconds += future * (matrix + rate * rounds)
            if not current or number < index or event.stage in {"validate", "record"}:
                continue
            if number > index:
                seconds += matrix
            elif event.stage == "matrix":
                seconds += max(0, matrix - event.stage_elapsed_s)
            completed = (event.iteration or 0) if number == index else 0
            seconds += rate * max(0, (event.max_iterations or rounds) - completed)
        return seconds

    return estimate(min, bounds[0]), estimate(max, bounds[1])


class TuningObserver:
    """One attempt. Only the training thread changes stages, telemetry also ticks."""

    def __init__(
        self, runtime, key, total, targets, bounds, on_progress=None, *, clock=monotonic
    ):
        self.runtime = runtime
        self.key = key
        self.targets = targets
        self.bounds = bounds
        self.on_progress = on_progress
        self.clock = clock
        self.lock = RLock()
        self.event = TuningProgress(
            **asdict(key),
            seq=0,
            stage="prepare",
            total=total,
            remaining=total,
            model_count=len(targets),
            updated_at_utc="",
        )
        self.last_emit = self.last_save = float("-inf")
        self.history = []
        self._pending_trials = deque()
        self._resume_uuid = None
        self.seconds = Counter()
        self.monitor_seconds = 0.0
        self.trial = None
        self.status = "FAILED"
        self.resources = TrainingTelemetry(scratch_root(), on_sample=self.tick)

    @contextmanager
    def observe(self, *, resume_dir=None):
        self.runtime.register(self.key)
        self.started = self.since = self.clock()
        self.phase = "prepare"
        saved = False
        try:
            with self.resources:
                with self.lock:
                    self._emit(force=True)
                token = _observer.set(self)
                try:
                    yield self
                finally:
                    _observer.reset(token)
        except BaseException as error:
            # A failed resume can precede ready(). Keep the intended Study separate
            # from the execution key, and never mask the original preparation error.
            if resume_dir is not None and self.key.study_uuid is None:
                try:
                    study = load_local_study(
                        resume_dir, self.key.study_id, region=self.key.region
                    )
                    self._resume_uuid = study.user_attrs.get("study_uuid")
                except Exception:
                    logger.warning("재개 대상 Study 확인 실패", exc_info=True)
            self.status = (
                "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
            )
            raise
        finally:
            try:
                self.resources.finish()
                with self.lock:
                    self._close()
                    stage = (
                        "error" if self.status in {"FAILED", "INTERRUPTED"} else "done"
                    )
                    self.event = replace(self.event, stage=stage, status=self.status)
                    saved = self._emit(force=True)
            finally:
                if not saved:
                    try:
                        self.runtime.finish(self.key)
                    except (OSError, sqlite3.OperationalError):
                        logger.exception("튜닝 종료 기록 실패")

    def monitor_score(self, elapsed):
        # Native validation prediction stays in fit. Split out only the Python score.
        self.monitor_seconds += elapsed

    def pruning_decision(self, elapsed):
        # 보고·비교도 fit에서 한 번만 빼고, 세부 비용은 Trial에 별도로 보존한다.
        self.monitor_score(elapsed)
        self.trial["pruning_decision_seconds"] = (
            self.trial.get("pruning_decision_seconds", 0.0) + elapsed
        )

    def _close(self):
        now = self.clock()
        if self.phase:
            elapsed = now - self.since
            if self.phase == "fit" and self.monitor_seconds and self.trial is not None:
                score = min(elapsed, self.monitor_seconds)
                self.monitor_seconds = 0.0
                elapsed -= score
                self.seconds["monitor"] += score
                self.trial["seconds"]["monitor"] += score
                self.trial["targets"].setdefault(self.event.target, Counter())["monitor"] += score
            self.seconds[self.phase] += elapsed
            if self.trial is not None:
                self.trial["seconds"][self.phase] += elapsed
                if self.phase in {"matrix", "fit", "monitor"}:
                    self.trial["targets"].setdefault(self.event.target, Counter())[
                        self.phase
                    ] += elapsed
        self.phase = None
        self.since = now

    def _emit(self, *, force=False, trial=None, target_finished=False):
        now = self.clock()
        if not force and not target_finished and now - self.last_emit < 1:
            return False
        rss, free = self.resources.peaks()
        event = replace(
            self.event,
            seq=self.event.seq + 1,
            elapsed_s=now - self.started,
            stage_elapsed_s=now - self.since,
            updated_at_utc=datetime.now(UTC).isoformat(),
            peak_rss_bytes=rss,
            min_free_bytes=free,
        )
        low, high = estimate_seconds(event, self.history, self.targets, self.bounds)
        self.event = replace(event, eta_low_s=low, eta_high_s=high)
        self.last_emit = now
        saved = False
        if force or now - self.last_save >= 5:
            self.last_save = now
            summary = {"seconds": dict(self.seconds)}
            if self._resume_uuid and self.event.stage == "error":
                summary["resume_uuid"] = self._resume_uuid
            if trial is not None:
                self._pending_trials.append((self.event, summary, trial))
            critical = trial is not None or self.event.stage in {"done", "error"}
            for _ in range(2 if critical else 1):
                try:
                    # Newer sequence numbers would fence out an unsaved Trial.
                    # Flush in order, keeping the original event even across stages.
                    while self._pending_trials:
                        event, totals, confirmed = self._pending_trials[0]
                        if not self.runtime.save(
                            event, summary=totals, trial=confirmed
                        ):
                            return False
                        self._pending_trials.popleft()
                    saved = trial is not None or self.runtime.save(
                        self.event, summary=summary
                    )
                except (OSError, sqlite3.OperationalError) as exc:
                    logger.warning("튜닝 진행 기록 실패 · %s", exc)
                    continue
                if not saved:
                    return False
                break
        if self.on_progress:
            try:
                self.on_progress(self.event)
            except Exception:
                logger.exception("튜닝 진행 알림 실패")
        return saved

    def tick(self):
        with self.lock:
            self._emit()

    def ready(self, study_uuid, report):
        with self.lock:
            self._close()
            self.key = self.runtime.ready(self.key, study_uuid)
            self.event = replace(self.event, study_uuid=study_uuid)
            self._counts(report)
            complete = {
                t["number"] for t in report["trials"] if t["state"] == "COMPLETE"
            }
            if complete:
                self._restore_history(study_uuid, complete)
            self._emit(force=True)

    def _restore_history(self, study_uuid, complete):
        # ETA is optional. Only the ownership check in runtime.ready is mandatory.
        for attempt in range(3):
            try:
                trials = self.runtime.timings(study_uuid)["trials"]
                for number, row in trials.items():
                    if number in complete:
                        self._remember(row)
                return
            except (sqlite3.Error, OSError, KeyError, TypeError, ValueError) as exc:
                if (
                    isinstance(exc, sqlite3.Error)
                    and is_sqlite_busy(exc)
                    and attempt < 2
                ):
                    sleep(0.05 * (attempt + 1))
                    continue
                self.history.clear()
                logger.warning("기존 계측 이력 없이 튜닝을 계속합니다 · %s", exc)
                return

    def _counts(self, report):
        remaining = report["remaining_trials"]
        counts = report["trial_counts"]
        self.event = replace(
            self.event,
            counts=counts,
            processed=self.event.total - remaining,
            succeeded=counts.get("COMPLETE", 0),
            remaining=remaining,
        )

    def begin(self, number):
        with self.lock:
            self.trial = {"seconds": Counter(), "targets": {}, "rounds": None}
            self.since = self.clock()
            self.event = replace(
                self.event,
                trial_number=number,
                ordinal=self.event.processed + 1,
                target=None,
                target_index=None,
                iteration=None,
                max_iterations=None,
                validation_month=None,
            )

    def candidate(self, rounds):
        with self.lock:
            if self.bounds is None:
                self.bounds = (rounds, rounds)
            self.trial["rounds"] = rounds
            self.event = replace(self.event, max_iterations=rounds)

    def stage(self, stage, target=None):
        with self.lock:
            self._close()
            self.event = replace(
                self.event,
                stage=stage,
                target=target,
                target_index=self.targets.index(target) + 1 if target else None,
                iteration=self.event.iteration
                if stage == "monitor"
                or self.event.stage == "monitor"
                and stage == "fit"
                else None,
                validation_month=None,
            )
            self._emit(force=True)
            self.phase = stage
            self.since = self.clock()

    def iteration(self, progress):
        if progress.iteration is not None:
            with self.lock:
                if self.trial is not None and self.event.target:
                    self.trial.setdefault("executed_rounds_by_target", {})[
                        self.event.target
                    ] = progress.iteration
                self.event = replace(self.event, iteration=progress.iteration)
                # Send a short fit's final iteration without another disk checkpoint.
                self._emit(
                    target_finished=progress.iteration == self.event.max_iterations
                )
        elif progress.target_index and progress.fitted == progress.target_index:
            # 조기 종료 직전의 실제 반복을 유지한 채 마지막 알림의 속도 제한만 푼다.
            with self.lock:
                self._emit(target_finished=True)

    def validation(self, month):
        with self.lock:
            self.event = replace(self.event, validation_month=month)
            self._emit(force=True)

    def recorded(self):
        # The FrozenTrial is durable on entry, before logging or MLflow.
        with self.lock:
            self._close()

    @contextmanager
    def tracking(self):
        start = self.clock()
        try:
            yield
        finally:
            with self.lock:
                duration = self.clock() - start
                self.seconds["mlflow"] += duration
                if self.trial is not None:
                    self.trial["seconds"]["mlflow"] += duration

    def _remember(self, row):
        if (
            isinstance(row, dict)
            and row.get("state") == "COMPLETE"
            and type(row.get("rounds")) is int
            and 0 < row["rounds"] <= sys.maxsize
            and isinstance(row.get("executed_rounds_by_target", {}), dict)
            and all(
                type(n) is int and 1 <= n <= row["rounds"]
                for n in row.get("executed_rounds_by_target", {}).values()
            )
            and valid_stage_seconds(row.get("seconds"))
            and isinstance(row.get("targets"), dict)
            and all(
                valid_stage_seconds(row["targets"].get(target))
                and "fit" in row["targets"][target]
                for target in self.targets
            )
        ):
            self.history.append(row)

    def confirmed(self, report, state):
        with self.lock:
            # The FrozenTrial is final even when its Study summary is unavailable.
            trial, self.trial = self.trial, None
            trial["state"] = state
            if report is not None:
                self._counts(report)
            self._remember(trial)
            self._emit(force=True, trial=trial)
