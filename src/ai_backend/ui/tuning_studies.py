"""Read persistent local Study progress from the dashboard's background I/O worker."""

import sqlite3
from collections.abc import Callable
from pathlib import Path
from stat import S_ISREG
from threading import Lock

from optuna import Study
from optuna.exceptions import OptunaError
from sqlalchemy.exc import SQLAlchemyError

from ai_backend.features.regions import SEOUL, regional_output
from ai_backend.training.tune_model_c import study_summary
from ai_backend.training.tuning_control import Runtime
from ai_backend.training.tuning_progress import TuningRuntime, is_sqlite_busy
from ai_backend.training.tuning_storage import load_local_study, local_study_database


def list_local_studies(
    storage_dir: Path,
    *,
    region: str = SEOUL,
    runtime_factory: Callable[..., Runtime] | None = None,
) -> list[str]:
    """Read runtime ownership only for a folder without a published Study yet."""
    items = []
    preparing = []
    try:
        for folder in regional_output(storage_dir, region).iterdir():
            try:
                stat = local_study_database(
                    storage_dir, folder.name, region=region
                ).stat()
            except FileNotFoundError:
                # A newly preparing Study has no published Optuna DB yet.
                try:
                    runtime = (runtime_factory or TuningRuntime)(
                        storage_dir, folder.name, region=region
                    )
                    # Preparation can fail before the Optuna DB exists.
                    if runtime.active():
                        preparing.append(folder.name)
                    elif not runtime_factory and (
                        (event := runtime.read())
                        and event.study_uuid is None
                        and event.status in {"FAILED", "INTERRUPTED"}
                    ):
                        items.append((runtime.path.stat().st_mtime_ns, folder.name))
                except (OSError, ValueError, TypeError, sqlite3.Error):
                    pass
                continue
            except (NotADirectoryError, PermissionError, ValueError):
                continue
            if S_ISREG(stat.st_mode):
                items.append((stat.st_mtime_ns, folder.name))
    except FileNotFoundError:
        return []
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("로컬 Study 저장 폴더를 읽을 수 없습니다.") from exc
    return preparing + [name for _, name in sorted(items, reverse=True)]


class StudyReader:
    """Reuse the Optuna reader while allowing another process to finish new trials."""

    def __init__(self, storage_dir: Path, study_name: str, *, region: str = SEOUL):
        self.storage_dir = storage_dir
        self.study_name = study_name
        self.region = region
        self.database = local_study_database(storage_dir, study_name, region=region)
        self._study: Study | None = None
        self._identity: tuple[int, int] | None = None
        self._lock = Lock()
        self.runtime = TuningRuntime(storage_dir, study_name, region=region)
        self.event = None
        self.timings = {}
        self._progress_uuid = None
        self.progress_unavailable = False
        self.busy_reads = 0

    @property
    def retry_progress(self) -> bool:
        # Only SQLite lock contention has the five-retry limit.
        return self.progress_unavailable and self.busy_reads <= 5

    def read_progress(self, study_uuid=None):
        """Keep local observability out of the portable report and its digest."""
        if self._progress_uuid != study_uuid:
            self._progress_uuid = study_uuid
            self.event = None
            self.timings = {}
            self.busy_reads = 0
        try:
            event, timings = self.runtime.read_snapshot(study_uuid)
            if event and study_uuid and event.study_uuid != study_uuid:
                attempts = timings.get("attempts", [])
                resume = attempts[-1] if attempts else {}
                linked = (
                    resume.get("resume_uuid") == study_uuid
                    and resume["execution_id"] == event.execution_id
                    and resume["attempt"] == event.attempt
                )
                if event.study_uuid is not None or (
                    event.status != "RUNNING" and not linked
                ):
                    event = None
        except (sqlite3.Error, ValueError, TypeError, KeyError, OSError) as exc:
            # A failed read is not an empty runtime. Keep only the last matching pair.
            self.progress_unavailable = True
            busy = isinstance(exc, sqlite3.Error) and is_sqlite_busy(exc)
            self.busy_reads = self.busy_reads + 1 if busy else 0
            return
        self.event, self.timings = event, timings
        self.progress_unavailable = False
        self.busy_reads = 0

    def read(self) -> dict | None:
        """Return the usual study_summary, or None until its database is published."""
        with self._lock:
            try:
                stat = self.database.stat()
            except FileNotFoundError:
                self._study = None
                self.read_progress()
                return None
            except OSError as exc:
                raise ValueError(
                    f"Study 파일을 확인할 수 없습니다. {self.study_name}"
                ) from exc
            try:
                identity = (stat.st_dev, stat.st_ino)
                if self._study is None or self._identity != identity:
                    self._study = load_local_study(
                        self.storage_dir, self.study_name, region=self.region
                    )
                    self._identity = identity
                # Optuna refreshes unfinished/new trials and caches terminal trial rows.
                report = study_summary(self._study)
                if report.get("status") in {
                    "COMPLETE",
                    "PARTIAL",
                    "FAILED",
                    "INTERRUPTED",
                }:
                    # Finalization can land between Optuna's trials and metadata queries.
                    report = study_summary(self._study)
                # The initialized DB is visible before its first execution status is written.
                report.setdefault("status", "PREPARING")
                self.read_progress(report.get("study_uuid"))
                if (
                    self.event
                    and self.event.stage in {"done", "error"}
                    and report["status"] in {"PREPARING", "RUNNING"}
                ):
                    # A terminal checkpoint can land after the first Optuna read.
                    report = study_summary(self._study)
                    report.setdefault("status", "PREPARING")
                return report
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                OptunaError,
                SQLAlchemyError,
            ) as exc:
                self._study = None
                raise ValueError(
                    f"저장된 Study 결과를 읽을 수 없습니다. {self.study_name}"
                ) from exc
