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
from ai_backend.training.tuning_control import Runtime, read_stop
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
                database = local_study_database(storage_dir, folder.name, region=region)
                if runtime_factory and not database.exists():
                    runtime = runtime_factory(storage_dir, folder.name, region=region)
                    key = runtime.active()
                    if (
                        key
                        and (key.region, key.study_id) == (region, folder.name)
                        and (state := read_stop(runtime, key))
                        and not state.closed
                    ):
                        preparing.append(folder.name)
                    continue
                stat = database.stat()
            except (FileNotFoundError, NotADirectoryError, PermissionError, ValueError):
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

    def read(self) -> dict | None:
        """Return the usual study_summary, or None until its database is published."""
        with self._lock:
            try:
                stat = self.database.stat()
            except FileNotFoundError:
                self._study = None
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
