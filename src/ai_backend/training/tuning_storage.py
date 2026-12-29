"""Single-writer local Optuna storage. Only completed reports belong on shared Drive."""

import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing, contextmanager
from ntpath import isreserved
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import optuna
from optuna.trial import TrialState
from sqlalchemy.pool import NullPool

from ai_backend.features.regions import (
    SEOUL,
    artifact_path,
    artifact_region,
    regional_output,
)


def local_study_database(root: Path, name: str, *, region: str = SEOUL) -> Path:
    """Resolve the on-disk location for a validated local Study name."""
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", name)
        or isreserved(name)
    ):
        raise ValueError(
            "Study ID는 영문·숫자로 시작하는 96자 이하의 영문·숫자·하이픈·밑줄이어야 합니다."
        )
    return artifact_path(regional_output(root, region), name, "study.sqlite3")


def _storage(path: Path, *, new: bool = False) -> optuna.storages.RDBStorage:
    # Fresh connections let Windows close the database even when the Study object survives.
    url_path = path.resolve().as_posix().replace("{", "{{").replace("}", "}}")
    return optuna.storages.RDBStorage(
        f"sqlite:///{url_path}",
        engine_kwargs={"poolclass": NullPool},
        skip_table_creation=not new,
    )


def load_local_study(storage_dir: Path, study_name: str, *, region: str = SEOUL) -> optuna.Study:
    """Open an existing study for inspection without acquiring its writer lease."""
    path = local_study_database(storage_dir, study_name, region=region)
    if not path.is_file():
        raise FileNotFoundError(f"저장된 Study가 없습니다. {study_name}")
    try:
        study = optuna.load_study(study_name=study_name, storage=_storage(path))
        if artifact_region(study.user_attrs) != region:
            raise ValueError("로컬 Study와 보관 폴더의 지역이 다릅니다.")
        return study
    except KeyError as exc:
        raise FileNotFoundError(f"저장된 Study가 없습니다. {study_name}") from exc


BUDGETED_STATES = frozenset({"COMPLETE", "FAIL", "PRUNED"})


def trial_state(trial: optuna.trial.FrozenTrial, interrupted: set[int]) -> str:
    """Recovery marks override Optuna's terminal state, including a repaired FAIL."""
    if trial.number in interrupted or trial.user_attrs.get("interrupted"):
        return "INTERRUPTED"
    return trial.state.name


def trial_states(trials: list[optuna.trial.FrozenTrial], attrs: dict) -> dict[int, str]:
    interrupted = set(attrs.get("interrupted_trial_numbers", ()))
    return {t.number: trial_state(t, interrupted) for t in trials}


def ranked_trials(
    trials: list[optuna.trial.FrozenTrial], states: dict[int, str], attrs: dict
) -> list[tuple[int, float]]:
    """Adapt Optuna trials to the same records used by shared Study snapshots."""
    records = (
        {
            "number": trial.number,
            "state": states[trial.number],
            "score": trial.value,
            "training_settings": trial.user_attrs.get("training_settings"),
            "validation": trial.user_attrs.get("validation"),
        }
        for trial in trials
    )
    return rank_trial_records(records, attrs)


def rank_trial_records(trials: Iterable[dict], attrs: dict) -> list[tuple[int, float]]:
    """Rank eligible candidates without removing excluded trials from the history."""
    from ai_backend.training.model_c_metrics import rank_reports

    metric = attrs["selection_metric"]
    records = {}
    values = {}
    for trial in trials:
        if trial["state"] != "COMPLETE":
            continue
        report = trial.get("validation")
        if (
            not isinstance(report, dict)
            or not isinstance(trial.get("training_settings"), dict)
            or report.get("max_minutes", 60) != attrs.get("max_minutes", 60)
            or report.get("selection_metric", metric) != metric
        ):
            continue
        records[trial["number"]] = report
        values[trial["number"]] = trial["score"]
    return [
        (number, score)
        for number, score in rank_reports(records, metric)
        if values[number] == score
    ]


def consumed_trials(states: dict[int, str]) -> int:
    return sum(state in BUDGETED_STATES for state in states.values())


def count_budgeted_trials(study: optuna.Study) -> int:
    return consumed_trials(trial_states(study.get_trials(deepcopy=False), study.user_attrs))


def _configure(study: optuna.Study, metadata: dict, resume: bool) -> None:
    saved = study.user_attrs
    adjustable = {"n_trials", "planned_trial_fits", "timeout_seconds", "local_only"}
    # A 정책 이름을 명시하기 전의 타슈 Study도 같은 기록 기준이면 재개할 수 있다.
    if (
        resume and metadata.get("target_policy") == "A"
        and saved.get("region") == metadata.get("region")
        and saved.get("target_basis") == metadata.get("target_basis")
        and "target_policy" not in saved
    ):
        adjustable.update({"target_policy", "target_policy_version"})
    # 재개 시 로컬 제한은 추가할 수만 있다. 새 입력에 표시가 없어도 기존 제한은 유지한다.
    if saved.get("local_only"):
        metadata = {**metadata, "local_only": True}
    if resume:
        saved = {"max_minutes": 60, **saved}
        # Only a study interrupted before its first trial can have partially written metadata.
        has_trials = bool(study.get_trials(deepcopy=False))
        if has_trials and "target_boundaries" not in saved:
            # 기존 Trial에 당시 저장하지 않은 근거를 소급해 붙이지 않는다.
            metadata = {
                key: value for key, value in metadata.items() if key != "target_boundaries"
            }
        changed = [
            key
            for key, value in metadata.items()
            if key not in adjustable
            and (key in saved or has_trials)
            and (key not in saved or saved[key] != value)
        ]
        # 선택 피처를 생략한 재개도 전체 열로 바뀌므로 역방향 차이를 검사한다.
        changed.extend(
            key
            for key in ("training_features", "feature_columns", "workflow_experiment")
            if key in saved and key not in metadata
        )
        if changed:
            raise ValueError(
                "저장된 Study와 실행 조건이 다릅니다. " + ", ".join(changed)
            )
        if metadata["n_trials"] < saved.get("n_trials", 0):
            raise ValueError("재개 시 전체 Trial 목표를 줄일 수 없습니다.")

    if "study_uuid" not in saved:
        study.set_user_attr("study_uuid", uuid4().hex)
    for key, value in metadata.items():
        if key not in saved or saved[key] != value:
            study.set_user_attr(key, value)

    # A process kill leaves RUNNING trials. With the writer lease, none is still executing.
    stale = study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
    if stale:
        interrupted = set(saved.get("interrupted_trial_numbers", ()))
        interrupted.update(t.number for t in stale)
        study.set_user_attr("interrupted_trial_numbers", sorted(interrupted))
        for trial in stale:
            study.tell(trial.number, state=TrialState.FAIL)


@contextmanager
def open_tuning_study(
    storage_dir: Path | None, study_name: str | None, resume: bool, metadata: dict
):
    if resume and (study_name is None or storage_dir is None):
        raise ValueError("재개 시 로컬 저장 경로와 Study ID가 필요합니다.")
    name = study_name if study_name is not None else f"study-{uuid4().hex}"
    sampler_type = {
        "random": optuna.samplers.RandomSampler,
        "tpe": optuna.samplers.TPESampler,
    }[metadata["sampler"]]
    options = {
        "study_name": name,
        "sampler": sampler_type(seed=metadata["seed"]),
        "pruner": optuna.pruners.NopPruner(),
    }
    if storage_dir is None:
        study = optuna.create_study(direction="minimize", **options)
        _configure(study, metadata, resume=False)
        yield study
        return

    region = artifact_region(metadata)
    path = local_study_database(storage_dir, name, region=region)
    folder = path.parent
    if resume and not path.is_file():
        raise FileNotFoundError(f"저장된 Study가 없습니다. {name}")
    folder.mkdir(parents=True, exist_ok=True)
    # Keep Optuna's database available to readers. SQLite releases this separate
    # file's write lock automatically on interpreter exit, including a process kill.
    with closing(sqlite3.connect(folder / "writer.lock", timeout=0)) as lease:
        try:
            lease.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise ValueError(
                    f"다른 실행에서 이 Study를 사용 중입니다. {name}"
                ) from exc
            raise
        if not resume and path.exists():
            raise FileExistsError(
                f"같은 ID의 Study가 있습니다. 재개를 선택하세요. {name}"
            )
        if not resume:
            # Publish the named database only when its schema and input contract are
            # durable. A crash during initialization must not reserve an unusable ID.
            with TemporaryDirectory(prefix=".init-", dir=folder) as scratch:
                staging_path = Path(scratch) / path.name
                storage = _storage(staging_path, new=True)
                try:
                    study = optuna.create_study(
                        storage=storage, direction="minimize", **options
                    )
                    _configure(study, metadata, resume=False)
                finally:
                    storage.remove_session()
                staging_path.replace(path)

        storage = _storage(path)
        try:
            try:
                study = optuna.load_study(storage=storage, **options)
            except KeyError as exc:
                raise FileNotFoundError(f"저장된 Study가 없습니다. {name}") from exc
            if resume:
                if artifact_region(study.user_attrs) != region:
                    raise ValueError("재개할 Study와 요청의 지역이 다릅니다.")
                # Sampler RNG is not persisted by Optuna. Use a new, reproducible
                # stream rather than drawing the original startup candidates again.
                offset = len(study.get_trials(deepcopy=False))
                study.sampler = sampler_type(seed=(metadata["seed"] + offset) % 2**32)
                _configure(study, metadata, resume=True)
            yield study
        finally:
            storage.remove_session()
