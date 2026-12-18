"""학습이 끝난 타깃부터 로컬에 보존하고 검증된 실행만 공개한다."""

import json
from contextlib import contextmanager, suppress
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory, mkdtemp

from ai_backend.features.data_versions import checksum
from ai_backend.training.prediction_horizons import PredictionHorizon

_SUFFIX = {
    "lightgbm": ".txt",
    "catboost": ".cbm",
    "xgboost": ".ubj",
    "random_forest": ".skops",
}


def write_model(pending: Path, model, target: str, manifest: dict) -> None:
    algorithm = manifest["algorithm"]
    if algorithm == "catboost":
        from ai_backend.training.catboost_adapter import save_catboost_model

        save_catboost_model(model, pending)
    elif algorithm == "xgboost":
        pending.write_bytes(model.save_raw(raw_format="ubj"))
    elif algorithm == "random_forest":
        from ai_backend.training.random_forest_io import save_random_forest

        save_random_forest(
            model,
            pending,
            manifest["run_id"],
            target,
            manifest["feature_columns"],
            manifest["category_values"],
        )
    else:
        pending.write_text(model.model_to_string(), encoding="utf-8", newline="\n")


def read_model(path: Path, target: str, manifest: dict, threads: int):
    algorithm = manifest["algorithm"]
    if algorithm == "lightgbm":
        from ai_backend.training.lightgbm_io import load_lightgbm_model

        return load_lightgbm_model(path)
    if algorithm == "random_forest":
        from ai_backend.training.random_forest_io import load_random_forest

        return load_random_forest(
            path,
            manifest["run_id"],
            target,
            tuple(manifest["feature_columns"]),
            manifest["category_values"],
        )
    if algorithm == "catboost":
        from catboost import CatBoostRegressor

        with path.open("rb") as stream:
            return CatBoostRegressor().load_model(stream=stream)
    if algorithm == "xgboost":
        from xgboost import Booster

        model = Booster(params={"device": "cpu", "nthread": threads})
        model.load_model(bytearray(path.read_bytes()))
        return model
    raise ValueError(f"지원하지 않는 알고리즘입니다. {algorithm}")


def fit_identity(manifest: dict) -> str:
    """실행자·표시 정보와 무관하게 학습 입력, 데이터 버전, 권한이 같아야 한다."""
    labels = {
        "run_id",
        "run_title",
        "run_description",
        "created_at_kst",
        "operator_id",
        "operator_name",
        "mlflow_run_id",
    }
    fields = {k: v for k, v in manifest.items() if k not in labels}
    return sha256(
        json.dumps(["fit-v1", fields], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class ModelArtifacts:
    """같은 실행 ID의 재시도도 별도 폴더에 기록해 이전 파일과 섞이지 않게 한다."""

    def __init__(self, models_dir: Path, manifest: dict, horizon: PredictionHorizon):
        root = models_dir / ".partial"
        root.mkdir(parents=True, exist_ok=True)
        if root.resolve() != models_dir.resolve() / root.name:
            raise ValueError("잘못된 중간 저장 폴더입니다.")
        self.folder = Path(mkdtemp(prefix=manifest["run_id"] + "-", dir=root))
        self.bundle = self.folder / "bundle"
        self.bundle.mkdir()
        self.targets = horizon.targets
        self.manifest = {**manifest, "max_minutes": horizon.max_minutes}
        if horizon.max_minutes == 120:
            # 같은 최대 시간의 이전 8개 모델 구성과 학습 조건을 구분한다.
            self.manifest["prediction_intervals"] = [
                list(pair) for pair in horizon.intervals
            ]
        self.completed: dict[str, dict] = {}

    def resume(self, threads: int, *, boundary=None) -> None:
        """이전 시도에서 검증한 파일만 한 개씩 현재 실행에 다시 저장한다."""
        identity = fit_identity(self.manifest)
        root = self.folder.parent
        if root.resolve() != root.parent.resolve() / root.name:
            raise ValueError("중간 저장 경로가 모델 폴더 밖을 가리킵니다.")
        # 다른 작업이 목록 조회 직후 중간 폴더를 정리해도 나머지 후보는 유효하다.
        markers = []
        for marker in root.glob("*/progress.json"):
            try:
                markers.append((marker.stat().st_mtime_ns, marker))
            except FileNotFoundError:
                continue
        for _, marker in sorted(markers, reverse=True):
            if (
                marker.parent == self.folder
                or marker.resolve() != root.resolve() / marker.parent.name / marker.name
            ):
                continue
            try:
                state = json.loads(marker.read_text(encoding="utf-8"))
                old = state["manifest"]
                if (
                    (boundary is not None and old["run_id"] != self.manifest["run_id"])
                    or state["schema_version"] != 1
                    or state["targets"] != list(self.targets)
                    or state["fit_identity"] != identity
                    or fit_identity(old) != identity
                    or not isinstance(state["completed"], dict)
                ):
                    continue
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            for target in self.targets:
                if target in self.completed:
                    continue
                if boundary:
                    boundary()
                name = target + _SUFFIX[self.manifest["algorithm"]]
                path = marker.parent / "bundle" / name
                try:
                    entry = state["completed"][target]
                    if (
                        entry["filename"] != name
                        or path.resolve() != marker.resolve().parent / "bundle" / name
                        or path.stat().st_size != entry["size_bytes"]
                        or checksum(path) != entry["sha256"]
                    ):
                        continue
                    # Random Forest 파일에는 실행 ID가 내장된다. 새 실행의 계약으로 재저장한다.
                    model = read_model(path, target, old, threads)
                except (KeyError, TypeError, ValueError, OSError):
                    continue
                if old.get("run_id") == self.manifest["run_id"]:
                    # Re-serialization (especially skops) can change the scoring identity.
                    with self.stage(target) as pending:
                        copyfile(path, pending)
                        if checksum(pending) != entry["sha256"]:
                            raise ValueError("복원 도중 모델 파일이 변경되었습니다.")
                else:
                    self.save(target, model)
                del model
            if len(self.completed) == len(self.targets):
                break

    def save(self, target: str, model) -> None:
        with self.stage(target) as pending:
            write_model(pending, model, target, self.manifest)

    @contextmanager
    def stage(self, target: str):
        """워커가 정상 종료해야 파일과 완료 기록을 차례로 확정한다."""
        if target not in self.targets or target in self.completed:
            raise ValueError(f"저장할 수 없는 학습 타깃입니다. {target}")
        name = target + _SUFFIX[self.manifest["algorithm"]]
        with TemporaryDirectory(dir=self.folder) as work:
            pending = Path(work) / name
            yield pending
            size = pending.stat().st_size
            if not size:
                raise ValueError(f"저장된 모델이 비어 있습니다. {target}")
            entry = {"filename": name, "size_bytes": size, "sha256": checksum(pending)}
            pending.replace(self.bundle / name)

        # 모델 파일 교체가 끝난 뒤에만 완료 기록을 교체한다. 중단 시 직전 기록은 유지된다.
        completed = {**self.completed, target: entry}
        progress = {
            "schema_version": 1,
            "manifest": self.manifest,
            "fit_identity": fit_identity(self.manifest),
            "targets": self.targets,
            "completed": completed,
        }
        marker = self.folder / "progress.tmp"
        try:
            marker.write_text(
                json.dumps(progress, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            marker.replace(self.folder / "progress.json")
        finally:
            marker.unlink(missing_ok=True)
        self.completed = completed

    def load_models(self, threads: int) -> dict:
        manifest = self.verified_manifest()
        return {
            target: read_model(self.bundle / name, target, manifest, threads)
            for target, name in manifest["models"].items()
        }

    def verified_manifest(self) -> dict:
        if self.completed.keys() != set(self.targets):
            raise ValueError("저장하지 않은 모델이 있습니다.")
        for target, entry in self.completed.items():
            path = self.bundle / entry["filename"]
            if (
                path.stat().st_size != entry["size_bytes"]
                or checksum(path) != entry["sha256"]
            ):
                raise ValueError(f"학습 후 모델 파일이 변경됐습니다. {target}")
        return {
            **self.manifest,
            "models": {k: v["filename"] for k, v in self.completed.items()},
            "model_sha256": {k: v["sha256"] for k, v in self.completed.items()},
        }

    def publish(self, destination: Path) -> None:
        # 진행 기록은 MLflow 아티팩트나 팀 공유 폴더에 포함하지 않는다.
        self.bundle.rename(destination)
        with suppress(OSError):
            (self.folder / "progress.json").unlink(missing_ok=True)
            self.folder.rmdir()
