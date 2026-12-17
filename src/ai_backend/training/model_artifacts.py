"""학습이 끝난 타깃부터 로컬에 보존하고 검증된 실행만 공개한다."""

import json
from contextlib import contextmanager, suppress
from pathlib import Path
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


class ModelArtifacts:
    """같은 실행 ID의 재시도도 별도 폴더에 기록해 이전 파일과 섞이지 않게 한다."""

    def __init__(self, models_dir: Path, manifest: dict, horizon: PredictionHorizon):
        root = models_dir / ".partial"
        root.mkdir(parents=True, exist_ok=True)
        self.folder = Path(mkdtemp(prefix=manifest["run_id"] + "-", dir=root))
        self.bundle = self.folder / "bundle"
        self.bundle.mkdir()
        self.targets = horizon.targets
        self.manifest = {**manifest, "max_minutes": horizon.max_minutes}
        self.completed: dict[str, dict] = {}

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
