"""학습이 끝난 타깃부터 로컬에 보존하고 검증된 실행만 공개한다."""

import json
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp

from ai_backend.features.data_versions import checksum
from ai_backend.training.catboost_adapter import save_catboost_model
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.random_forest_io import save_random_forest

_SUFFIX = {
    "lightgbm": ".txt",
    "catboost": ".cbm",
    "xgboost": ".ubj",
    "random_forest": ".skops",
}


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
        if target not in self.targets or target in self.completed:
            raise ValueError(f"저장할 수 없는 학습 타깃입니다. {target}")
        algorithm = self.manifest["algorithm"]
        name = target + _SUFFIX[algorithm]
        pending = self.folder / name
        try:
            if algorithm == "catboost":
                save_catboost_model(model, pending)
            elif algorithm == "xgboost":
                pending.write_bytes(model.save_raw(raw_format="ubj"))
            elif algorithm == "random_forest":
                save_random_forest(
                    model,
                    pending,
                    self.manifest["run_id"],
                    target,
                    self.manifest["feature_columns"],
                    self.manifest["category_values"],
                )
            else:
                pending.write_text(
                    model.model_to_string(), encoding="utf-8", newline="\n"
                )
            size = pending.stat().st_size
            if not size:
                raise ValueError(f"저장된 모델이 비어 있습니다. {target}")
            entry = {"filename": name, "size_bytes": size, "sha256": checksum(pending)}
            pending.replace(self.bundle / name)
        finally:
            pending.unlink(missing_ok=True)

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
