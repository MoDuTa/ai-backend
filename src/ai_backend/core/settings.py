"""Local paths stay relative to the launch directory unless the CLI overrides them."""

import os
from pathlib import Path

DATA = Path("data")
TRAINING_SETS = DATA / "training_sets"
MODEL_C = DATA / "models/model_c"
DEPLOYMENTS = DATA / "deployments"
OPTUNA = DATA / "optuna"
WORKFLOWS = DATA / "workflows"
EVALUATION = DATA / "evaluation"
SIMULATION_CACHE = DATA / "simulation_cache"


def drive_root(explicit: Path | None = None) -> Path | None:
    """Read at invocation time so .env loading and explicit CLI paths take precedence."""
    if explicit is not None:
        return explicit
    value = os.getenv("MODUTA_DRIVE_ROOT")
    return Path(value) if value else None


def tracking_dir() -> Path:
    return Path(os.getenv("MODUTA_MLFLOW_DIR") or DATA / "mlflow")
