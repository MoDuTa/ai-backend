"""Load LightGBM text models through Python's Unicode-aware file I/O."""

from pathlib import Path

import lightgbm as lgb


def load_lightgbm_model(path: Path) -> lgb.Booster:
    # LightGBM의 파일 경로 API는 Windows에서 한글 절대 경로를 열지 못할 수 있습니다.
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))
