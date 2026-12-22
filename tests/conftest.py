"""테스트에서 실제 학습·시험 날짜 원장을 읽거나 변경하지 않는다."""

from uuid import uuid4

import pytest


@pytest.fixture(autouse=True)
def isolate_rl_state(monkeypatch, tmp_path_factory):
    # 같은 테스트 안에서 작업 폴더를 바꿔도 동일한 경로를 유지한다.
    root = tmp_path_factory.getbasetemp() / uuid4().hex
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", str(root))
