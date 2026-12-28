from ai_backend.ui.generation_progress import GenerationProgress, size_mb


def test_generation_progress_reuse_and_eta(tmp_path):
    state = GenerationProgress(("2025-01", "2025-02", "2025-03"))
    state.finish(1, 5, True)
    assert "산정 중" in state.summary()
    state.finish(75, 10, False)
    assert "예상 잔여 1분 05초" in state.summary(10)
    assert "15.0 MiB" in state.summary()
    assert "재산정 중" in state.summary(100)
    state.finish(30, size_mb(tmp_path / "missing"), False)
    assert "100%" in state.summary() and "잔여" not in state.summary()
    assert "미확인" in state.summary()
