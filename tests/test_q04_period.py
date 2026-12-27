import pytest

from ai_backend.training import q04


@pytest.mark.parametrize("months", [
    ("2025-01", "2025-01", "2025-01"),
    ("2023-01", "2024-07", "2024-06"),
    ("2023-01", "", "2024-06"),
    ("2023-01", "2024-13", "2024-06"),
])
def test_invalid_period(months):
    with pytest.raises(ValueError):
        q04.check_period(*months)


def test_cli_period(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(q04, "build_q04", lambda **kw: calls.append(kw))
    q04.main([str(tmp_path)])
    q04.main([str(tmp_path), "--train-start", "2023-10", "--start", "2024-04", "--end", "2024-04"])
    assert calls[0]["start"] == "2025-07"
    assert calls[0]["end"] == "2025-12"
    assert calls[1]["train_start"] == "2023-10"
    assert calls[1]["start"] == calls[1]["end"] == "2024-04"
    q04.check_period("2023-10", "2024-04", "2024-04")
