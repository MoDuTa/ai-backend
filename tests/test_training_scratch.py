from types import SimpleNamespace

import pytest

from ai_backend import scratch
from ai_backend.training.model_c_data import snapshot_validation_sources


def test_scratch_override_and_snapshot_preflight(tmp_path, monkeypatch):
    configured = tmp_path / "임시 디스크"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(configured))
    assert scratch.scratch_root() == configured
    assert str(configured) in scratch.scratch_status()
    source = tmp_path / "input"
    source.write_bytes(b"0123456789")
    monkeypatch.setattr(scratch, "disk_usage", lambda _: SimpleNamespace(free=19))
    with pytest.raises(OSError, match="20 B"):
        snapshot_validation_sources(
            {"2024-01": (source, source)}, ("2024-01",), configured
        )
    assert list(configured.iterdir()) == []
