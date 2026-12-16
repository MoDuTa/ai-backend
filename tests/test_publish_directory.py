from pathlib import Path

import pytest

from ai_backend.features.publish_directory import publish_directory


@pytest.mark.parametrize("exists", [True, False])
def test_windows_lock_retries_only_before_publication(tmp_path, monkeypatch, exists):
    staged = tmp_path / "pending"
    destination = tmp_path / "final"
    staged.mkdir()
    if exists:
        destination.mkdir()
    attempts = []
    original = Path.rename

    def locked(path, target):
        attempts.append(target)
        if len(attempts) == 1:
            error = PermissionError("잠금")
            error.winerror = 5
            raise error
        return original(path, target)

    monkeypatch.setattr(Path, "rename", locked)
    if exists:
        with pytest.raises(PermissionError):
            publish_directory(staged, destination)
        assert attempts == [destination] and staged.is_dir()
    else:
        publish_directory(staged, destination)
        assert len(attempts) == 2 and destination.is_dir()
