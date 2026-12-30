import errno
from hashlib import sha256
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_backend.simulation import archive_batch as batch


def test_windows_short_lock_and_persistent_denial(monkeypatch):
    monkeypatch.setattr("ai_backend.checkpoint_files.sleep", lambda *_: None)
    locked = PermissionError()
    locked.winerror = 5
    staged = MagicMock()
    staged.replace.side_effect = [locked, None]
    batch.replace_cache(staged, "file")
    assert staged.replace.call_count == 2
    staged.reset_mock()
    staged.replace.side_effect = locked
    with pytest.raises(PermissionError):
        batch.replace_cache(staged, "file")
    assert staged.replace.call_count == 5


def test_disconnected_zip_resumes_checks_and_cleans(tmp_path, monkeypatch):
    source = tmp_path / "rides.zip"
    content = b"x" * (1024**2) + b"end"
    source.write_bytes(content)
    expected = sha256(content).hexdigest()
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(tmp_path))
    original = Path.open
    offsets = []

    def flaky(path, *args, **kw):
        stream = original(path, *args, **kw)
        if path != source:
            return stream
        wrapper = MagicMock()
        wrapper.__enter__.return_value = wrapper
        wrapper.__exit__.side_effect = lambda *_: stream.close()

        def seek(offset):
            offsets.append(offset)
            return stream.seek(offset)

        wrapper.seek.side_effect = seek

        def read(size):
            if stream.tell() and len(offsets) == 1:
                raise OSError(errno.EINVAL, "Drive")
            return stream.read(size)

        wrapper.read.side_effect = read
        return wrapper

    monkeypatch.setattr(Path, "open", flaky)
    monkeypatch.setattr(batch.time, "sleep", lambda *_: None)
    with batch.archive_batch():
        saved = batch.verified_archive(source, expected, "2026-04")
        assert saved != source and saved.read_bytes() == content
        assert batch.verified_archive(source, expected, "2026-05") == saved
        assert offsets == [0, 1024**2]
        with pytest.raises(ValueError, match="명세"):
            batch.verified_archive(source, "bad", "2026-05")
        source.write_bytes(b"other")
        with pytest.raises(ValueError, match="원본"):
            batch.verified_archive(source, expected, "2026-05")
    assert not saved.exists()
    with batch.archive_batch(), pytest.raises(ValueError, match="체크섬"):
        batch.verified_archive(source, expected, "2026-04")
    assert list(tmp_path.iterdir()) == [source]


def test_retry_limit_and_non_transient(monkeypatch):
    monkeypatch.setattr(batch.time, "sleep", lambda *_: None)

    def fail():
        try:
            raise OSError(errno.EIO, "Drive")
        except OSError as e:
            raise RuntimeError("CSV") from e

    read = MagicMock(side_effect=fail)
    with pytest.raises(RuntimeError, match="CSV"):
        batch.retry_month(read)
    assert read.call_count == 3
    read = MagicMock(side_effect=OSError(errno.ENOSPC, "local"))
    with pytest.raises(OSError):
        batch.retry_month(read)
    assert read.call_count == 1
    assert (
        batch.retry_month(MagicMock(side_effect=[OSError(errno.EINVAL, "Drive"), 42]))
        == 42
    )
