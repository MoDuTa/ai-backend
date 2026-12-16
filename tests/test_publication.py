import json
from pathlib import Path

import pytest

from ai_backend.preprocessing import publication
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.preprocessing.rental_10min import publish


@pytest.fixture
def inputs(tmp_path):
    files = [
        tmp_path / name for name in ("2024.parquet", "2025.parquet", "manifest.json")
    ]
    for source in files:
        source.write_bytes(b"new")
    return files


def test_copy_failure_leaves_no_partial_folder(tmp_path, inputs, monkeypatch):
    target = tmp_path / "out"
    copy = publication.shutil.copyfile

    def fail_second(source, dest):
        if source == inputs[1]:
            raise OSError("copy failed")
        return copy(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(publication.shutil, "copyfile", fail_second)
        with pytest.raises(OSError, match="copy failed"):
            publish(inputs, target, False)
    assert not target.exists()
    publish(inputs, target, False)
    assert all((target / p.name).read_bytes() == b"new" for p in inputs)


@pytest.mark.parametrize("overwrite", [False, True])
def test_manifest_failure_rolls_back_and_allows_retry(
    tmp_path, inputs, monkeypatch, overwrite
):
    folder = tmp_path / "out"
    folder.mkdir()
    unrelated = folder / "keep.txt"
    unrelated.write_bytes(b"keep")
    files = {Path("monthly/2024.parquet"): inputs[0], Path("manifest.json"): inputs[-1]}
    if overwrite:
        for name in files:
            (folder / name).parent.mkdir(exist_ok=True)
            (folder / name).write_bytes(b"old")
    replace = Path.replace

    def fail_manifest(path, dest):
        if path.name == "manifest.json" and path.parent.name == "ready":
            assert (folder / publication.PENDING).is_dir()
            raise OSError("manifest failed")
        return replace(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_manifest)
        with pytest.raises(OSError, match="manifest failed"):
            publication.publish_group(files, folder, overwrite, ".writer.lock")
    for name in files:
        if overwrite:
            assert (folder / name).read_bytes() == b"old"
        else:
            assert not (folder / name).exists()
    assert not (folder / publication.PENDING).exists()
    publication.publish_group(files, folder, overwrite, ".writer.lock")
    assert all((folder / name).read_bytes() == b"new" for name in files)
    assert unrelated.read_bytes() == b"keep"


def test_live_lock_blocks_publication_but_leftover_file_does_not(tmp_path, inputs):
    folder = tmp_path / "out"
    folder.mkdir()
    with output_lock(folder / ".writer.lock"), pytest.raises(FileExistsError):
        publish(inputs, folder, False, lock_name=".writer.lock")
    publish(inputs, folder, False, lock_name=".writer.lock")
    with pytest.raises(FileExistsError):
        publish(inputs, folder, False, lock_name=".writer.lock")


def test_interrupted_new_version_is_restored_before_retry(tmp_path, inputs):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    pending.mkdir(parents=True)
    (pending / "changes.json").write_text(
        json.dumps({p.name: False for p in inputs}), encoding="utf8"
    )
    (folder / inputs[0].name).write_bytes(b"partial")
    publish(inputs, folder, False)
    assert not pending.exists()
    assert all((folder / p.name).read_bytes() == b"new" for p in inputs)


@pytest.mark.parametrize("overwrite", [False, True])
def test_single_month_cannot_bypass_interrupted_group(tmp_path, overwrite):
    months = [tmp_path / name for name in ("2024-01.parquet", "2024-02.parquet")]
    for source in months:
        source.write_bytes(b"new")
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    (pending / "old").mkdir(parents=True)
    journal = pending / "changes.json"
    changes = json.dumps({p.name: True for p in months})
    journal.write_text(changes, encoding="utf8")
    # 첫 달을 백업한 직후 중단되어 대상 경로에 아직 파일이 없는 상태.
    backup = pending / "old" / months[0].name
    backup.write_bytes(b"old")
    (folder / months[1].name).write_bytes(b"old")
    target = folder / months[0].name
    with pytest.raises(ValueError, match="같은 파일 목록"):
        publish(months[:1], folder, overwrite)
    assert not target.exists()
    assert journal.read_text(encoding="utf8") == changes
    assert backup.read_bytes() == b"old"

    # 원래 목록으로 복구한 뒤에는 한 달만 교체해도 이전 판본이 되살아나지 않는다.
    with pytest.raises(FileExistsError):
        publish(months, folder, False)
    assert not pending.exists()
    assert target.read_bytes() == b"old"
    publish(months[:1], folder, True)
    assert target.read_bytes() == b"new"
    assert (folder / months[1].name).read_bytes() == b"old"


def test_single_month_respects_folder_lock_with_another_writer(tmp_path, inputs):
    folder = tmp_path / "out"
    with output_lock(tmp_path / ".out.publish.lock"), pytest.raises(FileExistsError):
        publish(inputs[:1], folder, True, lock_name=".inventory_hourly_2024.lock")
    assert not folder.exists()


def test_single_month_replaces_in_place_or_keeps_original(tmp_path, inputs, monkeypatch):
    folder = tmp_path / "out"
    folder.mkdir()
    target = folder / inputs[0].name
    target.write_bytes(b"old")

    def fail_replace(path, dest):
        assert dest == target
        assert target.read_bytes() == b"old"
        assert path.read_bytes() == b"new"
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        publish(inputs[:1], folder, True)
    assert target.read_bytes() == b"old"
    assert {p.name for p in folder.iterdir()} == {target.name, ".rental_10min.lock"}
