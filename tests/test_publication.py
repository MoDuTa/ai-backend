import hashlib
import json
from pathlib import Path

import pytest

from ai_backend.features.daejeon_monthly import manifest
from ai_backend.preprocessing import publication
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.preprocessing.rental_10min import publish


def recovery_token(folder):
    plan = publication.inspect_publication(folder)
    return plan.token if plan else "0" * 64


def recover_current(folder):
    return publication.recover_publication(folder, expected=recovery_token(folder))


def recover_args(folder):
    return ["publication", "--recover", str(folder), "--expect", recovery_token(folder)]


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


def test_restore_error_preserves_original_failure_and_allows_retry(
    tmp_path, inputs, monkeypatch, caplog
):
    folder = tmp_path / "out"
    folder.mkdir()
    for source in inputs:
        (folder / source.name).write_bytes(b"old")
    pending = folder / publication.PENDING
    journal = pending / "changes.json"
    replace = Path.replace
    original = OSError("publish failed")

    def fail_publish_and_restore(path, dest):
        if path == pending / "ready" / inputs[1].name:
            raise original
        if path == pending / "old" / inputs[1].name:
            raise PermissionError("backup locked")
        return replace(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_publish_and_restore)
        with pytest.raises(OSError, match="publish failed") as caught:
            publish(inputs, folder, True)
    assert caught.value is original
    assert "backup locked" in caplog.text
    assert str(journal) in caplog.text
    assert journal.is_file()
    assert not (pending / "old" / inputs[0].name).exists()
    assert (folder / inputs[0].name).read_bytes() == b"old"
    assert (pending / "old" / inputs[1].name).read_bytes() == b"old"

    # 같은 목록으로 재시도하면 남은 백업부터 복구하고 덮어쓰기 정책을 적용한다.
    with pytest.raises(FileExistsError):
        publish(inputs, folder, False)
    assert not pending.exists()
    assert all((folder / p.name).read_bytes() == b"old" for p in inputs)
    publish(inputs, folder, True)
    assert all((folder / p.name).read_bytes() == b"new" for p in inputs)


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
def test_cleanup_failure_keeps_completed_group_readable(
    tmp_path, inputs, monkeypatch, caplog, overwrite
):
    folder = tmp_path / "out"
    folder.mkdir()
    inputs[-1].write_text('{"region": "daejeon"}', encoding="utf8")
    if overwrite:
        for source in inputs:
            (folder / source.name).write_bytes(b"old")
    leftovers = []

    def fail_cleanup(path):
        leftovers.append(path)
        raise PermissionError("backup locked")

    with monkeypatch.context() as patch:
        patch.setattr(publication.shutil, "rmtree", fail_cleanup)
        publish(inputs, folder, overwrite)
    assert not (folder / publication.PENDING).exists()
    assert manifest(folder / "manifest.json")["region"] == "daejeon"
    assert (folder / inputs[0].name).read_bytes() == b"new"
    assert len(leftovers) == 1
    assert leftovers[0].parent == folder
    assert str(leftovers[0]) in caplog.text
    if overwrite:
        assert (leftovers[0] / "old" / inputs[0].name).read_bytes() == b"old"
    # 남은 백업은 새 게시의 복구 대상으로 쓰지 않는다.
    other = tmp_path / "2026.parquet"
    other.write_bytes(b"next")
    publish([other], folder, False)
    assert (folder / other.name).read_bytes() == b"next"
    assert (folder / inputs[0].name).read_bytes() == b"new"


def test_commit_rename_failure_restores_previous_group(tmp_path, inputs, monkeypatch):
    folder = tmp_path / "out"
    folder.mkdir()
    for source in inputs:
        (folder / source.name).write_bytes(b"old")
    rename = Path.rename

    def fail_commit(path, destination):
        if path == folder / publication.PENDING:
            assert (path / "changes.json").is_file()
            raise PermissionError("cannot commit")
        return rename(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_commit)
        with pytest.raises(PermissionError, match="cannot commit"):
            publish(inputs, folder, True)
    assert not (folder / publication.PENDING).exists()
    assert all((folder / p.name).read_bytes() == b"old" for p in inputs)
    publish(inputs, folder, True)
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
    changes = json.dumps({p.name: hashlib.sha256(b"old").hexdigest() for p in months})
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


@pytest.mark.parametrize("count", [1, 3])
def test_existing_output_does_not_write_to_parent(tmp_path, inputs, monkeypatch, count):
    folder = tmp_path / "out"
    folder.mkdir()
    for source in inputs:
        (folder / source.name).write_bytes(b"old")
    original_open, original_rename = Path.open, Path.rename
    original_temp = publication.TemporaryDirectory
    staging_parents = []

    def restricted_temp(*args, **kwargs):
        parent = Path(kwargs["dir"])
        assert parent == folder
        staging_parents.append(parent)
        return original_temp(*args, **kwargs)

    # Windows에서도 상위 폴더에 잠금 파일 생성과 백업 이동이 금지된 상황을 재현한다.
    def restricted_open(path, mode="r", *args, **kwargs):
        if path.parent == tmp_path and any(flag in mode for flag in "awx+"):
            raise PermissionError("parent is read-only")
        return original_open(path, mode, *args, **kwargs)

    def restricted_rename(path, dest):
        if dest.parent == tmp_path:
            raise PermissionError("parent is read-only")
        return original_rename(path, dest)

    monkeypatch.setattr(Path, "open", restricted_open)
    monkeypatch.setattr(Path, "rename", restricted_rename)
    monkeypatch.setattr(publication, "TemporaryDirectory", restricted_temp)
    publish(inputs[:count], folder, True)
    if count == 1:
        assert staging_parents == [folder]
    assert all((folder / p.name).read_bytes() == b"new" for p in inputs[:count])
    assert not (folder / publication.PENDING).exists()


def test_existing_output_serializes_different_writer_locks(
    tmp_path, inputs, monkeypatch
):
    folder = tmp_path / "out"
    folder.mkdir()
    copy = publication.shutil.copyfile

    def concurrent_publish(source, dest):
        if source == inputs[0]:
            with pytest.raises(FileExistsError):
                publish(inputs[1:2], folder, True, lock_name=".other.lock")
        return copy(source, dest)

    monkeypatch.setattr(publication.shutil, "copyfile", concurrent_publish)
    publish(inputs[:1], folder, False)
    assert not (folder / inputs[1].name).exists()
    publish(inputs[1:2], folder, False, lock_name=".other.lock")


def test_single_month_replaces_in_place_or_keeps_original(
    tmp_path, inputs, monkeypatch
):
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
    assert {p.name for p in folder.iterdir()} == {
        target.name,
        ".rental_10min.lock",
        publication.PUBLISH_LOCK,
    }


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_damaged_backup_blocks_entire_recovery(tmp_path, monkeypatch, capsys, damage):
    # 2월을 먼저 등록해 1월의 오류를 찾기 전에 2월을 되돌리지 않는지 확인한다.
    folder = tmp_path / "out"
    folder.mkdir()
    pending = folder / publication.PENDING
    jan, feb = "2024-01.parquet", "2024-02.parquet"
    files = []
    for name in (feb, jan):
        (folder / name).write_bytes(b"old-" + name.encode())
        source = tmp_path / name
        source.write_bytes(b"new-" + name.encode())
        files.append(source)

    def interrupt_commit(source, destination):
        assert source == pending
        backup = pending / "old" / jan
        if damage == "missing":
            backup.rename(tmp_path / "saved-jan")
        else:
            backup.write_bytes(b"corrupt")
        raise OSError("commit interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(publication, "commit_directory", interrupt_commit)
        with pytest.raises(OSError, match="commit interrupted"):
            publish(files, folder, True)

    def check_preserved():
        for source in files:
            assert (folder / source.name).read_bytes() == source.read_bytes()
        assert (pending / "changes.json").is_file()
        assert (pending / "old" / feb).read_bytes() == b"old-" + feb.encode()

    check_preserved()
    with pytest.raises(ValueError, match=jan):
        publish(files, folder, True)
    check_preserved()
    monkeypatch.setattr("sys.argv", recover_args(folder))
    with pytest.raises(SystemExit) as error:
        publication.main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert jan in captured.err and "복구 완료" not in captured.out
    check_preserved()

    # 올바른 백업을 되찾으면 같은 기록으로 전체를 복구할 수 있다.
    (pending / "old" / jan).write_bytes(b"old-" + jan.encode())
    assert recover_current(folder)
    assert not pending.exists()
    for name in (jan, feb):
        assert (folder / name).read_bytes() == b"old-" + name.encode()


@pytest.fixture
def legacy_between_months(tmp_path):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    (pending / "old").mkdir(parents=True)
    (pending / "ready").mkdir()
    jan, feb = "2024-01.parquet", "2024-02.parquet"
    (pending / "changes.json").write_text(json.dumps({jan: True, feb: True}))
    # 1월 교체 직후, 2월 원본을 백업으로 옮기기 전에 중단됐다.
    (pending / "old" / jan).write_bytes(b"old-jan")
    (folder / jan).write_bytes(b"new-jan")
    (folder / feb).write_bytes(b"old-feb")
    (pending / "ready" / feb).write_bytes(b"new-feb")
    return folder, pending, jan, feb


@pytest.mark.parametrize("retry", [False, True])
def test_legacy_recovery_between_months(legacy_between_months, monkeypatch, retry):
    folder, pending, jan, feb = legacy_between_months
    if retry:
        sources = [folder.parent / key for key in (jan, feb)]
        for source in sources:
            source.write_bytes(b"retry-" + source.name.encode())
        publish(sources, folder, True)
        for source in sources:
            assert (folder / source.name).read_bytes() == source.read_bytes()
    else:
        monkeypatch.setattr("sys.argv", recover_args(folder))
        publication.main()
        assert (folder / jan).read_bytes() == b"old-jan"
        assert (folder / feb).read_bytes() == b"old-feb"
    assert not pending.exists()


@pytest.mark.parametrize("damage", ["missing_target", "mismatched_digest"])
def test_staged_file_alone_cannot_prove_original(legacy_between_months, damage):
    folder, pending, jan, feb = legacy_between_months
    journal = pending / "changes.json"
    if damage == "missing_target":
        (folder / feb).unlink()
    else:
        digest = hashlib.sha256(b"other-feb").hexdigest()
        journal.write_text(json.dumps({jan: True, feb: digest}))
    before = journal.read_bytes()
    with pytest.raises(ValueError, match=feb):
        recover_current(folder)
    assert journal.read_bytes() == before
    assert (folder / jan).read_bytes() == b"new-jan"
    assert (pending / "old" / jan).read_bytes() == b"old-jan"
    assert (pending / "ready" / feb).read_bytes() == b"new-feb"


def test_legacy_journal_requires_backup_for_existing_file(tmp_path):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    (pending / "old").mkdir(parents=True)
    journal = pending / "changes.json"
    journal.write_text(json.dumps({"feb": True, "jan": True}))
    (pending / "old" / "feb").write_bytes(b"old-feb")
    (folder / "jan").write_bytes(b"new-jan")
    (folder / "feb").write_bytes(b"new-feb")
    with pytest.raises(ValueError, match="jan"):
        recover_current(folder)
    assert journal.is_file()
    assert (pending / "old" / "feb").read_bytes() == b"old-feb"
    assert (folder / "feb").read_bytes() == b"new-feb"
    assert (folder / "jan").read_bytes() == b"new-jan"


def test_interrupted_legacy_recovery_can_resume(tmp_path, monkeypatch):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    old = pending / "old"
    old.mkdir(parents=True)
    journal = pending / "changes.json"
    journal.write_text(json.dumps({"jan": True, "feb": True}))
    for month in ("jan", "feb"):
        (old / month).write_bytes(b"old")
        (folder / month).write_bytes(b"new")

    replace = Path.replace

    def interrupt_second_month(path, dest):
        if path == old / "feb":
            raise PermissionError("locked")
        return replace(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_second_month)
        with pytest.raises(PermissionError, match="locked"):
            recover_current(folder)

    assert not (old / "jan").exists()
    assert (folder / "jan").read_bytes() == b"old"
    assert recover_current(folder)
    assert (folder / "feb").read_bytes() == b"old"
    assert not pending.exists()


@pytest.mark.parametrize(
    "replacement", ["different_month", "identical_journal", "edited"]
)
def test_delayed_recovery_preserves_new_publication(
    tmp_path, monkeypatch, capsys, replacement
):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    first = "2024-01.parquet"
    (pending / "old").mkdir(parents=True)
    (folder / first).write_bytes(b"new")
    (pending / "old" / first).write_bytes(b"old")
    journal = pending / "changes.json"
    journal.write_text(json.dumps({first: True, "added": False}))
    monkeypatch.setattr("sys.argv", ["publication", "--inspect", str(folder)])
    publication.main()
    output = capsys.readouterr().out
    assert f"이전 판본 복원 · {first}" in output and "신규 파일 제거 · added" in output
    token = output.split("--expect ")[1].strip()
    assert (folder / first).read_bytes() == b"new"
    assert (pending / "old" / first).read_bytes() == b"old"

    # 같은 폴더에서 확인한 게시가 정리되고 다른 게시가 중단됐다.
    if replacement != "edited":
        pending.rename(tmp_path / "previous")
        (pending / "old").mkdir(parents=True)
    name = first if replacement == "identical_journal" else "2024-03.parquet"
    journal.write_text(json.dumps({name: True, "added": False}))
    (pending / "old" / name).write_bytes(b"original")
    (folder / name).write_bytes(b"replacement")
    (folder / "added").write_bytes(b"created")
    before = journal.read_bytes()
    monkeypatch.setattr(
        "sys.argv", ["publication", "--recover", str(folder), "--expect", token]
    )
    with pytest.raises(SystemExit) as exc:
        publication.main()
    assert exc.value.code == 2 and "복구 대상이 일치하지" in capsys.readouterr().err
    assert journal.read_bytes() == before
    assert (pending / "old" / name).read_bytes() == b"original"
    assert (folder / name).read_bytes() == b"replacement"
    assert (folder / "added").read_bytes() == b"created"


def test_recover_requires_confirmation_even_before_journal(
    tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    (pending / "ready").mkdir(parents=True)
    staged = pending / "ready" / "month"
    staged.write_bytes(b"new")
    monkeypatch.setattr("sys.argv", ["publication", "--recover", str(folder)])
    with pytest.raises(SystemExit):
        publication.main()
    assert "--expect" in capsys.readouterr().err and staged.is_file()
    expected = recovery_token(folder)
    assert publication.recover_publication(folder, expected=expected)
    assert not pending.exists()
    assert publication.inspect_publication(folder) is None
    assert not publication.recover_publication(folder, expected=expected)


def test_recover_without_sources_then_publish_one_month(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    (pending / "old").mkdir(parents=True)
    first, second = "2024-01.parquet", "2024-02.parquet"
    (pending / "changes.json").write_text(json.dumps({first: True, second: False}))
    (pending / "old" / first).write_bytes(b"original")
    (folder / first).write_bytes(b"partial")
    (folder / second).write_bytes(b"partial")
    monkeypatch.setattr("sys.argv", ["publication", "--inspect", str(folder)])
    publication.main()
    token = capsys.readouterr().out.split("--expect ")[1].strip()
    with output_lock(folder / publication.PUBLISH_LOCK), pytest.raises(FileExistsError):
        publication.recover_publication(folder, expected=token)
    monkeypatch.setattr(
        "sys.argv", ["publication", "--recover", str(folder), "--expect", token]
    )
    publication.main()
    assert "복구 완료" in capsys.readouterr().out
    assert not pending.exists()
    assert (folder / first).read_bytes() == b"original"
    assert not (folder / second).exists()
    assert not recover_current(folder)
    source = tmp_path / second
    source.write_bytes(b"second")
    publish([source], folder, False)
    assert (folder / first).read_bytes() == b"original"
    assert (folder / second).read_bytes() == b"second"


@pytest.mark.parametrize(
    "bad",
    [
        "../outside",
        "/absolute",
        ".publish.lock",
        "part/.publication-pending/f",
        "a/../b",
        "C:drive",
        "a\\b",
        "missing.parquet",
    ],
)
def test_recovery_validates_all_paths_before_changing_anything(tmp_path, bad):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    (pending / "old").mkdir(parents=True)
    backup = pending / "old" / "first"
    backup.write_bytes(b"original")
    target = folder / "first"
    target.write_bytes(b"partial")
    (tmp_path / "outside").write_bytes(b"outside")
    journal = pending / "changes.json"
    journal.write_text(json.dumps({"first": True, bad: True}))
    with pytest.raises(ValueError):
        recover_current(folder)
    assert journal.exists() and backup.read_bytes() == b"original"
    assert target.read_bytes() == b"partial"
    assert (tmp_path / "outside").read_bytes() == b"outside"


@pytest.mark.parametrize(
    "journal",
    [
        None,
        '{"first":false}',
        '{"first":true,"first":false}',
        '{"first":1}',
        '{"first":"invalid"}',
    ],
)
def test_invalid_journal_preserves_backup(tmp_path, journal):
    folder = tmp_path / "out"
    pending = folder / publication.PENDING
    (pending / "old").mkdir(parents=True)
    backup = pending / "old" / "first"
    backup.write_bytes(b"original")
    if journal is not None:
        (pending / "changes.json").write_text(journal)
    with pytest.raises(ValueError):
        recover_current(folder)
    assert backup.read_bytes() == b"original"


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("commit_fails", [False, True])
def test_staging_cleanup_error_does_not_change_publication_result(
    tmp_path, inputs, monkeypatch, caplog, existing, commit_fails
):
    folder = tmp_path / "out"
    target = folder / inputs[0].name
    if existing:
        folder.mkdir()
        target.write_bytes(b"old")
    staging_dirs = []

    def fail_cleanup(staging):
        staging_dirs.append(staging.name)
        raise PermissionError("cleanup denied")

    def fail_commit(*args):
        raise OSError("commit failed")

    with monkeypatch.context() as patch:
        patch.setattr(publication.TemporaryDirectory, "cleanup", fail_cleanup)
        if commit_fails:
            patch.setattr(Path, "replace" if existing else "rename", fail_commit)
            with pytest.raises(OSError, match="commit failed"):
                publish(inputs[:1], folder, True)
            if existing:
                assert target.read_bytes() == b"old"
            else:
                assert not folder.exists()
        else:
            publish(inputs[:1], folder, True)
            assert target.read_bytes() == b"new"
    assert len(staging_dirs) == 1
    assert staging_dirs[0] in caplog.text and "cleanup denied" in caplog.text


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("persistent", [False, True])
def test_directory_commit_retries_only_transient_windows_errors(
    tmp_path, inputs, monkeypatch, existing, persistent
):
    folder = tmp_path / "out"
    if existing:
        folder.mkdir()
        for source in inputs:
            (folder / source.name).write_bytes(b"old")
    rename = Path.rename
    attempts = []

    def blocked(path, dest):
        attempts.append(path)
        if persistent or len(attempts) == 1:
            error = PermissionError("directory busy")
            error.winerror = 5 if existing else 32
            raise error
        return rename(path, dest)

    monkeypatch.setattr(Path, "rename", blocked)
    if persistent:
        with pytest.raises(PermissionError, match="directory busy"):
            publish(inputs, folder, True)
        assert len(attempts) == 4
        if existing:
            assert all((folder / p.name).read_bytes() == b"old" for p in inputs)
        else:
            assert not folder.exists()
    else:
        publish(inputs, folder, True)
        assert 2 <= len(attempts) <= 4
        assert all((folder / p.name).read_bytes() == b"new" for p in inputs)
    assert not (folder / publication.PENDING).exists()
