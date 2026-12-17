"""같은 정제 실행에서 나온 파일을 모두 준비한 뒤 함께 게시합니다."""

import argparse
import hashlib
import json
import logging
import re
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ai_backend.preprocessing.output_lock import output_lock

PENDING = ".publication-pending"
PUBLISH_LOCK = ".publish.lock"
LOG = logging.getLogger(__name__)


def _valid_key(key: Path) -> bool:
    return (
        bool(key.name)
        and not key.anchor
        and all(
            not part.startswith(".")
            and not part.endswith((" ", "."))
            and "\\" not in part
            and ":" not in part
            for part in key.parts
        )
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_journal(pending: Path, changes: dict[Path, str | bool]) -> None:
    entries = {key.as_posix(): value for key, value in changes.items()}
    temp = pending / "changes.tmp"
    temp.write_text(json.dumps(entries), encoding="utf8")
    temp.replace(pending / "changes.json")


def _journal_entries(pairs):
    # 새 파일은 False, 기존 파일은 교체 전 SHA-256이다. 구버전은 True만 기록했다.
    changes = {}
    for name, previous in pairs:
        key = Path(name)
        if (
            not _valid_key(key)
            or key.as_posix() != name
            or key in changes
            or not (
                isinstance(previous, bool)
                or isinstance(previous, str)
                and re.fullmatch("[0-9a-f]{64}", previous)
            )
        ):
            raise ValueError(f"잘못된 복구 기록: {name}")
        changes[key] = previous
    return changes


def _validate_file(root: Path, key: Path) -> bool:
    path = root
    for part in key.parts:
        path /= part
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"다른 위치를 가리키는 복구 경로: {path}")
    if not path.exists():
        return False
    if not path.is_file():
        raise ValueError(f"복구할 파일 경로를 확인하세요: {path}")
    return True


@dataclass(frozen=True)
class RecoveryPlan:
    token: str
    changes: dict[Path, str | bool]


def _read_plan(pending: Path) -> RecoveryPlan:
    """게시 잠금 안에서 읽은 한 판본으로 대상 목록과 확인값을 함께 만든다."""
    if pending.is_symlink() or pending.is_junction() or not pending.is_dir():
        raise ValueError(f"게시 임시 폴더를 확인하세요: {pending}")
    for entry in pending.iterdir():
        if (
            entry.name not in {"ready", "old", "changes.tmp", "changes.json"}
            or entry.is_symlink()
            or entry.is_junction()
            or entry.is_dir() != (entry.name in {"ready", "old"})
        ):
            raise ValueError(f"잘못된 게시 임시 경로: {entry}")

    journal = pending / "changes.json"
    if not journal.is_file():
        # 저널 생성 전에는 아직 파일을 교체하지 않았다. 백업이 있다면 보존한다.
        if any(
            not p.is_dir() or p.is_symlink() or p.is_junction()
            for p in (pending / "old").rglob("*")
        ):
            raise ValueError(f"백업의 복구 기록이 없습니다: {journal}")
        raw = b""
        changes = {}
    else:
        raw = journal.read_bytes()
        changes = json.loads(raw, object_pairs_hook=_journal_entries)
        if not isinstance(changes, dict) or not changes:
            raise ValueError(f"잘못된 복구 기록: {journal}")

    # 같은 월과 원본으로 다른 게시를 시작하면 저널 내용까지 같을 수 있다.
    # 출력 위치, 임시 폴더와 저널의 파일 식별 정보도 묶어 이전 명령의 재사용을 막는다.
    paths = (pending, journal) if raw else (pending,)
    identity = [
        (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns)
        for stat in (path.stat() for path in paths)
    ]
    digest = hashlib.sha256(json.dumps([str(pending.resolve()), identity]).encode())
    digest.update(raw)
    return RecoveryPlan(digest.hexdigest(), changes)


def _restore(folder: Path, pending: Path, keys: set[Path]) -> None:
    plan = _read_plan(pending)
    if plan.changes and plan.changes.keys() != keys:
        raise ValueError("중단된 이전 게시와 같은 파일 목록으로 재시도하세요.")
    _apply_plan(folder, pending, plan)


def _apply_plan(folder: Path, pending: Path, plan: RecoveryPlan) -> None:
    """확인한 저널을 다시 읽지 않고 모든 백업을 검증한 다음 복원한다."""
    changes = plan.changes
    if not changes:
        shutil.rmtree(pending)
        return
    journal = pending / "changes.json"
    old = pending / "old"
    for path in old.rglob("*"):
        if (
            path.is_symlink()
            or path.is_junction()
            or (not path.is_dir() and not changes.get(path.relative_to(old)))
        ):
            raise ValueError(f"복구 기록과 다른 백업: {path}")

    # 모든 경로와 이전 판본을 먼저 검증한다. 한 파일이라도 불명확하면 아무것도 옮기지 않는다.
    restore = []
    remove = []
    legacy = {}
    for key, previous in changes.items():
        target = _validate_file(folder, key)
        backup = _validate_file(old, key)
        staged = _validate_file(pending / "ready", key)
        if previous is False:
            if staged and target:
                raise ValueError(f"게시 도중 새 파일이 생겼습니다: {key}")
            if target:
                remove.append(key)
            continue

        if backup:
            digest = _sha256(old / key)
            if previous is True:
                legacy[key] = digest
            elif digest != previous:
                raise ValueError(f"교체 전 파일과 백업의 SHA-256이 다릅니다: {key}")
            restore.append(key)
        elif previous is True and target and staged:
            # 구버전은 원본을 먼저 백업한 뒤 ready 파일을 이동하므로 둘 다 있으면 교체 전이다.
            legacy[key] = _sha256(folder / key)
        elif previous is True or not target or _sha256(folder / key) != previous:
            raise ValueError(f"백업이 없고 교체 전 파일을 확인할 수 없습니다: {key}")

    # 구버전의 백업과 미교체 원본도 첫 이동 전에 체크섬을 남겨 복구 도중 중단돼도 재시도할 수 있게 한다.
    if legacy:
        _write_journal(pending, changes | legacy)
    for key in restore:
        (old / key).replace(folder / key)
    for key in remove:
        (folder / key).unlink(missing_ok=True)
    journal.unlink()
    shutil.rmtree(pending)


@contextmanager
def _locked_plan(folder: Path):
    """확인값을 대조한 뒤 복구가 끝날 때까지 게시와 같은 잠금을 유지한다."""
    if not folder.is_dir():
        raise ValueError(f"기존 출력 폴더를 지정하세요: {folder}")
    with output_lock(folder / PUBLISH_LOCK):
        pending = folder / PENDING
        if not pending.exists() and not pending.is_symlink():
            yield None
        else:
            yield _read_plan(pending)


def inspect_publication(folder: Path) -> RecoveryPlan | None:
    """출력과 백업을 변경하지 않고 현재 복구 대상을 조회한다."""
    with _locked_plan(folder.absolute()) as plan:
        return plan


def recover_publication(folder: Path, *, expected: str) -> bool:
    """운영자가 확인한 미완료 게시만 취소한다."""
    folder = folder.absolute()
    with _locked_plan(folder) as plan:
        if plan is None:
            return False
        if plan.token != expected:
            raise ValueError(
                "복구 대상이 일치하지 않습니다. --inspect로 다시 확인하세요."
            )
        _apply_plan(folder, folder / PENDING, plan)
        return True


@contextmanager
def _staging_directory(parent: Path):
    """이름 변경이 끝나면 게시가 확정된다. 정리 오류가 게시 결과를 바꾸지 않게 한다."""
    staging = TemporaryDirectory(dir=parent, prefix=".publish-")
    try:
        yield Path(staging.name) / "ready"
    finally:
        try:
            staging.cleanup()
        except OSError as exc:
            LOG.warning("게시 임시 폴더 정리 실패: %s (%s)", staging.name, exc)


def commit_directory(source: Path, destination: Path) -> None:
    """Windows에서 폴더 핸들이 일시적으로 남아 있는 경우에만 짧게 재시도한다."""
    for delay in (0.05, 0.1, 0.2, None):
        try:
            source.rename(destination)
            return
        except PermissionError as exc:
            if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)


def publish_group(
    files: dict[Path, Path], folder: Path, overwrite: bool, lock_name: str
) -> None:
    """키는 결과 폴더 기준 상대 경로입니다. 기존 폴더의 다른 월과 파일은 보존합니다."""
    folder = folder.absolute()
    if not files or any(not _valid_key(key) or lock_name in key.parts for key in files):
        raise ValueError("게시할 파일 경로를 확인하세요.")
    if not folder.exists():
        # 최초 생성만 상위 폴더에서 잠근다. 잠금 획득 전에 다른 게시가 끝났을 수 있다.
        folder.parent.mkdir(parents=True, exist_ok=True)
        with output_lock(folder.parent / f".{folder.name}.publish.lock"):
            if not folder.exists():
                with _staging_directory(folder.parent) as ready:
                    _stage(files, ready)
                    commit_directory(ready, folder)
                return

    # 기존 출력은 상위 폴더 권한에 의존하지 않고, 정제기 이름이 달라도 직렬화한다.
    # 이전 정제기와도 잠금을 공유합니다. 잠금 파일은 실행 종료 후에도 남습니다.
    with output_lock(folder / PUBLISH_LOCK), output_lock(folder / lock_name):
        pending = folder / PENDING
        keys = set(files)
        if pending.exists() or pending.is_symlink():
            _restore(folder, pending, keys)
        existing = {}
        for key in files:
            target = folder / key
            if (
                not target.resolve().is_relative_to(folder.resolve())
                or target.is_symlink()
            ):
                raise ValueError(f"잘못된 게시 경로: {key}")
            if target.exists() and (not overwrite or not target.is_file()):
                raise FileExistsError(
                    f"이미 저장된 결과: {target}. 교체하려면 --overwrite"
                )
            existing[key] = target.exists()

        # 한 달도 같은 잠금과 복구 검사를 거친 뒤 기존 파일을 한 번에 교체합니다.
        if len(files) == 1:
            key = next(iter(files))
            target = folder / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with _staging_directory(target.parent) as ready:
                shutil.copyfile(files[key], ready)
                ready.replace(target)
            return

        # 다중 파일 교체는 manifest를 마지막에 수행하고 완료 전까지 읽기를 막습니다.
        pending.mkdir()
        try:
            ready = pending / "ready"
            _stage(files, ready)
            # 첫 교체 전에 게시 잠금 안에서 모든 기존 파일의 판본을 기록한다.
            _write_journal(
                pending,
                {
                    key: _sha256(folder / key) if existing[key] else False
                    for key in files
                },
            )
            for key in sorted(files, key=lambda k: k.name == "manifest.json"):
                target = folder / key
                target.parent.mkdir(parents=True, exist_ok=True)
                if existing[key]:
                    backup = pending / "old" / key
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    target.replace(backup)
                (ready / key).replace(target)
            # 복구 기록과 백업을 함께 옮기는 순간부터 새 결과를 읽을 수 있다.
            # 이동에 실패하면 저널이 그대로 남아 이전 판본으로 복구할 수 있다.
            cleanup = folder / f".publish-cleanup-{uuid4().hex}"
            commit_directory(pending, cleanup)
        except BaseException:
            # 호출자에게는 게시 오류를 전달하고 복구 실패는 별도로 기록한다.
            try:
                if pending.exists():
                    _restore(folder, pending, keys)
            except Exception:
                LOG.exception(
                    "게시 중단 후 복구 실패. 재시도 전 복구 기록을 확인하세요: %s",
                    pending / "changes.json",
                )
            raise
        try:
            shutil.rmtree(cleanup)
        except OSError as exc:
            LOG.warning("게시 완료 후 백업 정리 실패: %s (%s)", cleanup, exc)


def _stage(files: dict[Path, Path], ready: Path) -> None:
    for key, source in files.items():
        target = ready / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser(description="중단된 정제 결과 게시를 되돌립니다.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--inspect", type=Path, metavar="OUTPUT_DIR", help="복구 대상과 확인값 조회"
    )
    action.add_argument(
        "--recover", type=Path, metavar="OUTPUT_DIR", help="확인한 미완료 게시 복구"
    )
    parser.add_argument("--expect", metavar="SHA256", help="--inspect에서 확인한 값")
    args = parser.parse_args()
    if args.inspect and args.expect is not None:
        parser.error("--expect는 --recover와 함께 사용하세요.")
    if args.recover and not args.expect:
        parser.error(
            "--inspect로 대상을 확인한 뒤 --recover에 --expect 값을 지정하세요."
        )
    try:
        if args.inspect:
            plan = inspect_publication(args.inspect)
            if plan is None:
                print("복구할 게시 기록이 없습니다.")
                return
            print(f"출력 폴더 · {args.inspect.resolve()}")
            if not plan.changes:
                print("게시 기록 없음 · 남은 임시 폴더만 정리합니다.")
            for key, previous in plan.changes.items():
                action_name = (
                    "신규 파일 제거" if previous is False else "이전 판본 복원"
                )
                print(f"{action_name} · {key.as_posix()}")
            print(f"--expect {plan.token}")
            return
        recovered = recover_publication(args.recover, expected=args.expect)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("이전 결과 복구 완료" if recovered else "복구할 게시 기록이 없습니다.")


if __name__ == "__main__":
    main()
