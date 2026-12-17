"""같은 정제 실행에서 나온 파일을 모두 준비한 뒤 함께 게시합니다."""

import json
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ai_backend.preprocessing.output_lock import output_lock

PENDING = ".publication-pending"
PUBLISH_LOCK = ".publish.lock"
LOG = logging.getLogger(__name__)


def _restore(folder: Path, pending: Path, keys: set[str]) -> None:
    """실패한 교체를 되돌립니다. 복구도 중단되면 다음 실행에서 다시 시도합니다."""
    if pending.is_symlink() or pending.is_junction():
        raise ValueError(f"게시 임시 폴더가 다른 경로를 가리킵니다: {pending}")
    journal = pending / "changes.json"
    if any(
        p.name not in {"ready", "old", "changes.tmp", "changes.json"}
        for p in pending.iterdir()
    ):
        raise ValueError(f"게시 임시 폴더에 알 수 없는 파일이 있습니다: {pending}")
    if journal.is_file():
        changes = json.loads(journal.read_text(encoding="utf8"))
        if (
            not isinstance(changes, dict)
            or changes.keys() != keys
            or not all(isinstance(v, bool) for v in changes.values())
        ):
            raise ValueError("중단된 이전 게시와 같은 파일 목록으로 재시도하세요.")
        for name, existed in changes.items():
            if (
                existed
                and not (pending / "old" / name).is_file()
                and not (folder / name).is_file()
            ):
                raise ValueError(f"복구할 원본 또는 백업이 없습니다: {name}")
        for name, existed in changes.items():
            target = folder / name
            backup = pending / "old" / name
            if not target.resolve().is_relative_to(
                folder.resolve()
            ) or not backup.resolve().is_relative_to(pending.resolve()):
                raise ValueError(f"잘못된 복구 경로: {name}")
            if not existed and not (pending / "ready" / name).exists():
                target.unlink(missing_ok=True)
            elif backup.is_file():
                backup.replace(target)
        journal.unlink()
    shutil.rmtree(pending)


def recover_group(folder: Path, keys: set[str], lock_name: str) -> bool:
    """입력 파일을 다시 생성하지 않고 지정한 결과 묶음의 중단된 교체만 취소한다."""
    folder = folder.absolute()
    if not folder.is_dir():
        raise FileNotFoundError(f"복구할 결과 폴더가 없습니다: {folder}")
    if not keys or any(
        Path(k).name != k or k in {"", "..", PENDING, PUBLISH_LOCK, lock_name}
        for k in keys
    ):
        raise ValueError("복구할 파일 이름을 확인하세요.")
    with output_lock(folder / PUBLISH_LOCK), output_lock(folder / lock_name):
        pending = folder / PENDING
        if not pending.exists():
            return False
        _restore(folder, pending, keys)
        return True


def publish_group(
    files: dict[Path, Path], folder: Path, overwrite: bool, lock_name: str
) -> None:
    """키는 결과 폴더 기준 상대 경로입니다. 기존 폴더의 다른 월과 파일은 보존합니다."""
    folder = folder.absolute()
    if not files or any(
        key.is_absolute()
        or not key.name
        or any(part in {"..", PENDING, PUBLISH_LOCK, lock_name} for part in key.parts)
        for key in files
    ):
        raise ValueError("게시할 파일 경로를 확인하세요.")
    if not folder.exists():
        # 최초 생성만 상위 폴더에서 잠근다. 잠금 획득 전에 다른 게시가 끝났을 수 있다.
        folder.parent.mkdir(parents=True, exist_ok=True)
        with output_lock(folder.parent / f".{folder.name}.publish.lock"):
            if not folder.exists():
                with TemporaryDirectory(dir=folder.parent, prefix=".publish-") as tmp:
                    ready = Path(tmp) / "ready"
                    _stage(files, ready)
                    ready.rename(folder)
                return

    # 기존 출력은 상위 폴더 권한에 의존하지 않고, 정제기 이름이 달라도 직렬화한다.
    # 이전 정제기와도 잠금을 공유합니다. 잠금 파일은 실행 종료 후에도 남습니다.
    with output_lock(folder / PUBLISH_LOCK), output_lock(folder / lock_name):
        pending = folder / PENDING
        keys = {key.as_posix() for key in files}
        if pending.exists():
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
            existing[key.as_posix()] = target.exists()

        # 한 달도 같은 잠금과 복구 검사를 거친 뒤 기존 파일을 한 번에 교체합니다.
        if len(files) == 1:
            key = next(iter(files))
            target = folder / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent, prefix=".publish-") as tmp:
                ready = Path(tmp) / "ready"
                shutil.copyfile(files[key], ready)
                ready.replace(target)
            return

        # 다중 파일 교체는 manifest를 마지막에 수행하고 완료 전까지 읽기를 막습니다.
        pending.mkdir()
        try:
            ready = pending / "ready"
            _stage(files, ready)
            journal = pending / "changes.json"
            temp = pending / "changes.tmp"
            temp.write_text(json.dumps(existing), encoding="utf8")
            temp.replace(journal)
            for key in sorted(files, key=lambda k: k.name == "manifest.json"):
                target = folder / key
                target.parent.mkdir(parents=True, exist_ok=True)
                if existing[key.as_posix()]:
                    backup = pending / "old" / key
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    target.replace(backup)
                (ready / key).replace(target)
            # 복구 기록과 백업을 함께 옮기는 순간부터 새 결과를 읽을 수 있다.
            # 이동에 실패하면 저널이 그대로 남아 이전 판본으로 복구할 수 있다.
            cleanup = folder / f".publish-cleanup-{uuid4().hex}"
            pending.rename(cleanup)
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
