"""Preview or move nationwide bike API files into regional Drive folders."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from uuid import uuid4

from ai_backend.features.data_versions import checksum
from ai_backend.features.regions import (
    NATIONWIDE,
    NATIONWIDE_SNAPSHOT,
    REGION_ID,
    nationwide_destination,
)
from ai_backend.preprocessing.output_lock import output_lock

MANIFEST = Path("metadata/collection_manifest.csv")
JOURNAL = Path("metadata/.region-migration.json")


def inside(root: Path, relative: str | Path) -> Path:
    path = root / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f"Drive 폴더 밖의 경로입니다. {path}")
    return path


def make_plan(root: Path, region: str | None) -> list[dict]:
    base = inside(root, NATIONWIDE)
    roots = list((base / "daily_usage").glob("*"))
    roots.extend(
        folder
        for day in (base / "station").glob("*")
        if NATIONWIDE_SNAPSHOT.fullmatch(day.name)
        for folder in day.glob("*")
    )
    moves = []
    for source_root in sorted(roots):
        name = source_root.name
        if (
            not source_root.is_dir()
            or not REGION_ID.fullmatch(name)
            or (region and name != region)
        ):
            continue
        source_dir = source_root.relative_to(root)
        inside(root, source_dir)
        target_root = nationwide_destination(PurePosixPath(source_dir.as_posix()), name)
        if target_root is None:
            continue
        for path in sorted(source_root.rglob("*")):
            relative = path.relative_to(source_root)
            if (
                any(part.startswith(".") for part in relative.parts)
                or not path.is_file()
            ):
                continue
            source = path.relative_to(root)
            destination = target_root / relative
            inside(root, source)
            inside(root, destination)
            moves.append(
                {
                    "region": name,
                    "source": source.as_posix(),
                    "destination": destination.as_posix(),
                    "source_dir": source_dir.as_posix(),
                    "destination_dir": target_root.as_posix(),
                }
            )
    return moves


def write_atomic(path: Path, content: bytes) -> None:
    with NamedTemporaryFile(
        dir=path.parent, prefix=".migration-", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def updated_manifest(original: bytes, moves: list[dict]) -> tuple[bytes, int]:
    reader = csv.DictReader(io.StringIO(original.decode("utf-8-sig"), newline=""))
    if not reader.fieldnames or "path" not in reader.fieldnames:
        raise ValueError("수집 목록에서 path 열을 찾을 수 없습니다.")
    paths = {item["source"]: item["destination"] for item in moves}
    for item in moves:
        old, new = Path(item["source"]), Path(item["destination"])
        while old.as_posix() != item["source_dir"]:
            old, new = old.parent, new.parent
            paths[old.as_posix()] = new.as_posix()
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, reader.fieldnames)
    writer.writeheader()
    changed = 0
    for row in reader:
        value = row["path"]
        key = (value or "").replace("\\", "/").removeprefix("./").rstrip("/")
        if key in paths:
            row["path"] = paths[key]
            changed += 1
        writer.writerow(row)
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
    return (output.getvalue().encode(encoding) if changed else original), changed


def check_files(root: Path, moves: list[dict], *, resume: bool) -> None:
    for item in moves:
        source, target = (inside(root, item[key]) for key in ("source", "destination"))
        if source.is_symlink() or target.is_symlink():
            raise ValueError(f"심볼릭 링크를 확인하세요. {source} → {target}")
        if target.exists():
            if not resume or source.exists():
                raise FileExistsError(f"대상 경로가 이미 있습니다. {target}")
            if not target.is_file() or checksum(target) != item["sha256"]:
                raise ValueError(f"이동된 파일의 체크섬이 기록과 다릅니다. {target}")
        elif not source.is_file():
            raise FileNotFoundError(source)
        elif resume and checksum(source) != item["sha256"]:
            raise ValueError(f"원본 파일이 이동 계획 작성 이후 변경됐습니다. {source}")


def migrate(root: Path, region: str | None, *, apply: bool = False) -> tuple[int, int]:
    root = root.resolve(strict=True)
    if not root.is_dir() or (region and not REGION_ID.fullmatch(region)):
        raise ValueError("Drive 경로와 지역 ID를 확인하세요.")
    manifest, journal = (inside(root, path) for path in (MANIFEST, JOURNAL))
    if not apply:
        if journal.is_file():
            pending = json.loads(journal.read_text(encoding="utf-8"))
            raise ValueError(
                f"진행 중인 이동이 있습니다. {pending['selection']} 옵션으로 --apply를 다시 실행하세요."
            )
        moves = make_plan(root, region)
        check_files(root, moves, resume=False)
        _, changed = updated_manifest(manifest.read_bytes(), moves)
        for name, count in sorted(Counter(move["region"] for move in moves).items()):
            example = next(move for move in moves if move["region"] == name)
            print(
                f"{name}: {count:,}개 · {example['source']} → {example['destination']}"
            )
        return len(moves), changed

    selection = f"--region {region}" if region else "--all"
    with output_lock(inside(root, Path("metadata/.region-migration.lock"))):
        if journal.is_file():
            pending = json.loads(journal.read_text(encoding="utf-8"))
            if pending["selection"] != selection:
                raise ValueError(
                    f"진행 중인 이동을 먼저 이어가세요. {pending['selection']} --apply"
                )
            moves = pending["moves"]
            backup = inside(root, pending["backup"])
        else:
            original = manifest.read_bytes()
            moves = make_plan(root, region)
            check_files(root, moves, resume=False)
            updated_manifest(original, moves)
            if not moves:
                return 0, 0
            for item in moves:
                item["sha256"] = checksum(inside(root, item["source"]))
            backup = inside(
                root,
                Path("metadata")
                / f"collection_manifest.before-regions-{uuid4().hex[:10]}.csv",
            )
            write_atomic(backup, original)
            pending = {
                "selection": selection,
                "backup": backup.relative_to(root).as_posix(),
                "moves": moves,
            }
            write_atomic(journal, json.dumps(pending, indent=2).encode("utf-8"))

        original = backup.read_bytes()
        updated, changed = updated_manifest(original, moves)
        if manifest.read_bytes() not in (original, updated):
            raise ValueError("이동 계획 작성 이후 수집 목록이 변경됐습니다.")
        check_files(root, moves, resume=True)
        for index, item in enumerate(moves, 1):
            source, target = (
                inside(root, item[key]) for key in ("source", "destination")
            )
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise FileExistsError(target)
                source.rename(target)
            if not target.is_file() or source.exists():
                raise OSError(f"이동 결과를 확인할 수 없습니다. {target}")
            if index % 100 == 0 or index == len(moves):
                print(f"지역별 이동 확인 · {index:,}/{len(moves):,}", flush=True)
        current = manifest.read_bytes()
        if current == original:
            if updated != original:
                write_atomic(manifest, updated)
        elif current != updated:
            raise ValueError(
                "이동 도중 수집 목록이 변경됐습니다. 목록을 확인한 뒤 다시 실행하세요."
            )
        journal.unlink()
        print(f"수집 목록 백업 · {backup.relative_to(root)}")
        return len(moves), changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--region", help="지역 ID (예: daejeon)")
    selection.add_argument("--all", action="store_true", help="전국 API의 모든 지역")
    parser.add_argument(
        "--apply", action="store_true", help="파일과 수집 목록을 실제 변경"
    )
    args = parser.parse_args()
    try:
        files, rows = migrate(args.drive_root, args.region, apply=args.apply)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"오류 · {exc}\n")
    print(
        f"{'이동 완료' if args.apply else '미리보기'} · 파일 {files:,}개 · 수집 목록 {rows:,}행"
    )


if __name__ == "__main__":
    main()
