"""대기열 등록 건의 정지 요청을 workflow.json과 별도로 보존한다."""

import sqlite3
from contextlib import closing
from pathlib import Path

from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    artifact_path,
    regional_output,
    training_region,
)


def queue_database(root: Path, region: str) -> Path:
    base = root.parent.parent if training_region(region) == DAEJEON else root
    if regional_output(base, region) != root:
        raise ValueError("워크플로우 경로와 실행 지역이 다릅니다.")
    return artifact_path(base, "queue.sqlite3")


def record_stop(root: Path, data: dict, expected_id: int | None) -> bool:
    """상태 잠금 안에서 실행 차수와 등록 번호를 확인하고 JSON보다 먼저 커밋한다."""
    entry_id = data.get("queue_entry_id")
    if "queue_entry_id" in data and entry_id is None:
        return expected_id is None  # 대기열을 거치지 않은 단독 실행
    if entry_id is not None and expected_id not in (None, entry_id):
        return False

    region = data["request"].get("region", SEOUL)
    database = queue_database(root, region)
    required_id = entry_id if entry_id is not None else expected_id
    # 등록 번호를 기록하기 전의 단독 실행은 대기열 파일이 없을 수 있다.
    if required_id is None and not database.exists():
        return True
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id, queued_attempt FROM queue "
                "WHERE workflow_id=? AND region=? AND status='running'",
                (data["id"], region),
            ).fetchone()
            if row is None:
                return required_id is None
            if row[1] + 1 != data["attempt"] or required_id not in (None, row[0]):
                return False
            db.execute("INSERT OR IGNORE INTO stop_requests VALUES (?)", (row[0],))
    except sqlite3.Error as exc:
        raise RuntimeError("대기열에 정지 요청을 저장할 수 없습니다.") from exc
    return True


def stop_pending(root: Path, data: dict) -> bool:
    """DB 확정 직후 정지 요청자가 종료돼도 실행·게시 경계에서 정지를 감지한다."""
    if data["status"] == "stopping":
        return True
    entry_id = data.get("queue_entry_id")
    if data["status"] != "running" or entry_id is None:
        return False
    database = queue_database(root, data["request"].get("region", SEOUL))
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute(
                "SELECT 1 FROM stop_requests WHERE id=?", (entry_id,)
            ).fetchone() is not None
    except sqlite3.Error as exc:
        raise RuntimeError("대기열의 정지 요청을 확인할 수 없습니다.") from exc
