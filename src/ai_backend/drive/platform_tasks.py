"""Worker 전용. 허용한 작업만 실행하고 로컬 경로는 요청으로 받지 않는다."""

from pathlib import PurePosixPath

from ai_backend.features.drive_catalog import safe_pattern
from ai_backend.training.worker_model import inside

from .job_schema import Preview


def source_path(root, relative, region):
    safe_pattern(relative, region)
    if (
        any(c in relative for c in "*?[]{}")
        or PurePosixPath(relative).as_posix() != relative
    ):
        raise ValueError("잘못된 파일 선택")
    path = inside(root, root / relative)
    if not path.is_file():
        raise ValueError("동기화된 파일이 없습니다.")
    return path


def execute(worker, notify):
    request = worker.active.request
    task = request.operation
    if isinstance(task, Preview):
        from ai_backend.features.dataset_catalog import preview_row

        path = source_path(worker.drive, task.file, task.region)
        notify(30, "표 구조 확인 중")
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            schema = pq.read_schema(path)
            if (schema.metadata or {}).get(b"local_only", b"").lower() in (
                b"true",
                b"1",
            ):
                raise ValueError("로컬 전용 자료")
        from ai_backend.features.sharing_policy import restricted

        _, row = preview_row(path)
        if any(restricted(str(k)) for k in row):
            raise ValueError("로컬 전용 열")
        return {"row": {str(k)[:100]: str(v)[:120] for k, v in list(row.items())[:50]}}
    raise ValueError("Worker에서 지원하지 않는 작업입니다.")
