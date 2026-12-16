"""경량 웹 서버용 읽기. 등록된 작업의 체크섬과 압축 해제 한도를 확인한다."""

import gzip
import json
from hashlib import sha256
from io import BytesIO

from .auth import DriveError
from .client import FOLDER
from .platform_catalog import entries, lookup
from .training_requests import open_store


def read_replay(request, result):
    hashes = result.get("parts")
    if (
        not isinstance(hashes, list)
        or not 1 <= len(hashes) <= 17
        or request.operation.action != "replay"
    ):
        raise ValueError("재생 파일 목록 오류")
    with open_store() as store:
        folder = lookup(store, ("simulation", "replays", request.job_id))
        if not folder:
            return None
        items = entries(store, folder)
        # 동기화가 덜 끝난 동안에는 앞 조각의 본문도 다시 내려받지 않는다.
        names = [f"{i}.gz.part" for i in range(len(hashes))]
        if any(name not in items for name in names):
            return None
        if any(items[name]["mimeType"] == FOLDER for name in names):
            raise DriveError("재생 파일 조각이 폴더로 등록되어 있습니다.")
        compressed = BytesIO()
        for name, digest in zip(names, hashes, strict=True):
            data = store._get(items[name]["id"], alt="media")
            if sha256(data).hexdigest() != digest:
                raise DriveError("재생 파일 무결성 검사 실패")
            compressed.write(data)
        compressed.seek(0)
        limit = 24 * 1024 * 1024
        with gzip.GzipFile(fileobj=compressed) as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("하루 재생 용량 제한 초과")
        return json.loads(raw)
