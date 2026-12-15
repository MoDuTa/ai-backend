"""데스크톱 동기화 폴더 없이 bike-ai의 폴더와 지역별 카탈로그를 조회한다."""

import os
import re

import requests
from google.auth.exceptions import GoogleAuthError, RefreshError

from .auth import FILE_SCOPE, DriveError

FILES = "https://www.googleapis.com/drive/v3/files"
FOLDER = "application/vnd.google-apps.folder"
MAX_CATALOG_BYTES = 2 * 1024 * 1024


class Conflict(DriveError):
    """다른 요청이 먼저 같은 작업 차례를 기록했다."""


def root_id():
    value = os.getenv("MODUTA_DRIVE_FOLDER_ID", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise DriveError("MODUTA_DRIVE_FOLDER_ID에 bike-ai 폴더의 ID만 지정하세요.")
    return value


class Drive:
    def __init__(self, session):
        self.session = session
        self.root = root_id()
        folder = self._get(
            self.root,
            fields="name,mimeType,trashed,driveId,capabilities(canAddChildren)",
        )
        if (
            folder.get("name") != "bike-ai"
            or folder.get("mimeType") != FOLDER
            or folder.get("trashed")
        ):
            raise DriveError(
                "지정한 ID가 실제 bike-ai 폴더인지 확인하세요. 바로가기는 사용할 수 없습니다."
            )
        self.drive_id = folder.get("driveId")
        self._can_add = folder.get("capabilities", {}).get("canAddChildren", False)

    def check_job_access(self):
        if FILE_SCOPE not in (self.session.credentials.scopes or ()):
            raise DriveError("작업 쓰기 권한이 필요합니다. login --jobs를 실행하세요.")
        if not self._can_add:
            raise DriveError(
                "bike-ai에 파일을 추가할 수 없습니다. 폴더 편집 권한을 확인하세요."
            )

    def _get(self, file_id=None, **params):
        url = FILES
        if file_id is not None:
            if not isinstance(file_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]+", file_id
            ):
                raise DriveError("Drive 파일 ID가 올바르지 않습니다.")
            url += "/" + file_id
        if file_id != "generateIds":
            params["supportsAllDrives"] = "true"
        return self._request("GET", url, params)

    def _request(self, method, url, params, **kwargs):
        login = (
            "login --jobs"
            if FILE_SCOPE in (self.session.credentials.scopes or ())
            else "login"
        )
        try:
            with self.session.request(
                method, url, params=params, timeout=30, stream=True, **kwargs
            ) as response:
                if response.status_code == 409:
                    raise Conflict(
                        "이미 저장된 작업 또는 진행 기록입니다. 최신 상태를 다시 조회하세요."
                    )
                if response.status_code != 200:
                    reason = {
                        401: f"인증을 갱신하려면 {login}을 다시 실행하세요.",
                        403: "Drive API 활성화, 폴더 권한과 할당량을 확인하세요.",
                        404: "폴더 ID와 계정의 공유 권한을 확인하세요.",
                        429: "요청 한도를 초과했습니다. 잠시 후 다시 시도하세요.",
                    }.get(response.status_code, "잠시 후 다시 시도하세요.")
                    raise DriveError(f"Drive API 오류({response.status_code}) {reason}")
                if params.get("alt") == "media":
                    raw = bytearray()
                    for chunk in response.iter_content(65536):
                        if len(raw) + len(chunk) > MAX_CATALOG_BYTES:
                            raise DriveError(
                                "공유 카탈로그가 2 MiB 제한을 초과했습니다."
                            )
                        raw.extend(chunk)
                    return bytes(raw)
                data = response.json()
                if not isinstance(data, dict):
                    raise DriveError("Drive API 응답 형식을 확인하세요.")
                return data
        except RefreshError:
            raise DriveError(
                f"Google 인증 갱신 실패. 권한을 확인하고 다시 {login}을 실행하세요."
            ) from None
        except (requests.RequestException, GoogleAuthError, ValueError):
            raise DriveError(
                "Google Drive와 통신하지 못했습니다. 네트워크와 인증을 확인하세요."
            ) from None

    def _children(self, parent):
        # Drive의 폴더는 이름이 중복될 수 있다. 모든 페이지를 읽은 뒤 판정한다.
        if not isinstance(parent, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", parent):
            raise DriveError("Drive 폴더 ID가 올바르지 않습니다.")
        yield from self._list_items(
            f"'{parent}' in parents", "id,name,mimeType,appProperties"
        )

    def _list_items(self, query, fields):
        params = {
            "q": f"({query}) and trashed = false",
            "fields": f"nextPageToken,incompleteSearch,files({fields})",
            "pageSize": 1000,
            "includeItemsFromAllDrives": "true",
        }
        if self.drive_id:
            params.update(corpora="drive", driveId=self.drive_id)
        seen = set()
        while True:
            page = self._get(**params)
            if page.get("incompleteSearch") or not isinstance(page.get("files"), list):
                raise DriveError(
                    "Drive 폴더 조회 결과가 불완전합니다. 다시 시도하세요."
                )
            yield from page["files"]
            token = page.get("nextPageToken")
            if not token:
                return
            if token in seen:
                raise DriveError("Drive의 페이지 토큰이 반복되었습니다.")
            seen.add(token)
            params["pageToken"] = token

    def folders(self):
        return sorted(
            f["name"] for f in self._children(self.root) if f["mimeType"] == FOLDER
        )

    def catalog(self, region):
        """동일한 카탈로그 검사를 통과한 자료만 반환한다. 로컬 기본값으로 대체하지 않는다."""
        from ai_backend.features.drive_catalog import parse_catalog
        from ai_backend.features.registry import SOURCES

        if region not in {"seoul", "daejeon"}:
            raise DriveError("서울 또는 대전을 선택하세요.")
        parent = self.root
        for name in ("regions", region, "config", "catalog.json"):
            matches = [f for f in self._children(parent) if f["name"] == name]
            if len(matches) != 1:
                raise DriveError(
                    f"{name} 항목이 {len(matches)}개입니다. 공유 경로와 중복을 확인하세요."
                )
            item = matches[0]
            if name != "catalog.json":
                if item["mimeType"] != FOLDER:
                    raise DriveError(f"{name} 항목은 실제 폴더여야 합니다.")
            elif item["mimeType"].startswith("application/vnd.google-apps."):
                raise DriveError(
                    "catalog.json은 바로가기가 아닌 JSON 파일이어야 합니다."
                )
            parent = item["id"]
        raw = self._get(parent, alt="media")
        try:
            return parse_catalog(
                raw, region, dict(SOURCES) if region == "seoul" else {}
            )
        except ValueError:
            raise DriveError(
                f"{region} 공유 카탈로그의 형식과 버전을 확인하세요."
            ) from None
