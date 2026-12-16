"""카탈로그 조회와 작업 기록용 인증을 분리해 보관한다."""

import hashlib
import json
import os
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from google.auth.transport.requests import AuthorizedSession
from google.oauth2.credentials import Credentials
from oauthlib.oauth2 import OAuth2Error
from requests import RequestException
from requests_oauthlib import OAuth2Session

SCOPE = "https://www.googleapis.com/auth/drive.readonly"
FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REDIRECT = "http://127.0.0.1:8080/auth/google/callback"


class DriveError(Exception):
    """화면과 CLI에 표시해도 되는 오류. 인증 응답 원문은 노출하지 않는다."""


@dataclass(frozen=True)
class Client:
    client_id: str
    secret: str = field(repr=False)
    redirects: tuple[str, ...]
    jobs: bool = False

    @property
    def scopes(self):
        return [SCOPE, FILE_SCOPE] if self.jobs else [SCOPE]

    @property
    def token_env(self):
        return (
            "MODUTA_DRIVE_JOBS_REFRESH_TOKEN"
            if self.jobs
            else "MODUTA_DRIVE_REFRESH_TOKEN"
        )

    @classmethod
    def load(cls, *, jobs=False):
        # 로컬에서는 내려받은 JSON, 서버에서는 별도 마운트한 비밀 파일을 사용한다.
        path = os.getenv("MODUTA_GOOGLE_CLIENT_FILE")
        if not path:
            raise DriveError(
                "MODUTA_GOOGLE_CLIENT_FILE에 웹용 OAuth JSON 경로를 지정하세요."
            )
        try:
            web = json.loads(Path(path).read_text(encoding="utf-8-sig"))["web"]
            values = web["client_id"], web["client_secret"]
            if not all(isinstance(value, str) and value.strip() for value in values):
                raise ValueError
            return cls(*values, tuple(web.get("redirect_uris", ())), jobs)
        except (OSError, KeyError, TypeError, ValueError):
            raise DriveError(
                "웹 애플리케이션용 OAuth JSON 파일을 확인하세요."
            ) from None

    def token_path(self):
        # 서로 다른 OAuth 앱의 갱신 토큰을 섞거나 저장소에 보관하지 않는다.
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".config")
        key = hashlib.sha256(self.client_id.encode()).hexdigest()[:20]
        suffix = "-jobs" if self.jobs else ""
        return base / "MoDuTa" / f"drive-token-{key}{suffix}.json"

    def save_token(self, token):
        path = self.token_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=path.parent, mode="w", delete_on_close=False
        ) as tmp:
            json.dump({"refresh_token": token}, tmp)
            tmp.close()
            Path(tmp.name).replace(path)

    def session(self, token=None):
        token = token or os.getenv(self.token_env)
        if not token:
            try:
                token = json.loads(self.token_path().read_text(encoding="utf-8"))[
                    "refresh_token"
                ]
            except (OSError, ValueError, KeyError, TypeError):
                raise DriveError(
                    "작업 쓰기 인증이 없습니다. 먼저 login --jobs를 실행하세요."
                    if self.jobs
                    else "저장된 인증이 없습니다. 먼저 login을 실행하세요."
                ) from None
        if not isinstance(token, str) or not token.strip():
            raise DriveError(
                "저장된 인증이 올바르지 않습니다. 다시 login을 실행하세요."
            )
        credentials = Credentials(
            token=None,
            refresh_token=token,
            token_uri=TOKEN_URL,
            client_id=self.client_id,
            client_secret=self.secret,
            scopes=self.scopes,
        )
        return AuthorizedSession(credentials, refresh_timeout=20)

    def login(self):
        if REDIRECT not in self.redirects:
            raise DriveError(f"Google OAuth 리디렉션 URI에 {REDIRECT}을 등록하세요.")
        with OAuth2Session(
            self.client_id, scope=self.scopes, redirect_uri=REDIRECT, pkce="S256"
        ) as oauth:
            url, state = oauth.authorization_url(
                "https://accounts.google.com/o/oauth2/v2/auth",
                access_type="offline",
                prompt="consent",
            )
            code = receive_code(url, state)
            try:
                response = oauth.fetch_token(
                    TOKEN_URL,
                    code=code,
                    include_client_id=True,
                    client_secret=self.secret,
                    timeout=20,
                )
            except (OAuth2Error, RequestException, ValueError, Warning):
                # OAuth 라이브러리 예외에는 응답 본문이 포함될 수 있다.
                raise DriveError(
                    "Google 인증 코드 교환에 실패했습니다. 클라이언트 설정을 확인하세요."
                ) from None
            granted = response.get("scope", self.scopes)
            if isinstance(granted, str):
                granted = granted.split()
            if not set(self.scopes).issubset(granted):
                raise DriveError(
                    "요청한 Drive 권한을 모두 허용한 뒤 다시 로그인하세요."
                )
            if not response.get("refresh_token"):
                raise DriveError(
                    "갱신 토큰을 받지 못했습니다. 오프라인 접근에 동의하세요."
                )
            return response["refresh_token"]


def receive_code(url, state):
    """임시 콜백은 루프백에서만 받고, 다른 요청이 먼저 도착해도 기다린다."""
    result = None
    redirect = urlsplit(REDIRECT)

    class Callback(BaseHTTPRequestHandler):
        timeout = 3

        def log_message(self, *args):
            pass  # 기본 액세스 로그에 임시 인증 코드가 포함된다.

        def do_GET(self):
            nonlocal result
            target = urlsplit(self.path)
            if self.headers.get("Host") != redirect.netloc:
                self.send_error(400)
                return
            if target.path == "/":
                self.send_response(302)
                self.send_header("Location", url)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            params = parse_qs(target.query)
            if target.path != redirect.path or params.get("state") != [state]:
                self.send_error(400)
                return
            codes = params.get("code", [])
            result = codes[0] if len(codes) == 1 and "error" not in params else ""
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            message = (
                "인증 응답을 받았습니다. 터미널에서 Drive 연결 결과를 확인하세요."
                if result
                else "인증이 취소되었습니다."
            )
            self.wfile.write(message.encode())

    try:
        server = HTTPServer((redirect.hostname, redirect.port), Callback)
    except OSError:
        raise DriveError(
            "인증 포트 8080을 열 수 없습니다. 로컬 대시보드 사용 여부를 확인하세요."
        ) from None
    with server:
        server.timeout = 1
        start_url = f"http://{redirect.netloc}/"
        print(
            f"브라우저에서 Google 계정으로 동의하세요. {start_url} (10분 이내)",
            flush=True,
        )
        webbrowser.open(start_url)
        deadline = time.monotonic() + 600
        while result is None and time.monotonic() < deadline:
            server.handle_request()
    if not result:
        raise DriveError("인증이 취소되었거나 시간이 초과되었습니다.")
    return result
