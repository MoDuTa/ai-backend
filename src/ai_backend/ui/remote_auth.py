"""원격 학습 웹 전용 Google 로그인. Drive 작업용 토큰을 브라우저에 전달하지 않는다."""

import base64
import hashlib
import os
import re
import secrets
from dataclasses import dataclass, field
from urllib.parse import urlencode, urlsplit

import requests
from cachetools import TTLCache
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2.id_token import verify_oauth2_token
from nicegui import Client as PageClient
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from ai_backend.drive.auth import TOKEN_URL, Client, DriveError

CALLBACK = "/auth/google/callback"
START = "/auth/google"
FLOW_COOKIE = "moduta_login"
SESSION_COOKIE = "moduta_session"
SESSION_SECONDS = 8 * 3600
PUBLIC = {"/login", START, CALLBACK}


def allowed_emails(setting: str) -> frozenset[str]:
    emails = frozenset(
        item.strip().lower() for item in setting.split(",") if item.strip()
    )
    if not emails or any(
        len(email) > 100 or not re.fullmatch(r"[^@\s*]+@[^@\s*]+\.[^@\s*]+", email)
        for email in emails
    ):
        raise DriveError(
            "ALLOWED_EMAILS에 허용할 Google 계정 이메일을 쉼표로 구분해 입력하세요."
        )
    return emails


def recovery_emails(setting: str, members: frozenset[str]) -> frozenset[str]:
    """복구는 명시적으로 지정된 로그인 허용 계정에만 연다."""
    if not setting.strip():
        return frozenset()
    try:
        return allowed_emails(setting) & members
    except DriveError as exc:
        raise DriveError("MODUTA_RECOVERY_ALLOWED_EMAILS 형식을 확인하세요.") from exc


@dataclass(frozen=True)
class LoginAttempt:
    state: str = field(default_factory=secrets.token_urlsafe, repr=False)
    nonce: str = field(default_factory=secrets.token_urlsafe, repr=False)
    verifier: str = field(default_factory=lambda: secrets.token_urlsafe(48), repr=False)

    def url(self, client_id, redirect):
        digest = hashlib.sha256(self.verifier.encode()).digest()
        params = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect,
                "response_type": "code",
                "scope": "openid email",
                "prompt": "select_account",
                "state": self.state,
                "nonce": self.nonce,
                "code_challenge": base64.urlsafe_b64encode(digest).decode().rstrip("="),
                "code_challenge_method": "S256",
            }
        )
        return "https://accounts.google.com/o/oauth2/v2/auth?" + params


def verified_email(
    client: Client, redirect: str, attempt: LoginAttempt, code: str
) -> str:
    # 서명·발급자·수신자·유효기간은 Google 라이브러리로 확인한다.
    with requests.Session() as session:
        response = session.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "client_id": client.client_id,
                "client_secret": client.secret,
                "redirect_uri": redirect,
                "code": code,
                "code_verifier": attempt.verifier,
            },
            timeout=15,
            allow_redirects=False,
        )
        response.raise_for_status()
        claims = verify_oauth2_token(
            response.json()["id_token"],
            GoogleRequest(session=session),
            audience=client.client_id,
        )
    if (
        claims.get("nonce") != attempt.nonce
        or not claims.get("sub")
        or claims.get("email_verified") is not True
        or not isinstance(claims.get("email"), str)
    ):
        raise ValueError("Google 계정을 확인할 수 없습니다.")
    return claims["email"].lower()


def login_page(message="팀에 등록한 Google 계정으로 로그인하세요.", status=200):
    # message에는 아래 서버에서 정의한 고정 문구만 전달한다.
    return HTMLResponse(
        f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>모두타 학습 관리 · 로그인</title>
<style>
body{{margin:0;background:#eff4f5;color:#142837;font:16px 'Malgun Gothic',sans-serif;
      display:grid;min-height:100dvh;place-items:center}}
main{{margin:20px;padding:36px;background:white;border:1px solid #dfe8eb;border-radius:18px;
      width:min(410px,calc(100vw - 40px));box-sizing:border-box}}
strong{{color:#087765}} h1{{font-size:24px;margin:10px 0}}
p{{font-size:14px;line-height:1.65;color:#566b78;margin:0 0 26px;word-break:keep-all}}
a{{display:block;border:1px solid #aab8be;border-radius:24px;padding:12px 8px;
  text-decoration:none;text-align:center;color:#142837;font-weight:bold}}
a:hover{{background:#eff4f5}}
</style></head><body><main><strong>모두타</strong><h1>원격 학습 관리</h1>
<p>{message}</p><a href="{START}">Google 계정으로 로그인</a></main></body></html>""",
        status,
    )


class RemoteAuth:
    """단일 웹 프로세스의 메모리에만 저장한다. 재시작하면 기존 로그인도 폐기된다."""

    def __init__(self, client: Client, origin: str, emails: frozenset[str]):
        url = urlsplit(origin)
        self.secure = url.scheme == "https"
        if (
            not url.hostname
            or url.username is not None
            or origin != f"{url.scheme}://{url.netloc}"
            or not (
                self.secure
                or (url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost"})
            )
        ):
            raise DriveError(
                "MODUTA_WEB_ORIGIN은 경로 없는 HTTPS 주소 또는 로컬 HTTP 주소여야 합니다."
            )
        self.client = client
        self.origin = origin
        self.redirect = origin + CALLBACK
        self.emails = emails
        self.attempts = TTLCache(maxsize=512, ttl=600)
        self.sessions = TTLCache(maxsize=1024, ttl=SESSION_SECONDS)

    @classmethod
    def load(cls, port: int):
        emails = allowed_emails(os.getenv("ALLOWED_EMAILS", ""))
        origin = os.getenv("MODUTA_WEB_ORIGIN") or f"http://127.0.0.1:{port}"
        return cls(Client.load(), origin.rstrip("/"), emails)

    def install(self, app):
        app.add_middleware(RequireLogin, auth=self)
        app.add_api_route("/login", login_page_route, methods=["GET"])
        app.add_api_route(START, self.start, methods=["GET"])
        app.add_api_route(CALLBACK, self.callback, methods=["GET"])
        app.add_api_route("/logout", self.logout, methods=["POST"])

    def _cookie(self, response, key, value, seconds):
        response.set_cookie(
            key,
            value,
            max_age=seconds,
            httponly=True,
            secure=self.secure,
            samesite="lax",
            path="/",
        )

    async def start(self):
        # 브라우저에는 난수만 보관하고, state와 PKCE 검증 정보는 서버에 둔다.
        key = secrets.token_urlsafe()
        attempt = self.attempts[key] = LoginAttempt()
        response = RedirectResponse(
            attempt.url(self.client.client_id, self.redirect), 303
        )
        self._cookie(response, FLOW_COOKIE, key, 600)
        return response

    async def callback(self, request: Request):
        params = request.query_params
        attempt = self.attempts.pop(request.cookies.get(FLOW_COOKIE), None)
        if (
            not attempt
            or params.getlist("state") != [attempt.state]
            or "error" in params
            or len(params.getlist("code")) != 1
            or not params["code"]
        ):
            return login_page(
                "로그인이 취소되었거나 만료되었습니다. 다시 시도하세요.", 400
            )
        try:
            email = await run_in_threadpool(
                verified_email, self.client, self.redirect, attempt, params["code"]
            )
        except (
            GoogleAuthError,
            requests.RequestException,
            KeyError,
            ValueError,
            TypeError,
        ):
            return login_page(
                "Google 계정을 확인할 수 없습니다. 다시 로그인하세요.", 401
            )
        if email not in self.emails:
            return login_page(
                "접근 권한이 없는 계정입니다. 팀에 등록한 계정으로 다시 로그인하세요.",
                403,
            )
        self.sessions.pop(request.cookies.get(SESSION_COOKIE), None)
        key = secrets.token_urlsafe()
        self.sessions[key] = email
        response = RedirectResponse("/", 303)
        response.delete_cookie(FLOW_COOKIE, secure=self.secure, httponly=True)
        self._cookie(response, SESSION_COOKIE, key, SESSION_SECONDS)
        return response

    async def logout(self, request: Request):
        if request.headers.get("origin") != self.origin:
            return Response(status_code=403)
        self.sessions.pop(request.cookies.get(SESSION_COOKIE), None)
        self.attempts.pop(request.cookies.get(FLOW_COOKIE), None)
        response = RedirectResponse("/login", 303)
        for key in (SESSION_COOKIE, FLOW_COOKIE):
            response.delete_cookie(key, secure=self.secure, httponly=True)
        return response

    def operator(self, conn: HTTPConnection):
        email = self.sessions.get(conn.cookies.get(SESSION_COOKIE))
        if email not in self.emails:
            raise DriveError("로그인이 만료되었습니다. 다시 로그인하세요.")
        return email


async def login_page_route():
    return login_page()


class RequireLogin:
    """HTTP 페이지와 NiceGUI의 실시간 채널을 같은 로그인 세션에 묶는다."""

    def __init__(self, app, auth):
        self.app, self.auth = app, auth

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            return await self.app(scope, receive, send)
        conn = HTTPConnection(scope)
        websocket = scope["type"] == "websocket"
        path = scope["path"]
        socket = websocket or path.startswith("/_nicegui_ws")
        origin = conn.headers.get("origin")
        denied = conn.headers.get("host") != urlsplit(self.auth.origin).netloc
        if socket:
            # Socket.IO의 폴링 GET에는 Origin 헤더가 없을 수 있다.
            denied |= (websocket or origin is not None) and origin != self.auth.origin
            page = PageClient.instances.get(conn.query_params.get("client_id"))
            denied |= page is None or page.request.cookies.get(
                SESSION_COOKIE
            ) != conn.cookies.get(SESSION_COOKIE)
        if denied:
            if websocket:
                return await send({"type": "websocket.close", "code": 1008})
            return await Response(status_code=403)(scope, receive, send)

        async def private_send(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                # 일반 POST 폼은 no-referrer에서 Origin이 null이 된다.
                # 로그인 콜백의 일회용 코드는 다른 경로로도 전달하지 않는다.
                headers["Referrer-Policy"] = (
                    "no-referrer" if path in PUBLIC else "same-origin"
                )
                headers["X-Frame-Options"] = "DENY"
            await send(message)

        if socket or path not in PUBLIC:
            try:
                self.auth.operator(conn)
            except DriveError:
                if websocket:
                    return await send({"type": "websocket.close", "code": 1008})
                response = (
                    RedirectResponse("/login", 303)
                    if path == "/"
                    else Response(status_code=401)
                )
                return await response(scope, receive, private_send)
        await self.app(scope, receive, private_send)
