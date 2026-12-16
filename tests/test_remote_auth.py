"""외부 로그인 없이 Google 코드 교환 경계, 세션 및 실시간 연결을 확인한다."""

from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ai_backend.drive.auth import Client, DriveError
from ai_backend.ui import remote_auth as web

ORIGIN = "https://team.example.org"
EMAIL = "member@example.org"


@pytest.fixture
def login(monkeypatch):
    auth = web.RemoteAuth(
        Client("web-id", "web-secret", ()),
        ORIGIN,
        web.allowed_emails(f" {EMAIL.upper()}, other@gmail.com, {EMAIL} "),
    )
    app = FastAPI()
    auth.install(app)

    @app.get("/")
    async def home(request: Request):
        return auth.operator(request)

    @app.websocket("/_nicegui_ws/socket.io/")
    async def channel(ws: WebSocket):
        await ws.accept()
        await ws.send_text(auth.operator(ws))
        await ws.close()

    with TestClient(app, base_url=ORIGIN, follow_redirects=False) as browser:
        yield auth, browser


def start(browser):
    response = browser.get(web.START)
    assert response.status_code == 303
    url = urlsplit(response.headers["location"])
    assert url.netloc == "accounts.google.com"
    query = parse_qs(url.query)
    assert query["scope"] == ["openid email"]
    assert query["redirect_uri"] == [ORIGIN + web.CALLBACK]
    assert query["code_challenge_method"] == ["S256"]
    assert "web-secret" not in url.query
    return query


def finish(browser, query):
    return browser.get(
        web.CALLBACK, params={"code": "login-code", "state": query["state"][0]}
    )


def google(monkeypatch, query, **override):
    def post(session, url, *, data, **kwargs):
        assert url == web.TOKEN_URL
        assert data["code"] == "login-code"
        assert data["client_secret"] == "web-secret"
        assert data["redirect_uri"] == ORIGIN + web.CALLBACK
        assert data["code_verifier"]
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"id_token": "token"}
        )

    def verify(token, request, audience):
        assert token == "token" and audience == "web-id"
        return {
            "sub": "account",
            "nonce": query["nonce"][0],
            "email": EMAIL.upper(),
            "email_verified": True,
            **override,
        }

    monkeypatch.setattr(web.requests.Session, "post", post)
    monkeypatch.setattr(web, "verify_oauth2_token", verify)


@pytest.mark.parametrize(
    "value", ["", "  , ", "*.org", "*@gmail.com", "a@b.com,invalid", "a @example.org"]
)
def test_bad_allowlist(value):
    with pytest.raises(DriveError, match="ALLOWED_EMAILS"):
        web.allowed_emails(value)


def test_config(monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAILS", EMAIL)
    monkeypatch.delenv("MODUTA_WEB_ORIGIN", raising=False)
    monkeypatch.setattr(web.Client, "load", lambda: None)
    assert web.RemoteAuth.load(8080).redirect == "http://127.0.0.1:8080" + web.CALLBACK
    monkeypatch.setenv("MODUTA_WEB_ORIGIN", "http://team.example.org")
    with pytest.raises(DriveError, match="HTTPS"):
        web.RemoteAuth.load(8080)


def test_login_logout_and_replay(login, monkeypatch):
    auth, browser = login
    assert len(auth.emails) == 2
    assert browser.get("/").headers["location"] == "/login"
    assert "Google 계정으로 로그인" in browser.get("/login").text
    assert browser.get("/openapi.json").status_code == 401
    assert browser.get("/", headers={"host": "another.example.org"}).status_code == 403
    query = start(browser)
    google(monkeypatch, query)
    response = finish(browser, query)
    assert response.headers["location"] == "/"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    cookie = response.headers["set-cookie"]
    assert "Secure" in cookie and "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert EMAIL not in cookie
    key = browser.cookies[web.SESSION_COOKIE]
    dashboard = browser.get("/")
    assert dashboard.json() == EMAIL
    assert dashboard.headers["referrer-policy"] == "same-origin"
    assert finish(browser, query).status_code == 400
    for headers in ({}, {"origin": "null"}, {"origin": "https://other.example.org"}):
        assert browser.post("/logout", headers=headers).status_code == 403
        assert key in auth.sessions
    logged_out = browser.post("/logout", headers={"origin": ORIGIN})
    assert logged_out.status_code == 303
    assert web.SESSION_COOKIE not in browser.cookies
    assert key not in auth.sessions
    assert (
        browser.get("/", headers={"cookie": f"{web.SESSION_COOKIE}={key}"}).status_code
        == 303
    )


@pytest.mark.parametrize(
    ("claims", "status"),
    [
        ({"email": "other@example.org"}, 403),
        ({"email_verified": False}, 401),
        ({"email_verified": "true"}, 401),
        ({"nonce": "unrelated"}, 401),
        ({"sub": None}, 401),
    ],
)
def test_reject_unverified_or_unknown(login, monkeypatch, claims, status):
    auth, browser = login
    query = start(browser)
    google(monkeypatch, query, **claims)
    assert finish(browser, query).status_code == status
    assert not auth.sessions


def test_bad_state_and_error_do_not_leak_tokens(login, monkeypatch):
    auth, browser = login

    def broken(*args):
        raise ValueError("sensitive")

    monkeypatch.setattr(web, "verified_email", broken)
    query = start(browser)
    query["state"] = ["wrong"]
    assert finish(browser, query).status_code == 400
    response = finish(browser, start(browser))
    assert response.status_code == 401
    assert "sensitive" not in response.text and "login-code" not in response.text
    assert not auth.sessions


def test_socket_session_and_origin(login, monkeypatch):
    auth, browser = login
    query = start(browser)
    google(monkeypatch, query)
    finish(browser, query)
    key = browser.cookies[web.SESSION_COOKIE]
    page = SimpleNamespace(request=SimpleNamespace(cookies={web.SESSION_COOKIE: key}))
    monkeypatch.setitem(web.PageClient.instances, "client", page)
    url = "wss://team.example.org/_nicegui_ws/socket.io/?client_id=client"

    def rejected(origin):
        with (
            pytest.raises(WebSocketDisconnect),
            browser.websocket_connect(url, headers={"origin": origin}),
        ):
            pytest.fail("세션이 없는 연결입니다.")

    rejected("https://other.example.org")
    with browser.websocket_connect(url, headers={"origin": ORIGIN}) as ws:
        assert ws.receive_text() == EMAIL
    page.request.cookies[web.SESSION_COOKIE] = "different"
    rejected(ORIGIN)
    page.request.cookies[web.SESSION_COOKIE] = key
    auth.sessions.clear()
    rejected(ORIGIN)


def test_remote_recovery_requires_explicit_role():
    import asyncio

    from ai_backend.collection.public_status import read_public_day
    from ai_backend.ui import recovery_client
    from ai_backend.ui.remote_auth import recovery_emails
    from ai_backend.ui.remote_dashboard import collection_call

    admin = "admin@example.org"
    member = "member@example.org"
    accounts = frozenset([admin, member])
    assert not recovery_emails("", accounts)
    ops = recovery_emails("ADMIN@example.org,other@example.org", accounts)
    assert ops == {admin}
    calls = []

    async def io(function, *args):
        if function is recovery_client.dispatch:
            assert args == ("start", "end", admin, ops)
        calls.append(function)

    async def scenario():
        await collection_call(io, member, ops, read_public_day)
        for fn in (recovery_client.dispatch, recovery_client.status):
            with pytest.raises(ValueError, match="운영자"):
                await collection_call(io, member, ops, fn)
        await collection_call(io, admin, ops, recovery_client.dispatch, "start", "end")

    asyncio.run(scenario())
    assert calls == [read_public_day, recovery_client.dispatch]
