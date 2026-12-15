"""실제 계정 없이 OAuth 교환, 갱신, Drive REST 요청과 카탈로그 검사를 확인한다."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from ai_backend.drive import auth, client
from ai_backend.drive.__main__ import main
from ai_backend.drive.auth import Client, DriveError
from ai_backend.drive.client import FOLDER, Drive


@pytest.fixture
def configured(tmp_path, monkeypatch):
    path = tmp_path / "client.json"
    path.write_text(
        json.dumps(
            {
                "web": {
                    "client_id": "demo",
                    "client_secret": "test-secret",
                    "redirect_uris": [auth.REDIRECT],
                }
            }
        )
    )
    monkeypatch.setenv("MODUTA_GOOGLE_CLIENT_FILE", str(path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("MODUTA_DRIVE_FOLDER_ID", "bike-test")
    monkeypatch.delenv("MODUTA_DRIVE_REFRESH_TOKEN", raising=False)
    return Client.load()


@pytest.fixture
def fake_google(monkeypatch):
    calls, replies = [], []

    def send(self, request, **kwargs):
        calls.append(request)
        status, body = replies.pop(0)
        response = requests.Response()
        response.request = request
        response.status_code = status
        response._content = (
            body if isinstance(body, bytes) else json.dumps(body).encode()
        )
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return calls, replies


ROOT = {"mimeType": FOLDER, "name": "bike-ai", "trashed": False}
REFRESHED = {"access_token": "access", "expires_in": 3600, "token_type": "Bearer"}


def test_login_and_refresh(configured, fake_google, monkeypatch, capsys):
    calls, replies = fake_google

    def authorize(url, state):
        params = parse_qs(urlsplit(url).query)
        assert params["scope"] == [auth.SCOPE]
        assert params["redirect_uri"] == [auth.REDIRECT]
        assert params["access_type"] == ["offline"]
        assert params["state"] == [state] and state
        assert params["code_challenge_method"] == ["S256"]
        assert "test-secret" not in url
        return "test-code"

    monkeypatch.setattr(auth, "receive_code", authorize)
    monkeypatch.setattr("sys.argv", ["drive", "login"])
    replies.extend(
        [
            (200, dict(REFRESHED, refresh_token="test-refresh")),
            (200, REFRESHED),
            (200, dict(ROOT, driveId="shared")),
            (200, {"files": [], "nextPageToken": "more"}),
            (200, {"files": [{"name": "regions", "mimeType": FOLDER}]}),
        ]
    )
    main()
    assert "code_verifier" in calls[0].body
    assert calls[1].url == auth.TOKEN_URL and "test-refresh" in str(calls[1].body)
    assert calls[2].headers["Authorization"] == "Bearer access"
    assert "driveId=shared" in calls[3].url and "pageToken=more" in calls[4].url
    assert "test-refresh" in configured.token_path().read_text()
    output = capsys.readouterr().out
    assert (
        "regions" in output
        and "test-refresh" not in output
        and "test-secret" not in output
    )

    # 저장된 인증으로 브라우저를 다시 열지 않고 조회한다.
    replies.extend([(200, REFRESHED), (200, ROOT), (200, {"files": []})])
    monkeypatch.setattr("sys.argv", ["drive", "check"])
    main()
    assert not replies


def test_rejected_login_preserves_previous_token(
    configured, fake_google, monkeypatch, capsys
):
    configured.save_token("before")
    monkeypatch.setattr(Client, "login", lambda self: "after")
    monkeypatch.setattr("sys.argv", ["drive", "login"])
    fake_google[1].extend([(200, REFRESHED), (403, {"error": "secret-error-detail"})])
    with pytest.raises(SystemExit, match="1"):
        main()
    assert "before" in configured.token_path().read_text()
    output = capsys.readouterr().err
    assert "403" in output and "secret-error-detail" not in output


def test_callback_ignores_wrong_state_and_path(monkeypatch, capsys):
    from threading import Thread

    # 임의의 로컬 포트에서만 콜백을 재현한다.
    server = auth.HTTPServer(("127.0.0.1", 0), auth.BaseHTTPRequestHandler)
    monkeypatch.setattr(
        auth, "REDIRECT", f"http://127.0.0.1:{server.server_port}/callback"
    )

    def bind(address, handler):
        server.RequestHandlerClass = handler
        return server

    monkeypatch.setattr(auth, "HTTPServer", bind)
    statuses = []

    def browser():
        with requests.Session() as local:
            local.trust_env = False
            for suffix in (
                "/other?state=right",
                "/callback?state=wrong&code=bad",
                "/callback?state=right&code=correct",
            ):
                res = local.get(
                    f"http://127.0.0.1:{server.server_port}" + suffix, timeout=5
                )
                statuses.append(res.status_code)

    worker = Thread(target=browser)
    monkeypatch.setattr(auth.webbrowser, "open", lambda url: worker.start())
    assert auth.receive_code("https://example.org", "right") == "correct"
    worker.join(timeout=5)
    assert statuses == [400, 400, 200]
    assert "correct" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "root",
    [
        dict(ROOT, name="other"),
        dict(ROOT, trashed=True),
        dict(ROOT, mimeType="application/vnd.google-apps.shortcut"),
    ],
)
def test_wrong_root(configured, fake_google, root):
    fake_google[1].extend([(200, REFRESHED), (200, root)])
    with (
        configured.session("token") as session,
        pytest.raises(DriveError, match="bike-ai"),
    ):
        Drive(session)


def test_missing_credentials(configured, monkeypatch):
    with pytest.raises(DriveError, match="login"):
        configured.session()
    monkeypatch.setenv(
        "MODUTA_DRIVE_FOLDER_ID", "https://drive.google.com/drive/folders/test"
    )
    with pytest.raises(DriveError, match="ID"):
        client.root_id()
    monkeypatch.delenv("MODUTA_GOOGLE_CLIENT_FILE")
    with pytest.raises(DriveError, match="JSON"):
        Client.load()


def test_invalid_refresh(configured, fake_google):
    fake_google[1].append((400, {"error": "invalid_grant"}))
    with (
        configured.session("expired") as session,
        pytest.raises(DriveError, match="login"),
    ):
        Drive(session)


def page(name, mime=FOLDER):
    return {
        "files": [
            {"id": "id-" + name.replace(".", "-"), "name": name, "mimeType": mime}
        ]
    }


def test_catalog(configured, fake_google, monkeypatch):
    calls, replies = fake_google
    monkeypatch.setenv("MODUTA_DRIVE_REFRESH_TOKEN", "test-token")
    catalog = {"region": "daejeon", "version": 1, "sources": {}, "groups": {}}
    replies.extend([(200, REFRESHED), (200, ROOT)])
    responses = [(200, page(n)) for n in ("regions", "daejeon", "config")]
    responses.append((200, page("catalog.json", "application/json")))
    with configured.session() as session:
        drive = Drive(session)
        replies.extend([*responses, (200, catalog)])
        assert drive.catalog("daejeon").digest
        assert "alt=media" in calls[-1].url
        assert not configured.token_path().exists()
        replies.extend([*responses, (200, dict(catalog, region="seoul"))])
        with pytest.raises(DriveError, match="카탈로그"):
            drive.catalog("daejeon")
        monkeypatch.setattr(client, "MAX_CATALOG_BYTES", 5)
        replies.extend([*responses, (200, b"123456")])
        with pytest.raises(DriveError, match="제한"):
            drive.catalog("daejeon")


@pytest.mark.parametrize(
    "pages",
    [
        [{"files": []}],
        [dict(page("regions"), nextPageToken="more"), page("regions")],
        [page("regions", "application/vnd.google-apps.shortcut")],
        [dict(page("regions"), incompleteSearch=True)],
        [dict(page("regions"), nextPageToken="loop")] * 2,
    ],
)
def test_ambiguous_or_incomplete_path(configured, fake_google, pages):
    fake_google[1].extend([(200, REFRESHED), (200, ROOT), *((200, p) for p in pages)])
    with configured.session("token") as session, pytest.raises(DriveError):
        Drive(session).catalog("seoul")
