"""계정 연결 없이 실제 OAuth 코드와 Drive multipart 요청 형식을 검사한다."""

import json
from email import policy
from email.parser import BytesParser
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
import requests
from google.auth.transport.requests import AuthorizedSession
from google.oauth2.credentials import Credentials
from pydantic import ValidationError

from ai_backend.drive import auth, jobs
from ai_backend.drive.auth import FILE_SCOPE, SCOPE, Client, DriveError
from ai_backend.drive.client import FILES, FOLDER, Conflict
from ai_backend.drive.job_schema import Request, Training
from ai_backend.drive.job_store import UPLOAD, JobStore


def test_separate_login(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("MODUTA_DRIVE_JOBS_REFRESH_TOKEN", raising=False)
    monkeypatch.delenv("MODUTA_DRIVE_REFRESH_TOKEN", raising=False)
    reader = Client("demo", "secret", (auth.REDIRECT,))
    writer = Client("demo", "secret", (auth.REDIRECT,), jobs=True)
    reader.save_token("read")
    with pytest.raises(DriveError, match="login --jobs"):
        writer.session()

    def callback(url, state):
        assert set(parse_qs(urlsplit(url).query)["scope"][0].split()) == {
            SCOPE,
            FILE_SCOPE,
        }
        return "test-code"

    monkeypatch.setattr(auth, "receive_code", callback)
    monkeypatch.setattr(
        auth.OAuth2Session,
        "fetch_token",
        lambda *a, **kw: {"refresh_token": "write", "scope": [SCOPE]},
    )
    with pytest.raises(DriveError, match="권한"):
        writer.login()
    writer.save_token("write")
    with writer.session() as w, reader.session() as r:
        assert r.credentials.refresh_token == "read"
        assert w.credentials.refresh_token == "write"
        assert w.credentials.scopes == [SCOPE, FILE_SCOPE]
    monkeypatch.setenv("MODUTA_DRIVE_JOBS_REFRESH_TOKEN", "server")
    with writer.session() as w:
        assert w.credentials.refresh_token == "server"


class MemoryDrive:
    """Store file IDs independently of names, as Drive permits duplicate names."""

    def __init__(self):
        self.items = {}
        self.contents = {}
        self.can_add = True

    def send(self, request, **kwargs):
        target = urlsplit(request.url)
        params = parse_qs(target.query)
        url = request.url.split("?")[0]
        code = 200
        if url == FILES + "/generateIds":
            assert request.method == "GET" and "supportsAllDrives" not in params
            data = {"ids": [uuid4().hex]}
        elif request.method == "GET" and url == FILES + "/bike-test":
            data = {
                "name": "bike-ai",
                "mimeType": FOLDER,
                "capabilities": {"canAddChildren": self.can_add},
            }
        elif request.method == "GET" and url == FILES:
            parent = params["q"][0].split("'")[1]
            data = {
                "files": [
                    item for item in self.items.values() if item["parents"] == [parent]
                ]
            }
        elif request.method == "GET":
            assert params["alt"] == ["media"]
            data = self.contents[url.split("/")[-1]]
        elif url == FILES and request.method == "POST":
            data = json.loads(request.body)
            assert data["mimeType"] == FOLDER
            data["id"] = uuid4().hex
            self.items[data["id"]] = data
        else:
            assert url == UPLOAD and request.method == "POST"
            assert params["uploadType"] == ["multipart"]
            header = "Content-Type: " + request.headers["Content-Type"] + "\r\n\r\n"
            msg = BytesParser(policy=policy.default).parsebytes(
                header.encode() + request.body
            )
            metadata, content = list(msg.iter_parts())
            data = json.loads(metadata.get_payload(decode=True))
            if data["id"] in self.items:
                code = 409
            else:
                self.items[data["id"]] = data
                self.contents[data["id"]] = content.get_payload(decode=True)
        response = requests.Response()
        response.request = request
        response.status_code = code
        response._content = (
            data if isinstance(data, bytes) else json.dumps(data).encode()
        )
        response._content_consumed = True
        return response


@pytest.fixture
def memory(monkeypatch):
    drive = MemoryDrive()
    monkeypatch.setenv("MODUTA_DRIVE_FOLDER_ID", "bike-test")
    monkeypatch.setattr(
        requests.Session, "send", lambda session, *a, **kw: drive.send(*a, **kw)
    )
    return drive


@pytest.fixture
def store(memory):
    with AuthorizedSession(Credentials("token", scopes=[SCOPE, FILE_SCOPE])) as session:
        yield JobStore(session)


@pytest.fixture
def request_record(store):
    return Request(
        job_id=store.reserve(),
        worker_id="desktop",
        operator_id="tester",
        training=Training(
            algorithm="catboost",
            profile="features-holidays-weather",
            training_months=("2024-01", "2024-02"),
            validation_months=("2025-01",),
            title="서울 학습",
        ),
    )


def test_request_and_status(store, request_record, memory):
    job = request_record.job_id
    assert store.list_jobs("desktop") == [] and not memory.items
    store.submit(request_record)
    ((saved, initial),) = store.list_jobs("desktop")
    assert saved == request_record
    assert initial.revision == 0 and initial.progress == 0 and initial.state == "queued"
    assert not store.list_jobs("different")
    with pytest.raises(DriveError):
        store.get("different", job)
    with pytest.raises(Conflict):
        store.submit(request_record)
    with pytest.raises(DriveError):
        store.update("desktop", job, revision=0, state="succeeded", progress=100)
    store.update("desktop", job, revision=0, state="running", progress=10)
    with pytest.raises(Conflict):
        store.update("desktop", job, revision=0, state="running", progress=20)
    with pytest.raises(DriveError):
        store.update("desktop", job, revision=1, state="running", progress=5)
    with pytest.raises(DriveError, match="run_id"):
        store.update("desktop", job, revision=1, state="succeeded", progress=100)
    final = store.update(
        "desktop",
        job,
        revision=1,
        state="succeeded",
        progress=100,
        run_id="run-20261215-120000-12345678",
    )
    assert store.get("desktop", job) == (request_record, final)
    with pytest.raises(DriveError):
        store.update("desktop", job, revision=2, state="running", progress=0)
    assert len(memory.contents) == 3


def test_interrupted_submission_does_not_block_worker(store, request_record):
    store._path("desktop", request_record.job_id, create=True)
    assert store.list_jobs("desktop") == []
    store.submit(request_record)
    assert store.list_jobs("desktop")[0][0] == request_record


def test_concurrent_claim_uses_single_reserved_id(store, request_record):
    store.submit(request_record)
    folder = store._path("desktop", request_record.job_id)
    _, initial, slot = store._snapshot("desktop", request_record.job_id, folder)
    a = initial.advance(0, "running", 0, "첫 번째")
    b = initial.advance(0, "running", 0, "두 번째")
    store._append(folder, slot, a)
    with pytest.raises(Conflict):
        store._append(folder, slot, b)
    assert store.get("desktop", request_record.job_id)[1] == a


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_terminal_states(store, request_record, state):
    store.submit(request_record)
    job = request_record.job_id
    store.update("desktop", job, revision=0, state=state, progress=0, message="중단")
    assert store.get("desktop", job)[1].state == state
    with pytest.raises(DriveError):
        store.update("desktop", job, revision=1, state="running", progress=1)


@pytest.mark.parametrize(
    "values",
    [
        {"profile": "../other"},
        {"algorithm": "shell"},
        {"command": "anything"},
        {"training_months": ("2025-02",)},
        {"validation_months": ("2025-00",)},
        {"training_months": ("2024-01", "2024-01")},
    ],
)
def test_reject_invalid_training(request_record, values):
    with pytest.raises(ValidationError):
        Training.model_validate(request_record.training.model_dump() | values)


def test_permission_and_traversal(memory, store):
    with AuthorizedSession(Credentials("token", scopes=[SCOPE])) as session:
        with pytest.raises(DriveError, match="login --jobs"):
            JobStore(session).reserve()
        memory.can_add = False
        session.credentials = Credentials("token", scopes=[SCOPE, FILE_SCOPE])
        with pytest.raises(DriveError, match="편집 권한"):
            JobStore(session).reserve()
    with pytest.raises(ValidationError):
        store.list_jobs("../raw")
    assert not memory.items


def test_reject_tampering_and_duplicates(memory, store, request_record):
    store.submit(request_record)
    item_id = request_record.job_id.removeprefix("job-")
    memory.contents[item_id] = b"{}"
    with pytest.raises(DriveError, match="변경"):
        store.get("desktop", request_record.job_id)
    folder = next(x for x in memory.items.values() if x["name"] == "jobs")
    memory.items["other"] = dict(folder, id="other")
    with pytest.raises(DriveError, match="중복"):
        store.submit(request_record)


def test_probe_cli(monkeypatch, memory, capsys):
    monkeypatch.setattr(
        Client, "load", classmethod(lambda cls, **kw: Client("d", "s", (), **kw))
    )
    monkeypatch.setattr(
        Client,
        "session",
        lambda self: AuthorizedSession(Credentials("test", scopes=self.scopes)),
    )
    monkeypatch.setattr(
        "sys.argv", ["jobs", "probe", "--worker", "drive-check", "--operator", "tester"]
    )
    jobs.main()
    assert '"progress": 100' in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["jobs", "list", "--worker", "drive-check"])
    jobs.main()
    assert "probe tester succeeded" in capsys.readouterr().out
