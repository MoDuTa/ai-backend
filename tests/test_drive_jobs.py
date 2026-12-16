"""계정 연결 없이 실제 OAuth 코드와 Drive multipart 요청 형식을 검사한다."""

import json
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from email import policy
from email.parser import BytesParser
from threading import Barrier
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
            data.setdefault("id", uuid4().hex)
            if self.items.setdefault(data["id"], data) is not data:
                code = 409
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
    store.initialize("desktop")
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
    assert store.list_jobs("desktop") == [] and len(memory.items) == 2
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
    store._append(folder["id"], slot, a)
    with pytest.raises(Conflict):
        store._append(folder["id"], slot, b)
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
        {"validation_months": ("2025-01", "2025-03")},
        {"title": "가" * 81},
        {"title": "탭\t"},
        {"title": "\n제목"},
        {"title": "첫\u2028줄"},
        {"training_months": ("2024-01", "2024-01")},
    ],
)
def test_reject_invalid_training(request_record, values):
    with pytest.raises(ValidationError):
        Training.model_validate(request_record.training.model_dump() | values)


@pytest.mark.parametrize(
    ("title", "months"),
    [
        ("가" * 81, ["2025-01"]),
        ("첫\t줄", ["2025-01"]),
        ("정상", ["2025-01", "2025-03"]),
    ],
)
def test_invalid_cli_request_rejected_before_reserving(title, months):
    args = Namespace(
        action="submit",
        worker="desktop",
        title=title,
        algorithm="lightgbm",
        profile="features-base",
        train=["2024-01"],
        validate=months,
        job=None,
        operator="member",
    )
    with pytest.raises(ValidationError):
        jobs.execute(None, args)


def test_valid_title_and_cross_year_validation(request_record):
    title = "가" * 77 + "👩‍💻"
    spec = Training.model_validate(
        request_record.training.model_dump()
        | {
            "title": "  " + title + " ",
            "training_months": ("2024-01", "2024-03"),
            "validation_months": ("2024-12", "2025-01"),
        }
    )
    assert spec.title == title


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
    item_id = store._request_id(store._path("desktop", request_record.job_id))
    memory.contents[item_id] = b"{}"
    with pytest.raises(DriveError, match="변경"):
        store.get("desktop", request_record.job_id)
    folder = next(x for x in memory.items.values() if x["name"] == "jobs")
    memory.items["other123456"] = dict(folder, id="other123456", appProperties={})
    with pytest.raises(DriveError, match="앱에서"):
        store.submit(request_record)


def test_missing_pc_requires_single_setup(memory, store, request_record):
    before = dict(memory.items)
    with pytest.raises(DriveError, match="init --worker laptop"):
        store.submit(request_record.model_copy(update={"worker_id": "laptop"}))
    assert memory.items == before
    assert store.initialize("desktop") == store._worker("desktop")
    assert memory.items == before


@pytest.mark.parametrize("retry", [True, False])
def test_simultaneous_first_requests(memory, store, request_record, retry):
    barrier = Barrier(2, timeout=5)
    area = store._worker("desktop")
    second = (
        request_record
        if retry
        else request_record.model_copy(update={"job_id": store.reserve()})
    )

    def submit(record):
        with AuthorizedSession(
            Credentials("token", scopes=[SCOPE, FILE_SCOPE])
        ) as session:
            writer = JobStore(session)
            children = writer._children

            def simultaneous(parent):
                items = list(children(parent))
                if parent == area and not items:
                    barrier.wait()
                return items

            writer._children = simultaneous
            try:
                writer.submit(record)
            except Conflict:
                return False
            return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, [request_record, second]))
    assert sum(results) == (1 if retry else 2)
    assert (
        len([item for item in memory.items.values() if item["name"] == "desktop"]) == 1
    )
    assert len(list(store._children(area))) == sum(results)
    assert {r.job_id for r, _ in store.list_jobs("desktop")} == {
        request_record.job_id,
        second.job_id,
    }


def test_recover_legacy_job_and_empty_duplicate(memory, store, request_record):
    area = store._worker("desktop")
    legacy = uuid4().hex
    memory.items[legacy] = dict(
        memory.items[area], id=legacy, parents=[area], name=request_record.job_id
    )
    store._append(legacy, request_record.job_id.removeprefix("job-"), request_record)
    extra = uuid4().hex
    memory.items[extra] = dict(memory.items[area], id=extra)
    assert store.initialize("desktop") == area
    assert store.list_jobs("desktop")[0][0] == request_record
    assert (
        store.update(
            "desktop", request_record.job_id, revision=0, state="running", progress=3
        ).progress
        == 3
    )
    # 두 폴더 모두 내용이 있으면 임의로 하나를 선택하거나 삭제하지 않는다.
    other = uuid4().hex
    memory.items[other] = dict(memory.items[legacy], id=other, parents=[extra])
    before = dict(memory.items)
    with pytest.raises(DriveError, match="중복"):
        store.list_jobs("desktop")
    assert memory.items == before


def test_probe_cli(monkeypatch, memory, capsys):
    monkeypatch.setattr(
        Client, "load", classmethod(lambda cls, **kw: Client("d", "s", (), **kw))
    )
    monkeypatch.setattr(
        Client,
        "session",
        lambda self: AuthorizedSession(Credentials("test", scopes=self.scopes)),
    )
    monkeypatch.setattr("sys.argv", ["jobs", "init", "--worker", "drive-check"])
    jobs.main()
    monkeypatch.setattr(
        "sys.argv", ["jobs", "probe", "--worker", "drive-check", "--operator", "tester"]
    )
    jobs.main()
    assert '"progress": 100' in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["jobs", "list", "--worker", "drive-check"])
    jobs.main()
    assert "probe tester succeeded" in capsys.readouterr().out


def test_rollback_only_sees_compatible_jobs(store, request_record, memory):
    from ai_backend.drive.job_schema import Build

    store.submit(request_record)
    store.update(
        "desktop", request_record.job_id, revision=0, state="running", progress=1
    )
    probe = request_record.model_copy(
        update={"job_id": store.reserve(), "kind": "probe", "training": None}
    )
    store.submit(probe)
    for extra in (
        {"metric": "rmse"},
        {"settings": {"rounds": 2}},
        {"description": "설명"},
        {"tuning_months": ("2024-12",)},
    ):
        spec = type(request_record.training)(
            **(request_record.training.model_dump() | extra)
        )
        store.submit(
            request_record.model_copy(
                update={"job_id": store.reserve(), "training": spec}
            )
        )
    task = request_record.model_copy(
        update={
            "job_id": store.reserve(),
            "kind": "task",
            "training": None,
            "operation": Build(months=("2024-01",), features=()),
        }
    )
    store.submit(task)
    store.update("desktop", task.job_id, revision=0, state="running", progress=1)
    store.update(
        "desktop",
        task.job_id,
        revision=1,
        state="succeeded",
        progress=100,
        result={"rows": 4},
    )
    assert len(store.list_jobs("desktop")) == 7
    area = store._worker("desktop")
    visible = [
        d for d in store._children(area) if d["appProperties"]["modutaJobs"] == "1"
    ]
    assert {d["name"] for d in visible} == {request_record.job_id, probe.job_id}
    for folder in visible:
        for item in store._children(folder["id"]):
            data = json.loads(memory.contents[item["id"]])
            if item["name"] == "request.json":
                assert set(data) == {
                    "version",
                    "job_id",
                    "worker_id",
                    "operator_id",
                    "created_at",
                    "kind",
                    "training",
                }
                if data["training"] is not None:
                    assert set(data["training"]) == {
                        "region",
                        "algorithm",
                        "profile",
                        "training_months",
                        "validation_months",
                        "title",
                    }
            else:
                assert "result" not in data
