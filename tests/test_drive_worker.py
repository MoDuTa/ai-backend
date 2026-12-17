"""격리된 Drive와 소형 월별 Parquet으로 실제 Worker 실행을 검증한다."""

import json
import re
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from google.auth.transport.requests import AuthorizedSession
from google.oauth2.credentials import Credentials
from test_drive_jobs import MemoryDrive
from test_model_c_training import make_training_fixture

from ai_backend.drive import worker
from ai_backend.drive.auth import FILE_SCOPE, SCOPE
from ai_backend.drive.client import FOLDER
from ai_backend.drive.job_schema import Request, Training
from ai_backend.drive.training_requests import TrainingStore
from ai_backend.drive.worker import Worker
from ai_backend.features.data_versions import checksum
from ai_backend.training import worker_model
from ai_backend.training.model_catalog import read_model_run


class TestStoreStub(TrainingStore):
    __test__ = False

    def _list_items(self, query, fields):
        # 테스트용 REST 저장소는 단일 부모만 지원한다. 학습셋의 다중 부모 조회도 재현한다.
        if "sha256Checksum" in fields:
            parents = re.findall(r"'([^']+)' in parents", query)
            for item in self.memory.items.values():
                if item["parents"][0] in parents:
                    yield item
            return
        yield from super()._list_items(query, fields)

    def sync_folder(self, path, parent=None):
        file_id = uuid4().hex
        folder = path.is_dir()
        self.memory.items[file_id] = {
            "parents": [parent or self.root],
            "id": file_id,
            "name": path.name,
            "mimeType": FOLDER if folder else "application/octet-stream",
            "size": str(path.stat().st_size),
            "sha256Checksum": None if folder else checksum(path),
        }
        if folder:
            for child in path.iterdir():
                self.sync_folder(child, file_id)


@pytest.fixture
def pc(tmp_path, monkeypatch):
    monkeypatch.setenv("MODUTA_DRIVE_FOLDER_ID", "bike-test")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    drive = tmp_path / "bike-ai"
    (drive / "training_sets").mkdir(parents=True)
    with AuthorizedSession(Credentials("test", scopes=[SCOPE, FILE_SCOPE])) as session:
        memory = MemoryDrive()
        monkeypatch.setattr(session, "send", memory.send)
        store = TestStoreStub(session)
        store.memory = memory
        yield Worker(store, "desktop", drive, tmp_path / "models", tmp_path / "mlflow")


def restart(pc):
    return Worker(pc.store, pc.id, pc.drive, pc.models, pc.tracking)


def submit(pc, *, device="desktop", kind="train", sync=True, algorithm="lightgbm"):
    request = Request(
        job_id=pc.store.reserve(),
        worker_id=device,
        operator_id="member-a",
        kind=kind,
        training=Training(
            algorithm=algorithm,
            profile="features-base",
            training_months=("2024-01",),
            validation_months=("2024-02",),
            title="소형 학습",
        )
        if kind == "train"
        else None,
    )
    pc.store.initialize(device)
    pc.store.submit(request)
    if sync:
        folder = pc.drive / "jobs" / request.worker_id / request.job_id
        folder.mkdir(parents=True)
        (folder / "request.json").write_text(
            request.model_dump_json(), encoding="utf-8"
        )
    return request


def datasets(pc):
    source, _ = make_training_fixture(pc.drive)
    destination = pc.drive / "training_sets"
    (source / "features-base").rename(destination / "features-base")
    for folder in (destination / "features-base").iterdir():
        path = folder / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["month"] = folder.name
        path.write_text(json.dumps(manifest), encoding="utf-8")
    pc.store.sync_folder(destination)


@pytest.mark.parametrize(
    "algorithm", ["lightgbm", "catboost", "xgboost", "random_forest"]
)
def test_train_publish_and_confirm_after_restart(pc, monkeypatch, algorithm):
    datasets(pc)
    req = submit(pc, algorithm=algorithm)

    def status():
        return pc.store.get(pc.id, req.job_id)[1]

    # 게시가 한 번 실패해도 재실행 시 학습과 MLflow 실행은 한 번뿐이어야 한다.
    publish = worker_model.publish_run
    with monkeypatch.context() as patch:

        def offline(*args):
            raise OSError("Drive offline")

        patch.setattr(worker_model, "publish_run", offline)
        with pytest.raises(OSError, match="offline"):
            pc.poll()
    assert status().progress == 95 and pc.receipt.exists()
    run_id = pc.active.run_id
    monkeypatch.setattr(worker_model, "train", lambda *a: pytest.fail("중복 학습"))
    assert restart(pc).poll() == "sync"
    assert status().progress == 99
    assert publish is worker_model.publish_run
    shared = pc.drive / "models" / algorithm / run_id
    model = read_model_run(shared, "Drive")
    assert model.algorithm == algorithm
    assert model.manifest["operator_id"] == "member-a"
    assert model.manifest["run_title"] == "소형 학습"
    assert len(model.manifest["models"]) == 4
    assert (shared / "run.json").is_file()
    assert (
        json.loads((shared / "artifacts/metrics.json").read_bytes())["run_id"] == run_id
    )
    pc.store.sync_folder(pc.drive / "models")
    remote = next(
        f for f in pc.store.memory.items.values() if f["name"] == "metrics.json"
    )
    digest = remote["sha256Checksum"]
    remote["sha256Checksum"] = "0" * 64
    assert restart(pc).poll() == "sync"
    remote["sha256Checksum"] = digest
    assert restart(pc).poll() == "succeeded"
    assert status().run_id == run_id and status().progress == 100
    assert not pc.receipt.exists()
    assert restart(pc).poll() == "idle"
    updates = sorted(
        json.loads(b)["progress"]
        for b in pc.store.memory.contents.values()
        if "progress" in json.loads(b)
    )
    assert updates == [1, 10, 28, 46, 64, 85, 90, 95, 99, 100]


@pytest.mark.parametrize(
    "changes", [{"title": "가" * 81}, {"validation_months": ("2024-02", "2024-04")}]
)
def test_old_invalid_request_only_fails_its_own_job(pc, changes, monkeypatch):
    # 기존 v1 형식으로 직접 기록해 새 등록 검사를 거치지 않았던 요청을 재현한다.
    pc.store.initialize(pc.id)
    req = Request(
        job_id=pc.store.reserve(),
        worker_id=pc.id,
        operator_id="member",
        training=Training(
            algorithm="lightgbm",
            profile="features-base",
            training_months=("2024-01",),
            validation_months=("2024-02",),
        ),
    )
    old = req.model_copy(update={"training": req.training.model_copy(update=changes)})
    with pytest.raises(ValueError):
        pc.store.submit(old)
    item = pc.store._path(pc.id, old.job_id, create=True)
    pc.store._append(item["id"], pc.store._request_id(item), old)
    local = pc.drive / "jobs" / pc.id / old.job_id / "request.json"
    local.parent.mkdir(parents=True)
    local.write_bytes(old.model_dump_json().encode())
    next_request = submit(pc)
    monkeypatch.setattr(
        pc.store, "input_versions", lambda *_: pytest.fail("잘못된 요청의 입력 조회")
    )
    assert pc.poll() == "failed"
    assert pc.store.get(pc.id, old.job_id)[1].state == "failed"
    assert restart(pc).queued() == [next_request]
    assert len(pc.store.list_jobs(pc.id)) == 2


def test_filter_wait_busy_and_missing_dataset(pc, monkeypatch):
    submit(pc, kind="probe")
    other = submit(pc, device="laptop")
    assert pc.poll() == "idle"
    req = submit(pc, sync=False)
    assert pc.poll() == "waiting"

    @contextmanager
    def busy():
        raise FileExistsError
        yield

    with monkeypatch.context() as patch:
        patch.setattr(worker, "local_job", busy)
        assert pc.poll() == "busy"
    assert pc.store.get(pc.id, req.job_id)[1].state == "queued"
    source = pc.drive / "jobs" / pc.id / req.job_id / "request.json"
    source.parent.mkdir(parents=True)
    source.write_text(req.model_dump_json(), encoding="utf-8")
    assert pc.poll() == "failed"
    assert pc.store.get(pc.id, req.job_id)[1].state == "failed"
    assert pc.store.get("laptop", other.job_id)[1].state == "queued"
    assert pc.poll() == "idle"


@pytest.fixture
def clock(monkeypatch):
    # 다른 라이브러리의 시계와 실제 대기 시간을 건드리지 않는다.
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: clock.now))
    return clock


def test_sync_timeout_survives_restart_and_next_job_trains(pc, clock):
    datasets(pc)
    blocked = submit(pc, sync=False)
    ready = submit(pc)
    assert pc.poll() == "waiting"
    clock.now += 599
    assert pc.poll() == "waiting"
    pc = restart(pc)
    clock.now += 1
    assert pc.poll() == "failed"
    status = pc.store.get(pc.id, blocked.job_id)[1]
    assert (status.state, status.progress, status.revision) == ("failed", 0, 1)
    assert "request.json" in status.message and "600초" in status.message
    assert not pc.receipt.exists() and not pc.wait_record.exists()
    assert pc.store.get(pc.id, ready.job_id)[1].state == "queued"
    assert pc.poll() == "sync"
    assert pc.active.request == ready
    pc.store.sync_folder(pc.drive / "models")
    assert pc.poll() == "succeeded"


def test_sync_timeout_defers_when_local_drive_is_unavailable(pc, clock):
    first = submit(pc, sync=False)
    second = submit(pc, sync=False)
    assert pc.poll() == "waiting"
    clock.now += 700
    assert pc.poll() == "waiting"
    assert pc.queued() == [first, second]
    folder = pc.drive / "jobs" / pc.id / second.job_id
    folder.mkdir(parents=True)
    (folder / "request.json").write_bytes(second.model_dump_json().encode())
    (pc.drive / "training_sets").rename(pc.drive / "offline")
    assert pc.poll() == "waiting"
    assert pc.queued() == [first, second]
    (pc.drive / "offline").rename(pc.drive / "training_sets")
    assert pc.poll() == "failed"
    assert pc.queued() == [second]


def test_synced_request_wins_at_deadline(pc, clock, monkeypatch):
    req = submit(pc, sync=False)
    assert pc.poll() == "waiting"
    clock.now += 600
    folder = pc.drive / "jobs" / pc.id / req.job_id
    folder.mkdir(parents=True)
    (folder / "request.json").write_bytes(req.model_dump_json().encode())
    monkeypatch.setattr(pc, "_process", lambda: "claimed")
    assert pc.poll() == "claimed"
    assert pc.active.request == req
    assert not pc.wait_record.exists()


@pytest.mark.parametrize("state", ["cancelled", "running"])
def test_timeout_does_not_overwrite_another_writer(pc, clock, monkeypatch, state):
    req = submit(pc, sync=False)
    (pc.drive / "jobs" / pc.id / req.job_id).mkdir(parents=True)
    assert pc.poll() == "waiting"
    clock.now += 600
    update = pc.store.update

    def race(worker_id, job_id, **options):
        update(worker_id, job_id, revision=0, state=state, progress=0)
        return update(worker_id, job_id, **options)

    monkeypatch.setattr(pc.store, "update", race)
    assert pc.poll() == "retry"
    assert pc.store.get(pc.id, req.job_id)[1].state == state
    assert pc.poll() == "idle"


def test_basic_receipt_remains_readable_after_rollback(pc):
    from ai_backend.drive.job_store import record_bytes

    req = submit(pc)
    pc.active = worker.Active(request=req, run_id="run-20241212-123456-12345678")
    # 이전 개발 버전의 기본 학습 기록도 재시작 시 v1 형식으로 되돌린다.
    pc.receipt.parent.mkdir(parents=True, exist_ok=True)
    pc.receipt.write_text(pc.active.model_dump_json(), encoding="utf-8")
    restored = restart(pc)
    restored._restore(restored.receipt)
    for phase in ("claim", "training", "publish", "sync", "failed"):
        if phase != "claim":
            restored._save(phase)
        saved = json.loads(pc.receipt.read_bytes())
        assert set(saved) == {"request", "run_id", "phase", "checksums", "error"}
        assert saved["request"] == json.loads(record_bytes(req))
        assert saved["phase"] == phase
        assert not pc.extended_receipt.exists()
        assert worker.Active.read_saved(pc.receipt.read_bytes()) == restored.active


@pytest.mark.parametrize("confirmed", [True, False])
def test_damaged_past_publication_status_and_rollback(
    pc, monkeypatch, clock, confirmed
):
    req = submit(pc)
    pc.active = worker.Active(request=req, run_id="run-20241212-123456-12345678")
    hashes = {"run.json": "a" * 64}
    pc._save("sync", checksums=hashes)
    for revision in range(2):
        status = pc.store.update(
            pc.id, req.job_id, revision=revision, state="running", progress=99
        )
    old = next(
        item
        for item in pc.store.memory.items.values()
        if item["name"] == "status-000001.json"
    )
    pc.store.memory.contents[old["id"]] = b"damaged"
    clock.now = status.updated_at.timestamp() + pc.publish_timeout
    monkeypatch.setattr(pc.store, "published", lambda *args: confirmed)
    fresh = restart(pc)
    if confirmed:
        assert fresh.poll() == "succeeded"
    else:

        def stop_before_cleanup():
            raise KeyboardInterrupt

        monkeypatch.setattr(fresh, "_finish", stop_before_cleanup)
        with pytest.raises(KeyboardInterrupt):
            fresh.poll()
        assert pc.store.get(pc.id, req.job_id)[1].state == "failed"
        # 구버전이 종료된 원본을 정리하더라도 독립 사본이 남아야 한다.
        backup = pc.models / ".publication-timeouts" / f"{req.job_id}.json"
        assert worker.Active.read_saved(backup.read_bytes()).checksums == hashes
        assert pc.receipt.exists()
        assert restart(pc).poll() == "failed"
        saved = pc.models / ".publication-timeouts" / f"{req.job_id}.json"
        assert worker.Active.read_saved(saved.read_bytes()).checksums == hashes
    assert restart(pc).poll() == "idle"


def test_timeout_retries_failed_status_write(pc, clock, monkeypatch):
    req = submit(pc, sync=False)
    (pc.drive / "jobs" / pc.id / req.job_id).mkdir(parents=True)
    assert pc.poll() == "waiting"
    clock.now += 600

    def offline(*args, **options):
        raise worker.DriveError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(pc.store, "update", offline)
        with pytest.raises(worker.DriveError, match="offline"):
            pc.poll()
    assert pc.queued() == [req]
    assert restart(pc).poll() == "failed"
    assert pc.store.get(pc.id, req.job_id)[1].state == "failed"


def test_wait_time_is_per_request_and_configurable(pc, clock):
    first = submit(pc, sync=False)
    second = submit(pc, sync=False)
    (pc.drive / "jobs" / pc.id / second.job_id).mkdir(parents=True)
    pc = Worker(
        pc.store, pc.id, pc.drive, pc.models, pc.tracking, request_sync_timeout=5
    )
    assert pc.poll() == "waiting"
    clock.now += 60
    pc.store.update(pc.id, first.job_id, revision=0, state="cancelled", progress=0)
    assert pc.poll() == "waiting"
    clock.now += 5
    assert pc.poll() == "failed"
    assert "5초" in pc.store.get(pc.id, second.job_id)[1].message


def test_only_winner_trains(pc, monkeypatch):
    req = submit(pc)
    update = pc.store.update

    def race(worker_id, job_id, **options):
        update(
            worker_id,
            job_id,
            revision=0,
            state="running",
            progress=1,
            message="다른 실행",
        )
        return update(worker_id, job_id, **options)

    monkeypatch.setattr(pc.store, "update", race)
    monkeypatch.setattr(worker_model, "train", lambda *a: pytest.fail("중복 실행"))
    assert pc.poll() == "running"
    assert not pc.receipt.exists()
    assert pc.poll() == "idle"
    assert pc.store.get(pc.id, req.job_id)[1].message == "다른 실행"


def test_cancel_during_fit_blocks_publication(pc, monkeypatch):
    req = submit(pc)
    monkeypatch.setattr(pc.store, "input_versions", lambda _: {})

    def cancel(*args):
        pc.store.update(pc.id, req.job_id, revision=1, state="cancelled", progress=1)

    monkeypatch.setattr(worker_model, "train", cancel)
    monkeypatch.setattr(
        worker_model, "publish", lambda *a: pytest.fail("취소 이후 게시")
    )
    assert pc.poll() == "cancelled"
    assert not pc.receipt.exists()


def test_interrupted_training_does_not_restart(pc, monkeypatch):
    req = submit(pc)
    monkeypatch.setattr(pc.store, "input_versions", lambda _: {})

    def die(*args):
        raise SystemExit(42)

    monkeypatch.setattr(worker_model, "train", die)
    with pytest.raises(SystemExit):
        pc.poll()
    assert restart(pc).poll() == "failed"
    assert pc.store.get(pc.id, req.job_id)[1].state == "failed"


def test_stale_input_rejected_before_training(pc, monkeypatch):
    datasets(pc)
    submit(pc)
    manifest = pc.drive / "training_sets/features-base/2024-01/manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        worker_model,
        "train_model_c",
        lambda *a, **kw: pytest.fail("잘못된 데이터 사용"),
    )
    assert pc.poll() == "failed"
    assert not (pc.drive / "models").exists()


def test_once_and_check(pc):
    req = submit(pc)
    flags = SimpleNamespace(once=True, check=True, poll_seconds=1, sync_timeout=0)
    assert worker.run(pc, flags) == 0
    assert pc.store.get(pc.id, req.job_id)[1].state == "queued"
    flags.check = False
    assert worker.run(pc, flags) == 1
    assert worker.run(pc, flags) == 0


def _expiring_basic(pc, clock, monkeypatch):
    req = submit(pc)
    pc.active = worker.Active(request=req, run_id="run-20241212-123456-12345678")
    pc._save("sync", checksums={"run.json": "b" * 64})
    status = pc.store.update(
        pc.id, req.job_id, revision=0, state="running", progress=99
    )
    clock.now = status.updated_at.timestamp() + pc.publish_timeout
    monkeypatch.setattr(pc.store, "published", lambda *args: False)
    return req


def test_timeout_locked_backups_and_original_allow_next_job(pc, clock, monkeypatch):
    from pathlib import Path

    req = _expiring_basic(pc, clock, monkeypatch)
    before = pc.receipt.read_bytes()
    archive, fallback = pc._timeout_paths()
    original = Path.replace

    def locked(path, target):
        if path == pc.receipt or target in {archive, fallback}:
            raise PermissionError("locked")
        return original(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", locked)
        patch.setattr(
            Path, "rename", lambda *_: pytest.fail("기본 기록은 먼저 이동하지 않습니다")
        )
        assert pc.poll() == "failed"
        assert pc.store.get(pc.id, req.job_id)[1].state == "failed"
        second = submit(pc)
        assert pc.poll() == "failed"
        assert pc.store.get(pc.id, second.job_id)[1].state == "failed"
        assert pc.receipt.read_bytes() == before
    assert restart(pc).poll() == "failed"
    assert archive.read_bytes() == before


def test_timeout_before_terminal_write_keeps_v1_receipt(pc, clock, monkeypatch):
    req = _expiring_basic(pc, clock, monkeypatch)
    before = pc.receipt.read_bytes()
    with monkeypatch.context() as patch:

        def offline(*args, **kwargs):
            raise worker.DriveError("offline")

        patch.setattr(pc.store, "update", offline)
        with pytest.raises(worker.DriveError, match="offline"):
            pc.poll()
    assert pc.store.get(pc.id, req.job_id)[1].state == "running"
    assert pc.receipt.read_bytes() == before
    assert "result" not in json.loads(before)
    assert restart(pc).poll() == "failed"


def test_current_worker_recovers_pending_basic_job_before_rollback(
    pc, clock, monkeypatch
):
    from pathlib import Path

    _expiring_basic(pc, clock, monkeypatch)
    before = pc.receipt.read_bytes()
    archive, _ = pc._timeout_paths()
    original = Path.replace

    def locked(path, target):
        if path == pc.receipt:
            raise PermissionError("locked")
        return original(path, target)

    def stop_training(*args):
        raise SystemExit(42)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", locked)
        assert pc.poll() == "failed"
        assert archive.read_bytes() == pc.receipt.read_bytes() == before
        second = submit(pc)
        patch.setattr(pc.store, "input_versions", lambda _: {})
        patch.setattr(worker_model, "train", stop_training)
        with pytest.raises(SystemExit):
            pc.poll()
        pending = pc.pending_receipt()
        assert pending != pc.receipt
        assert pending.name.endswith(f"-pending-{second.job_id}.json")
        assert pc.store.get(pc.id, second.job_id)[1].state == "running"

    # 잠금 해제 후에는 이전 종료 기록과 후속 처리 기록을 각각 인수해야 한다.
    restored = restart(pc)
    assert restored.poll() == "failed"
    assert restored.pending_receipt() == pending
    assert restored.poll() == "failed"
    assert restored.store.get(pc.id, second.job_id)[1].state == "failed"
    assert restored.pending_receipt() is None
    assert archive.read_bytes() == before
