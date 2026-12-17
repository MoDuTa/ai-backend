"""격리된 Drive에서 원격 명령 경계, 실제 집계와 게시, 정책 결과를 검증한다."""

import json
from contextlib import nullcontext

import pytest
from prefect.testing.utilities import prefect_test_harness
from test_drive_worker import datasets, restart
from test_drive_worker import pc as pc  # noqa: PLC0414
from test_training_workflow import write_workflow_inputs

from ai_backend.drive import remote_replay
from ai_backend.drive.auth import DriveError
from ai_backend.drive.job_schema import (
    Build,
    Evaluate,
    Pipeline,
    Policy,
    Preview,
    Register,
    Replay,
    Request,
    Resume,
    Training,
    Tune,
)
from ai_backend.features.registry import RENTAL_COUNTS, STATION_SNAPSHOTS
from ai_backend.simulation.seoul import HISTORY, INVENTORY


def enqueue(pc, operation=None, *, training=None):
    req = Request(
        job_id=pc.store.reserve(),
        worker_id=pc.id,
        operator_id="team@example.com",
        kind="train" if training else "task",
        training=training,
        operation=operation,
    )
    pc.store.initialize(pc.id)
    pc.store.submit(req)
    folder = pc.drive / "jobs" / pc.id / req.job_id
    folder.mkdir(parents=True)
    (folder / "request.json").write_text(req.model_dump_json(), encoding="utf-8")
    return req


def execute(pc, op):
    req = enqueue(pc, op)
    assert pc.poll() == "succeeded"
    saved, state = pc.store.get(pc.id, req.job_id)
    assert req == saved and state.progress == 100 and state.result
    return req, state.result


@pytest.mark.parametrize(
    "file",
    [
        "./regions/seoul/raw/x.csv",
        "raw//x.csv",
        "../a.csv",
        "jobs/x/request.json",
        "data/dem.csv",
        "raw/../x.csv",
        "regions/daejeon/raw/a.csv",
        "raw/.env",
        "raw/a.py",
    ],
)
def test_invalid_file(file):
    with pytest.raises(ValueError):
        Preview(file=file)


def test_web_task_validation():
    with pytest.raises(ValueError):
        Pipeline(
            training_months=("2024-05",),
            validation_months=("2024-05",),
            algorithm="lightgbm",
            features=(),
        )
    with pytest.raises(ValueError):
        Evaluate(
            run_id="run-20220101-000000-11111111",
            algorithm="lightgbm",
            months=("2024-01", "2024-03"),
            kind="independent_test",
        )
    with pytest.raises(ValueError):
        Replay(day="2025-02-29")
    with pytest.raises(ValueError):
        Training(
            algorithm="lightgbm",
            profile="features-base",
            training_months=("2024-01",),
            validation_months=("2024-02",),
            settings={"bad": 1},
        )


@pytest.mark.parametrize(
    "change",
    [
        {"label": "가" * 81},
        {"label": " "},
        {"files": ("raw/a.csv", "raw/b.parquet")},
        {"files": ("raw/a.csv", "raw/a.csv")},
        {"values": ("ID",)},
        {"files": ("./regions/seoul/raw/x.csv",)},
    ],
)
def test_registration_checks_before_submission(change):
    fields = {
        "region": "seoul",
        "label": "측정값",
        "files": ("raw/a.csv", "raw/b.csv.gz"),
        "scope": "station",
        "keys": ("id",),
        "available_column": "time",
        "values": ("value",),
        "max_age_minutes": 60,
    }
    Register(**fields)
    with pytest.raises(ValueError):
        Register(**(fields | change))


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("raw", [True, False])
def test_remote_srtm_respects_local_only_manifest(pc, region, raw):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.features.sharing_policy import SRTM_TABLES
    from ai_backend.preprocessing.seoul_srtm import RAW

    relative = next(x for x in SRTM_TABLES if region in x)
    table = pc.drive / relative
    table.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {"station_no": ["100"], "time": ["2024-01-01 00:00:00"], "value": [3]}
        ),
        table,
    )
    area = pc.drive if region == "seoul" else pc.drive / "regions" / region
    (area / RAW).mkdir(parents=True, exist_ok=True)
    report = (area / RAW if raw else table.parent) / "manifest.json"
    other = (table.parent if raw else area / RAW) / "manifest.json"
    other.write_text('{"local_only": false}')
    preview = Preview(region=region, file=relative)
    registration = Register(
        region=region,
        files=(relative,),
        label="입력",
        scope="station",
        keys=("station_no",),
        available_column="time",
        values=("value",),
        max_age_minutes=60,
    )
    for missing in (True, False):
        if not missing:
            report.write_text('{"local_only": true}')
        for task in (preview, registration):
            req = enqueue(pc, task)
            assert pc.poll() == "failed"
            assert pc.store.get(pc.id, req.job_id)[1].result is None
        assert not list(
            (pc.drive / "regions" / region / "config" / "custom_features").glob(
                "*.json"
            )
        )
    report.write_text('{"local_only": false}')
    assert execute(pc, preview)[1]["row"]["value"] == "3"
    assert execute(pc, registration)[1]["feature_id"].startswith("custom_")


def test_features_and_build(pc):
    write_workflow_inputs(pc.drive)
    relative = f"{RENTAL_COUNTS}/2024-06.parquet"
    _, preview = execute(pc, Preview(file=relative))
    assert preview["row"]["station_no"] == "1"
    _, registered = execute(
        pc,
        Register(
            region="seoul",
            label="수치",
            files=(relative,),
            scope="station",
            keys=("station_no",),
            available_column="bucket_start_kst",
            values=("return_count",),
            max_age_minutes=10,
        ),
    )
    assert registered["feature_id"].startswith("custom_")
    _, built = execute(pc, Build(months=("2024-06",), features=()))
    assert built["months"]["2024-06"]["rows"] > 0
    assert (pc.drive / "training_sets/features-base/2024-06/quality.json").is_file()


def test_tuning_command(pc, monkeypatch):
    from types import SimpleNamespace

    import pyarrow.parquet as pq

    from ai_backend.drive import worker
    from ai_backend.features.data_versions import checksum
    from ai_backend.training import worker_model
    from ai_backend.training.run_history import read_run_export
    from ai_backend.training.tuning_origin import origin_tags
    from ai_backend.ui.remote_dashboard import training_request
    from ai_backend.ui.training_settings_state import TrainingSettingsState

    datasets(pc)
    spec = Training(
        algorithm="lightgbm",
        profile="features-base",
        training_months=("2024-01",),
        validation_months=("2024-02",),
    )
    with prefect_test_harness():
        _, result = execute(
            pc,
            Tune(
                training=spec,
                trials=1,
                space={
                    "ranges": {"rounds": [2, 3]},
                    "fixed_settings": {"num_threads": 1},
                },
            ),
        )
    assert result["settings"]["rounds"] in (2, 3)
    assert result["ranking"][0]["trial"] == 0

    settings = TrainingSettingsState()
    fields = spec.model_dump(
        include={"metric", "profile", "training_months", "validation_months"}
    )

    def load(saved):
        settings.load_trial(
            spec.algorithm, saved["settings"], source=(spec.model_dump(), saved)
        )
        return training_request(settings, **fields)

    old = load({k: v for k, v in result.items() if k != "study_uuid"})
    assert old.tuning_reference is None and old.tuning_months == ("2024-02",)
    refit = load(result)
    changed = training_request(
        settings, **{**fields, "validation_months": ("2024-03",)}
    )
    assert changed.tuning_reference is None and changed.tuning_months == ("2024-02",)
    settings.set_value("rounds", 4)
    edited = training_request(settings, **fields)
    assert edited.tuning_reference is None and edited.tuning_months == ("2024-02",)
    assert refit.tuning_reference.trial_number == 0

    # 공유본을 찾을 수 없는 재학습은 일반 학습으로 바꿔서 실행하지 않는다.
    missing = load({**result, "share_digest": "0" * 64})
    failed = enqueue(pc, training=missing)
    with monkeypatch.context() as patch:
        clock = SimpleNamespace(now=1000.0)
        patch.setattr(worker, "time", SimpleNamespace(time=lambda: clock.now))
        assert pc.poll() == "waiting"
        clock.now += pc.request_sync_timeout
        assert restart(pc).poll() == "failed"
    status = pc.store.get(pc.id, failed.job_id)[1]
    assert (status.state, status.progress) == ("failed", 0)
    assert "Optuna Study" in status.message and not pc.wait_record.exists()

    folder = pc.drive / "tuning_studies" / result["study_uuid"] / result["share_digest"]
    summary = folder / "study.json"
    trials = folder / "trials.json"
    # 손상된 공유본과 잘못 지정한 Trial은 동기화 대기 대상으로 취급하지 않는다.
    original = trials.read_bytes()
    trials.write_bytes(original + b" ")
    damaged = enqueue(pc, training=refit)
    assert pc.poll() == "failed"
    assert pc.store.get(pc.id, damaged.job_id)[1].state == "failed"
    trials.write_bytes(original)
    wrong = refit.tuning_reference.model_copy(update={"trial_number": 99})
    enqueue(pc, training=refit.model_copy(update={"tuning_reference": wrong}))
    assert pc.poll() == "failed" and not pc.wait_record.exists()

    # 다른 PC에 요청 → 요약 → Trial 순으로 도착해도 같은 요청으로 한 번만 실행한다.
    req = enqueue(pc, training=refit)
    summary.rename(folder / "summary.tmp")
    trials.rename(folder / "trials.tmp")
    assert pc.poll() == "waiting"
    waiting = pc.wait_record.read_bytes()
    (folder / "summary.tmp").rename(summary)
    pc = restart(pc)
    assert pc.poll() == "waiting"
    assert pc.wait_record.read_bytes() == waiting
    assert pc.store.get(pc.id, req.job_id)[1].state == "queued"
    assert pc.pending_receipt() is None
    (folder / "trials.tmp").rename(trials)
    assert pc.poll() == "sync"
    assert pc.active.request == req and not pc.wait_record.exists()
    run_id = pc.active.run_id
    pc.store.sync_folder(pc.drive / "models")
    assert restart(pc).poll() == "succeeded"
    assert pc.store.get(pc.id, req.job_id)[0].training == refit
    shared = pc.drive / "models" / spec.algorithm / run_id
    manifest = json.loads((shared / "artifacts/manifest.json").read_bytes())
    origin = manifest["tuning_origin"]
    assert refit.tuning_reference.matches(origin)
    assert origin["study_uuid"] == result["study_uuid"]
    assert origin["share_digest"] == result["share_digest"]
    assert origin["training_settings"] == result["settings"]
    assert manifest["tuning_validation_months"] == ["2024-02"]
    assert origin["datasets"] == manifest["datasets"] and len(origin["datasets"]) == 2
    tags = read_run_export(shared)["tags"]
    assert origin_tags(origin).items() <= tags.items()

    # Drive와 PC가 같은 새 판본을 보고 있어도 원본 Study와 달라지면 재학습을 막는다.
    versions = pc.store.input_versions(refit)
    features = pc.drive / "training_sets/features-base/2024-01/features.parquet"
    pq.write_table(pq.read_table(features), features, compression="gzip")
    versions["2024-01"]["features.parquet"] = checksum(features)
    with pytest.raises(ValueError, match="원본 Study·Trial.*데이터 버전"):
        worker_model.train(
            req, None, pc.drive, pc.models, pc.tracking, versions, lambda _: None
        )


@pytest.mark.parametrize("result", [None, {}])
def test_task_success_needs_result(pc, result):
    req = enqueue(pc, Replay(day="2024-05-01"))
    pc.store.update(pc.id, req.job_id, revision=0, state="running", progress=1)
    with pytest.raises(DriveError, match="결과 본문"):
        pc.store.update(
            pc.id,
            req.job_id,
            revision=1,
            state="succeeded",
            progress=100,
            result=result,
        )
    assert pc.store.get(pc.id, req.job_id)[1].state == "running"


@pytest.mark.parametrize("confirmed", [True, False])
@pytest.mark.parametrize("resume", [True, False])
def test_publication_deadline_preserves_receipt_and_unblocks_queue(
    pc, monkeypatch, confirmed, resume
):
    from types import SimpleNamespace

    from ai_backend.drive import platform_tasks, worker
    from ai_backend.training import worker_model

    op = (
        Resume(job_id="job-0123456789")
        if resume
        else Pipeline(
            training_months=("2024-05",),
            validation_months=("2024-06",),
            algorithm="lightgbm",
            features=(),
        )
    )
    req = enqueue(pc, op)
    result = {"algorithm": "lightgbm", "run_id": "run-20261216-123456-00000001"}
    hashes = {"artifacts/metrics.json": "a" * 64}
    with monkeypatch.context() as patch:
        patch.setattr(platform_tasks, "execute", lambda *_: result)
        patch.setattr(worker_model, "publication_checksums", lambda _: hashes)
        assert pc.poll() == "sync"
    status = pc.store.get(pc.id, req.job_id)[1]
    deadline = status.updated_at.timestamp() + pc.publish_timeout
    for message in ("동기화 확인 중", "아직 확인 중"):
        status = pc.store.update(
            pc.id,
            req.job_id,
            revision=status.revision,
            state="running",
            progress=99,
            message=message,
        )
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: deadline - 1))
    assert restart(pc).poll() == "sync"
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: deadline))
    monkeypatch.setattr(pc.store, "published", lambda *_: confirmed)
    assert restart(pc).poll() == ("succeeded" if confirmed else "failed")
    status = pc.store.get(pc.id, req.job_id)[1]
    assert not pc.receipt.exists()
    if confirmed:
        assert status.result == result
    else:
        assert status.progress == 99 and status.result is None
        archive = pc.models / ".publication-timeouts" / f"{req.job_id}.json"
        saved = worker.Active.read_saved(archive.read_bytes())
        assert saved.result == result and saved.checksums == hashes
    (pc.drive / "raw").mkdir(exist_ok=True)
    (pc.drive / "raw/x.csv").write_text("value\n1\n")
    execute(pc, Preview(file="raw/x.csv"))


@pytest.mark.parametrize("locked", [False, True])
def test_timeout_archive_error_preserves_result_and_allows_next_task(
    pc, monkeypatch, locked
):
    from pathlib import Path
    from types import SimpleNamespace

    from ai_backend.drive import platform_tasks, worker
    from ai_backend.training import worker_model

    req = enqueue(pc, Resume(job_id="job-0123456789"))
    result = {"algorithm": "lightgbm", "run_id": "run-20261216-123456-00000001"}
    hashes = {"artifacts/metrics.json": "a" * 64}
    with monkeypatch.context() as patch:
        patch.setattr(platform_tasks, "execute", lambda *_: result)
        patch.setattr(worker_model, "publication_checksums", lambda _: hashes)
        assert pc.poll() == "sync"
    archive = pc.models / ".publication-timeouts"
    archive.touch()
    fallback = pc.models / f".publication-timeout-{req.job_id}.json"
    deadline = pc.status.updated_at.timestamp() + pc.publish_timeout
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: deadline))
    original = Path.replace

    def move(path, target):
        if locked and target == fallback:
            raise PermissionError("locked")
        return original(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", move)
        assert pc.poll() == "failed"
        assert pc.store.get(pc.id, req.job_id)[1].progress == 99
        (pc.drive / "raw").mkdir(exist_ok=True)
        (pc.drive / "raw/x.csv").write_text("value\n1\n")
        execute(pc, Preview(file="raw/x.csv"))
        saved = worker.Active.read_saved(
            (pc.extended_receipt if locked else fallback).read_bytes()
        )
        assert saved.result == result and saved.checksums == hashes

    archive.unlink()
    if locked:
        restored = restart(pc)
        assert restored.poll() == "failed"
        assert (
            worker.Active.read_saved((archive / f"{req.job_id}.json").read_bytes())
            == saved
        )
        assert restored.poll() == "idle"


def test_finished_receipt_delete_failure_does_not_block_next_request(pc, monkeypatch):
    from pathlib import Path

    (pc.drive / "raw").mkdir(exist_ok=True)
    (pc.drive / "raw/x.csv").write_text("value\n1\n")
    remove = Path.unlink

    def deny(path, *args, **kwargs):
        if path == pc.extended_receipt:
            raise PermissionError("locked")
        return remove(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", deny)
        first, _ = execute(pc, Preview(file="raw/x.csv"))
        saved = pc.extended_receipt.read_bytes()
        assert restart(pc).poll() == "succeeded"
        second, _ = execute(pc, Preview(file="raw/x.csv"))
        assert first != second and pc.extended_receipt.read_bytes() == saved
        assert pc.poll() == "idle"
        assert pc._deferred[pc.extended_receipt] == (first.job_id, "delete")
    restored = restart(pc)
    assert restored.poll() == "succeeded"
    assert not pc.extended_receipt.exists() and restored.poll() == "idle"


def test_progress_read_error_does_not_override_workflow_result(pc, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ai_backend.drive import remote_workflow as flow

    task = Pipeline(
        training_months=("2024-05",),
        validation_months=("2024-06",),
        algorithm="lightgbm",
        features=(),
    )
    pc.active = SimpleNamespace(request=enqueue(pc, task))
    job = SimpleNamespace(
        id="job",
        model_id="model",
        read=Mock(
            side_effect=[
                OSError("transient"),
                OSError("final read"),
                {"request": {"algorithm": "lightgbm"}, "attempt": 1, "steps": {}},
            ]
        ),
    )
    monkeypatch.setattr(flow, "create_workflow", lambda *_: job)
    monkeypatch.setattr(flow, "execute_workflow", lambda _, **kwargs: None)
    monkeypatch.setattr(
        flow,
        "wait",
        Mock(side_effect=[SimpleNamespace(done=False), SimpleNamespace(done=True)]),
    )
    assert flow.run(pc, task, lambda *_: None)["run_id"] == "model"
    assert job.read.call_count == 3


def test_remote_flow_resume(pc, monkeypatch):
    from types import SimpleNamespace

    from ai_backend.drive import remote_workflow, worker

    write_workflow_inputs(pc.drive)
    task = Pipeline(
        training_months=("2024-05",),
        validation_months=("2024-06",),
        algorithm="lightgbm",
        features=(),
        prepare_missing=True,
        settings={"rounds": 2, "num_threads": 1},
    )
    failed = enqueue(pc, task)
    counts = pc.drive / RENTAL_COUNTS / "2024-06.parquet"
    with prefect_test_harness():
        saved = counts.read_bytes()
        counts.unlink()
        assert pc.poll() == "failed"
        counts.write_bytes(saved)
        req = enqueue(pc, Resume(job_id=failed.job_id))
        assert pc.poll() == "sync"
        assert pc.store.get(pc.id, req.job_id)[1].progress == 99
        pc.store.sync_folder(pc.drive / "models")
        remote = next(
            f for f in pc.store.memory.items.values() if f["name"] == "metrics.json"
        )
        digest = remote["sha256Checksum"]
        remote["sha256Checksum"] = "0" * 64
        assert restart(pc).poll() == "sync"
        deadline = (
            pc.store.get(pc.id, req.job_id)[1].updated_at.timestamp()
            + pc.publish_timeout
        )
        with monkeypatch.context() as patch:
            patch.setattr(worker, "time", SimpleNamespace(time=lambda: deadline))
            assert restart(pc).poll() == "failed"

        monkeypatch.setattr(
            remote_workflow,
            "execute_workflow",
            lambda *_, **kwargs: pytest.fail("완료한 실행을 재학습함"),
        )
        # Worker가 별도 만료 기록을 남기기 전에 종료돼도 완료 스냅샷만으로 복원한다.
        marker = next(
            (pc.models.parent / "remote_jobs" / failed.job_id).glob(
                "workflows/*/workflow.json"
            )
        )
        snapshot = json.loads(marker.read_bytes())
        assert (
            snapshot["status"] == "completed"
            and snapshot["publication_checksums"]["artifacts/metrics.json"] == digest
        )
        (pc.models / ".publication-timeouts" / f"{req.job_id}.json").unlink()
        op = Resume(job_id=failed.job_id)
        conflict = enqueue(pc, op)
        assert pc.poll() == "failed"
        assert "체크섬 충돌" in pc.store.get(pc.id, conflict.job_id)[1].message

        # API와 동기화 폴더에서 같은 파일이 사라진 상태로 복구한다.
        run_id = next((pc.drive / "models/lightgbm").glob("run-*")).name
        model = pc.models / run_id
        artifacts = pc.drive / "models/lightgbm" / run_id / "artifacts"
        metrics = artifacts / "metrics.json"
        before = metrics.read_bytes()
        metrics.unlink()
        del pc.store.memory.items[remote["id"]]
        manifest = artifacts / "manifest.json"
        manifest_bytes = manifest.read_bytes()
        manifest.write_bytes(b"conflict")
        enqueue(pc, op)
        assert pc.poll() == "failed"
        assert not metrics.exists() and manifest.read_bytes() == b"conflict"
        manifest.write_bytes(manifest_bytes)

        local_metrics = model / "metrics.json"
        local_metrics.write_bytes(before + b" ")
        damaged = enqueue(pc, op)
        assert pc.poll() == "failed"
        assert "로컬 모델" in pc.store.get(pc.id, damaged.job_id)[1].message
        assert not metrics.exists()
        local_metrics.write_bytes(before)
        recovered = enqueue(pc, op)
        assert restart(pc).poll() == "sync"
        assert metrics.read_bytes() == before
        remote["sha256Checksum"] = digest
        pc.store.memory.items[remote["id"]] = remote
        assert restart(pc).poll() == "succeeded"
        result = pc.store.get(pc.id, recovered.job_id)[1].result
        assert result["restored_files"] == 1 and result["run_id"] == run_id
        assert pc.store.get(pc.id, req.job_id)[1].state == "failed"
        # API가 완전한 경우 동기화 폴더의 충돌은 차단하고 미도착 파일은 허용한다.
        manifest.write_bytes(b"conflict")
        mismatch = enqueue(pc, op)
        assert pc.poll() == "failed"
        assert "동기화 폴더" in pc.store.get(pc.id, mismatch.job_id)[1].message
        manifest.write_bytes(manifest_bytes)
        metrics.unlink()
        assert execute(pc, op)[1]["restored_files"] == 0
        assert not metrics.exists()
        metrics.write_bytes(before)
        assert execute(pc, op)[1]["restored_files"] == 0
    assert result["attempt"] == 2
    run_id = result["run_id"]
    assert (pc.drive / "models/lightgbm" / run_id / "artifacts/metrics.json").is_file()
    _, scores = execute(
        pc,
        Evaluate(
            algorithm="lightgbm",
            run_id=run_id,
            months=("2024-06",),
            kind="revalidation",
        ),
    )
    assert scores["run_id"] == run_id


def test_remote_policy_and_replay(pc, monkeypatch):
    import pandas as pd

    station = pc.drive / STATION_SNAPSHOTS
    station.parent.mkdir(parents=True)
    station.write_text(
        "snapshot_month,portal_modified_date,station_no,station_name,latitude,longitude\n2021-11,2021-12-01,001,A,37.5,127.0\n2021-11,2021-12-01,002,B,37.5005,127.0\n",
        encoding="utf-8",
    )
    history = pc.drive / HISTORY / "2022/서울_2201.csv"
    history.parent.mkdir(parents=True)
    day = "2022-01-05"
    history.write_text(
        "대여일시,대여 대여소번호,반납일시,반납 대여소번호,자전거번호\n2022-01-05 07:00:00,1,2022-01-05 07:10:00,2,BIKE-1\n",
        encoding="utf-8",
    )
    inventory = pc.drive / INVENTORY / "2022-01.parquet"
    inventory.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_no": ["1", "2", "1", "2"],
            "observed_at_kst": pd.to_datetime(
                [day + " 00:00"] * 2 + [day + " 08:00"] * 2
            ),
            "stock_count": [1, 0, 0, 1],
        }
    ).to_parquet(inventory)
    orig, report = execute(
        pc,
        Policy(
            start=day,
            end=day,
            reward=500,
            acceptance=0.3,
            radius=300,
            limit=100,
            budget=30000,
        ),
    )
    assert report["baseline"]["missed"] == 0
    req, result = execute(pc, Replay(day=day, policy="fixed", comparison=orig.job_id))
    assert result["mapped_trips"] == 1
    pc.store.sync_folder(pc.drive / "simulation")

    def read(file_id, **params):
        return (
            pc.drive
            / "simulation/replays"
            / req.job_id
            / pc.store.memory.items[file_id]["name"]
        ).read_bytes()

    monkeypatch.setattr(remote_replay, "open_store", lambda: nullcontext(pc.store))
    monkeypatch.setattr(pc.store, "_get", read)

    def children(parent):
        return [
            item
            for item in pc.store.memory.items.values()
            if item["parents"] == [parent]
        ]

    monkeypatch.setattr(pc.store, "_children", children)
    data = remote_replay.read_replay(req, result)
    assert data["mapped_trips"] == 1 and "BIKE-1" not in json.dumps(data)
    with pytest.raises(DriveError):
        remote_replay.read_replay(req, dict(result, parts=["bad"]))


def test_cancel_and_progress(pc, monkeypatch):
    from ai_backend.drive import training_requests

    monkeypatch.setattr(training_requests, "open_store", lambda: nullcontext(pc.store))
    api = training_requests.TrainingService((pc.id,))
    req = enqueue(pc, Build(months=("2024-06",), features=()))
    with pytest.raises(DriveError):
        api.cancel(pc.id, "other", req.job_id)
    assert api.progress(pc.id, [req.job_id])[0][1].state == "queued"
    api.cancel(pc.id, req.operator_id, req.job_id)
    with pytest.raises(DriveError):
        api.cancel(pc.id, req.operator_id, req.job_id)
    assert pc.poll() == "idle"


@pytest.mark.parametrize("legacy_path", [False, True])
def test_task_receipt_prevents_second_execution(pc, monkeypatch, legacy_path):
    from test_drive_worker import restart

    from ai_backend.drive import platform_tasks

    req = enqueue(pc, Build(months=("2024-06",), features=()))
    calls = []

    def execute_once(worker, notify):
        calls.append(worker.id)
        return {"test": 1}

    monkeypatch.setattr(platform_tasks, "execute", execute_once)
    original = pc.store.update

    def offline(*args, **kwargs):
        if kwargs["state"] == "succeeded":
            raise DriveError("offline")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pc.store, "update", offline)
        with pytest.raises(DriveError, match="offline"):
            pc.poll()
    assert not pc.receipt.exists() and pc.extended_receipt.exists()
    if legacy_path:
        pc.extended_receipt.rename(pc.receipt)
    else:
        # 구버전이 별도 기본 학습을 시작한 뒤 신버전으로 재전환한 상황.
        from test_drive_worker import submit

        from ai_backend.drive.worker import Active

        basic = submit(pc)
        pc.active = Active(request=basic, run_id="run-20241212-123456-12345678")
        pc._save("claim")
        assert restart(pc).poll() == "failed"  # 기본 학습에 필요한 월 자료가 없음
        assert pc.extended_receipt.exists() and not pc.receipt.exists()
    assert restart(pc).poll() == "succeeded"
    assert pc.pending_receipt() is None
    assert pc.store.get(pc.id, req.job_id)[1].result == {"test": 1}
    assert calls == [pc.id]


def test_drive_model_report_and_dataset_detail(pc, monkeypatch):
    from ai_backend.drive import platform_catalog as catalog

    key = "lightgbm/run-20240101-120000-1234abcd"
    folder = pc.drive / "models" / key / "artifacts"
    folder.mkdir(parents=True)
    data = {
        "algorithm": "lightgbm",
        "run_id": folder.parent.name,
        "profile": "features-base",
    }
    for name in ("manifest", "metrics"):
        (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    month = pc.drive / "training_sets/features-base/2024-01"
    month.mkdir(parents=True)
    (month / "manifest.json").write_text(
        '{"month":"2024-01","dataset_id":"one"}', encoding="utf-8"
    )
    (month / "quality.json").write_text('{"dataset_id":"one"}', encoding="utf-8")
    for section in ("training_sets", "models"):
        pc.store.sync_folder(pc.drive / section)

    def read(file_id, **params):
        names = []
        while file_id != pc.store.root:
            item = pc.store.memory.items[file_id]
            names.append(item["name"])
            file_id = item["parents"][0]
        return pc.drive.joinpath(*reversed(names)).read_bytes()

    def children(parent):
        return [
            item
            for item in pc.store.memory.items.values()
            if item["parents"] == [parent]
        ]

    monkeypatch.setattr(catalog, "open_store", lambda: nullcontext(pc.store))
    monkeypatch.setattr(pc.store, "_children", children)
    monkeypatch.setattr(pc.store, "_get", read)
    assert key in catalog.model_list()
    assert catalog.model_report([key])[0][0]["run_id"] == folder.parent.name
    assert (
        catalog.dataset_detail("features-base", "2024-01")["quality"]["dataset_id"]
        == "one"
    )
    (folder / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(DriveError):
        catalog.model_report([key])


def test_replay_download_waits_for_all_parts(monkeypatch):
    import gzip
    from hashlib import sha256
    from types import SimpleNamespace

    from ai_backend.drive.client import FOLDER

    downloads = []
    raw = gzip.compress(b'{"mapped_trips": 1}')
    parts = [raw[:10], raw[10:]]
    hashes = {"parts": [sha256(part).hexdigest() for part in parts]}
    request = SimpleNamespace(job_id="job-example", operation=Replay(day="2024-01-01"))

    def get(part, **kwargs):
        downloads.append(part)
        return parts[part]

    store = SimpleNamespace(_get=get)
    items = {"0.gz.part": {"id": 0, "mimeType": "application/octet-stream"}}
    monkeypatch.setattr(remote_replay, "open_store", lambda: nullcontext(store))
    monkeypatch.setattr(remote_replay, "lookup", lambda *_: "folder")
    monkeypatch.setattr(remote_replay, "entries", lambda *_: items)
    for _ in range(3):
        assert remote_replay.read_replay(request, hashes) is None
    items["1.gz.part"] = {"id": 1, "mimeType": FOLDER}
    with pytest.raises(DriveError, match="폴더"):
        remote_replay.read_replay(request, hashes)
    assert downloads == []
    items["1.gz.part"]["mimeType"] = "application/octet-stream"
    assert remote_replay.read_replay(request, hashes) == {"mapped_trips": 1}
    assert downloads == [0, 1]


@pytest.mark.parametrize("damaged", [False, True])
def test_restore_written_replay(pc, monkeypatch, damaged):
    from ai_backend.drive import simulation_tasks

    req = enqueue(pc, Replay(day="2024-01-01"))
    monkeypatch.setattr(
        simulation_tasks,
        "replay",
        lambda *args: {"mapped_trips": 1, "offers": [], "trips": []},
    )
    save = pc._save

    def interrupt(phase, **kw):
        if phase == "result":
            raise KeyboardInterrupt
        save(phase, **kw)

    monkeypatch.setattr(pc, "_save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        pc.poll()
    monkeypatch.setattr(
        simulation_tasks, "replay", lambda *args: pytest.fail("중복 계산")
    )
    part = pc.drive / "simulation/replays" / req.job_id / "0.gz.part"
    assert part.is_file()
    if damaged:
        part.write_bytes(b"damaged")
    assert restart(pc).poll() == ("failed" if damaged else "succeeded")
    status = pc.store.get(pc.id, req.job_id)[1]
    if damaged:
        assert status.result is None
    else:
        assert status.result == pc.active.result and status.result["parts"]
