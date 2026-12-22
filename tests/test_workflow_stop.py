from concurrent.futures import ThreadPoolExecutor

import pytest

from ai_backend.flows import training_pipeline as flow
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow


def test_stop_during_unit_and_resume(tmp_path, monkeypatch):
    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            True,
            rounds=1,
        ),
    )
    monkeypatch.setattr(flow, "use_configured_api", lambda: True)

    def run(root, job_id):
        assert job.active()
        with pytest.raises(FileExistsError):
            flow.execute_workflow(job)

        def process():
            assert not job.request_stop(attempt=0)
            assert not job.request_stop(attempt=2)
            assert job.read()["status"] == "running"
            with ThreadPoolExecutor() as pool:
                stop = pool.submit(job.request_stop, attempt=1)
                job.update_step("train", message="모델 저장 중")
                assert stop.result()
            assert job.stopping()
            return False, "모델 저장 완료"

        flow.run_stage(job, "train", process)
        flow.run_stage(job, "validate", lambda: pytest.fail("unexpected validation"))

    monkeypatch.setattr(flow, "training_workflow", run)
    assert flow.execute_workflow(job) is None
    assert not job.active() and not job.request_stop()
    assert job.read()["status"] == "stopped"
    assert job.read()["steps"]["train"]["message"] == "모델 저장 완료"
    job.update(status="running")
    assert not job.active()

    def second_attempt(root, job_id):
        assert job.read()["attempt"] == 2
        assert not job.request_stop(attempt=1)
        assert job.read()["status"] == "running"
        assert job.request_stop()
        assert job.stopping()
        job.boundary()
        return job_id

    monkeypatch.setattr(flow, "training_workflow", second_attempt)
    assert flow.execute_workflow_result(job) == flow.WorkflowOutcome(None, 2)
    assert job.read()["attempt"] == 2
    assert job.read()["status"] == "stopped"

    monkeypatch.setattr(flow, "training_workflow", lambda root, job_id: job_id)
    assert flow.execute_workflow(job) == job.id
    assert job.read()["attempt"] == 3
    job.update(status="completed", output=None)
    assert flow.execute_workflow_result(job) == flow.WorkflowOutcome(None)


def test_cli_exit_codes_for_completed_and_stopped(tmp_path, monkeypatch, capsys):
    import sys

    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            False,
            rounds=1,
        ),
    )
    argv = [
        "training_pipeline",
        "--workflow-dir",
        str(tmp_path / "jobs"),
        "--resume",
        job.id,
    ]
    monkeypatch.setattr(sys, "argv", argv)

    monkeypatch.setattr(flow, "execute_workflow", lambda _: str(tmp_path / "out"))
    flow.main()
    completed = capsys.readouterr()
    assert f"워크플로우 ID · {job.id}" in completed.out
    assert str(tmp_path / "out") in completed.out
    assert completed.err == ""

    monkeypatch.setattr(flow, "execute_workflow", lambda _: None)
    with pytest.raises(SystemExit) as stopped_exit:
        flow.main()
    assert stopped_exit.value.code == 3
    stopped = capsys.readouterr()
    assert f"워크플로우 ID · {job.id}" in stopped.out
    assert "안전 정지 완료" in stopped.out
    assert stopped.err == ""

    def fail(_):
        raise RuntimeError("실행 오류")

    monkeypatch.setattr(flow, "execute_workflow", fail)
    with pytest.raises(SystemExit) as failed_exit:
        flow.main()
    assert failed_exit.value.code == 1
    failed = capsys.readouterr()
    assert "워크플로우 오류 · 실행 오류" in failed.err

    monkeypatch.setattr(sys, "argv", ["training_pipeline"])
    with pytest.raises(SystemExit) as arg_exit:
        flow.main()
    assert arg_exit.value.code == 2


def test_activity_probe_serializes_resume_and_local_completion(tmp_path, monkeypatch):
    from threading import Event

    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            True,
            rounds=1,
        ),
    )
    job.update(status="running", attempt=1)
    with job.state_lock(), monkeypatch.context() as scoped:
        from ai_backend.flows import workflow_state

        scoped.setattr(
            workflow_state, "sleep", lambda _: pytest.fail("UI waited for lock")
        )
        assert job.read_activity() is None
    assert job.read_activity()[1] is False
    started, release = Event(), Event()

    def probe(self):
        with self.execution_lock():
            started.set()
            assert release.wait(5)
            return False

    def local_result(root, job_id):
        assert job.request_stop(attempt=2)
        return "local-model"

    monkeypatch.setattr(flow, "use_configured_api", lambda: True)
    monkeypatch.setattr(flow, "training_workflow", local_result)
    with ThreadPoolExecutor() as pool:
        with monkeypatch.context() as patch:
            patch.setattr(flow.WorkflowRecord, "active", probe)
            reading = pool.submit(job.read_activity)
            assert started.wait(5)
            resume = pool.submit(flow.execute_workflow, job)
            try:
                with pytest.raises(TimeoutError):
                    resume.result(timeout=0.15)
            finally:
                patch.undo()
                release.set()
            assert not reading.result()[1]
        assert resume.result() is None
    assert job.read()["status"] == "stopped"


@pytest.mark.parametrize("errors", [1, 3])
def test_stop_retries_mlflow_without_masking_stop(
    tmp_path, monkeypatch, caplog, errors
):
    from datetime import datetime
    from unittest.mock import Mock

    from ai_backend.training import run_history as history

    client = Mock()
    client.create_run.return_value.info.run_id = "tracked"
    client.set_terminated.side_effect = [OSError("locked")] * errors + [None]
    monkeypatch.setattr(history, "tracking_client", lambda directory: client)
    monkeypatch.setattr(history, "experiment_id", lambda *args: "1")
    with (
        pytest.raises(flow.WorkflowStopped),
        history.tracked_run(tmp_path, "local", datetime.now(), history.Operator(), {}),
    ):
        raise flow.WorkflowStopped()
    assert client.set_terminated.call_count == min(errors + 1, 3)
    client.set_terminated.assert_called_with("tracked", status="KILLED")
    assert "MLflow 중지 기록 실패" in caplog.text


def test_execute_workflow_serializes_active_lock_and_attempt_init(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager
    from time import sleep

    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            False,
            rounds=1,
        ),
    )
    # 이전 시도(1회)가 강제 종료되어 status=running, attempt=1만 남은 상태를 재현한다.
    job.update(status="running", attempt=1)
    monkeypatch.setattr(flow, "use_configured_api", lambda: True)
    original_lock = job.execution_lock
    stop_future = None

    with ThreadPoolExecutor(max_workers=1) as pool:

        @contextmanager
        def lock_with_concurrent_stale_stop():
            nonlocal stop_future
            with original_lock():
                if stop_future is None:
                    # .active 획득 직후 아직 attempt=2 기록 전이라면 state_lock이 막아야 한다.
                    stop_future = pool.submit(job.request_stop, attempt=1)
                    sleep(0.05)
                yield

        monkeypatch.setattr(
            flow.WorkflowRecord,
            "execution_lock",
            lambda self: lock_with_concurrent_stale_stop(),
        )
        monkeypatch.setattr(flow, "training_workflow", lambda root, job_id: job_id)
        assert flow.execute_workflow(job) == job.id
        assert stop_future is not None
        assert not stop_future.result()
    assert job.read()["status"] == "completed"
    assert job.read()["attempt"] == 2


def test_run_stage_converts_only_transient_io_errors_while_stopping(tmp_path):
    import errno

    from ai_backend.local_job import WorkflowStopped

    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            False,
            rounds=1,
        ),
    )

    with job.execution_lock():
        # 비재시도 OSError(FileExistsError, WinError 5)는 정지 요청 중에도 실패 원인을 보존한다.
        for exc_type, error in (
            (FileExistsError, FileExistsError("공유 대상이 이미 존재합니다.")),
            (
                PermissionError,
                type("AccessDenied", (PermissionError,), {"winerror": 5})("접근 거부"),
            ),
        ):
            job.update(status="running", attempt=1)

            def fail_permanent(err=error):
                assert job.request_stop()
                raise err

            with pytest.raises(exc_type):
                flow.run_stage(job, "share:2024-05", fail_permanent)
            step = job.read()["steps"]["share:2024-05"]
            assert step["status"] == "failed"
            assert str(error) in step["message"]

        # 재시도 대상 일시적 OSError(EIO, WinError 32, __cause__ 체인 포함)는 WorkflowStopped로 전환한다.
        win_busy = PermissionError("sharing violation")
        win_busy.winerror = 32
        wrapped = RuntimeError("wrapped io")
        wrapped.__cause__ = win_busy
        for transient in (OSError(errno.EIO, "offline"), win_busy, wrapped):
            job.update(status="running", attempt=2)

            def fail_transient(err=transient):
                assert job.request_stop()
                raise err

            with pytest.raises(WorkflowStopped):
                flow.run_stage(job, "share:2024-05", fail_transient)
            assert job.read()["steps"]["share:2024-05"]["status"] == "running"


def test_prefect_stops_after_dataset_trial_model_and_month(tmp_path, monkeypatch):
    import json

    from prefect.testing.utilities import prefect_test_harness
    from test_training_workflow import write_workflow_inputs

    from ai_backend.flows import monthly_pipeline
    from ai_backend.training import model_c_metrics
    from ai_backend.training.model_artifacts import ModelArtifacts
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint
    from ai_backend.training.tuning_storage import load_local_study
    from ai_backend.training.tuning_tracking import TuningTracking

    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(drive),
            str(tmp_path / "sets"),
            str(tmp_path / "models"),
            str(tmp_path / "tracking"),
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            True,
            max_minutes=30,
            tuning_trials=2,
            tuning_space={
                "ranges": {"rounds": [1, 2]},
                "fixed_settings": {"num_threads": 1},
            },
        ),
    )

    def stop_after(owner, name):
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            if owner is not MonthlyCheckpoint or not kwargs.get("partial"):
                assert job.request_stop()
            return result

        with monkeypatch.context() as patch:
            patch.setattr(owner, name, wrapped)
            assert flow.execute_workflow(job) is None
            assert job.read()["status"] == "stopped"

    with prefect_test_harness():
        import errno

        def offline(*args, **kwargs):
            assert job.request_stop()
            raise OSError(errno.EIO, "offline during stop")

        with monkeypatch.context() as patch:
            patch.setattr(monthly_pipeline, "find_month_inputs", offline)
            assert flow.execute_workflow(job) is None
        assert job.read()["steps"]["prepare:2024-05"]["task_attempt"] == 1
        assert job.read()["status"] == "stopped"
        stop_after(monthly_pipeline, "build_monthly_dataset")
        assert job.read()["steps"]["quality:2024-05"]["status"] == "pending"
        stop_after(TuningTracking, "record_trial")
        assert job.read()["steps"]["dataset:2024-05"]["status"] == "reused"
        study_name = job.id.replace("workflow-", "study-")
        store = job.path.parent / "studies"
        assert len(load_local_study(store, study_name).trials) == 1

        original = ModelArtifacts.stage
        from contextlib import contextmanager

        @contextmanager
        def first_model(self, target):
            with original(self, target) as pending:
                yield pending
            assert job.request_stop()

        with monkeypatch.context() as patch:
            patch.setattr(ModelArtifacts, "stage", first_model)
            assert flow.execute_workflow(job) is None
        assert len(load_local_study(store, study_name).trials) == 2
        stop_after(MonthlyCheckpoint, "save")
        assert (job.path.parent / "validation/2024-06.json").is_file()
        monkeypatch.setattr(
            model_c_metrics,
            "cache_predictions",
            lambda *args: pytest.fail("repeated inference"),
        )
        validation = job.path.parent / "validation"
        unrelated = validation / "2023-01.json"
        unrelated.write_bytes(b"unrelated")
        partial = tmp_path / "models/.partial"
        assert list(partial.glob("*/progress.json"))
        from pathlib import Path

        locked = validation / "2024-06.partial.json"
        record = json.loads((validation / "2024-06.json").read_bytes())
        identity = record["payload"]["identity"]
        checkpoint = MonthlyCheckpoint(validation, identity["model"], lambda: None)
        checkpoint.save("2024-06", identity, {}, {}, partial=True)
        unlink = Path.unlink

        def busy(path, *args, **kwargs):
            if path == locked:
                raise PermissionError("in use")
            return unlink(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", busy)
            assert flow.execute_workflow(job)
        assert job.read()["status"] == "completed"
        assert not list(partial.glob("*/progress.json"))
        assert set(validation.iterdir()) == {unrelated, locked}


def test_repair_only_owned_month(tmp_path):
    from test_training_workflow import write_workflow_inputs

    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "alias" / ".." / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
    )
    job = create_workflow(tmp_path / "jobs", req)
    (tmp_path / "alias").mkdir()
    month = "2024-05"
    flow.prepare_month.fn(job, req, month)
    flow.generate_month.fn(job, req, month)
    expected = flow.verify_month.fn(job, req, month)
    folder = flow.month_folder(req, month)
    features = folder / "features.parquet"
    before = features.stat().st_mtime_ns
    (folder / "targets.parquet").write_bytes(b"broken")
    other = create_workflow(tmp_path / "jobs", req)
    with pytest.raises(ValueError):
        flow.verify_month.fn(other, req, month)
    assert flow.verify_month.fn(job, req, month) == expected
    assert features.stat().st_mtime_ns == before
    assert job.read()["steps"][f"quality:{month}"]["repaired"]


def test_repair_rejects_source_version_drift_during_rebuild(tmp_path, monkeypatch):
    import json

    from test_training_workflow import write_workflow_inputs

    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
    )
    job = create_workflow(tmp_path / "jobs", req)
    month = "2024-05"
    flow.prepare_month.fn(job, req, month)
    flow.generate_month.fn(job, req, month)
    flow.verify_month.fn(job, req, month)
    folder = flow.month_folder(req, month)
    (folder / "targets.parquet").write_bytes(b"broken")

    from ai_backend.flows import monthly_pipeline

    original_build = monthly_pipeline.build_monthly_dataset

    def drifted_build(drive_root, out_dir, *args, **kwargs):
        result = original_build(drive_root, out_dir, *args, **kwargs)
        rebuilt_manifest = out_dir / req.profile / month / "manifest.json"
        data = json.loads(rebuilt_manifest.read_text(encoding="utf-8"))
        data["source_versions"][0]["sha256"] = "0" * 64
        rebuilt_manifest.write_text(json.dumps(data), encoding="utf-8")
        return result

    monkeypatch.setattr(monthly_pipeline, "build_monthly_dataset", drifted_build)
    with pytest.raises(ValueError, match="복구 결과가 원래 학습셋과 다릅니다"):
        flow.verify_month.fn(job, req, month)
    assert (folder / "targets.parquet").read_bytes() == b"broken"
    assert not job.read()["steps"][f"quality:{month}"].get("repaired")

    # 전국 경로에서 서울 지역 경로로 이동한 동일 해시 입력은 정규화 후 일치로 인정한다.
    legacy = {
        "source_versions": [
            {
                "path": "raw/bike/nationwide/daily_usage/seoul/2024/05/common.csv",
                "sha256": "abc",
            }
        ]
    }
    migrated = {
        "source_versions": [
            {
                "path": "regions/seoul/raw/bike/daily_usage/2024/05/common.csv",
                "sha256": "abc",
            }
        ]
    }
    assert flow._recorded_source_versions(legacy) == flow._recorded_source_versions(
        migrated
    )
    current = {legacy["source_versions"][0]["path"]: "abc"}
    assert flow._recorded_source_versions(legacy, current=current) == current


def test_publish_boundary_and_stop_request_are_atomic(tmp_path, monkeypatch):
    from test_training_workflow import write_workflow_inputs

    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
        rounds=1,
        max_minutes=30,
        settings={"num_threads": 1},
    )
    job = create_workflow(tmp_path / "jobs", req)
    request = WorkflowRequest(**job.read()["request"])
    datasets = {}
    for month in ("2024-05", "2024-06"):
        flow.prepare_month.fn(job, request, month)
        flow.generate_month.fn(job, request, month)
        datasets[month] = flow.verify_month.fn(job, request, month)
    flow.train_workflow_model.fn(job, request, datasets)
    monkeypatch.setattr(flow, "use_configured_api", lambda: True)

    # 순서 1: 정지가 먼저 수락되면 begin_publish()가 WorkflowStopped를 발생시켜 게시를 건너뛴다.
    publish_calls = []

    def stop_before_begin():
        assert job.request_stop(attempt=job.read()["attempt"])
        original_begin()

    original_begin = job.begin_publish

    def run_validate(root, job_id):
        try:
            return flow.validate_and_publish.fn(job, request, datasets)
        except flow.WorkflowStopped:
            return None

    with monkeypatch.context() as scoped:
        scoped.setattr(flow, "training_workflow", run_validate)
        scoped.setattr(
            flow,
            "publish_run",
            lambda folder, d: publish_calls.append(folder) or folder,
        )
        scoped.setattr(
            flow.WorkflowRecord, "begin_publish", lambda self: stop_before_begin()
        )
        assert flow.execute_workflow(job) is None
    assert not publish_calls
    assert job.read()["status"] == "stopped"
    assert job.read()["publishing"] is False

    # 게시 도중 실패하면 publishing=False로 복원되어 재개 시 정지 요청이 다시 수락된다.
    def fail_publish(folder, d):
        assert job.read()["publishing"] is True
        assert not job.request_stop()
        raise RuntimeError("drive disconnected")

    with monkeypatch.context() as scoped:
        scoped.setattr(flow, "training_workflow", run_validate)
        scoped.setattr(flow, "publish_run", fail_publish)
        with pytest.raises(RuntimeError, match="drive disconnected"):
            flow.execute_workflow(job)
    assert job.read()["status"] == "failed"
    assert job.read()["publishing"] is False

    def stop_after_resume(root, job_id):
        assert job.read()["publishing"] is False
        assert job.request_stop(attempt=job.read()["attempt"])
        try:
            job.boundary()
        except flow.WorkflowStopped:
            return None
        return job_id

    with monkeypatch.context() as scoped:
        scoped.setattr(flow, "training_workflow", stop_after_resume)
        assert flow.execute_workflow(job) is None
    assert job.read()["status"] == "stopped"
    assert job.read()["publishing"] is False

    # 순서 2: 게시가 먼저 시작되면 publish_run 진행 중 정지 요청은 거부되고 완료된다.
    real_publish = flow.publish_run
    stop_rejected_during_publish = False

    def publish_with_concurrent_stop(folder, d):
        nonlocal stop_rejected_during_publish
        assert job.read()["publishing"] is True
        assert not job.request_stop()
        assert not job.request_stop(attempt=job.read()["attempt"])
        stop_rejected_during_publish = True
        return real_publish(folder, d)

    with monkeypatch.context() as scoped:
        scoped.setattr(flow, "training_workflow", run_validate)
        scoped.setattr(flow, "publish_run", publish_with_concurrent_stop)
        output = flow.execute_workflow(job)
    assert stop_rejected_during_publish
    assert (
        output
        and (drive / "models" / "horizon-30m" / "lightgbm" / job.model_id).is_dir()
    )
    assert job.read()["status"] == "completed"
    assert job.read()["publishing"] is False


def test_validate_and_publish_blocks_tampered_model_metrics_and_drive_copy(
    tmp_path, monkeypatch
):
    import json
    import re
    import shutil
    from pathlib import Path

    from test_training_workflow import write_workflow_inputs

    from ai_backend.features.data_versions import checksum
    from ai_backend.training import run_history
    from ai_backend.training.lightgbm_io import load_lightgbm_model

    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
        rounds=2,
        settings={"num_threads": 1},
    )
    job = create_workflow(tmp_path / "jobs", req)
    request = WorkflowRequest(**job.read()["request"])
    datasets = {}
    for month in ("2024-05", "2024-06"):
        flow.prepare_month.fn(job, request, month)
        flow.generate_month.fn(job, request, month)
        datasets[month] = flow.verify_month.fn(job, request, month)
    flow.train_workflow_model.fn(job, request, datasets)

    local_folder = Path(request.models) / job.model_id
    published_dir = drive / "models" / "lightgbm" / job.model_id

    # 1) 피처명이 동일한 채로 모델 예측값만 변조된 경우 SHA-256 검증으로 게시 차단
    model_file = local_folder / "rental_0_30.txt"
    original_model_bytes = model_file.read_bytes()
    original_model = original_model_bytes.decode("utf-8")
    tampered_model, count = re.subn(
        r"leaf_value=([^\n]+)", "leaf_value=99.5", original_model, count=1
    )
    assert count == 1 and tampered_model != original_model
    model_file.write_text(tampered_model, encoding="utf-8", newline="\n")
    assert load_lightgbm_model(model_file).feature_name() == list(
        json.loads((local_folder / "manifest.json").read_text(encoding="utf-8"))[
            "feature_columns"
        ]
    )
    with pytest.raises(ValueError, match="저장 모델 파일이 변경"):
        flow.checked_model(job, request, datasets)
    with pytest.raises(ValueError, match="저장 모델 파일이 변경"):
        flow.validate_and_publish.fn(job, request, datasets)
    with pytest.raises(ValueError, match="체크섬"):
        run_history.publish_run(local_folder, drive)
    assert not published_dir.exists()
    model_file.write_bytes(original_model_bytes)

    # model_sha256가 누락된 v2 번들도 차단한다.
    manifest_file = local_folder / "manifest.json"
    original_manifest = manifest_file.read_bytes()
    stripped = json.loads(original_manifest)
    del stripped["model_sha256"]
    manifest_file.write_text(json.dumps(stripped), encoding="utf-8")
    with pytest.raises(ValueError, match="체크섬 기록이 누락"):
        flow.checked_model(job, request, datasets)
    with pytest.raises(ValueError, match="체크섬"):
        run_history.publish_run(local_folder, drive)
    manifest_file.write_bytes(original_manifest)

    # 2) 저장된 metrics.json의 재고·월별·비교 지표 변조 시 게시 차단
    metrics_file = local_folder / "metrics.json"
    original_metrics = metrics_file.read_bytes()

    def mutate_metrics(mutator):
        data = json.loads(original_metrics)
        mutator(data)
        metrics_file.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="검증 지표|재고 비교|종합 점수"):
            flow.validate_and_publish.fn(job, request, datasets)
        assert not published_dir.exists()

    mutate_metrics(lambda d: d["overall"]["inventory_60"].__setitem__("mae", 9876.0))
    mutate_metrics(
        lambda d: d["monthly"]["2024-06"]["inventory_60"].__setitem__("mae", 9876.0)
    )
    mutate_metrics(
        lambda d: d["inventory_comparison"]["overall"]["model_c"].__setitem__(
            "mae", 9876.0
        )
    )
    mutate_metrics(
        lambda d: d["inventory_comparison"]["monthly"]["2024-06"][
            "model_c"
        ].__setitem__("mae", 9876.0)
    )
    mutate_metrics(lambda d: d.pop("inventory_comparison"))
    mutate_metrics(
        lambda d: (
            d["overall"].pop("inventory_60"),
            d["monthly"]["2024-06"].pop("inventory_60"),
        )
    )
    mutate_metrics(lambda d: d["overall"]["inventory_60"].pop("rmse"))
    metrics_file.write_bytes(original_metrics)

    # 같은 (지표, step)에 상충하는 MLflow 값이 섞여 있으면 게시를 차단한다.
    run_file = local_folder / "run.json"
    original_run_json = run_file.read_bytes()
    conflicted = json.loads(original_run_json)
    conflicted["mlflow"]["metrics"]["validation/inventory_60/mae"].append(
        {"step": 0, "timestamp": 0, "value": 9876.0}
    )
    run_file.write_text(json.dumps(conflicted), encoding="utf-8")
    with pytest.raises(ValueError, match="검증 지표"):
        flow.validate_and_publish.fn(job, request, datasets)
    assert not published_dir.exists()
    run_file.write_bytes(original_run_json)

    # 3) Drive 임시 복사본이 손상된 경우 rename 전에 무결성 검증으로 차단
    real_copyfile = shutil.copyfile

    for corrupt_name in ("rental_0_30.txt", "run.json"):

        def corrupt_drive_copy(src, dst, target_name=corrupt_name):
            result = real_copyfile(src, dst)
            if Path(dst).name == target_name:
                Path(dst).write_bytes(b"corrupted-drive-copy")
            return result

        with monkeypatch.context() as scoped:
            scoped.setattr(run_history.shutil, "copyfile", corrupt_drive_copy)
            with pytest.raises(ValueError, match="무결성"):
                flow.validate_and_publish.fn(job, request, datasets)
        assert not published_dir.exists()
        assert not list((drive / "models" / "lightgbm").glob(".pub-*"))

    # 정상 상태에서는 게시 성공 및 Drive 모델 체크섬 일치
    output = Path(flow.validate_and_publish.fn(job, request, datasets))
    assert output == published_dir
    recorded_hashes = json.loads(original_manifest)["model_sha256"]
    for target, filename in json.loads(original_manifest)["models"].items():
        assert checksum(output / "artifacts" / filename) == recorded_hashes[target]

    # 이미 게시된 동일 폴더를 다시 publish_run에 넘겨도 변조된 모델은 차단한다.
    published_model = output / "artifacts" / "rental_0_30.txt"
    published_bytes = published_model.read_bytes()
    published_model.write_bytes(b"tampered-in-place")
    with pytest.raises(ValueError, match="체크섬"):
        run_history.publish_run(output, drive)
    published_model.write_bytes(published_bytes)
    assert run_history.publish_run(output, drive) == output


def test_finish_stop_preserves_prior_attempt_running_step_for_publication_resume(
    tmp_path,
):
    drive = tmp_path / "drive"
    drive.mkdir()
    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(drive),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            True,
        ),
    )
    # 1회차 학습 저장 직후 중단되어 train=running(attempt=1)이 남은 상태
    job.update(status="running", attempt=1)
    job.update_step("train", status="running", message="4/4 모델 저장")
    # 2회차 게시 재개 중 validate 실행 시점에 안전 정지 요청
    job.update(status="running", attempt=2)
    job.update_step("validate", status="running")
    job.finish_stop()
    stopped = job.read()
    assert stopped["status"] == "stopped"
    assert stopped["steps"]["validate"]["status"] == "stopped"
    assert stopped["steps"]["train"]["status"] == "running"
    assert flow._can_resume_publication(job, stopped)

    # attempt 키가 없는 구버전 기록의 train=running도 보존한다.
    legacy = job.read()
    legacy["steps"]["train"].pop("attempt", None)
    legacy["attempt"] = 3
    job.write(legacy)
    job.update_step("validate", status="running")
    job.finish_stop()
    assert job.read()["steps"]["train"]["status"] == "running"
    assert flow._can_resume_publication(job, job.read())

    # 현재 시도에서 시작한 train=running은 정상적으로 stopped로 전환된다.
    job.update(status="running", attempt=4)
    job.update_step("train", status="running")
    job.finish_stop()
    assert job.read()["steps"]["train"]["status"] == "stopped"


@pytest.mark.parametrize("link", ["is_symlink", "is_junction"])
@pytest.mark.parametrize("component", ["root", "profile", "month", "file"])
def test_repair_rejects_link_components(tmp_path, monkeypatch, link, component):
    from pathlib import Path

    req = WorkflowRequest(
        str(tmp_path),
        str(tmp_path / "sets"),
        "models",
        "tracking",
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
        max_minutes=120,
    )
    folder = flow.month_folder(req, "2024-05")
    bad = {
        "root": req.dataset_root,
        "profile": folder.parent,
        "month": folder,
        "file": folder / "targets.parquet",
    }[component]
    original = getattr(Path, link)
    monkeypatch.setattr(Path, link, lambda p: p == bad or original(p))
    with pytest.raises(ValueError, match="링크"):
        flow.month_folder(req, "2024-05")


@pytest.mark.parametrize(
    ("winerror", "failures", "attempts"),
    [(5, 2, 3), (32, 5, 5), (33, 1, 2), (19, 1, 1)],
)
def test_windows_read_and_replace(tmp_path, monkeypatch, winerror, failures, attempts):
    from pathlib import Path

    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            True,
        ),
    )
    cp = MonthlyCheckpoint(tmp_path / "validation", {}, lambda: None)
    month = "2024-06"
    cp.save(month, {"v": 1}, {}, {})
    path = cp.root / (month + ".json")
    old = path.read_bytes()
    monkeypatch.setattr("ai_backend.checkpoint_files.sleep", lambda seconds: None)
    for name, operation in (
        ("read_text", job.read),
        ("replace", lambda: cp.save(month, {"v": 2}, {}, {})),
    ):
        original = getattr(Path, name)
        exc = PermissionError("blocked")
        exc.winerror = winerror
        calls = []

        def blocked(*args, calls=calls, exc=exc, original=original, **kwargs):
            calls.append(1)
            if len(calls) <= failures:
                raise exc
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, name, blocked)
            if failures >= attempts:
                with pytest.raises(PermissionError) as failure:
                    operation()
                assert failure.value is exc
                assert path.read_bytes() == old
            else:
                operation()
            assert len(calls) == attempts


def test_uncertain_publish_outcome_never_marks_stopped(tmp_path, monkeypatch):
    import errno
    from pathlib import Path

    from test_training_workflow import write_workflow_inputs

    from ai_backend.training import run_history

    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
        rounds=2,
        settings={"num_threads": 1},
    )
    job = create_workflow(tmp_path / "jobs", req)
    request = WorkflowRequest(**job.read()["request"])
    datasets = {}
    for month in ("2024-05", "2024-06"):
        flow.prepare_month.fn(job, request, month)
        flow.generate_month.fn(job, request, month)
        datasets[month] = flow.verify_month.fn(job, request, month)
    flow.train_workflow_model.fn(job, request, datasets)

    published = drive / "models" / "lightgbm" / job.model_id
    real_publish_dir = run_history.publish_directory
    real_read_export = run_history.read_run_export
    stop_attempt_result = []

    def publish_then_lose_ack(source, destination):
        real_publish_dir(source, destination)
        raise OSError(errno.EIO, "drive ack lost")

    def fail_drive_reread(folder):
        if Path(folder) == published:
            raise OSError(errno.EIO, "drive reread failed")
        return real_read_export(folder)

    def run_validate_and_try_stop(root, job_id):
        try:
            return flow.validate_and_publish.fn(job, request, datasets)
        except OSError:
            assert job.read()["publishing"] is True
            stop_attempt_result.append(job.request_stop(attempt=job.read()["attempt"]))
            raise

    monkeypatch.setattr(flow, "use_configured_api", lambda: True)
    with monkeypatch.context() as scoped:
        scoped.setattr(run_history, "publish_directory", publish_then_lose_ack)
        scoped.setattr(run_history, "read_run_export", fail_drive_reread)
        scoped.setattr(flow, "training_workflow", run_validate_and_try_stop)
        with pytest.raises(RuntimeError, match="drive reread failed"):
            flow.execute_workflow(job)

    assert stop_attempt_result == [False]
    assert job.read()["status"] == "failed"
    assert job.read()["publishing"] is False
    assert (published / "run.json").is_file()
    assert real_read_export(published)["info"]["status"] == "FINISHED"

    # Drive가 복구된 뒤 같은 ID로 재개하면 기존 공유본을 대조해 정상 완료된다.
    with monkeypatch.context() as scoped:
        scoped.setattr(
            flow,
            "training_workflow",
            lambda root, job_id: flow.validate_and_publish.fn(job, request, datasets),
        )
        assert flow.execute_workflow(job) == str(published)
    assert job.read()["status"] == "completed"
    assert job.read()["publishing"] is False


def test_resume_repairs_deleted_month_file_from_generate_through_verify(tmp_path):
    from test_training_workflow import write_workflow_inputs

    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    req = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-05",),
        "2024-06",
        "2024-06",
        (),
        True,
    )
    job = create_workflow(tmp_path / "jobs", req)
    month = "2024-05"
    flow.prepare_month.fn(job, req, month)
    flow.generate_month.fn(job, req, month)
    original_id = flow.verify_month.fn(job, req, month)
    folder = flow.month_folder(req, month)
    targets = folder / "targets.parquet"
    targets.unlink()
    assert not targets.exists()

    # 이어 실행 순서(generate_month -> verify_month)로 누락 파일이 복구되고 동일 ID를 유지한다.
    flow.generate_month.fn(job, req, month)
    assert flow.verify_month.fn(job, req, month) == original_id
    assert targets.is_file()
    assert job.read()["steps"][f"quality:{month}"].get("repaired") is True

    # 다른 실행이 만든 월은 누락 파일이 있어도 복구로 넘기지 않고 차단한다.
    other = create_workflow(tmp_path / "jobs", req)
    targets.unlink()
    with pytest.raises(ValueError, match="누락 파일"):
        flow.generate_month.fn(other, req, month)
    assert not targets.exists()

    # 입력이 바뀐 월도 복구로 넘기지 않고 차단한다.
    stations = drive / "processed/bike/seoul/station/station_weather_grid_snapshots.csv"
    original_stations = stations.read_bytes()
    updated_stations = original_stations.replace(b",127", b",128")
    assert updated_stations != original_stations
    stations.write_bytes(updated_stations)
    with pytest.raises(ValueError, match="입력 버전"):
        flow.generate_month.fn(job, req, month)
    assert not targets.exists()
    stations.write_bytes(original_stations)

    # manifest.json이 누락된 월도 복구하지 않고 차단한다.
    manifest = folder / "manifest.json"
    manifest.unlink()
    with pytest.raises(ValueError, match="누락 파일"):
        flow.generate_month.fn(job, req, month)
