"""Follow a real study through the dashboard and refit the selected (second-ranked) candidate."""

import asyncio
import json
from contextlib import asynccontextmanager
from functools import partial
from shutil import copyfile
from threading import Event

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from prefect.testing.utilities import prefect_test_harness
from test_model_c_training import make_training_fixture
from test_training_settings_ui import select_months, set_field

from ai_backend.features.data_versions import dataset_checksum
from ai_backend.features.dataset_sharing import publish_monthly_dataset
from ai_backend.training import tune_model_c as tuner
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.run_history import publish_run
from ai_backend.training.study_sharing import read_shared_study
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.tuning_space import build_tuning_space
from ai_backend.training.tuning_storage import load_local_study
from ai_backend.ui.dashboard import dashboard
from ai_backend.ui.model_c_results import tuning_improvement
from ai_backend.ui.training_job import TrainingJob
from ai_backend.ui.training_months import study_dataset_location


@pytest.fixture
def dashboard_user(tmp_path, monkeypatch):
    # 한 테스트 안의 모든 작업은 같은 실제 파일 잠금을 사용한다.
    monkeypatch.setattr("ai_backend.local_job._lock_folder", lambda: tmp_path)

    @asynccontextmanager
    async def simulate(page):
        job = TrainingJob()
        async with user_simulation(partial(page, training_job=job)) as user:
            try:
                yield user
            finally:
                # SQLite 폴링이 먼저 '탐색 완료'를 표시할 수 있다. Prefect 서버와
                # NiceGUI 루프를 닫기 전에 실행 스레드가 잠금을 반환할 때까지 기다린다.
                async with asyncio.timeout(120):
                    while job.occupied:
                        await asyncio.sleep(0.05)

    return simulate


def test_study_location_requires_all_feature_and_target_versions_in_one_copy(tmp_path):
    candidates = {}
    for location in ("local", "drive"):
        months = {}
        for month in ("2024-01", "2024-02"):
            folder = tmp_path / location / month
            folder.mkdir(parents=True)
            paths = folder / "features.parquet", folder / "targets.parquet"
            for path in paths:
                path.write_bytes(f"{month}/{path.name}".encode())
            months[month] = paths
        candidates[location] = months
    study = {
        "profile": "features-base",
        "training_months": ["2024-01"],
        "validation_months": ["2024-02"],
        "datasets": [
            {
                "name": f"features-base/{m}",
                "context": role,
                "sha256": dataset_checksum(candidates["local"][m]),
            }
            for m, role in (("2024-01", "training"), ("2024-02", "validation"))
        ],
    }
    assert study_dataset_location(study, candidates) == "local"
    candidates["local"]["2024-02"][1].write_bytes(b"old targets")
    assert study_dataset_location(study, candidates) == "drive"
    candidates["drive"]["2024-01"][0].write_bytes(b"old features")
    assert study_dataset_location(study, candidates) is None


def test_dashboard_resumes_only_remaining_trials_with_saved_inputs(
    tmp_path, monkeypatch, dashboard_user
):
    datasets, _ = make_training_fixture(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    studies = tmp_path / "studies"
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "mlflow"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    interrupted = tuner.tune_model_c(
        datasets,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        build_tuning_space(
            "lightgbm", ranges={"rounds": [1, 2]}, fixed_settings={"num_threads": 1}
        ),
        storage_dir=studies,
        study_name="resume-demo",
        n_trials=2,
        selection_metric="mse",
        sampler="random",
        seed=13,
        timeout_seconds=180,
        on_trial_end=lambda study, trial: study.stop(),
    )
    before = tuner.study_summary(interrupted)
    assert before["status"] == "PARTIAL" and before["remaining_trials"] == 1
    page = partial(
        dashboard, drive, datasets, tmp_path / "models", tmp_path / "jobs", studies
    )

    async def exercise():
        async with dashboard_user(page) as user:
            await user.open("/")
            user.find(kind=ui.tab, content="학습").click()
            user.find(marker="mode-optuna").click()
            await user.should_see("resume-demo", retries=100)
            user.find(marker="open-study").click()
            await user.should_see("일부 완료", retries=100)
            await user.should_see("기본 탐색 · RANDOM · 시드 13")
            # The draft for a different, new Study must not affect this resume.
            with user:
                user.find(marker="tuning-preset").elements.pop().set_value("lightgbm-fast")
            await user.should_see("9,000회")

            # 새 화면은 120분, 저장된 Study는 60분이다. 시간 불일치와 파일 누락을 따로 검증한다.
            [horizon] = user.find(marker="training-horizon").elements
            assert horizon.value == 120
            user.find(marker="resume-study").click()
            await user.should_see("Study와 같은 최대 예측 시간을 선택하세요", retries=100)
            with user:
                horizon.set_value(60)
            await user.should_see(kind=ui.checkbox, content="2024-02", retries=100)

            targets = datasets / "features-base/2024-02/targets.parquet"
            offline = targets.rename(targets.with_suffix(".syncing"))
            user.find(marker="resume-study").click()
            await user.should_see("학습셋을 찾지 못했습니다", retries=100)
            assert len(load_local_study(studies, "resume-demo").trials) == 1
            offline.rename(targets)
            user.find(marker="resume-study").click()
            user.find(marker="resume-study").trigger("click")
            await user.should_see("2 / 2 Trial 처리", retries=600)
            await user.should_see("탐색 완료", retries=600)
            [resume] = user.find(marker="resume-study").elements
            assert not resume.enabled

    with prefect_test_harness(server_startup_timeout=90):
        asyncio.run(exercise())
    assert [db.parent.name for db in studies.glob("*/study.sqlite3")] == ["resume-demo"]
    after = tuner.study_summary(load_local_study(studies, "resume-demo"))
    for key in (
        "study_uuid",
        "datasets",
        "sampler",
        "tuning_options",
        "seed",
        "timeout_seconds",
        "search_space",
        "selection_metric",
        "n_trials",
    ):
        assert after[key] == before[key]
    assert after["status"] == "COMPLETE" and after["remaining_trials"] == 0
    assert after["trials"][:1] == before["trials"]
    assert [trial["number"] for trial in after["trials"]] == [0, 1]


def test_dashboard_tunes_reopens_and_refits_the_chosen_trial(
    tmp_path, monkeypatch, dashboard_user
):
    datasets, _ = make_training_fixture(tmp_path)
    models, studies = tmp_path / "models", tmp_path / "studies"
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "mlflow"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    page = partial(dashboard, drive, datasets, models, tmp_path / "jobs", studies)
    for month in (datasets / "features-base").iterdir():
        manifest = month / "manifest.json"
        content = json.loads(manifest.read_text(encoding="utf-8"))
        manifest.write_text(
            json.dumps({**content, "month": month.name}), encoding="utf-8"
        )
        publish_monthly_dataset(month, datasets, drive)
    pc_b = tmp_path / "b"
    second_page = partial(
        dashboard,
        drive,
        pc_b / "sets",
        pc_b / "models",
        pc_b / "jobs",
        pc_b / "studies",
    )

    # Keep the second trial in flight long enough to see a real intermediate DB snapshot.
    continue_trial = Event()
    evaluate = tuner._evaluate_trial

    def evaluate_after_poll(trial, *args):
        if trial.number == 1:
            assert continue_trial.wait(timeout=45), (
                "진행 중인 Trial이 화면에 표시되지 않았습니다."
            )
        return evaluate(trial, *args)

    monkeypatch.setattr(tuner, "_evaluate_trial", evaluate_after_poll)

    async def run():
        async with dashboard_user(page) as user:
            await select_months(user)
            user.find(marker="mode-optuna").click()
            for key, value in (
                ("tuning-trials", "2"),
                ("tuning-rounds-low", "1"),
                ("tuning-rounds-high", "3"),
            ):
                [control] = user.find(marker=key).elements
                with user:
                    control.set_value(value)
            [metric] = user.find(kind=ui.select, content="모델 선택 지표").elements
            with user:
                metric.set_value("mse")
            await user.should_see("2 Trial · 최대 8회")
            button = user.find(kind=ui.button, content="튜닝 시작")
            button.click()
            button.trigger("click")
            try:
                await user.should_see("1 / 2 Trial 처리", retries=800)
                await user.should_see(marker="tuning-chart")
                [apply] = user.find(marker="apply-trial").elements
                assert not apply.enabled
            finally:
                continue_trial.set()
            await user.should_see("탐색 완료", retries=800)
            await user.should_see("2 / 2 Trial 처리")
            [action] = user.find(marker="apply-trial").elements
            for _ in range(200):
                if action.enabled:
                    break
                await asyncio.sleep(0.1)
            assert action.enabled
            assert not list(models.glob("run-*"))
            databases = list(studies.glob("*/study.sqlite3"))
            assert len(databases) == 1
            name = databases[0].parent.name

        # The local validation targets have changed since tuning; Drive still has the original.
        validation_targets = datasets / "features-base" / "2024-02" / "targets.parquet"
        copyfile(
            validation_targets.parent.parent / "2024-03" / "targets.parquet",
            validation_targets,
        )
        # Re-open as a fresh client so recommendations must come from the local database.
        async with dashboard_user(page) as user:
            await select_months(user)
            user.find(marker="mode-optuna").click()
            [local] = user.find(marker="local-study").elements
            for _ in range(100):
                if name in local.options:
                    break
                await asyncio.sleep(0.1)
            assert name in local.options
            with user:
                local.set_value(name)
            user.find(marker="open-study").click()
            # 새 클라이언트는 SQLite에서 저장된 Study를 비동기로 다시 읽는다.
            await user.should_see("탐색 완료", retries=100)
            assert not (drive / "tuning_studies").exists()
            user.find(marker="apply-trial").click()
            await user.should_see("재학습 시 데이터 버전 확인")
            await user.should_see(marker="restore-study-data")
            # Simulate an incomplete Drive sync while the local copy is stale.
            shared_target = (
                drive / "training_sets/features-base/2024-02/targets.parquet"
            )
            syncing = shared_target.rename(shared_target.with_suffix(".syncing"))
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("학습셋을 찾지 못했습니다", retries=100)
            assert not list(models.glob("run-*"))
            syncing.rename(shared_target)
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("공유 Drive 게시 완료", retries=450)
            [location] = user.find(kind=ui.select, content="학습셋 위치").elements
            assert location.value == str((drive / "training_sets").resolve())
            copyfile(shared_target, validation_targets)
            published = list((drive / "tuning_studies").glob("*/*/study.json"))
            assert len(published) == 1
            digest = published[0].parent.name
            [pc_a_folder] = models.glob("run-*")
            shared = read_model_run(
                drive / "models" / "lightgbm" / pc_a_folder.name, "Drive"
            )
            origin = shared.manifest["tuning_origin"]
            assert origin["share_digest"] == digest
            source = read_shared_study(drive, origin["study_uuid"], digest)
            assert source["ranking"][0]["trial"] == origin["trial_number"]

            # Retries keep the completed local run and cannot expose an orphan model.
            retry_drive = tmp_path / "retry-drive"
            retry_drive.mkdir()
            different = {**source, "study_id": "another-study"}
            different.pop("share_digest")
            with pytest.raises(ValueError, match="원본 기록"):
                publish_run(pc_a_folder, retry_drive, source_study=different)
            destination = retry_drive / "models" / "lightgbm" / pc_a_folder.name
            assert not destination.exists()
            assert publish_run(pc_a_folder, retry_drive) == destination
            assert (
                read_shared_study(retry_drive, origin["study_uuid"], digest) == source
            )
            assert publish_run(pc_a_folder, retry_drive) == destination

        # PC B has separate tracking, model and SQLite directories. It can only see
        # PC A's study and dataset through the Drive exports.
        monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(pc_b / "mlflow"))
        async with dashboard_user(second_page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=50)
            user.find(kind=ui.tab, content="학습").click()
            user.find(marker="mode-optuna").click()
            [shared] = user.find(marker="shared-study").elements
            for _ in range(200):
                if shared.options:
                    break
                await asyncio.sleep(0.1)
            assert len(shared.options) == 1
            with user:
                shared.set_value(next(iter(shared.options)))
            user.find(marker="open-shared-study").click()
            await user.should_see("탐색 완료", retries=100)
            [resume] = user.find(marker="resume-study").elements
            assert not resume.enabled
            [picker] = user.find(marker="recommended-trial").elements
            assert len(picker.options) == 2
            second = list(picker.options)[1]
            with user:
                picker.set_value(second)
            [detail] = user.find(marker="trial-settings").elements
            expected = json.loads(detail.text)
            user.find(marker="apply-trial").click()
            await user.should_see(f"불러온 설정 · {name} · Trial {second}")
            user.find(marker="restore-study-data").click()
            await user.should_see("재학습 시 데이터 버전 확인")
            await user.should_see("Study와 같은 버전의 학습셋을 선택했습니다.")
            [config] = user.find(kind=ui.expansion, content="실제 적용 설정").elements
            with user:
                config.set_value(True)
            [form_json] = user.find(marker="effective-settings").elements
            assert json.loads(form_json.text) == expected
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("공유 Drive 게시 완료", retries=450)
            return name, second, expected, digest

    with prefect_test_harness(server_startup_timeout=90):
        name, number, expected, digest = asyncio.run(run())
    assert not (pc_b / "studies").exists()
    [folder] = (pc_b / "models").glob("run-*")
    model = read_model_run(folder, "대시보드")
    study = load_local_study(studies, name)
    assert (
        expected
        == study.trials[number].user_attrs["training_settings"]
        == model.manifest["training_settings"]
    )
    assert model.manifest["selection_metric"] == "mse"
    assert sorted(model.manifest["datasets"], key=str) == sorted(
        study.user_attrs["datasets"], key=str
    )

    shared_model = read_model_run(drive / "models" / "lightgbm" / folder.name, "Drive")
    origin = shared_model.manifest["tuning_origin"]
    assert (origin["study_id"], origin["trial_number"], origin["share_digest"]) == (
        name,
        number,
        digest,
    )
    assert origin == model.manifest["tuning_origin"]

    # Fit the same algorithm's unmodified default and evaluate both on March,
    # which was used by neither January training nor February tuning.
    baseline = train_model_c(
        datasets,
        models,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        selection_metric="mse",
        tracking_dir=tmp_path / "mlflow",
        share_drive=drive,
    )
    reports = [
        evaluate_saved_model(
            item,
            drive / "training_sets",
            "2024-03",
            "2024-03",
            evaluation_kind="independent_test",
            selection_metric="mse",
            record_to=(pc_b / "models" if item is shared_model else models),
            tracking_dir=(
                pc_b / "mlflow" if item is shared_model else tmp_path / "mlflow"
            ),
            share_drive=drive,
        )
        for item in (read_model_run(baseline, "PC A"), shared_model)
    ]
    assert reports[0]["comparison_context"] == reports[1]["comparison_context"]
    difference, reason = tuning_improvement(*reports, "mse")
    assert difference, reason
    base, tuned = [report["target_averages"]["overall"]["mse"] for report in reports]
    assert difference["default"] == base
    assert difference["tuned"] == tuned
    assert difference["improvement_pct"] == pytest.approx(100 * (base - tuned) / base)

    async def inspect_shared_results():
        async with dashboard_user(second_page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=50)
            user.find(kind=ui.tab, content="성능 검증").click()
            await user.should_see(shared_model.label, retries=100)
            # 같은 날 학습한 기본 모델과 튜닝 모델은 날짜 제목을 공유할 수 있다.
            baseline_model = read_model_run(baseline, "PC A")
            tuned_button = user.find(marker=f"select-{shared_model.identity}")
            [tuned] = tuned_button.elements
            [default] = user.find(marker=f"select-{baseline_model.identity}").elements
            assert tuned.text != default.text
            tuned_button.click()
            await user.should_see(marker="model-study-origin")
            [selector] = user.find(kind=ui.select, content="비교할 평가 기록").elements
            keys = [
                key
                for key in selector.options
                if any(r["evaluation_id"] in key for r in reports)
            ]
            assert len(keys) == 2
            [metric] = user.find(marker="comparison-metric").elements
            with user:
                selector.set_value(keys)
                metric.set_value("mse")
            await user.should_see(f"오차 개선율 {difference['improvement_pct']:+.2f}%")
            user.find(marker="open-origin-study").click()
            await user.should_see(marker="recommended-trial", retries=100)
            [candidate] = user.find(marker="recommended-trial").elements
            assert candidate.value == number
            [settings] = user.find(marker="trial-settings").elements
            assert json.loads(settings.text) == expected

            # A changed final validation period and edited settings still use the
            # recommendation chosen on February's data.
            user.find(marker="apply-trial").click()
            user.find(marker="restore-study-data").click()
            await user.should_see("재학습 시 데이터 버전 확인")
            with user.scope(marker="training-panel"):
                for label in ("검증 종료 월", "검증 시작 월"):
                    [field] = user.find(kind=ui.select, content=label).elements
                    with user:
                        field.set_value("2024-03")
            set_field(user, "rounds", expected["rounds"] + 1)
            await user.should_see("튜닝 검증 월 2024-02")
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("공유 Drive 게시 완료", retries=450)

    asyncio.run(inspect_shared_results())
    [custom_folder] = [p for p in (pc_b / "models").glob("run-*") if p != folder]
    custom = read_model_run(drive / "models" / "lightgbm" / custom_folder.name, "Drive")
    assert custom.validation_months == ("2024-03",)
    assert custom.tuning_validation_months == ("2024-02",)
    assert "tuning_origin" not in custom.manifest


@pytest.mark.parametrize("after", [(120, 1), (60, 2), (60, 1)])
def test_study_location_rechecks_horizon_and_dataset_list(monkeypatch, after):
    from nicegui import run

    from ai_backend.ui.dashboard import _checked_study_location

    state = (60, 1)

    async def lookup(*args):
        nonlocal state
        state = after
        return "old-path"

    monkeypatch.setattr(run, "io_bound", lookup)
    check = _checked_study_location({"max_minutes": 60}, {}, lambda: state)
    if after == (60, 1):
        assert asyncio.run(check) == "old-path"
    else:
        with pytest.raises(ValueError, match="조회 중"):
            asyncio.run(check)
