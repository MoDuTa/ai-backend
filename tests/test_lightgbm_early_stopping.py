"""실제 LightGBM 학습, 표본 점수, 완료 모델과 사용자 중지의 경계."""

from dataclasses import replace

import duckdb
import lightgbm as lgb
import numpy as np
import pytest
from test_model_c_period_evidence import make_inputs

from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.training import tuning_monitor
from ai_backend.training.daejeon_policy import WEIGHTED
from ai_backend.training.lightgbm_early_stopping import (
    EarlyStopping,
    EarlyStoppingSpec,
    RoundSummary,
)
from ai_backend.training.model_artifacts import read_model, write_model
from ai_backend.training.model_c_data import install_encoding
from ai_backend.training.model_c_preparation import (
    PreparedModelCData,
    prepare_model_c_data,
)
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.train_model_c import fit_model_c, score_model_c
from ai_backend.training.tuning_control import (
    StopMode,
    TuningControl,
    TuningStopRequested,
    request_stop,
)
from ai_backend.training.tuning_monitor import MonitorSpec, build_monitor
from ai_backend.training.tuning_observer import TuningObserver
from ai_backend.training.tuning_progress import Execution, TuningRuntime

HORIZON = PredictionHorizon(30)
RENT, RETURN = HORIZON.targets
SETTINGS = {"objective": "regression", "num_threads": 1, "rounds": 70}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(tmp_path / "scratch"))
    with duckdb.connect(config={"threads": 1}) as db:
        files = {}
        for month in ("2025-01", "2025-02"):
            # 검증 월에는 대여 패턴만 뒤집는다. 반납은 상한까지 개선된다.
            rental = "if(i=0, 3, 10 - flow)" if month == "2025-02" else "flow"
            path = files[month] = tmp_path / f"{month}.parquet"
            db.sql(f"""
                SELECT 'ST' || i AS station_no,
                       TIMESTAMP '{month}-01' + i * INTERVAL '10 minutes' AS prediction_at_kst,
                       i%2 AS peak, if(i%3=0, 'A', 'B') AS model_station_id,
                       if(i%5=0, NULL, 1) AS weather,
                       {rental} AS target_rental_0_30, flow AS target_return_0_30,
                       if(i%4<2, 0.5, 1) AS weight_0_30
                FROM (SELECT i, (i%2)*10 AS flow FROM range(128) t(i))
            """).write_parquet(str(path))
        encoding = {"model_station_id": ["B", "A"]}
        install_encoding(db, encoding)
        yield PreparedModelCData(
            db=db,
            region="daejeon",
            target_basis=WEIGHTED,
            columns=("peak", "model_station_id", "weather"),
            categorical=["model_station_id"],
            encoding=encoding,
            horizon=HORIZON,
            staged=files,
            train_files=[str(files["2025-01"])],
            training_rows=dict.fromkeys(HORIZON.targets, 128),
            validation_rows=dict.fromkeys(HORIZON.targets, 128),
            validation_features={"2025-02": files["2025-02"]},
            inputs=[],
            local_only=True,
            target_boundaries=[],
        )


def test_minimum_patience_and_reset():
    state = EarlyStopping(EarlyStoppingSpec())
    for i in range(1, 111):
        # 79회까지 개선, 80회가 최적. 같은 점수는 개선으로 세지 않는다.
        assert state.observe(i, 100 - min(i, 80)) == (i == 110)
    assert (state.best_round, state.executed) == (80, 110)
    state = EarlyStopping(EarlyStoppingSpec())
    for i in range(1, 51):
        assert state.observe(i, 10 - min(i, 10)) == (i == 50)
    assert state.best_round == 10
    state = EarlyStopping(EarlyStoppingSpec(1, 3))
    assert [state.observe(i, v) for i, v in enumerate([5, 6, 5, 4, 4, 4, 4], 1)] == [
        False
    ] * 6 + [True]
    assert state.best_round == 4


def test_reject_invalid_scores_and_partial_or_inconsistent_maps():
    for score in (-1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            EarlyStopping(EarlyStoppingSpec()).observe(1, score)
    for kwargs in (
        {"min_rounds": 0},
        {"patience": True},
        {"min_delta": np.nan},
        {"min_delta": -1},
    ):
        with pytest.raises(ValueError):
            EarlyStoppingSpec(**kwargs)
    for bad in (
        {},
        {RENT: 1},
        {RENT: 1, RETURN: 0},
        {RENT: 1, RETURN: True},
        {RENT: 11, RETURN: 1},
        {RENT: 1, RETURN: 1, "extra": 1},
    ):
        with pytest.raises(ValueError):
            RoundSummary({RENT: 10, RETURN: 10}, bad).validate(HORIZON.targets, 10)
    with pytest.raises(ValueError):
        RoundSummary({RENT: 11, RETURN: 10}, {RENT: 1, RETURN: 1}).validate(
            HORIZON.targets, 10
        )


@pytest.mark.parametrize("limit", [40, 70])
def test_selected_boosters_match_full_prefix_and_reloaded_predictions(
    data, tmp_path, limit
):
    settings = {**SETTINGS, "rounds": limit}
    monitor = build_monitor(data, MonitorSpec("rmse", max_rows=63))
    samples = {key: monitor.for_target(key) for key in HORIZON.targets}
    full = fit_model_c(data, settings=settings, report=lambda _: None)
    events, records, received, scores = [], [], {}, {}

    def completed(target, model):
        received[target] = model
        sample = monitor.for_target(target)
        assert sample is samples[target]
        scores[target] = monitor.score(target, model.predict(sample.X, num_threads=1))

    models = fit_model_c(
        data,
        settings=settings,
        report=events.append,
        on_model=completed,
        monitor=monitor,
        early_stopping=EarlyStoppingSpec(),
        on_rounds=records.append,
    )
    assert tuple(received) == HORIZON.targets
    [summary] = records
    assert summary.executed_rounds_by_target == {RENT: min(50, limit), RETURN: limit}
    assert summary.best_rounds_by_target == {RENT: 1, RETURN: limit}
    assert settings["rounds"] == limit
    for index, (target, model) in enumerate(models.items(), 1):
        assert received[target] is model
        best = summary.best_rounds_by_target[target]
        executed = summary.executed_rounds_by_target[target]
        assert [
            (e.iteration, e.max_iterations, e.target_index)
            for e in events
            if e.iteration and e.target == target
        ] == [(i, limit, index) for i in range(1, executed + 1)]
        assert model.current_iteration() == model.best_iteration == best
        assert full[target].current_iteration() == limit
        assert model.best_score["monitor"] == pytest.approx({"rmse": scores[target]})
        path = tmp_path / f"{target}.txt"
        manifest = {"algorithm": "lightgbm"}
        write_model(path, model, target, manifest)
        restored = read_model(path, target, manifest, threads=1)
        assert restored.current_iteration() == best
        x = samples[target].X
        expected = full[target].predict(x, num_iteration=best, num_threads=1)
        for candidate in (model, restored):
            np.testing.assert_array_equal(
                candidate.predict(x, num_iteration=-1, num_threads=1), expected
            )
    result = score_model_c(
        data, models, threads=1, selection_metric="rmse", include_inventory=False
    )
    assert result["overall"][RENT]["samples"] == 128
    assert result["selection_score"] != pytest.approx(monitor.average(scores))
    # 같은 모델을 전체 128개 행에 별도로 적용한 결과와 일치한다.
    all_rows = build_monitor(data, MonitorSpec("rmse"))
    for target, model in models.items():
        x = all_rows.for_target(target).X
        assert result["overall"][target]["rmse"] == pytest.approx(
            all_rows.score(target, model.predict(x, num_threads=1))
        )


def test_disabled_and_monitor_only_keep_all_rounds(data, monkeypatch):
    monitor = build_monitor(data, MonitorSpec())

    def unexpected(*args, **kwargs):
        pytest.fail("비활성 학습에서 검증을 수행했습니다.")

    monkeypatch.setattr(tuning_monitor, "build_monitor", unexpected)
    monkeypatch.setattr(lgb.Dataset, "create_valid", unexpected)
    monkeypatch.setattr(lgb.Booster, "predict", unexpected)
    full = fit_model_c(data, settings=SETTINGS, report=lambda _: None)
    received, records = {}, []
    models = fit_model_c(
        data,
        settings=SETTINGS,
        report=lambda _: None,
        monitor=monitor,
        on_model=received.__setitem__,
        on_rounds=records.append,
    )
    assert models == received
    assert (
        records[0].executed_rounds_by_target
        == records[0].best_rounds_by_target
        == dict.fromkeys(HORIZON.targets, 70)
    )
    for target, model in models.items():
        assert model.model_to_string() == full[target].model_to_string()
        assert model.current_iteration() == 70


def test_invalid_configuration_and_interrupted_model_not_published(data, monkeypatch):
    monitor = build_monitor(data, MonitorSpec())
    received, records = [], []
    options = {
        "report": lambda _: None,
        "settings": SETTINGS,
        "early_stopping": EarlyStoppingSpec(),
        "on_model": lambda *args: received.append(args),
        "on_rounds": records.append,
    }
    with pytest.raises(ValueError, match="검증 표본"):
        fit_model_c(data, **options)
    with pytest.raises(ValueError, match="LightGBM"):
        fit_model_c(data, algorithm="xgboost", monitor=monitor, **options)
    with pytest.raises(ValueError, match="피처"):
        fit_model_c(
            replace(data, columns=data.columns[::-1]), monitor=monitor, **options
        )
    monkeypatch.setattr(tuning_monitor.TuningMonitor, "score", lambda *args: np.nan)
    with pytest.raises(ValueError, match="점수"):
        fit_model_c(data, monitor=monitor, **options)
    assert not received and not records


@pytest.mark.parametrize("mode", [StopMode.IMMEDIATE, StopMode.AFTER_TRIAL])
def test_control_wins_on_stopping_iteration_and_releases_runtime(data, tmp_path, mode):
    runtime = TuningRuntime(tmp_path, "monitor-test", region=data.region)
    key = Execution(data.region, "monitor-test")
    events, received, records = [], [], []
    observer = TuningObserver(runtime, key, 1, HORIZON.targets, (70, 70), events.append)
    monitor = build_monitor(data, MonitorSpec())
    iterations = []
    with observer.observe():
        control = TuningControl(runtime, key)
        observer.ready(
            "example", {"remaining_trials": 1, "trial_counts": {}, "trials": []}
        )
        key = observer.key
        control.bind(key.study_id, key.study_uuid)
        assert control.boundary(None)
        observer.begin(0)
        observer.candidate(70)

        def check(*, force=False, final=False):
            # 50번째 on_iteration의 확인 시점에 이미 접수된 요청을 읽는다.
            race = len(iterations) == 49
            if race:
                request_stop(runtime, key, mode=mode)
            control.check_stop(force=force or race, final=final)

        def progress(event):
            if event.iteration:
                iterations.append(event.iteration)
            observer.iteration(event)

        def train():
            return fit_model_c(
                replace(data, check_stop=check, on_stage=observer.stage),
                settings=SETTINGS,
                report=progress,
                monitor=monitor,
                early_stopping=EarlyStoppingSpec(),
                on_model=lambda target, model: received.append(target),
                on_rounds=records.append,
            )

        if mode == StopMode.IMMEDIATE:
            with pytest.raises(TuningStopRequested):
                train()
            assert control.state.stop_acknowledged
            assert iterations == list(range(1, 50))
            assert not received and not records
        else:
            models = train()
            assert tuple(received) == HORIZON.targets
            assert records[0].executed_rounds_by_target == {RENT: 50, RETURN: 70}
            assert any(
                e.target == RENT and e.iteration == 50 and e.max_iterations == 70
                for e in events
            )
            assert all(
                e.iteration is None or e.iteration <= 50
                for e in events
                if e.target == RENT
            )
            assert {e.target for e in events if e.stage == "matrix"} == set(
                HORIZON.targets
            )
            assert all(e.version == 1 for e in events)
            assert not control.state.stop_acknowledged
            observer.stage("validate")
            assert (
                score_model_c(data, models, threads=1, include_inventory=False)[
                    "selection_score"
                ]
                is not None
            )
            assert not control.boundary(0)
            assert control.state.stop_acknowledged
            observer.status = "PARTIAL"
        control.close()
    assert runtime.active() is None
    assert not list((tmp_path / "scratch").iterdir())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_six_targets_reuse_the_same_samples_without_extra_trees(tmp_path, region):
    # 18행에서 min_data_in_leaf=20이면 첫 트리 뒤에 새 분할이 없다.
    # 반복 콜백 수와 물리적인 트리 수의 차이를 검증한다.
    make_inputs(tmp_path, region)
    sources = output_profiles(tmp_path, region=region)["features-base"]
    with prepare_model_c_data(
        tmp_path,
        "features-base",
        sources,
        ("2025-06",),
        ("2025-07",),
        region=region,
        horizon=PredictionHorizon(120),
        threads=1,
    ) as prepared:
        monitor = build_monitor(prepared, MonitorSpec())
        before = monitor.metadata()
        reports = []
        for spec in (None, EarlyStoppingSpec()):
            scores = {}

            def completed(target, model, scores=scores):
                sample = monitor.for_target(target)
                scores[target] = monitor.score(
                    target, model.predict(sample.X, num_threads=1)
                )

            models = fit_model_c(
                prepared,
                settings=SETTINGS,
                report=lambda _: None,
                on_model=completed,
                on_rounds=reports.append,
                early_stopping=spec,
                monitor=monitor,
            )
            assert tuple(scores) == prepared.horizon.targets
            assert monitor.metadata() == before
            assert all(model.num_trees() == 1 for model in models.values())
            full = score_model_c(prepared, models, threads=1, include_inventory=False)
            assert full["selection_score"] == pytest.approx(monitor.average(scores))
        assert reports[0].executed_rounds_by_target == dict.fromkeys(
            prepared.horizon.targets, 70
        )
        assert reports[1].executed_rounds_by_target == dict.fromkeys(
            prepared.horizon.targets, 50
        )
        assert reports[1].best_rounds_by_target == dict.fromkeys(
            prepared.horizon.targets, 1
        )


def test_bagging_keeps_best_tree_prefix_and_actual_refit_round(data, tmp_path):
    # 이 설정은 일부 반복에서만 잎당 최소 행 수를 만족한다.
    data = replace(
        data, columns=("peak",), categorical=[], encoding={}, target_basis=""
    )
    settings = {
        **SETTINGS,
        "rounds": 30,
        "min_data_in_leaf": 25,
        "bagging_freq": 1,
        "bagging_fraction": 0.45,
        "seed": 42,
    }

    def fit(limit):
        return fit_model_c(
            data, settings={**settings, "rounds": limit}, report=lambda _: None
        )[RENT]

    full = fit(30)
    prefix = fit(15)
    trees = prefix.num_trees()
    assert 1 < trees < 15 and trees < full.num_trees()
    # 15회 실행으로 얻은 두 집단의 예측값이 검증 정답인 경우를 구성한다.
    probe = np.array([[0], [1]], dtype=np.float32)
    low, high = prefix.predict(probe, num_threads=1).tolist()
    path = tmp_path / "bagging.parquet"
    data.db.sql(
        """
        SELECT * REPLACE (if(peak=0, ?::DOUBLE, ?::DOUBLE) AS target_rental_0_30)
        FROM read_parquet(?)
    """,
        params=[low, high, str(data.staged["2025-02"])],
    ).write_parquet(str(path))
    data = replace(data, staged={**data.staged, "2025-02": path})
    monitor = build_monitor(data, MonitorSpec("mse"))
    reports = []
    selected = fit_model_c(
        data,
        settings=settings,
        report=lambda _: None,
        early_stopping=EarlyStoppingSpec(),
        monitor=monitor,
        on_rounds=reports.append,
    )[RENT]
    best = reports[0].best_rounds_by_target[RENT]
    assert reports[0].executed_rounds_by_target[RENT] == 30
    assert trees < best <= 15
    assert selected.num_trees() == trees
    for model in (selected, fit(best)):
        np.testing.assert_array_equal(
            model.predict(probe, num_iteration=-1, num_threads=1),
            full.predict(probe, num_iteration=trees, num_threads=1),
        )


def test_interior_best_at_cap_without_on_model(data, tmp_path):
    # 학습률 0.1에서 두 집단의 7회차 예측값에 맞춘 검증 정답이다.
    path = tmp_path / "interior.parquet"
    data.db.sql(
        """
        SELECT * REPLACE (5 + (target_return_0_30 - 5) * (1 - pow(0.9, 7))
                          AS target_rental_0_30)
        FROM read_parquet(?)
    """,
        params=[str(data.staged["2025-02"])],
    ).write_parquet(str(path))
    data = replace(data, staged={**data.staged, "2025-02": path})
    monitor = build_monitor(data, MonitorSpec("mse"))
    settings = {**SETTINGS, "rounds": 20, "learning_rate": 0.1}
    baseline = fit_model_c(data, settings=settings, report=lambda _: None)
    reports = []
    selected = fit_model_c(
        data,
        settings=settings,
        report=lambda _: None,
        early_stopping=EarlyStoppingSpec(),
        monitor=monitor,
        on_rounds=reports.append,
    )
    assert reports[0].executed_rounds_by_target[RENT] == 20
    assert reports[0].best_rounds_by_target[RENT] == selected[RENT].num_trees() == 7
    sample = monitor.for_target(RENT)
    np.testing.assert_array_equal(
        baseline[RENT].predict(sample.X, num_iteration=7, num_threads=1),
        selected[RENT].predict(sample.X, num_iteration=-1, num_threads=1),
    )
