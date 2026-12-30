"""타깃별 워커의 수명, 출력 및 중단 시 완료 기록을 확인한다."""

import json
import os
from pathlib import Path

import numpy as np
import psutil
import pytest
from test_prediction_horizons import prepare

from ai_backend.training import train_model_c as training
from ai_backend.training.model_artifacts import ModelArtifacts
from ai_backend.training.worker_process import run_worker


@pytest.mark.parametrize("refit", [False, True])
def test_six_targets_use_separate_workers_and_match_direct_fit(tmp_path, monkeypatch, refit):
    workers = []
    observed = []
    parent = psutil.Process()

    def monitor(folder, target, progress, on_memory, *, algorithm):
        assert not any(worker.is_running() for worker in workers)
        request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
        assert request["rounds"] == (best[target] if refit else 2)
        assert request["train_files"] == data.train_files
        assert request["rows"] == data.training_rows[target]
        assert tuple(artifacts.completed) == data.horizon.targets[: len(workers)]

        def record(event):
            if event["stage"] == "worker_ready":
                worker = psutil.Process(event["pid"])
                assert worker.pid != os.getpid()
                workers.append(worker)
            elif event["stage"] == "fit":
                assert workers[-1].pid == event["pid"]
                observed.append((parent.memory_info().rss, event["worker_rss_bytes"]))
            elif event["stage"] == "worker_exit":
                assert event["exit_code"] == 0

        run_worker(folder, target, progress, record, algorithm=algorithm)
        assert not workers[-1].is_running()

    monkeypatch.setattr(training, "run_worker", monitor)
    with prepare(tmp_path, 120) as data:
        best = {target: i for i, target in enumerate(data.horizon.targets, 1)}
        manifest = {"run_id": "test", "algorithm": "lightgbm"}
        if refit:
            manifest["best_rounds_by_target"] = best
        artifacts = ModelArtifacts(tmp_path, manifest, data.horizon)
        with monkeypatch.context() as patch:

            def no_parent_fit(*args, **kwargs):
                pytest.fail("부모 프로세스에서 학습 또는 검증 모델 로딩 시도")

            patch.setattr(training, "fit_lightgbm_regressor", no_parent_fit)
            patch.setattr(artifacts, "load_models", no_parent_fit)
            training._fit_targets(
                data,
                algorithm="lightgbm",
                settings={"rounds": 6 if refit else 2, "num_threads": 1, "min_data_in_leaf": 2},
                report=lambda _: None,
                sink=artifacts,
            )
        assert len(workers) == 6
        assert observed
        print(
            "Sampled fit RSS (parent, worker) MiB",
            [(round(p / 2**20, 1), round(w / 2**20, 1)) for p, w in observed],
        )
        direct = training.fit_model_c(
            data,
            settings={"rounds": 6 if refit else 2, "num_threads": 1, "min_data_in_leaf": 2},
            report=lambda _: None,
        )
        saved = artifacts.load_models(threads=1)
        assert tuple(saved) == data.horizon.targets
        for target in saved:
            with data.training_matrix(target) as (matrix, _):
                np.testing.assert_allclose(
                    saved[target].predict(matrix, num_threads=1),
                    direct[target].predict(matrix, num_threads=1, num_iteration=best[target] if refit else 2),
                    rtol=0, atol=0,
                )


def test_interrupted_worker_does_not_commit_partial_model(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(scratch))

    def abort(folder, target, progress, on_memory, *, algorithm):
        request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
        Path(request["scratch"], "spill.tmp").write_bytes(b"spill")
        (folder / request["filename"]).write_bytes(b"partial")
        raise RuntimeError("워커 중단")

    monkeypatch.setattr(training, "run_worker", abort)
    with prepare(tmp_path, 60) as data:
        artifacts = ModelArtifacts(
            tmp_path, {"run_id": "test", "algorithm": "random_forest"}, data.horizon
        )
        with pytest.raises(RuntimeError, match="워커 중단"):
            training._fit_targets(
                data,
                algorithm="random_forest",
                settings=None,
                report=lambda _: None,
                sink=artifacts,
            )
        assert not artifacts.completed
        assert not list(artifacts.bundle.iterdir())
        assert list(artifacts.folder.iterdir()) == [artifacts.bundle]
    assert not list(scratch.iterdir())


def test_monthly_validation_releases_previous_predictor(tmp_path, monkeypatch):
    import weakref

    from ai_backend.training.model_c_metrics import ScoringFeatures, evaluate_months

    scratch = tmp_path / "scratch"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(scratch))
    refs = []

    def load(target):
        assert all(ref() is None for ref in refs)

        def predict(batch):
            return {target: np.zeros(batch.num_rows)}

        refs.append(weakref.ref(predict))
        return ScoringFeatures("x.slot_10min", "", 1, predict)

    with prepare(tmp_path, 60) as data:
        report = evaluate_months(
            data.db, data.validation_features, data.staged, ("2024-02",), load, None
        )
        assert report["overall"]["return_0_30"]["samples"] == 16
        assert report["overall"]["return_0_60"]["samples"] == 13
    assert len(refs) == 4 and all(ref() is None for ref in refs)
    assert not list(scratch.iterdir())
