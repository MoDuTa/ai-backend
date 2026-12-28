"""Regression checks for saved evaluation reports and metric selection in NiceGUI."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.model_c_data import RECORDED_TARGET_BASIS, TARGETS
from ai_backend.training.model_catalog import read_report
from ai_backend.ui.model_c_results import comparable_flow_scores, comparison_panel


def report(mae: float, mse: float) -> dict:
    row = {
        target: {"samples": 3, "mae": mae, "mse": mse, "rmse": mse**0.5}
        for target in TARGETS
    }
    return {
        "profile": "features-base",
        "target_basis": RECORDED_TARGET_BASIS,
        "evaluation_kind": "independent_test",
        "comparison_context": {
            "region": "seoul",
            "profile": "features-base",
            "target_basis": RECORDED_TARGET_BASIS,
            "scoring_version": FLOW_SCORING_VERSION,
            "evaluation_kind": "independent_test",
            "datasets": {"2024-03": "a" * 64},
        },
        "monthly": {"2024-03": deepcopy(row)},
        "overall": row,
        "selection_metric": "mse",
    }


def test_saved_metrics_verify_manifest_and_keep_legacy_and_unavailable_scores(
    tmp_path: Path,
):
    path = tmp_path / "metrics.json"
    scores = report(1, 3)
    manifest = {
        **{k: scores[k] for k in ("profile", "target_basis", "evaluation_kind")},
        "region": "seoul",
        "scoring_version": FLOW_SCORING_VERSION,
        "evaluation_months": ["2024-03"],
        "datasets": [
            {"name": "features-base/2024-03", "context": "test", "sha256": "a" * 64}
        ],
    }
    path.with_name("manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    path.write_text(json.dumps(scores), encoding="utf8")
    saved = read_report(path, "features-base")
    assert saved["comparison_context"] == scores["comparison_context"]
    assert (
        saved["selection_score"] == 3
        and saved["target_averages"]["overall"]["mse"] == 3
    )
    assert saved["overall"][TARGETS[0]] == scores["overall"][TARGETS[0]]
    scores["selection_unavailable_reason"] = (
        "정답 기준이 달라 종합 점수를 계산할 수 없습니다."
    )
    path.write_text(json.dumps(scores), encoding="utf8")
    blocked = read_report(path, "features-base")
    assert (
        blocked["selection_unavailable_reason"]
        == scores["selection_unavailable_reason"]
    )
    assert (
        blocked["selection_score"] is None
        and blocked["target_averages"]["monthly"]["2024-03"]["mse"] is None
    )
    manifest["datasets"][0]["sha256"] = "b" * 64
    path.with_name("manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    assert "comparison_context" not in read_report(path, "features-base")
    old = {"samples": 2, "mae": 1.5}
    path.write_text(
        json.dumps(
            {"overall": {TARGETS[0]: old}, "monthly": {"2024-03": {TARGETS[0]: old}}}
        ),
        encoding="utf8",
    )
    legacy = read_report(path, "features-base")
    assert legacy["overall"][TARGETS[0]] == old and "comparison_context" not in legacy


@pytest.mark.parametrize(
    "mismatch",
    ["region", "kind", "checksum", "count", "postprocessing", "missing", "unavailable"],
)
def test_different_reports_cannot_receive_a_joint_ranking(mismatch: str):
    first, second = report(1, 5), report(2, 4)
    context = second["comparison_context"]
    if mismatch == "region":
        context["region"] = "daejeon"
    elif mismatch == "kind":
        context["evaluation_kind"] = second["evaluation_kind"] = "revalidation"
    elif mismatch == "checksum":
        context["datasets"]["2024-03"] = "b" * 64
    elif mismatch == "count":
        second["monthly"]["2024-03"][TARGETS[1]]["samples"] = second["overall"][
            TARGETS[1]
        ]["samples"] = 2
    elif mismatch == "postprocessing":
        context["scoring_version"] = "different"
    elif mismatch == "missing":
        del second["comparison_context"]
    else:
        second["selection_unavailable_reason"] = "기준 미확인"
    ranks, reason = comparable_flow_scores({"A": first, "B": second}, "mae")
    assert not ranks and reason


@pytest.mark.parametrize(
    "counts, comparable",
    [
        ((4, 6), False),
        ((4, 4), True),
        ((None, 6), True),
        ((None, 4, 4), True),
        ((None, 4, 6), False),
        ((4, None, 6), False),
        ((4, 6, None), False),
    ],
)
def test_ranking_compares_known_candidate_counts_across_models(counts, comparable):
    selected = {}
    for i, count in enumerate(counts):
        scores = report(i + 1, (i + 1) ** 2)
        if count is not None:
            for row in (scores["overall"], scores["monthly"]["2024-03"]):
                for target in TARGETS:
                    row[target]["candidate_samples"] = count
        selected[str(i)] = scores

    ranked, reason = comparable_flow_scores(selected, "mae")
    if comparable:
        assert ranked == [(str(i), i + 1) for i in range(len(counts))]
        assert not reason
    else:
        assert not ranked and "후보 표본 수" in reason


def test_ranking_checks_each_month_and_target_even_when_totals_match():
    first, second = report(1, 1), report(2, 4)
    for scores, counts in ((first, (4, 6)), (second, (6, 4))):
        scores["comparison_context"]["datasets"]["2024-04"] = "b" * 64
        scores["monthly"]["2024-04"] = deepcopy(scores["monthly"]["2024-03"])
        for target in TARGETS:
            scores["overall"][target]["samples"] = 6
        scores["overall"][TARGETS[-1]]["candidate_samples"] = 10
        for month, count in zip(("2024-03", "2024-04"), counts, strict=True):
            scores["monthly"][month][TARGETS[-1]]["candidate_samples"] = count
    ranked, reason = comparable_flow_scores({"A": first, "B": second}, "rmse")
    assert not ranked and "후보 표본 수" in reason


def test_daejeon_policy_labels_and_comparison_notice():
    from ai_backend.training.daejeon_policy import BASES

    reports = {}
    for key, basis in BASES.items():
        row = report(1, 5)
        row.update(region="daejeon", target_basis=basis)
        row["comparison_context"].update(region="daejeon", target_basis=basis)
        reports[key] = row

    def page():
        comparison_panel(reports, {k: f"실행 {k}" for k in reports})

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            [records] = user.find(kind=ui.select, content="비교할 평가 기록").elements
            for key in BASES:
                assert f"정답 정책 {key}" in records.options[key]
            with user:
                records.set_value(["A", "C"])
            await user.should_see("평가 표본이 다를 수 있습니다")
            with user:
                records.set_value(["B", "C"])
            await user.should_see("학습 가중치가 다릅니다")
            await user.should_not_see("실측 재고")
            await user.should_not_see("평가 표본이 다를 수 있습니다")

    asyncio.run(interact())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_web_shows_demand_baselines_and_can_switch_month(region):
    recorded = report(1, 1)
    recorded["region"] = region
    metrics = {"samples": 3, "candidate_samples": 5, "mae": 1., "rmse": 1., "wape": 10.}
    comparison = {
        "methods": {method: metrics for method in ("model", "zero_demand", "historical_mean")},
        "mae_improvement_pct": {"zero_demand": 0., "historical_mean": 0.},
    }
    recorded["demand_comparison"] = {
        "overall": {"rental_0_30": comparison},
        "monthly": {"2024-03": {"return_0_30": comparison}},
        "notes": {"2024-03": "일부 기준선 입력 확인 필요"},
    }

    def page():
        comparison_panel({"current": recorded}, {"current": "실행"})

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("대여·반납량 기준선 비교")
            summary_note = "2024-03 · 일부 기준선 입력 확인 필요"
            await user.should_see(summary_note)
            [table] = user.find(marker="demand-comparison").elements
            assert {row["method"] for row in table.rows} == {"모델 C", "0건", "56일 평균"}
            assert all(row["samples"] == "3 / 5" for row in table.rows)
            [period] = user.find(kind=ui.select, content="평가 월").elements
            with user:
                period.set_value("2024-03")
            [table] = user.find(marker="demand-comparison").elements
            assert {(row["target"], row["method"]) for row in table.rows} == {
                ("0~30분 반납", method) for method in ("모델 C", "0건", "56일 평균")
            }
            await user.should_see("일부 기준선 입력 확인 필요")
            await user.should_not_see(summary_note)
            with user:
                period.set_value("전체")
            await user.should_see(summary_note)

    asyncio.run(interact())


@pytest.mark.parametrize("missing", [None, "wape", "rmse"])
def test_saved_demand_report_requires_displayed_keys_even_without_common_rows(tmp_path, missing):
    recorded = report(1, 1)
    flow = {
        **recorded["overall"],
        **{key: {"samples": 3, "mae": 1} for key in ("rental_0_60", "return_0_60")},
    }
    recorded["overall"] = flow
    recorded["monthly"]["2024-03"] = flow
    metrics = {
        "samples": 0, "candidate_samples": 3, "mae": None, "rmse": None, "wape": None,
    }
    comparison = {
        key: {"methods": {
            method: dict(metrics) for method in ("model", "zero_demand", "historical_mean")
        }} for key in flow
    }
    if missing:
        del comparison["rental_0_30"]["methods"]["historical_mean"][missing]
    recorded["demand_comparison"] = {
        "overall": comparison, "monthly": {"2024-03": comparison},
    }
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(recorded), encoding="utf8")
    restored = read_report(path, "features-base")
    assert restored["overall"]["rental_0_30"]["mae"] == 1
    assert ("demand_comparison" in restored) is (missing is None)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("total", [0, 1, 2])
def test_only_demand_comparison_is_dropped_on_inconsistent_monthly_counts(
    tmp_path, region, total
):
    recorded = report(1, 1)
    recorded["region"] = region
    flow = recorded["overall"]
    for key in ("rental_0_60", "return_0_60"):
        flow[key] = {"samples": 3, "mae": 1}
    recorded["monthly"] = {
        month: {key: {**score, "samples": n} for key, score in flow.items()}
        for month, n in (("2024-03", 1), ("2024-04", 2))
    }

    def comparison(samples, candidates):
        metric = {
            "samples": samples,
            "candidate_samples": candidates,
            "mae": 1 if samples else None,
            "rmse": 1 if samples else None,
            "wape": None,
        }
        return {
            key: {
                "methods": dict.fromkeys(
                    ("model", "zero_demand", "historical_mean"), metric
                )
            }
            for key in flow
        }

    overall = comparison(1, 3)
    overall["return_0_60"] = comparison(total, 3)["return_0_60"]
    recorded["demand_comparison"] = {
        "overall": overall,
        "monthly": {"2024-03": comparison(1, 1), "2024-04": comparison(0, 2)},
    }
    path = tmp_path / "metrics.json"
    (tmp_path / "manifest.json").write_text(
        json.dumps({"region": region}), encoding="utf8"
    )
    path.write_text(json.dumps(recorded), encoding="utf8")
    restored = read_report(path, "features-base", region=region)
    assert restored["overall"]["return_0_60"]["mae"] == 1
    assert restored["selection_score"] == 1
    assert ("demand_comparison" in restored) is (total == 1)


def test_changing_comparison_metric_updates_scores_units_and_rank():
    first, second = report(1, 5), report(2, 4)

    def page():
        comparison_panel({"A": first, "B": second}, {"A": "모델 A", "B": "모델 B"})

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            [records] = user.find(kind=ui.select, content="비교할 평가 기록").elements
            with user:
                records.set_value(["A", "B"])
            [table] = user.find(marker="flow-scores").elements
            assert [(entry["key"], entry["rank"]) for entry in table.rows] == [
                ("A", "1"),
                ("B", "2"),
            ]
            [choice] = user.find(marker="comparison-metric").elements
            with user:
                choice.set_value("mse")
            [table] = user.find(marker="flow-scores").elements
            assert [(e["key"], e["average"]) for e in table.rows] == [
                ("B", "4.000"),
                ("A", "5.000"),
            ]
            await user.should_see("월별 MSE · 건²")
            assert table.rows[0][TARGETS[0]] == "4.000 · 3행"
            assert set(choice.options) == {"mae", "mse", "rmse"}
            for details in user.find(marker="flow-report").elements:
                names = {col["name"] for col in details.columns}
                assert {"mae", "mse", "rmse", "wape", "r2", "bias"} <= names
                assert details.rows[1]["wape"] == "미계산"
                assert details.rows[1]["candidates"] == "미기록"

    asyncio.run(interact())


def test_independent_evaluation_filters_months_and_runs_selected_metric(
    tmp_path, monkeypatch
):
    from ai_backend.training.model_catalog import read_model_run
    from ai_backend.training.run_history import Operator
    from ai_backend.ui import model_validation

    folder = tmp_path / "run-demo"
    folder.mkdir()
    files = {target: f"{target}.txt" for target in TARGETS}
    for filename in files.values():
        (folder / filename).write_text("test model", encoding="utf8")
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": folder.name,
                "workflow_experiment": {
                    "experiment_id": "exp-1",
                    "group_id": "group-check",
                },
                "created_at_kst": "2024-04-01T16:00:00+09:00",
                "profile": "features-base",
                "algorithm": "lightgbm",
                "feature_columns": ["station_no"],
                "models": files,
                "training_months": ["2024-01"],
                "validation_months": ["2024-02"],
                "tuning_validation_months": ["2024-03"],
                "selection_metric": "rmse",
            }
        ),
        encoding="utf8",
    )
    model = read_model_run(folder, "로컬")
    choices = {
        "features-base": dict.fromkeys(["2024-02", "2024-03", "2024-04", "2024-06"])
    }
    roots = {str(tmp_path): ("로컬", choices)}
    monkeypatch.setattr(
        model_validation,
        "scan_validation_sources",
        lambda *_, region: ([model], 0, roots, {}),
    )
    captured = []

    def evaluate(model, path, start, end, **kwargs):
        captured.append(
            (start, end, kwargs["evaluation_kind"], kwargs["selection_metric"])
        )
        result = report(1, 3)
        result["monthly"] = {start: result["overall"]}
        result["evaluation_months"] = [start]
        return {**result, "evaluation_id": "eval-test"}

    monkeypatch.setattr(model_validation, "evaluate_saved_model", evaluate)

    def page():
        model_validation.validation_workspace(
            tmp_path, tmp_path, lambda: None, Operator("tester", "테스터")
        )

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="모델 새로고침").click()
            await user.should_see(model.label)
            user.find(kind=ui.button, content=model.label).click()
            await user.should_see("실행 제목 · 2024-04-01")
            [groups] = user.find(marker="validation-experiment-group").elements
            assert "group-check" in groups.options
            with user:
                groups.set_value("group-check")
            await user.should_see("실험 그룹 · group-check · exp-1")
            [kind] = user.find(marker="evaluation-kind").elements
            [metric] = user.find(marker="evaluation-metric").elements
            [first] = user.find(kind=ui.select, content="검증 시작 월").elements
            [last] = user.find(kind=ui.select, content="검증 종료 월").elements
            [start] = user.find(kind=ui.button, content="검증 실행").elements
            await user.should_see("튜닝 검증 월 · 2024-03")
            assert metric.value == "rmse" and first.value == "2024-02" and start.enabled
            assert "2024-03" in first.options
            with user:
                kind.set_value("independent_test")
                metric.set_value("mse")
            assert (
                first.options == ["2024-04", "2024-06"]
                and first.value == last.value == "2024-04"
            )
            with user:
                last.set_value("2024-06")
            assert not start.enabled
            await user.should_see("학습셋이 없는 월")
            with user:
                last.set_value("2024-04")
            user.find(kind=ui.button, content="검증 실행").click()
            await user.should_see("독립 테스트 완료")
            assert captured == [("2024-04", "2024-04", "independent_test", "mse")]
            [selector] = user.find(marker="comparison-metric").elements
            assert selector.value == "mse"

    asyncio.run(interact())


def test_dashboard_daejeon_evaluation_only_offers_matching_months(
    tmp_path, monkeypatch
):
    from ai_backend.ui.dashboard import dashboard

    drive, datasets, models = tmp_path / "drive", tmp_path / "sets", tmp_path / "models"
    area = Path("regions/daejeon")
    (drive / area).mkdir(parents=True)
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    for month in ("2025-07", "2025-12", "2026-01", "2026-06", "2026-07"):
        folder = datasets / area / "features-base" / month
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(
            json.dumps({"month": month, "region": "daejeon"}), encoding="utf8"
        )
        for name in ("features.parquet", "targets.parquet"):
            (folder / name).touch()
    model = models / area / "run-demo"
    model.mkdir(parents=True)
    files = {target: f"{target}.txt" for target in TARGETS}
    for filename in files.values():
        (model / filename).write_text("test model", encoding="utf8")
    manifest = {
        "region": "daejeon",
        "run_title": "타슈 실험",
        "profile": "features-base",
        "feature_columns": ["station_no"],
        "models": files,
        "training_months": ["2025-06"],
        "validation_months": ["2025-07"],
        "target_basis": RECORDED_TARGET_BASIS,
    }
    (model / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    (model / "metrics.json").write_text(
        json.dumps({"region": "daejeon", "overall": {}, "monthly": {}}), encoding="utf8"
    )

    def page():
        dashboard(drive, datasets, models, tmp_path / "jobs")

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=50)
            [area_select] = user.find(kind=ui.select, content="지역").elements
            with user:
                area_select.set_value("daejeon")
            await user.should_see("대전은 NASA", retries=50)
            user.find(kind=ui.tab, content="성능 검증").click()
            await user.should_see("대전 · 조회된 모델 1개", retries=50)
            await user.should_not_see("서울 Q04 · 공통 평가")
            user.find(kind=ui.button, content="LightGBM · 타슈 실험").click()
            [first] = user.find(marker="evaluation-start-month").elements
            [kind] = user.find(marker="evaluation-kind").elements
            assert first.options == ["2025-07", "2025-12"]
            with user:
                kind.set_value("independent_test")
            assert first.options == ["2026-01", "2026-06"]
            assert first.value == "2026-01"
            assert all(
                "inventory" not in toggle.options
                for toggle in user.find(kind=ui.toggle).elements
            )
            with user:
                area_select.set_value("seoul")
            await user.should_see("서울 · 조회된 모델 0개", retries=50)
            await user.should_see("서울 Q04 · 공통 평가", retries=50)
            await user.should_not_see("타슈 실험")

    asyncio.run(interact())


def test_horizon_comparison_keeps_legacy_runs_out_of_extended_rankings():
    from ai_backend.training.prediction_horizons import PredictionHorizon

    extended = report(2, 4)
    extended["max_minutes"] = 120
    for row in [extended["overall"], extended["monthly"]["2024-03"]]:
        for name in PredictionHorizon(120).metric_keys:
            row[name] = {"samples": 3, "mae": 2, "mse": 4, "rmse": 2}
    assert not comparable_flow_scores(
        {"old": report(1, 1), "extended": extended}, "mae"
    )[0]

    def page():
        comparison_panel(
            {"A": extended, "B": report(1, 1)}, {"A": "긴 모델", "B": "기존 모델"}
        )

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            [records] = user.find(kind=ui.select, content="비교할 평가 기록").elements
            with user:
                records.set_value(["A", "B"])
                choice = next(
                    item
                    for item in user.find(kind=ui.toggle).elements
                    if 120 in item.options
                )
                choice.set_value(120)
            await user.should_see("120분 평가 기록 없음")
            [table] = user.find(marker="flow-scores").elements
            assert table.rows[0]["return_60_120"].startswith("2.000")
            assert table.rows[1]["return_60_120"] == "—"

    asyncio.run(interact())


def test_extended_report_round_trip_and_incomplete_period(tmp_path):
    from ai_backend.ui.model_c_results import flow_rows

    scores = report(2, 5)
    path = tmp_path / "metrics.json"
    for row in (scores["overall"], scores["monthly"]["2024-03"]):
        row[TARGETS[0]].update(wape=150, r2=-2, bias=-1, candidate_samples=4)
    scores.update(evaluation_months=["2024-03", "2024-04"], inventory_included=False)
    path.write_text(json.dumps(scores), encoding="utf8")
    saved = read_report(path, scores["profile"])
    assert "inventory_60" not in saved["overall"]
    assert saved["selection_score"] is None
    assert "부분 결과" in saved["selection_unavailable_reason"]
    assert not comparable_flow_scores({"A": saved, "B": scores}, "mae")[0]
    for month in (None, "2024-03"):
        first = flow_rows(saved, month)[0]
        assert first["wape"] == "150.0000"
        assert first["bias"] == "-1.0000"
        assert first["r2"] == "-2.0000"
        assert first["coverage"] == "75.0%"
    for key, invalid in (
        ("r2", 1.1),
        ("bias", float("inf")),
        ("wape", -1),
        ("candidate_samples", 2),
    ):
        bad = deepcopy(scores)
        bad["overall"][TARGETS[0]][key] = invalid
        path.write_text(json.dumps(bad), encoding="utf8")
        assert read_report(path, scores["profile"]) is None


def test_inventory_completion_is_specific_to_duration_and_month():
    from ai_backend.ui.model_c_results import evaluation_summary, inventory_status

    scores = report(1, 2)
    scores.update(evaluation_months=["2024-03"], inventory_included=True)
    assert "재고 실측 부족" in evaluation_summary(scores)
    assert evaluation_summary(dict(scores, inventory_notes=["offline"])) == "부분 평가"
    scores.update(
        evaluation_months=["2024-03", "2024-04", "2024-05"],
        inventory_comparison={
            "monthly": {
                "2024-03": {"candidate_samples": 4, "observed_samples": 3},
                "2024-04": {"candidate_samples": 6, "observed_samples": 0},
            },
            "failures": {"2024-04": "stock"},
        },
    )
    status = inventory_status(scores, 60)
    assert "부분 평가" in status and "실측 평가 월 2024-03" in status
    assert "2024-04 실측 조회 실패" in status and "2024-05 기록 누락" in status
    assert "미기록" in inventory_status(scores, 120)
    assert "제외" in inventory_status(dict(scores, inventory_included=False), 60)


def test_mismatched_saved_period_and_totals_cannot_look_complete(tmp_path):
    from ai_backend.ui.model_c_results import flow_status

    path = tmp_path / "metrics.json"
    path.with_name("manifest.json").write_text(
        json.dumps({"evaluation_months": ["2024-03"]}), encoding="utf8"
    )
    scores = report(1, 2)
    scores["evaluation_months"] = ["2024-03", "2024-04"]
    path.write_text(json.dumps(scores), encoding="utf8")
    saved = read_report(path, scores["profile"])
    status, detail = flow_status(saved)
    assert status == "부분 평가" and "2024-04" in detail
    assert saved["selection_score"] is None

    scores["evaluation_months"] = ["2024-03"]
    for key in ("samples", "candidate_samples"):
        scores["overall"][TARGETS[0]][key] = 4
        scores["monthly"]["2024-03"][TARGETS[0]][key] = 3
        path.write_text(json.dumps(scores), encoding="utf8")
        saved = read_report(path, scores["profile"])
        assert saved["selection_score"] is None
        assert flow_status(saved)[0] == "부분 평가"
        scores["overall"][TARGETS[0]][key] = 3


def test_report_identity_checks_allow_legacy_and_distinguish_evaluation_id(tmp_path):
    path = tmp_path / "metrics.json"
    scores = report(1, 2)
    manifest = {
        "run_id": "eval-1",
        "model_run_id": "run-1",
        "profile": scores["profile"],
        "target_basis": scores["target_basis"],
        "max_minutes": 60,
    }
    path.with_name("manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    path.write_text(json.dumps(scores), encoding="utf8")
    assert read_report(path, scores["profile"])
    scores.update(run_id="run-1", evaluation_id="eval-1")
    path.write_text(json.dumps(scores), encoding="utf8")
    assert read_report(path, scores["profile"])
    for key, wrong in (
        ("run_id", "run-2"),
        ("evaluation_id", "eval-2"),
        ("profile", "another"),
        ("target_basis", "another"),
        ("max_minutes", 30),
    ):
        path.write_text(json.dumps({**scores, key: wrong}), encoding="utf8")
        assert read_report(path, scores["profile"]) is None


def test_unknown_candidates_do_not_erase_observed_stock_month():
    from ai_backend.ui.model_c_results import inventory_status

    scores = report(1, 2)
    scores["evaluation_months"] = ["2024-03"]
    scores["monthly"]["2024-03"]["inventory_60"] = {"samples": 3}
    scores["inventory_comparison"] = {
        "monthly": {"2024-03": {"candidate_samples": None, "observed_samples": 3}}
    }
    status = inventory_status(scores, 60)
    assert "실측 평가 월 2024-03" in status and "후보 집계 미완료" in status


def test_stock_months_must_match_aggregate_and_legacy_candidates_stay_unknown():
    from ai_backend.training.inventory_benchmarks import InventoryScores
    from ai_backend.training.model_catalog import read_inventory_comparison
    from ai_backend.ui.model_c_results import inventory_status

    stock = InventoryScores(candidates=4)
    stock.model.samples = 3
    row = stock.comparison()
    old = deepcopy(row)
    del old["candidate_samples"], old["observation_coverage_pct"]
    comparison = read_inventory_comparison(
        {
            "history_days": 28,
            "monthly": {"2024-03": old},
            "overall": old,
            "periods": dict.fromkeys(stock.periods, row),
        }
    )
    assert comparison["overall"]["candidate_samples"] is None
    assert comparison["overall"]["observation_coverage_pct"] is None
    scores = report(1, 2)
    scores.update(evaluation_months=["2024-03"], inventory_comparison=comparison)
    for metrics in (scores["overall"], scores["monthly"]["2024-03"]):
        metrics["inventory_60"] = {"samples": 3}
    assert "후보 집계 미완료" in inventory_status(scores, 60)
    comparison.update(overall=row, monthly={"2024-03": row})
    assert inventory_status(scores, 60).startswith("완료")
    scores["overall"]["inventory_60"]["samples"] = 4
    assert "월별·전체 재고 표본 수 불일치" in inventory_status(scores, 60)
