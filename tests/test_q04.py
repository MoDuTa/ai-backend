"""서울 고정 평가셋의 실제 월 경계와 모형 간 표본 보존 검사."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.features.profile_versions import LEGACY_ESTIMATED_TARGET_BASIS
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.q04 import HORIZON, STATION, build_q04, dump, verify
from ai_backend.training.q04_scoring import evaluate_q04, score_keys
from ai_backend.training.q04_sharing import (
    cache_set,
    catalog,
    publish_score,
    publish_set,
)
from ai_backend.training.run_history import Operator
from ai_backend.ui import model_validation
from ai_backend.ui.q04 import auto_share, q04_panel, rescore, share
from ai_backend.ui.training_job import EvaluationJob


@pytest.fixture
def fixed(tmp_path):
    return build_fixed(tmp_path)


def build_fixed(tmp_path, empty=()):
    station = tmp_path / STATION
    station.parent.mkdir(parents=True)
    station.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2025-01,2025-01-01,0001,60,127\n2025-07,2025-07-31,002,60,127\n",
        encoding="utf8",
    )
    bike = station.parent.parent
    rental = bike / "rental_10min"
    inventory = bike / "inventory"
    rental.mkdir()
    inventory.mkdir()
    with duckdb.connect() as db:
        for month, start, n in [
            ("05", "05-01", 1),
            ("06", "06-24", 12),
            ("07", "07-01", 3),
            ("08", "08-01", 12),
        ]:
            extra = (
                """UNION ALL SELECT '2',TIMESTAMP '2025-08-02' + i*INTERVAL '10 minutes',
                1,1 FROM range(3) t(i)"""
                if month == "08" and month not in empty
                else ""
            )
            # 8월 1일 00시 거래도 7월 말의 30~60분·60~120분 정답이 될 수 있다.
            # 7월을 비울 때는 8월 2일의 2번 대여소만 유효한 구간으로 남긴다.
            if month in empty or (month == "08" and "07" in empty):
                n = 1
            db.sql(f"""SELECT '1' station_no,TIMESTAMP '2025-{start}' + i*INTERVAL '10 minutes' bucket_start_kst,
               1 rental_count,2 return_count FROM range({n}) t(i) {extra}""").write_parquet(
                str(rental / f"2025-{month}.parquet")
            )
        for month, rows in [
            (
                "07",
                "('07-01 00',5),('07-01 00',5),('07-01 01',6),('07-01 02',7),('07-01 03',9),('07-01 03',8),('07-31 23',8)",
            ),
            ("08", "('08-01 00',6),('08-01 01',9),('08-31 23',2),('09-01 00',7)"),
        ]:
            if month in empty:
                rows = f"('{month}-15 00',5)"  # 정각 재고 쌍도 없음
            db.sql(f"""SELECT '1' station_no, ('2025-'||ts||':00')::TIMESTAMP observed_at_kst, stock_count
                FROM (VALUES {rows}) t(ts,stock_count)""").write_parquet(
                str(inventory / f"2025-{month}.parquet")
            )
    return build_q04(
        tmp_path, tmp_path / "evaluation", train_start="2025-05", end="2025-08"
    )


def test_fixed_targets_and_inventory_are_independent(fixed):
    meta = verify(fixed)
    july = meta["files"]["2025-07"]
    assert july["stock_conflicts"] == 1
    assert july["counts"]["inventory_60"] == 3
    assert july["counts"]["inventory_120"] == 2
    # 6월 24일 00시와 01시의 완전한 두 시간은 각각 60분, 함께 120분 표본이다.
    assert july["counts"]["inventory_common_60"] == 2
    assert july["counts"]["inventory_common_120"] == 1
    assert meta["files"]["2025-08"]["counts"]["inventory_60"] == 0
    path = fixed / "2025-07" / "keys.parquet"
    with duckdb.connect() as db:
        rows = db.execute(
            """SELECT target_rental_0_30,target_return_30_60,target_return_60_120,
            actual_60,actual_120,net_60,net_120 FROM read_parquet(?)
            WHERE prediction_at_kst IN ('2025-07-01 00:00','2025-07-31 23:00') ORDER BY prediction_at_kst""",
            [str(path)],
        ).fetchall()
        assert rows == [
            (3, None, None, 6, 7, 6, 12),
            (None, None, 12, 6, 9, None, None),
        ]
        assert db.execute(
            "SELECT DISTINCT station_no,usage_group FROM read_parquet(?)",
            [str(fixed / "2025-08" / "keys.parquet")],
        ).fetchall() == [("2", "unknown")]
    with path.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="변경"):
        verify(fixed)


def saved_run(tmp_path, profile, partial):
    # 실제 저장된 LightGBM 6개를 복원한다. 모델 측 정답 파일은 고정 평가에서 읽으면 안 된다.
    folder = tmp_path / profile
    folder.mkdir()
    files = {key: key + ".txt" for key in HORIZON.targets}
    model = lgb.train(
        {"objective": "regression", "num_threads": 1, "verbosity": -1},
        lgb.Dataset(np.zeros((40, 1)), label=np.ones(40), feature_name=["station_no"]),
        num_boost_round=1,
    )
    for name in files.values():
        # Windows 한글 경로에서도 실제 모델 저장과 같은 UTF-8 형식을 사용한다.
        (folder / name).write_text(
            model.model_to_string(), encoding="utf-8", newline="\n"
        )
    dump(
        folder / "manifest.json",
        {
            "profile": profile,
            "models": files,
            "max_minutes": 120,
            "feature_columns": ["station_no"],
            "categorical": ["station_no"],
            "category_values": {"station_no": ["1", "2"]},
            "training_months": ["2025-05"],
            "validation_months": ["2025-07"],
            "run_id": profile,
            "target_basis": profile,
        },
    )
    with duckdb.connect() as db:
        for m in ("07", "08"):
            dest = tmp_path / "sets" / profile / f"2025-{m}"
            dest.mkdir(parents=True)
            db.sql(f"""SELECT '1' station_no, TIMESTAMP '2025-{m}-01' + i*INTERVAL '1 hour' prediction_at_kst
                FROM range({1 if partial else 2}) t(i)""").write_parquet(
                str(dest / "features.parquet")
            )
            (dest / "targets.parquet").touch()
    return read_model_run(folder, "로컬")


def test_q04_subset_uses_model_columns_and_fixed_labels(tmp_path, fixed):
    model = saved_run(tmp_path, "features-base", False)
    root = tmp_path / "sets"
    # 월별 파일에는 계절도 있지만 기본 열로 학습한 모델은 대여소 번호만 쓴다.
    with duckdb.connect() as db:
        for month in ("2025-07", "2025-08"):
            folder = root / model.profile / month
            path = folder / "features.parquet"
            rows = db.read_parquet(str(path)).project("3 AS season, *").to_arrow_table()
            db.from_arrow(rows).write_parquet(str(path))
            # 공유 제한 검사는 파일 스키마를 읽지만 점수는 Q04의 실측만 써야 한다.
            db.sql("SELECT 999 AS target_rental_0_30").write_parquet(
                str(folder / "targets.parquet")
            )
            dump(folder / "manifest.json", {"month": month, "feature_groups": ["season"]})
    with pytest.raises(ValueError, match="피처 컬럼"):
        evaluate_q04(fixed, [model], root)
    manifest = model.artifact_dir / "manifest.json"
    dump(manifest, {**model.manifest, "training_features": []})
    selected = read_model_run(model.folder, "로컬")
    assert selected.identity != model.identity
    report = evaluate_q04(fixed, [selected], root)
    assert report["overall"]["rental_0_30"]["methods"]["M1"]["mae"] == 2
    assert report["models"]["M1"]["training_features"] == []
    assert report["models"]["M1"]["feature_columns"] == ["station_no"]
    assert report["overall"]["inventory_60"]["methods"]["M1"]["predicted"] == 2
    # 잘못된 묶음은 실제 모델이 필요한 열을 모두 갖고 있어도 거부한다.
    dump(manifest, {**model.manifest, "training_features": ["season"]})
    with pytest.raises(ValueError, match="피처 컬럼"):
        evaluate_q04(fixed, [read_model_run(model.folder, "로컬")], root)


def test_compare_uses_intersection_and_keeps_coverage(tmp_path, fixed, monkeypatch):
    models = [
        saved_run(tmp_path, "features-base", False),
        saved_run(tmp_path, "features-base-estimated_zero_v2", True),
    ]
    result = evaluate_q04(fixed, models, tmp_path / "sets")
    assert result["local_only"]  # 이전 피처에 출처를 확인할 명세가 없다.
    row = result["overall"]["inventory_60"]
    assert row["eligible"] == 3
    assert [row["methods"][m]["predicted"] for m in ("B01", "M1", "M2")] == [3, 2, 1]
    assert all(x["samples"] == 1 and x["mae"] == 1 for x in row["methods"].values())
    assert result["overall"]["inventory_common_60"]["methods"]["B02"]["mae"] == 5
    assert result["overall"]["rental_0_30"]["methods"]["M1"]["mae"] == 2
    assert result["overall"]["rental_0_60"]["methods"]["M1"]["samples"] == 0
    assert (
        json.loads(next((fixed / "scores").glob("*.json")).read_text(encoding="utf8"))[
            "set_id"
        ]
        == fixed.name
    )

    monkeypatch.setattr("ai_backend.ui.q04.ROOT", fixed.parent)
    # 이전 보고서에는 허용 오차별 비율이 없을 수 있다.
    result["overall"]["inventory_60"]["methods"]["B01"].pop("within_1_pct")
    dump(fixed / "scores" / f"{result['evaluation_id']}.json", result)
    legacy = saved_run(tmp_path, "features-base-estimated_zero_v1", False)
    other = saved_run(tmp_path, "features-other", False)
    daejeon = replace(other, manifest={**other.manifest, "region": "daejeon"})
    old_basis = replace(
        other,
        manifest={**other.manifest, "target_basis": LEGACY_ESTIMATED_TARGET_BASIS},
    )
    candidates = [*models, legacy, daejeon, old_basis]
    places = {
        str(tmp_path / HORIZON.dataset_folder): (
            "로컬",
            {m.profile: {"2025-07", "2025-08"} for m in candidates},
        )
    }

    async def interact():
        async with user_simulation(
            lambda: q04_panel(candidates, places, lambda: None, None)
        ) as user:
            await user.open("/")
            [panel] = user.find(
                kind=ui.expansion, content="서울 Q04 · 공통 평가"
            ).elements
            with user:
                panel.set_value(True)
            await user.should_see("같이 채점할 모델")
            [choice] = user.find(kind=ui.select, content="같이 채점할 모델").elements
            assert set(choice.options) == {m.identity for m in models}
            [table] = user.find(kind=ui.table).elements
            assert [r["missing"] for r in table.rows] == [0, 1, 2]
            assert table.rows[0]["within_1_pct"] == "—"
            assert table.rows[1]["within_1_pct"] == table.rows[1]["within_2_pct"] == 100
            [metric] = user.find(kind=ui.select, content="평가 항목").elements
            with user:
                metric.set_value("rental_0_30")
            [table] = user.find(kind=ui.table).elements
            assert "within_1_pct" not in table.rows[0]
            with user:
                metric.set_value("inventory_common_120")
            [table] = user.find(kind=ui.table).elements
            assert [r["model"] for r in table.rows] == ["B01", "M1", "M2", "B02"]

    asyncio.run(interact())

    duplicate = tmp_path / "duplicate.parquet"
    with duckdb.connect() as db:
        predictions = ", ".join(f"0.0 AS {key}" for key in HORIZON.targets)
        db.sql(
            f"SELECT '999' station_no, TIMESTAMP '2025-07-01' prediction_at_kst,{predictions} FROM range(2)"
        ).write_parquet(str(duplicate))
        # 평가 키에 없는 대여소도 JOIN 전에 검사해야 한다.
        with pytest.raises(ValueError, match="M1.*중복"):
            score_keys(db, fixed / "2025-07/keys.parquet", [duplicate])


def test_refresh_cannot_remove_active_q04_error_panel(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_backend.ui.q04.ROOT", tmp_path / "local")
    scans = []

    def scan(*args, region):
        scans.append(region)
        return [], 0, {}, {}

    monkeypatch.setattr(model_validation, "scan_validation_sources", scan)
    evaluation = EvaluationJob()

    async def interact():
        pending = asyncio.get_running_loop().create_future()
        monkeypatch.setattr(evaluation, "start", lambda *args: pending)

        def page():
            nonlocal reload_models
            reload_models = model_validation.validation_workspace(
                tmp_path,
                tmp_path,
                lambda: tmp_path,
                Operator("tester"),
                evaluation=evaluation,
            )

        reload_models = None
        async with user_simulation(page) as user:
            await user.open("/")
            [refresh] = user.find(kind=ui.button, content="모델 새로고침").elements
            user.find(kind=ui.button, content="모델 새로고침").click()
            await user.should_see("서울 Q04 · 공통 평가", retries=30)
            [panel] = user.find(
                kind=ui.expansion, content="서울 Q04 · 공통 평가"
            ).elements
            with user:
                panel.set_value(True)
            user.find(marker="q04-create").click()
            await user.should_see("진행 상황은 모델 목록에서 확인하세요.")
            assert not refresh.enabled
            await reload_models()
            assert scans == ["seoul"] and not panel.is_deleted
            pending.set_exception(ValueError("입력 누락"))
            await user.should_see("Q04 실패 · 입력 누락")
            assert refresh.enabled

    asyncio.run(interact())


def test_empty_first_month_preserves_later_results(tmp_path):
    folder = build_fixed(tmp_path, empty=("07",))
    model = saved_run(tmp_path, "features-base", False)
    result = evaluate_q04(folder, [model], tmp_path / "sets")
    july, august = result["monthly"].values()
    assert august["rental_0_30"]["eligible"] > 0
    assert result["overall"] == august
    assert july.keys() == august.keys()
    assert set(july["inventory_common_120"]["methods"]) == {"M1", "B01", "B02"}
    for row in july.values():
        assert row["eligible"] == 0
        for method in row["methods"].values():
            assert method["samples"] == method["predicted"] == 0
            assert method["mae"] is None and method["coverage_pct"] is None
    assert (folder / "scores" / f"{result['evaluation_id']}.json").is_file()


def test_no_observations_in_any_month_rejects_report(tmp_path):
    folder = build_fixed(tmp_path, empty=("07", "08"))
    model = saved_run(tmp_path, "features-base", False)
    with pytest.raises(ValueError, match="실측 평가 표본"):
        evaluate_q04(folder, [model], tmp_path / "sets")
    assert not (folder / "scores").exists()


def test_requires_complete_inputs(tmp_path: Path):
    with pytest.raises(ValueError, match="입력 누락"):
        build_q04(tmp_path, tmp_path / "evaluation")
    assert not (tmp_path / "evaluation").exists()


def test_drive_set_roundtrip_and_no_overwrite(fixed, tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    (fixed / "scores").mkdir()
    (fixed / "scores" / "private.json").write_text("{}")
    (fixed / "2025-07" / "scratch.csv").touch()
    shared = publish_set(fixed, drive)
    assert shared == drive / "evaluation/seoul" / fixed.name
    assert len([p for p in shared.rglob("*") if p.is_file()]) == 5
    assert not (shared / "scores").exists()
    entries, warnings = catalog(fixed.parent, drive)
    assert not warnings and entries[fixed.name].locations == {"Drive", "로컬"}
    cache = tmp_path / "other"
    copied = cache_set(cache, fixed.name, drive)
    assert verify(copied) == verify(fixed)
    assert cache_set(cache, fixed.name, None) == copied
    assert publish_set(fixed, drive) == shared
    bad = shared / "2025-07/keys.parquet"
    bad.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="변경"):
        publish_set(fixed, drive)
    assert bad.read_bytes() == b"invalid"
    with pytest.raises(ValueError, match="변경"):
        cache_set(tmp_path / "third", fixed.name, drive)
    assert not (tmp_path / "third" / fixed.name).exists()
    with pytest.raises(ValueError):
        cache_set(cache, "../other", drive)


def test_repair_cache_preserves_local_scores_and_ignores_drive_scores(fixed, tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    shared = publish_set(fixed, drive)
    cache = tmp_path / "cache"
    local = cache_set(cache, fixed.name, drive)
    for folder, content in ((local, b"private"), (shared, b"shared")):
        (folder / "scores").mkdir()
        (folder / "scores/local.json").write_bytes(content)

    (local / "2025-07/keys.parquet").write_bytes(b"broken")
    (local / "2025-08/manifest.json").unlink()
    with pytest.raises(ValueError, match="변경"):
        cache_set(cache, fixed.name, None)
    assert cache_set(cache, fixed.name, drive) == local
    assert verify(local) == verify(fixed)
    assert (local / "scores/local.json").read_bytes() == b"private"

    (local / "manifest.json").write_text("[]")
    assert cache_set(cache, fixed.name, drive) == local
    assert verify(local) == verify(fixed)
    assert (shared / "scores/local.json").read_bytes() == b"shared"


def test_invalid_drive_copy_leaves_broken_cache_untouched(fixed, tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    shared = publish_set(fixed, drive)
    (fixed / "2025-07/keys.parquet").write_bytes(b"local")
    (shared / "2025-08/keys.parquet").write_bytes(b"bad drive copy")
    with pytest.raises(ValueError, match="2025-08"):
        cache_set(fixed.parent, fixed.name, drive)
    assert (fixed / "2025-07/keys.parquet").read_bytes() == b"local"
    assert not list(fixed.parent.glob(".q04-repair-*"))


@pytest.mark.parametrize("private", [False, True])
def test_rescore_from_drive_and_view_on_another_pc(
    tmp_path, fixed, monkeypatch, private
):
    drive = tmp_path / "drive"
    drive.mkdir()
    shared = publish_set(fixed, drive)
    model = saved_run(tmp_path, "features-srtm_elevation", False)
    sets = tmp_path / "sets"
    for month in ("2025-07", "2025-08"):
        dest = sets / model.profile / month
        dump(
            dest / "manifest.json",
            {"feature_groups": ["srtm_elevation"], "local_only": private},
        )
        with duckdb.connect() as db:
            db.sql("SELECT 1 AS unused").write_parquet(str(dest / "targets.parquet"))
    root = tmp_path / "scorer"
    monkeypatch.setattr("ai_backend.ui.q04.ROOT", root)
    result = rescore(
        fixed.name, drive, [model], sets, Operator("tester"), progress=print
    )
    assert result["local_only"] is private
    key = result["evaluation_id"]
    score = root / fixed.name / "scores" / f"{key}.json"
    assert score.exists() and result["operator_id"] == "tester"
    remote = shared / "scores" / score.name
    if private:
        assert "record_warning" in result and not remote.exists()
        with pytest.raises(ValueError, match="로컬 전용"):
            publish_score(root / fixed.name, key, drive)
        return
    assert remote.read_bytes() == score.read_bytes()
    assert publish_score(root / fixed.name, key, drive) == remote
    reviewer = tmp_path / "reviewer"
    monkeypatch.setattr("ai_backend.ui.q04.ROOT", reviewer)

    async def view():
        async with user_simulation(
            lambda: q04_panel([], {}, lambda: drive, None)
        ) as user:
            await user.open("/")
            [panel] = user.find(
                kind=ui.expansion, content="서울 Q04 · 공통 평가"
            ).elements
            with user:
                panel.set_value(True)
            await user.should_see("Q04 재채점 기록")
            [logs] = user.find(kind=ui.select, content="Q04 재채점 기록").elements
            assert "tester" in logs.options[key] and "Drive" in logs.options[key]
            [table] = user.find(kind=ui.table).elements
            assert table.rows[1]["model"] == "M1"
            assert not reviewer.exists()

    asyncio.run(view())
    remote.write_bytes(b"{}")
    with pytest.raises(ValueError, match="보존"):
        publish_score(root / fixed.name, key, drive)
    entries, warnings = catalog(root, drive)
    assert warnings and key not in entries[fixed.name].published
    assert remote.read_bytes() == b"{}"


def test_offline_publication_can_retry(fixed, tmp_path, monkeypatch):
    offline = tmp_path / "offline"
    result = auto_share(fixed, offline, print)
    assert "record_warning" in result and not offline.exists()
    entries, warnings = catalog(fixed.parent, offline)
    assert warnings and entries[fixed.name].locations == {"로컬"}
    offline.mkdir()
    rename = Path.rename
    attempts = []

    def temporarily_locked(source, target):
        attempts.append(target)
        if len(attempts) == 1:
            error = PermissionError("Windows 폴더 잠금")
            error.winerror = 5
            raise error
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", temporarily_locked)
    assert share(fixed, offline, progress=print)["evaluation_id"] == fixed.name
    assert len(attempts) >= 2
    entries, warnings = catalog(fixed.parent, offline)
    assert not warnings and "Drive" in entries[fixed.name].locations


def test_regional_q04_inputs_and_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    area = tmp_path / "regions/seoul"
    (area / "processed").mkdir(parents=True)
    before = build_fixed(tmp_path)
    (tmp_path / "processed/bike/seoul").rename(area / "processed/bike")
    fixed = build_q04(
        tmp_path, tmp_path / "local", train_start="2025-05", end="2025-08"
    )
    assert verify(fixed)["inputs"] == verify(before)["inputs"]
    assert all(key.startswith("processed/bike/seoul/") for key in verify(fixed)["inputs"])
    assert fixed.name == before.name
    shared = publish_set(fixed, tmp_path)
    assert shared == area / "evaluation" / fixed.name
    assert verify(shared) == verify(fixed)
