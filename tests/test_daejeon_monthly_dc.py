import asyncio
import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.features import daejeon_monthly
from ai_backend.features.build_monthly_dataset import BuildStage, build_monthly_dataset
from ai_backend.features.daejeon_monthly import source_path
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import list_datasets
from ai_backend.features.drive_catalog import seed
from ai_backend.features.monthly_inputs import find_month_inputs
from ai_backend.features.registry import DAEJEON_LABELS, GROUP_OUTPUT_COLUMNS
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.preprocessing import daejeon_srtm, daejeon_targets, seoul_srtm
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.ui.data_workspace import dataset_workspace

MONTH = "2025-04"


def workflow_month(plan, tmp_path):
    from ai_backend.flows import training_pipeline as flow
    from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow

    request = WorkflowRequest(
        str(plan.drive),
        str(tmp_path / "repair"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        (MONTH,),
        "2025-07",
        "2025-07",
        (),
        False,
        region="daejeon",
        max_minutes=120,
        target_policy=plan.target_policy,
    )
    job = create_workflow(tmp_path / "jobs", request)
    flow.generate_month.fn(job, request, MONTH)
    folder = request.monthly.folder(MONTH)
    original = (folder / "manifest.json").read_bytes()
    quality = folder / "quality.json"
    quality.unlink()

    def repair():
        result = flow.verify_month.fn(job, request, MONTH)
        assert quality.is_file()
        assert (folder / "manifest.json").read_bytes() == original
        return result

    return repair


def meta(path, **info):
    path.write_text(json.dumps({"region": "daejeon", **info}), encoding="utf8")


@pytest.fixture
def drive(tmp_path: Path):
    root = tmp_path / "drive"
    stations, targets, recent, dc = [
        source_path(root, k, MONTH)
        for k in ("monthly_stations", "targets", "recent", "station_neighbors_dc")
    ]
    for path in [stations, targets, recent, dc]:
        path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["ST0003", "ST0004", "ST0005"]
    pd.DataFrame(
        {
            "station_no": keys + ["ST9999"],
            "snapshot_month": ["2025-03"] * 3 + [MONTH],
            "month_end_exclusive_kst": pd.to_datetime(
                ["2025-04-01"] * 3 + ["2025-05-01"]
            ),
            "excluded_from_trips": False,
            "latitude": [36.95, 36.5, None, 36.8],
            "longitude": [127.1, 127.5, None, 127.6],
            "nx": 66,
            "ny": 101,
        }
    ).to_parquet(stations, index=False)
    meta(
        stations.parent.parent / "manifest.json",
        trip_checksums={"2025-03": "prev"},
        outputs={"monthly/monthly.parquet": {"sha256": checksum(stations), "rows": 4}},
    )
    at = pd.Timestamp("2025-04-01 07:10")
    pd.DataFrame(
        {
            "station_no": [keys[0]],
            "prediction_at_kst": at,
            **dict.fromkeys(GROUP_OUTPUT_COLUMNS["rentals"], 1),
        }
    ).to_parquet(targets, index=False)
    meta(
        targets.with_name("manifest.json"),
        month=MONTH,
        target_basis=RECORDED_TARGET_BASIS,
        gap_policy="within_split",
        sha256=checksum(targets),
        sources={"2025-04.parquet": "current"},
    )
    pd.DataFrame(
        {
            "station_no": keys[1:],
            "prediction_at_kst": at,
            "rental_last_10m": [0, 77],
            "rental_last_30m": [2, 77],
            "rental_last_60m": [None, 77],
            "return_last_10m": [77, 3],
            "return_last_30m": [77, 5],
            "return_last_60m": [77, 9],
        }
    ).to_parquet(recent, index=False)
    meta(
        recent.with_name("manifest.json"),
        input_manifest_sha256="trip-version",
        outputs={
            MONTH: {
                "month": MONTH,
                "region": "daejeon",
                "basis": "recorded",
                "gap_policy": "recorded_only",
                "sources": {"2025-03.parquet": "prev", "2025-04.parquet": "current"},
                "sha256": checksum(recent),
            }
        },
    )
    pd.DataFrame(
        {
            "station_no": keys[0],
            "neighbor_station_no": keys[1:],
            "apply_month": MONTH,
            "direction": ["rental", "return"],
            "case": 19,
            "version": "V4",
            "basis": "v4_exclude_joint_estimated",
            "is_default": True,
            "exclude_joint": True,
            "rank": 1,
            "correlation": 0.7,
            "common_hours": 168,
            "hours_before": 200,
            "joint_estimated_hours_before": 32,
            "min_hours": 168,
        }
    ).to_parquet(dc, index=False)
    meta(
        dc.with_name("manifest.json"),
        apply_month=MONTH,
        case=19,
        version="V4",
        default_basis="v4_exclude_joint_estimated",
        default_min_hours=168,
        min_correlation=0.5,
        top_k=10,
        history_end="2025-03",
        cutoff_exclusive_kst="2025-04-01T00:00:00",
        trip_sha256="prev",
        hourly_sha256={"2025-03": "hour"},
        trip_checksums={"2025-03": "prev"},
        links=2,
        outputs={dc.name: checksum(dc)},
    )
    dc.with_name("comparison.csv").touch()
    (dc.parent.parent / "summary.csv").touch()
    return root


def test_monthly_pipeline_separates_regions_and_rechecks_sources(drive, tmp_path, monkeypatch):
    def reject_seoul(*args, **kwargs):
        pytest.fail("대전 요청에서 서울 원본에 접근했습니다.")

    monkeypatch.setattr("ai_backend.flows.monthly_pipeline.prepare_seoul_inputs", reject_seoul)
    out = tmp_path / "sets"
    plan = MonthlyPipeline(drive, out, ("dc",), "daejeon")
    seoul = MonthlyPipeline(drive, out, ("dc",), "seoul")
    assert plan.prepare(MONTH) == []
    assert plan.generate(MONTH) == (3 * 144 * 30, 1)
    assert plan.generate(MONTH) is None
    with pytest.raises(ValueError, match="카탈로그"):
        plan.generate(MONTH, expected_catalog="changed")
    with pytest.raises(FileExistsError):
        plan.generate(MONTH, reuse=False)
    dataset_id = plan.verify(MONTH)
    published = plan.publish(MONTH, dataset_id)
    assert published == drive.resolve() / "regions/daejeon/training_sets/features-dc" / MONTH
    assert plan.publish(MONTH, dataset_id) == published
    assert not seoul.folder(MONTH).exists()
    assert not (drive / "training_sets").exists()
    assert not (drive / "processed").exists()

    # 이전 서울 학습셋은 지역 항목이 없다. 대전 폴더에 있더라도 재사용할 수 없다.
    path = plan.folder(MONTH) / "manifest.json"
    original = path.read_bytes()
    record = json.loads(original)
    del record["region"]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="지역"):
        plan.generate(MONTH)
    with pytest.raises(ValueError, match="지역"):
        plan.verify(MONTH)
    with pytest.raises(ValueError, match="지역"):
        plan.publish(MONTH, dataset_id)
    path.write_bytes(original)
    record = json.loads(original)
    record["feature_groups"] = ["sd"]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="피처 조합"):
        plan.generate(MONTH)
    path.write_bytes(original)
    target = source_path(drive, "targets", MONTH).with_name("manifest.json")
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="입력 버전"):
        plan.generate(MONTH)


def test_daejeon_pipeline_rejects_seoul_options_and_missing_gap_policy(drive, tmp_path):
    out = tmp_path / "sets"
    with pytest.raises(ValueError, match="자동 정제"):
        MonthlyPipeline(drive, out, (), "daejeon", prepare_missing=True)
    with pytest.raises(ValueError, match="기록 기반"):
        MonthlyPipeline(drive, out, (), "daejeon", include_estimated_zeros=True)
    with pytest.raises(ValueError, match="지역"):
        MonthlyPipeline(drive, out, (), "unknown")
    with pytest.raises(ValueError, match="피처"):
        MonthlyPipeline(drive, out, ("population_sdot",), "daejeon").prepare(MONTH)
    target = source_path(drive, "targets", MONTH).with_name("manifest.json")
    record = json.loads(target.read_bytes())
    del record["gap_policy"]
    target.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="분할별 공백"):
        MonthlyPipeline(drive, out, (), "daejeon").prepare(MONTH)
    assert not out.exists()


def test_dc_selection_and_region_isolation(drive, tmp_path):
    out = tmp_path / "out"
    entries = list_datasets(drive, out, region="daejeon")
    assert not any(not e.registered for e in entries)
    [dc] = [e for e in entries if "DC" in e.name and e.files]
    assert dc.period == "2025-04-01 ~ 2025-04-30"
    assert "dc" not in find_month_inputs(drive, MONTH).files
    assert "dc" in find_month_inputs(drive, MONTH, region="daejeon").files
    for selected in ((), ("dc",)):
        assert build_monthly_dataset(drive, out, MONTH, selected, region="daejeon") == (
            3 * 144 * 30,
            1,
        )
    base = out / "regions/daejeon/features-base" / MONTH
    full = out / "regions/daejeon/features-dc" / MONTH
    assert not set(GROUP_OUTPUT_COLUMNS["dc"]).intersection(
        pd.read_parquet(base / "features.parquet")
    )
    assert (
        checksum(base / "targets.parquet")
        == checksum(full / "targets.parquet")
        == checksum(source_path(drive, "targets", MONTH))
    )
    manifest = json.loads((full / "manifest.json").read_text("utf8"))
    assert (
        manifest["region"] == "daejeon"
        and manifest["feature_groups"] == ["dc"]
        and manifest["dc_case"] == 19
    )
    assert all(p.startswith("regions/daejeon/") for p in manifest["source_files"])
    assert not any(e.kind == "학습" for e in list_datasets(drive, out))
    assert (
        len(
            [e for e in list_datasets(drive, out, region="daejeon") if e.kind == "학습"]
        )
        == 4
    )
    cols = ",".join(GROUP_OUTPUT_COLUMNS["dc"])
    with duckdb.connect() as db:
        rows = db.execute(
            f"SELECT {cols} FROM read_parquet(?) WHERE station_no='ST0003' AND prediction_at_kst BETWEEN '2025-04-01 07:10' AND '2025-04-01 07:20' ORDER BY prediction_at_kst",
            [str(full / "features.parquet")],
        ).fetchall()
    assert rows == [(0, 2, None, 3, 5, 9), (None,) * 6]
    with pytest.raises(ValueError, match="기록 기반"):
        build_monthly_dataset(
            drive, out, MONTH, ("dc",), region="daejeon", include_estimated_zeros=True
        )


def test_wrong_dc_or_missing_usage_cannot_be_selected(drive, tmp_path):
    f = source_path(drive, "station_neighbors_dc", MONTH).with_name("manifest.json")
    original = f.read_text("utf8")
    for change in [
        {"case": 11},
        {"history_end": MONTH},
        {"default_min_hours": 720},
        {"outputs": {}},
    ]:
        f.write_text(json.dumps(json.loads(original) | change), encoding="utf8")
        assert "dc" not in find_month_inputs(drive, MONTH, region="daejeon").files
    f.write_text(original, encoding="utf8")
    source_path(drive, "recent", MONTH).unlink()
    with pytest.raises(ValueError, match="최근 이용량"):
        build_monthly_dataset(drive, tmp_path / "out", MONTH, ("dc",), region="daejeon")


@pytest.fixture
def all_maps(drive):
    for key in ("sd", "od"):
        path = source_path(drive, "station_neighbors_" + key, MONTH)
        path.parent.mkdir(parents=True)
        if key == "sd":
            fields = {"snapshot_month": "2025-03"}
            values = {"distance_m": [80, 1100], "is_default": [True, False]}
            config = {
                "default_radius_m": 1000,
                "stations_sha256": checksum(
                    source_path(drive, "monthly_stations", MONTH)
                ),
            }
        else:
            fields = {"history_start": "2025-03", "history_end": "2025-03"}
            values = {
                "outbound_count": [4, 1],
                "inbound_count": [2, 1],
                "total_count": [6, 2],
                "is_default": [True, True],
            }
            config = {
                "history_months": 12,
                "inputs": {"2025-03": {}},
                "rental_manifest_sha256": "trip-version",
            }
        pd.DataFrame(
            {
                "apply_month": MONTH,
                "station_no": "ST0003",
                "neighbor_station_no": ["ST0004", "ST0005"],
                "rank": [1, 2],
                **fields,
                **values,
            }
        ).to_parquet(path, index=False)
        meta(
            path.with_name("manifest.json"),
            method=key,
            default_limit=10,
            **config,
            outputs={
                path.name: {
                    **fields,
                    "cutoff_exclusive_kst": "2025-04-01T00:00:00",
                    "history_months": 1,
                    "rows": 2,
                    "default_rows": sum(values["is_default"]),
                    "sha256": checksum(path),
                }
            },
        )
    return drive


@pytest.mark.parametrize(
    "selected",
    [
        ("sd",),
        ("od",),
        ("sd", "od"),
        ("sd", "dc"),
        ("od", "dc"),
        ("sd", "od", "dc"),
    ],
)
def test_neighbor_combinations(all_maps, tmp_path, selected):
    out = tmp_path / "out"
    assert build_monthly_dataset(all_maps, out, MONTH, selected, region="daejeon") == (
        12960,
        1,
    )
    result = out / "regions/daejeon" / ("features-" + "-".join(selected)) / MONTH
    feature = pd.read_parquet(result / "features.parquet")
    sample = feature.loc[
        (feature.station_no == "ST0003")
        & (feature.prediction_at_kst == "2025-04-01 07:10")
    ]
    assert len(sample) == 1
    expected = {
        "sd": [0, 2, None, 77, 77, 77],
        "od": [77, 79, 77, 80, 82, 86],
        "dc": [0, 2, None, 3, 5, 9],
    }
    report = json.loads((result / "quality.json").read_text("utf8"))
    assert len(report["neighbor_coverage"]) == 6 * len(selected)
    assert checksum(result / "targets.parquet") == checksum(
        source_path(all_maps, "targets", MONTH)
    )
    for key, values in expected.items():
        for column, value in zip(GROUP_OUTPUT_COLUMNS[key], values, strict=True):
            if key not in selected:
                assert column not in feature
            elif value is None:
                assert pd.isna(sample[column].item())
            else:
                assert sample[column].item() == value


@pytest.mark.parametrize(
    "change",
    [
        {"rental_manifest_sha256": "old"},
        {"trip_checksums": {"2025-03": "old"}},
        {"outputs": None},
        {"inputs": None},
    ],
)
def test_wrong_od_version_only_disables_od(all_maps, change):
    path = source_path(all_maps, "station_neighbors_od", MONTH).with_name(
        "manifest.json"
    )
    path.write_text(
        json.dumps(json.loads(path.read_text("utf8")) | change), encoding="utf8"
    )
    inputs = find_month_inputs(all_maps, MONTH, region="daejeon")
    assert "od" in inputs.custom_errors
    assert {"dc", "sd"} <= inputs.files.keys()


@pytest.mark.parametrize("key", ["sd", "od", "dc"])
def test_one_bad_map_does_not_disable_other_groups(all_maps, key):
    path = source_path(all_maps, "station_neighbors_" + key, MONTH)
    path.write_bytes(b"damaged")
    inputs = find_month_inputs(all_maps, MONTH, region="daejeon")
    assert set(inputs.files) & set(DAEJEON_LABELS) == {
        "month", "season", "weekend", "recent_usage", "sd", "od", "dc"
    } - {key}
    assert key in inputs.custom_errors


@pytest.fixture
def heights(drive, monkeypatch):
    # 실제 전처리와 동일한 검증 기록을 만들되 타일을 3×3으로 축소한다.
    monkeypatch.setattr(seoul_srtm, "SIDE", 3)
    tile = source_path(drive, "daejeon_srtm_raw", MONTH)
    tile.parent.mkdir(parents=True)
    grid = np.array([[63, 50, 11], [12, 0, 15], [5, 7, 10]], dtype=">i2")
    with ZipFile(tile, "w") as archive:
        archive.writestr("N36E127.hgt", grid.tobytes())
    daejeon_srtm.build(drive / "regions/daejeon")
    return source_path(drive, "daejeon_station_srtm", MONTH)


def test_height_receipt_restricts_monthly_sharing(drive, heights, tmp_path):
    receipt = source_path(drive, "daejeon_srtm_raw", MONTH).with_name("manifest.json")
    report = json.loads(receipt.read_text("utf8"))
    receipt.write_text(json.dumps(report | {"local_only": True}), encoding="utf8")
    out = tmp_path / "out"
    build_monthly_dataset(drive, out, MONTH, ("srtm_elevation",), region="daejeon")
    folder = out / "regions/daejeon/features-srtm_elevation" / MONTH
    assert json.loads((folder / "manifest.json").read_text("utf8"))["local_only"]


def test_height_without_neighbors(drive, heights, tmp_path):
    source_path(drive, "recent", MONTH).unlink()
    inputs = find_month_inputs(drive, MONTH, region="daejeon")
    assert "srtm_elevation" in inputs.files and "sd" not in inputs.files
    out = tmp_path / "out"
    build_monthly_dataset(drive, out, MONTH, ("srtm_elevation",), region="daejeon")
    result = out / "regions/daejeon/features-srtm_elevation" / MONTH
    frame = pd.read_parquet(result / "features.parquet")
    assert set(frame.station_no) == {"ST0003", "ST0004", "ST0005"}
    assert frame.loc[frame.station_no == "ST0003", "srtm_elevation_m"].eq(63).all()
    assert frame.loc[frame.station_no == "ST0004", "srtm_elevation_m"].eq(0).all()
    assert frame.loc[frame.station_no == "ST0005", "srtm_elevation_m"].isna().all()
    report = json.loads((result / "quality.json").read_text("utf8"))
    assert report["feature_missing"]["srtm_elevation_m"]["count"] == 30 * 144
    assert "neighbor_coverage" not in report
    info = json.loads((result / "manifest.json").read_text("utf8"))
    assert info["feature_groups"] == ["srtm_elevation"]
    assert {
        "path": heights.relative_to(drive).as_posix(),
        "sha256": checksum(heights),
    } in info["source_versions"]
    assert checksum(result / "targets.parquet") == checksum(
        source_path(drive, "targets", MONTH)
    )


@pytest.mark.parametrize(
    "invalid",
    ["month", "future", "coordinates", "status", "duplicate", "source", "tile"],
)
def test_height_mismatch_keeps_neighbor_options(all_maps, heights, invalid, tmp_path):
    table = pd.read_parquet(heights)
    report = heights.with_name("manifest.json")
    info = json.loads(report.read_text("utf8"))
    if invalid == "month":
        table["snapshot_month"] = MONTH
    elif invalid == "future":
        table["available_from"] = date(2025, 5, 1)
    elif invalid == "coordinates":
        table["latitude"] += 0.1
    elif invalid == "status":
        table["elevation_status"] = "nodata"
    elif invalid == "duplicate":
        table = pd.concat([table, table.iloc[[0]]])
    elif invalid == "source":
        info["inputs"]["processed/bike/station_basics/monthly/monthly.parquet"] = (
            "wrong"
        )
    elif invalid == "tile":
        source_path(all_maps, "daejeon_srtm_raw", MONTH).write_bytes(b"changed")
    table.to_parquet(heights, index=False)
    info["sha256"] = checksum(heights)
    report.write_text(json.dumps(info), encoding="utf8")
    inputs = find_month_inputs(all_maps, MONTH, region="daejeon")
    assert "srtm_elevation" in inputs.custom_errors
    assert set(inputs.files) & set(DAEJEON_LABELS) == {
        "month", "season", "weekend", "recent_usage", "sd", "od", "dc"
    }
    with pytest.raises(ValueError, match="NASA SRTM"):
        build_monthly_dataset(
            all_maps, tmp_path / "out", MONTH, ("srtm_elevation",), region="daejeon"
        )


def test_daejeon_neighbor_checkboxes(all_maps, heights, tmp_path):
    out = tmp_path / "out"

    # 공유 목록에서 정답 표의 표시명을 바꿔도 선택 가능한 월은 그대로다.
    config = Path(__file__).parents[1] / "src/ai_backend/config/daejeon.toml"
    catalog = seed(all_maps, "daejeon", config)
    data = json.loads(catalog.read_bytes())
    data["sources"]["targets"]["name"] = "팀 공용 타슈 정답"
    catalog.write_text(json.dumps(data), encoding="utf-8")

    def page():
        region = ui.select({"seoul": "서울"}, value="seoul", label="지역")
        dataset_workspace(all_maps, out, region, lambda _: None, lambda *_: None)

    async def view():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=40)
            [region] = user.find(kind=ui.select, content="지역").elements
            with user:
                region.set_value("daejeon")
            await user.should_see("타슈 DC 수요 상관관계", retries=40)
            [month] = user.find(kind=ui.select, content="생성할 월").elements
            with user:
                month.set_value(MONTH)
            await user.should_see(
                kind=ui.checkbox, content=DAEJEON_LABELS["dc"], retries=40
            )
            [policy] = user.find(marker="dataset-target-policy").elements
            await user.should_see("60~120분은 6칸")
            await user.should_see("기록 기반 A 자료")
            await user.should_not_see("target_rental_60_120")
            assert policy.value == "A" and set(policy.options) == {"A", "B", "C"}
            [generate] = user.find(kind=ui.button, content="월별 데이터셋 생성").elements
            for choice in ("B", "C"):
                with user:
                    policy.set_value(choice)
                await user.should_see("현재 A만 생성할 수 있어요.")
                assert not generate.enabled
            with user:
                policy.set_value("A")
            assert generate.enabled
            for key in ("recent_usage", "month", "season", "weekend"):
                [box] = [
                    item for item in user.find(kind=ui.checkbox).elements
                    if item.text == DAEJEON_LABELS[key]
                ]
                assert box.enabled and not box.value
            for key in ("srtm_elevation", "sd", "od", "dc"):
                [box] = user.find(
                    kind=ui.checkbox, content=DAEJEON_LABELS[key]
                ).elements
                assert box.enabled and not box.value
                with user:
                    box.set_value(True)
            user.find(kind=ui.button, content="월별 데이터셋 생성").click()
            await user.should_see("생성 완료", retries=80)
            result = out / "regions/daejeon/features-srtm_elevation-sd-od-dc" / MONTH
            frame = pd.read_parquet(result / "features.parquet")
            assert len(frame) == 3 * 144 * 30
            for key in ("srtm_elevation", "sd", "od", "dc"):
                assert set(GROUP_OUTPUT_COLUMNS[key]) <= set(frame.columns)
            assert not (all_maps / "training_sets").exists()
            await user.should_see("이미 생성됐습니다.", retries=80)
            assert region.enabled
            with user:
                region.set_value("seoul")
            await user.should_not_see("대전 정답 정책", retries=80)

    asyncio.run(view())


@contextmanager
def linked_rental_manifest(monkeypatch, receipt):
    # Windows에서 링크 생성 권한 없이도 같은 Drive 내부로 연결된 명세를 재현한다.
    other = receipt.with_name("original.json")
    other.write_bytes(receipt.read_bytes())
    resolve = Path.resolve

    def redirected(path, *args, **kwargs):
        return resolve(other if path == receipt else path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", redirected)
        yield


def test_only_corrected_month_with_linked_rekey_manifest(drive, tmp_path, monkeypatch):
    from ai_backend.features.dataset_catalog import CatalogLookup
    from ai_backend.preprocessing.publication import PENDING

    horizon = PredictionHorizon(120)
    table = source_path(drive, "station_identity", MONTH)
    stations = source_path(drive, "monthly_stations", MONTH)
    station_meta = stations.parent.parent / "manifest.json"
    info = json.loads(station_meta.read_text("utf8"))
    info["trip_checksums"][MONTH] = "current"
    meta(station_meta, **info)
    table.parent.mkdir()
    pd.read_parquet(stations).to_parquet(table, index=False)
    meta(table.with_name("manifest.json"), source_manifest_sha256=checksum(station_meta),
         source_sha256=checksum(stations), outputs={table.name: {"sha256": checksum(table)}})

    original = source_path(drive, "targets", MONTH)
    corrected = source_path(drive, "id_targets", MONTH)
    corrected.parent.mkdir(parents=True)
    original.rename(corrected)
    receipt = corrected.with_name("manifest.json")
    original.with_name("manifest.json").rename(receipt)
    trips = source_path(drive, "rentals", MONTH)
    trips.parent.mkdir(exist_ok=True)
    trips.touch()
    meta(trips.with_name("manifest.json"), range=["2025-03", MONTH])

    release = table.parent.parent / "station_rekey_v1/manifest.json"
    release.touch()
    actual = drive / "versions/rekey.json"
    actual.parent.mkdir()
    meta(actual, version="station_rekey_v1", identity_sha256=checksum(table),
         trip_checksums=info["trip_checksums"],
         outputs={p.relative_to(release.parent).as_posix(): checksum(p)
                  for p in (corrected, receipt)})
    outside = tmp_path / "outside.json"
    outside.write_bytes(actual.read_bytes())
    resolve = Path.resolve
    destination = outside

    def redirected(path, *args, **kwargs):
        return resolve(destination if path == release else path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected)
    lookup = CatalogLookup()

    def listed():
        entries = list_datasets(drive, tmp_path / "out", region="daejeon",
                                horizon=horizon, lookup=lookup)
        return next(e.files for e in entries if e.selection_key == "source:targets")

    def discover():
        return find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon, custom_keys=())

    assert listed() == ()
    assert "stations" in discover().custom_errors
    destination = actual
    pending = actual.parent / PENDING
    pending.touch()
    assert listed() == () and not lookup.reused
    assert "게시 중" in discover().custom_errors["stations"]
    pending.unlink()
    assert listed() == (corrected,) and not lookup.reused
    inputs = discover()
    assert inputs.extended_targets and inputs.files["rentals"][0] == corrected
    paths = inputs.files["station_identity"]
    assert paths[-1] == actual
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    copies = daejeon_monthly.identity_snapshot(
        paths, tuple(map(checksum, paths)), scratch, MONTH, station_meta
    )
    assert checksum(copies[-1]) == checksum(actual)
    corrected.write_bytes(b"changed")
    assert "체크섬" in discover().custom_errors["rentals"]


def test_identity_rekey_and_encoding(drive, tmp_path, monkeypatch):
    from ai_backend.training.model_c_data import (
        feature_columns,
        load_encoding,
        stage_month,
    )

    path = source_path(drive, "station_identity", MONTH)
    path.parent.mkdir()
    stations = source_path(drive, "monthly_stations", MONTH)
    report = stations.parent.parent / "manifest.json"
    station_report = json.loads(report.read_text("utf8"))
    station_report["trip_checksums"][MONTH] = "current"
    report.write_text(json.dumps(station_report), encoding="utf8")
    snapshots = pd.read_parquet(stations)
    snapshots["model_station_id"] = ["DJ_A", "DJ_B", "DJ_C", "DJ_FUTURE"]
    snapshots["available_from_kst"] = snapshots.month_end_exclusive_kst
    version = path.parent.parent / "station_rekey_v1"
    version.mkdir()
    target = source_path(drive, "targets", MONTH)
    replacement = version / target.relative_to(version.parent)
    replacement.parent.mkdir(parents=True)
    new = pd.read_parquet(target)
    new["target_rental_0_30"] = 7
    new.to_parquet(replacement, index=False)
    updated = json.loads(target.with_name("manifest.json").read_text("utf8"))
    updated["sha256"] = checksum(replacement)
    receipt = replacement.with_name("manifest.json")
    meta(receipt, **updated)

    def publish():
        snapshots.to_parquet(path, index=False)
        meta(
            path.with_name("manifest.json"),
            source_manifest_sha256=checksum(report),
            source_sha256=checksum(stations),
            outputs={path.name: {"sha256": checksum(path)}},
        )
        meta(
            version / "manifest.json",
            version=version.name,
            identity_sha256=checksum(path),
            trip_checksums=json.loads(report.read_text("utf8"))["trip_checksums"],
            outputs={
                p.relative_to(version).as_posix(): checksum(p)
                for p in (replacement, receipt)
            },
        )

    out = tmp_path / "sets"
    plan = MonthlyPipeline(drive, out, ("dc",), "daejeon", station_identity=False)
    publish()
    with pytest.raises(ValueError, match="내부 ID 적용 여부"):
        plan.generate(MONTH)

    def swap_targets(*args, **kwargs):
        result = find_month_inputs(*args, **kwargs)
        replacement.write_bytes(target.read_bytes())
        receipt.write_bytes(target.with_name("manifest.json").read_bytes())
        return result

    with monkeypatch.context() as patch:
        patch.setattr("ai_backend.features.build_monthly_dataset.find_month_inputs", swap_targets)
        with pytest.raises(ValueError, match="보정 정답"):
            build_monthly_dataset(drive, out, MONTH, ("dc",), region="daejeon")
    new.to_parquet(replacement, index=False)
    meta(receipt, **updated)

    def swap_after_discovery(*args, **kwargs):
        result = find_month_inputs(*args, **kwargs)
        snapshots.assign(model_station_id=["X", "Y", "Z", "W"]).to_parquet(path, index=False)
        return result

    with monkeypatch.context() as patch:
        patch.setattr("ai_backend.features.build_monthly_dataset.find_month_inputs", swap_after_discovery)
        with pytest.raises(ValueError, match="내부 ID"):
            build_monthly_dataset(drive, out, MONTH, ("dc",), region="daejeon")
    assert not list(out.rglob("features.parquet"))
    publish()
    build_monthly_dataset(drive, out, MONTH, ("dc",), region="daejeon")
    folder = out / "regions/daejeon/features-dc-id_v1" / MONTH
    features = folder / "features.parquet"
    assert set(pd.read_parquet(features).model_station_id) == {"DJ_A", "DJ_B", "DJ_C"}
    assert checksum(folder / "targets.parquet") == checksum(replacement)
    manifest = json.loads((folder / "manifest.json").read_text("utf8"))
    assert manifest["station_identity"]["snapshot_month"] == "2025-03"
    assert any(p.endswith("station_identity.parquet") for p in manifest["source_files"])
    cols = feature_columns([features])
    assert "model_station_id" in cols and "station_no" not in cols
    staged = tmp_path / "sample.parquet"
    with duckdb.connect() as db:
        stage_month(
            db,
            (features, folder / "targets.parquet"),
            staged,
            MONTH,
            date(2025, 5, 1),
            cols,
            region="daejeon",
        )
        assert load_encoding(db, [str(staged)], cols) == {"model_station_id": ["DJ_A"]}
    assert pd.read_parquet(staged).station_no.tolist() == ["ST0003"]
    # 빈 실적 디렉터리가 있어도 내부 ID와 일치하는 사전 생성 120분 정답을 선택한다.
    source_path(drive, "rentals", MONTH).parent.mkdir(parents=True, exist_ok=True)
    prebuilt = target.parents[2] / "model_c_recorded_v1_120m-v2" / MONTH / target.name
    prebuilt.parent.mkdir(parents=True)
    new.assign(target_rental_60_120=1, target_return_60_120=2).to_parquet(prebuilt, index=False)
    meta(prebuilt.with_name("manifest.json"),
         **{**updated, "sha256": checksum(prebuilt), "max_minutes": 120})
    release = prebuilt.parents[1] / "manifest.json"
    meta(release, identity_sha256=checksum(path), outputs={MONTH: {"sha256": "older"}})
    horizon = PredictionHorizon(120)
    wrong = find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon)
    assert "최상위 manifest" in wrong.custom_errors["rentals"]
    meta(release, identity_sha256=checksum(path), range=[MONTH, MONTH],
         outputs={MONTH: {"sha256": checksum(prebuilt)}})
    inputs = find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon)
    assert not inputs.extended_targets and inputs.files["rentals"][0] == prebuilt

    def listed():
        return [e for e in list_datasets(drive, out, region="daejeon", horizon=horizon)
                if e.selection_key.startswith("source:targets")]

    assert listed()[0].files == (prebuilt,)
    trips = source_path(drive, "rentals", MONTH)
    trips.touch()
    meta(trips.with_name("manifest.json"), range=["2025-03", MONTH])
    assert listed()[0].files == (replacement,)

    # 10분 명세만 내부 링크이면 증강 후보를 제외하되 고정된 사전 생성본은 유지한다.
    with linked_rental_manifest(monkeypatch, trips.with_name("manifest.json")):
        assert listed()[0].files == (prebuilt,)
        auto = find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon)
        assert "rentals" not in auto.files
        assert "manifest.json을 실제 파일로 복원" in auto.custom_errors["rentals"]
        pinned = find_month_inputs(
            drive, MONTH, region="daejeon", horizon=horizon, target_mode="prebuilt"
        )
        assert pinned.files["rentals"][0] == prebuilt
        for minutes in (30, 60):
            short = find_month_inputs(
                drive, MONTH, region="daejeon", horizon=PredictionHorizon(minutes)
            )
            assert short.files["rentals"][0] == replacement
    assert listed()[0].files == (replacement,)
    from ai_backend.preprocessing.publication import PENDING
    from ai_backend.preprocessing.tashu_10min import INTERNAL

    pending = trips.parent / PENDING
    pending.touch()
    for minutes in (30, 60):
        ready = find_month_inputs(drive, MONTH, region="daejeon", horizon=PredictionHorizon(minutes))
        assert ready.files["rentals"][0] == replacement
        assert not ready.can_estimate_targets
        assert "게시 중" in ready.custom_errors["daejeon_estimates"]
    pending.unlink()
    meta(trips.with_name("manifest.json"), range=["2025-01", MONTH],
         excluded_if_either_station=sorted(INTERNAL))
    for m in ("2025-01", "2025-03"):
        trips.with_name(f"{m}.parquet").touch()
    ready = find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon)
    assert ready.extended_targets and not ready.can_estimate_targets
    assert "2025-02" in ready.custom_errors["daejeon_estimates"]
    trips.with_name("2025-02.parquet").touch()
    assert find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon).can_estimate_targets
    other = prebuilt.parents[1] / "2025-03" / prebuilt.name
    other.parent.mkdir()
    other.touch()
    assert [e.files for e in listed()] == [(replacement,), (other,)]
    other.unlink()
    replacement.unlink()
    inputs = find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon)
    assert not inputs.extended_targets and inputs.files["rentals"][0] == prebuilt
    assert listed()[0].files == (prebuilt,)
    plan = MonthlyPipeline(drive, out, (), "daejeon", horizon=horizon)
    plan.generate(MONTH)
    assert checksum(plan.folder(MONTH) / "targets.parquet") == checksum(prebuilt)
    saved = plan.folder(MONTH) / "manifest.json"
    record = json.loads(saved.read_text("utf8"))
    assert record["target_mode"] == "prebuilt"
    for identity in ({"version": "station_rekey_v2"}, {}, True, None):
        saved.write_text(json.dumps({**record, "station_identity": identity}), encoding="utf8")
        with pytest.raises(ValueError, match="내부 ID 버전"):
            plan.generate(MONTH)
        with pytest.raises(ValueError, match="내부 ID 버전"):
            plan.verify(MONTH)
    saved.write_text(json.dumps(record), encoding="utf8")
    assert plan.verify(MONTH) == record["dataset_id"]

    # 내부 ID가 있는 사전 생성본도 새 월을 추가하면 기존 월을 다시 사용할 수 있다.
    repair = workflow_month(plan, tmp_path)
    base = json.loads(release.read_text("utf8"))
    extended = {**base, "range": [MONTH, "2025-05"],
                "outputs": {**base["outputs"], "2025-05": {"sha256": "new"}}}
    meta(release, **extended)
    assert plan.generate(MONTH) is None
    assert plan.verify(MONTH) == record["dataset_id"]
    meta(release, **{**extended, "identity_sha256": "changed"})
    with pytest.raises(ValueError, match="내부 ID"):
        plan.generate(MONTH)
    meta(release, **base)

    # 게시 전 60분 기준 정답이 복원되어도 이미 만든 월은 사전 생성본으로 검증한다.
    new.to_parquet(replacement, index=False)
    assert find_month_inputs(drive, MONTH, region="daejeon", horizon=horizon).extended_targets
    meta(release, **extended)
    assert repair() == record["dataset_id"]
    meta(release, **base)
    assert plan.prepare(MONTH) == []
    assert plan.generate(MONTH) is None
    del record["target_mode"]
    saved.write_text(json.dumps(record), encoding="utf8")
    assert plan.generate(MONTH) is None
    original = prebuilt.read_bytes()
    prebuilt.write_bytes(original + b"modified")
    with pytest.raises(ValueError, match="입력 버전"):
        plan.generate(MONTH)
    prebuilt.write_bytes(original)
    replacement.unlink()
    with pytest.raises(ValueError, match="60분 기준 정답"):
        plan.matching_sources(MONTH, {**record, "target_mode": "augmented"})
    with pytest.raises(ValueError, match="생성 방식"):
        plan.matching_sources(MONTH, {**record, "target_mode": "invalid"})
    with pytest.raises(ValueError, match="60분 기준 정답"):
        build_monthly_dataset(drive, out, MONTH, (), region="daejeon", horizon=horizon, target_policy="B")
    new.to_parquet(replacement, index=False)
    snapshots.loc[0, "model_station_id"] = "DJ_B"
    publish()
    with pytest.raises(ValueError, match="일대일"):
        build_monthly_dataset(drive, out, MONTH, (), region="daejeon")
    replacement.unlink()
    assert (
        "rentals" in find_month_inputs(drive, MONTH, region="daejeon").missing_required
    )


@pytest.mark.parametrize("policy", ["A", "B", "C"])
@pytest.mark.parametrize("last", ["2025-04", "2025-05"])
def test_extended_receipt_only_reuses_unchanged_months(drive, tmp_path, policy, last, monkeypatch):
    from ai_backend.preprocessing.tashu_10min import INTERNAL

    trips = source_path(drive, "rentals", MONTH).parent
    trips.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for m in ("2025-03", MONTH, "2025-05", "2025-06"):
        path = trips / f"{m}.parquet"
        pd.DataFrame({
            "station_no": ["ST0003"], "bucket_start_kst": [pd.Timestamp(f"{m}-01 07:10")],
            "rental_count": [1], "return_count": [1],
        }).to_parquet(path, index=False)
        outputs[m] = {"sha256": checksum(path), "rows": 1}
    receipt = trips / "manifest.json"

    def publish(last, gaps=()):
        meta(receipt, range=["2025-03", last], excluded_if_either_station=sorted(INTERNAL),
             citywide_no_rentals_12h_kst_half_open=gaps,
             outputs={m: entry for m, entry in outputs.items() if m <= last})

    publish(last)
    stations = source_path(drive, "monthly_stations", MONTH)
    hashes = {m: entry["sha256"] for m, entry in outputs.items() if m <= "2025-05"}
    report = stations.parent.parent / "manifest.json"
    meta(report, trip_checksums=hashes,
         outputs={"monthly/monthly.parquet": {"sha256": checksum(stations), "rows": 4}})
    identity = source_path(drive, "station_identity", MONTH)
    identity.parent.mkdir()
    table = pd.read_parquet(stations).iloc[:3].copy()
    table["model_station_id"] = table.station_no
    table["available_from_kst"] = table.month_end_exclusive_kst
    pd.concat([table.assign(snapshot_month=m) for m in hashes]).to_parquet(identity, index=False)
    meta(identity.with_name("manifest.json"), source_manifest_sha256=checksum(report),
         source_sha256=checksum(stations), outputs={identity.name: {"sha256": checksum(identity)}})
    release = identity.parent.parent / "station_rekey_v1"
    release.mkdir()
    meta(release / "manifest.json", version=release.name, identity_sha256=checksum(identity),
         trip_checksums=hashes, outputs={})
    baseline = source_path(drive, "targets", MONTH).with_name("manifest.json")
    original = json.loads(baseline.read_text("utf8"))
    original["sources"] = {f"{m}.parquet": h for m, h in hashes.items()}
    meta(baseline, **original)

    plan = MonthlyPipeline(drive, tmp_path / "out", (), "daejeon", target_policy=policy,
                           horizon=PredictionHorizon(120))
    plan.generate(MONTH)
    dataset_id = plan.verify(MONTH)
    repair = workflow_month(plan, tmp_path)
    if policy == "A" and last == MONTH:
        with (
            linked_rental_manifest(monkeypatch, receipt),
            pytest.raises(ValueError, match="10분 실적 명세.*manifest.json을 실제 파일로 복원"),
        ):
            plan.generate(MONTH)
        assert plan.generate(MONTH) is None
        assert plan.verify(MONTH) == dataset_id
    publish("2025-06", [("2025-06-01", "2025-06-02")])
    if last == MONTH:
        # 5월이 추가되면 4월 말의 다음 달 실적 범위가 달라진다.
        with pytest.raises(ValueError, match="입력 버전"):
            plan.generate(MONTH)
        with pytest.raises(ValueError, match="입력 버전"):
            repair()
        return
    assert repair() == dataset_id
    assert plan.prepare(MONTH) == []
    assert plan.generate(MONTH) is None
    assert plan.verify(MONTH) == dataset_id
    assert plan.publish(MONTH, dataset_id).is_dir()
    saved = json.loads((plan.folder(MONTH) / "manifest.json").read_text("utf8"))
    saved.pop("target_receipt_scope")
    with pytest.raises(ValueError, match="입력 버전"):
        plan.matching_sources(MONTH, saved)
    publish("2025-06", [("2025-04-30 12:00", "2025-05-01 01:00")])
    with pytest.raises(ValueError, match="입력 버전"):
        plan.generate(MONTH)
    publish("2025-06")
    (trips / "2025-05.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="입력 버전"):
        plan.generate(MONTH)


def test_rekey_rejects_replaced_identity_pair_before_seal(tmp_path):
    from ai_backend.preprocessing import daejeon_rekey as rekey

    identity = tmp_path / "id.parquet"
    out = tmp_path / "release"
    trips = tmp_path / "trips"
    out.mkdir()
    trips.mkdir()
    meta(trips / "manifest.json", outputs={})
    for model_id in ("old", "new"):
        pd.DataFrame([{"snapshot_month": MONTH, "station_no": "1", "model_station_id": model_id}]).to_parquet(identity)
        meta(identity.with_name("manifest.json"), outputs={identity.name: {"sha256": checksum(identity)}})
        if model_id == "old":
            approved = checksum(identity)
    with pytest.raises(ValueError, match="판본 불일치"):
        rekey.seal(identity, trips, out, expected_hash=approved)
    assert not (out / "manifest.json").exists()


def test_rekey_never_reuses_a_future_number():
    from ai_backend.preprocessing.daejeon_rekey import aliases_at

    feb, mar, apr = pd.period_range("2025-02", "2025-04", freq="M")
    ids = {
        feb: pd.Series({"ST1": "A", "ST2": "B"}),
        mar: pd.Series({"ST1": "B"}),
        apr: pd.Series({"ST3": "A"}),
    }
    assert aliases_at(ids, feb) == {"A": "ST1", "B": "ST2"}
    assert aliases_at(ids, mar) == {"B": "ST1"}
    assert aliases_at(ids, apr) == {"B": "ST1", "A": "ST3"}

@pytest.mark.parametrize("with_height", [False, True])
def test_station_rollback_during_feature_read_uses_verified_snapshot(
    drive, heights, tmp_path, monkeypatch, with_height
):
    station = source_path(drive, "monthly_stations", MONTH)
    original_hash = checksum(station)
    backup = tmp_path / "old.parquet"
    changed = tmp_path / "new.parquet"
    table = pd.read_parquet(station)
    table["nx"] = 77
    table["latitude"] = 36.01
    table.to_parquet(changed, index=False)
    replaced = False

    def switch_after_verification(path):
        nonlocal replaced
        digest = checksum(path)
        if path.name == station.name and not replaced:
            replaced = True
            station.replace(backup)
            changed.replace(station)
        return digest

    def rollback(stage):
        if stage == BuildStage.FEATURES:
            # 목록 조회에 쓰는 검사는 건드리지 않고 실제 피처 생성 중 교체한다.
            monkeypatch.setattr(daejeon_monthly, "checksum", switch_after_verification)
        if stage == BuildStage.TARGETS:
            assert replaced
            backup.replace(station)

    out = tmp_path / "out"
    selected = ("srtm_elevation",) if with_height else ()
    build_monthly_dataset(
        drive, out, MONTH, selected, region="daejeon", progress=rollback
    )
    [result] = out.glob("regions/daejeon/features-*/2025-04")
    features = pd.read_parquet(result / "features.parquet")
    assert features.nx.eq(66).all()
    if with_height:
        assert (
            features.loc[features.station_no == "ST0003", "srtm_elevation_m"]
            .eq(63)
            .all()
        )
    metadata = json.loads((result / "manifest.json").read_text("utf8"))
    assert {
        "path": station.relative_to(drive).as_posix(),
        "sha256": original_hash,
    } in metadata["source_versions"]
    assert checksum(station) == original_hash


@pytest.mark.parametrize("part", ["station", "manifest"])
def test_station_snapshot_rejects_changes_since_source_hash(drive, tmp_path, part):
    station = source_path(drive, "monthly_stations", MONTH)
    report = station.parent.parent / "manifest.json"

    def change_input(stage):
        if stage != BuildStage.FEATURES:
            return
        data = json.loads(report.read_text("utf8"))
        if part == "station":
            pd.read_parquet(station).assign(nx=77).to_parquet(station, index=False)
            data["outputs"]["monthly/monthly.parquet"]["sha256"] = checksum(station)
        report.write_text(json.dumps(data, indent=2), encoding="utf8")

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="기준판.*변경"):
        build_monthly_dataset(
            drive, out, MONTH, (), region="daejeon", progress=change_input
        )
    assert not list(out.rglob("features.parquet"))


def test_dataset_publish_retries_busy_directory(drive, tmp_path, monkeypatch):
    out = tmp_path / "out"
    rename = Path.rename
    blocked = False

    def deny_once(path, target):
        nonlocal blocked
        if not blocked and target.name == MONTH and path.name.startswith(".publish-"):
            blocked = True
            error = PermissionError("temporary sharing violation")
            error.winerror = 5
            raise error
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", deny_once)
    build_monthly_dataset(drive, out, MONTH, (), region="daejeon")
    assert blocked
    [result] = out.glob("regions/daejeon/features-*/2025-04")
    assert (result / "features.parquet").is_file()
    assert (result / "manifest.json").is_file()


@pytest.mark.parametrize(("minutes", "complete"), [(30, 10), (120, 1)])
def test_extended_daejeon_target_generation_and_monthly_selection(
    drive, tmp_path, minutes, complete
):
    trips = tmp_path / "trips"
    trips.mkdir()
    path = trips / f"{MONTH}.parquet"
    pd.DataFrame(
        {
            "station_no": "ST0003",
            "bucket_start_kst": pd.date_range("2025-04-01", periods=12, freq="10min"),
            "rental_count": 1,
            "return_count": 0,
        }
    ).to_parquet(path, index=False)
    meta(
        trips / "manifest.json",
        range=[MONTH, MONTH],
        excluded_if_either_station=sorted(daejeon_targets.INTERNAL),
        outputs={MONTH: {"sha256": checksum(path), "rows": 12}},
        citywide_no_rentals_12h_kst_half_open=[],
    )
    original = source_path(drive, "targets", MONTH)
    tag = "120m-v2" if minutes == 120 else "30m"
    extended = original.parents[2] / f"model_c_recorded_v1_{tag}"
    out = tmp_path / "out"
    horizon = PredictionHorizon(minutes)
    with pytest.raises(ValueError, match="필수 입력"):
        build_monthly_dataset(drive, out, MONTH, (), region="daejeon", horizon=horizon)
    report = daejeon_targets.run(trips, extended, max_minutes=minutes)
    assert report["outputs"][MONTH]["all_intervals"] == complete
    build_monthly_dataset(drive, out, MONTH, (), region="daejeon", horizon=horizon)
    folder = out / f"horizon-{tag}/regions/daejeon/features-base" / MONTH
    plan = MonthlyPipeline(drive, out, (), "daejeon", horizon=horizon)
    assert plan.folder(MONTH) == folder
    published = plan.publish(MONTH, plan.verify(MONTH))
    assert published == drive / f"regions/daejeon/training_sets/horizon-{tag}/features-base" / MONTH
    assert checksum(folder / "targets.parquet") == checksum(
        extended / MONTH / "targets.parquet"
    )
    assert (
        find_month_inputs(drive, MONTH, region="daejeon").files["rentals"][0]
        == original
    )

    if minutes == 120:
        release = extended / "manifest.json"
        original_release = release.read_bytes()
        saved = json.loads((folder / "manifest.json").read_text("utf8"))
        # 내부 ID가 없는 기존 자료는 10분 실적 명세 없이 사전 생성본을 자동 선택한다.
        assert not source_path(drive, "rentals", MONTH).with_name("manifest.json").exists()
        assert "station_identity" not in saved and saved["target_mode"] == "prebuilt"
        expanded = {
            **report, "range": [MONTH, "2025-05"],
            "outputs": {**report["outputs"], "2025-05": {"sha256": "new"}},
            "input_manifest_sha256": "extended", "coverage_sha256": "extended",
            "gaps_kst_half_open": [["2025-05-10", "2025-05-12"]],
        }
        meta(release, **expanded)
        assert plan.generate(MONTH) is None
        assert plan.verify(MONTH) == saved["dataset_id"]
        assert plan.publish(MONTH, saved["dataset_id"]) == published

        legacy = dict(saved)
        legacy.pop("target_receipt_scope")
        with pytest.raises(ValueError, match="입력 버전"):
            plan.matching_sources(MONTH, legacy)
        for change in (
            {"target_writer_sha256": "changed"},
            {"gaps_kst_half_open": [["2025-05-01 00:30", "2025-05-02"]]},
            {"outputs": {**expanded["outputs"], MONTH: {**report["outputs"][MONTH], "rows": 0}}},
            {"range": [MONTH, MONTH], "outputs": report["outputs"]},
        ):
            meta(release, **{**expanded, **change})
            with pytest.raises(ValueError, match="입력 버전"):
                plan.generate(MONTH)
        # 적용 범위 기록이 없는 구버전은 원래 명세의 바이트가 같아야 한다.
        release.write_bytes(original_release)
        plan.matching_sources(MONTH, legacy)


def test_pipeline_rejects_missing_identity_before_generation(drive, tmp_path):
    plan = MonthlyPipeline(drive, tmp_path / "sets", ("dc",), "daejeon", station_identity=True)
    with pytest.raises(ValueError, match="내부 ID 적용 여부"):
        plan.generate(MONTH)
