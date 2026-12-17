import asyncio
import json
from datetime import datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.features.build_monthly_dataset import build_monthly_dataset
from ai_backend.features.dataset_catalog import (
    feature_profile,
    list_datasets,
    output_profiles,
    profile_label,
)
from ai_backend.features.registry import (
    FEATURE_SOURCES,
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    STATION_SNAPSHOTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.features.upgrade_targets import upgrade_targets
from ai_backend.flows.training_pipeline import (
    generate_month,
    matching_sources,
    prepare_month,
    verify_month,
)
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.preprocessing.rental_status import build_rental_status
from ai_backend.training.build_targets import (
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.model_c_data import validate_target_basis
from ai_backend.ui.data_workspace import dataset_workspace

START = datetime(2024, 1, 1)
END = datetime(2024, 2, 1)
STEP = timedelta(minutes=10)


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def event(t, station="0101", count=1):
    return {
        "station_no": station,
        "bucket_start_kst": t,
        "rental_count": count,
        "return_count": int(station == "202") * count,
    }


def stock(t, n):
    return {"station_no": "101", "observed_at_kst": t, "stock_count": n}


def fixture(root):
    snapshot = root / STATION_SNAPSHOTS
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n"
        "2023-12,2023-12-01,0101,60,127\n"
        "2024-01,2024-01-01,0101,60,127\n"
        "2024-01,2024-01-01,202,60,127\n",
        encoding="utf-8",
    )
    # 다른 대여소의 실적으로 월초·월말 각 한 시간의 서울 대여/반납을 채웁니다.
    background = [
        event(t + i * STEP, "202") for t in (START, END - 6 * STEP) for i in range(6)
    ]
    save(root / RENTAL_COUNTS / "2023-12.parquet", [event(START - STEP)])
    save(
        root / RENTAL_COUNTS / "2024-01.parquet",
        [*background, event(START + 5 * STEP), event(END - 6 * STEP)],
    )
    save(root / RENTAL_COUNTS / "2024-02.parquet", [event(END)])
    save(
        root / INVENTORY_COUNTS / "2024-01.parquet",
        [stock(START, 1), stock(START + 6 * STEP, 0), stock(END - 6 * STEP, 1)],
    )
    save(root / INVENTORY_COUNTS / "2024-02.parquet", [stock(END, 0)])


def station_rows(path):
    rows = pq.read_table(path, filters=[("station_no", "=", "101")]).to_pylist()
    return {r["bucket_start_kst"]: r for r in rows}


def test_status_opt_in_only_changes_targets_and_preserves_month_boundary(tmp_path):
    drive = tmp_path / "drive"
    fixture(drive)
    # 2월 00:00의 실적과 00:10~00:40의 추정 0건을 1월 말 정답에 연결합니다.
    save(
        drive / RENTAL_COUNTS / "2024-02.parquet",
        [
            event(END),
            event(END + 5 * STEP),
            *[event(END + i * STEP, "202") for i in range(6)],
        ],
    )
    save(
        drive / INVENTORY_COUNTS / "2024-02.parquet",
        [stock(END, 2), stock(END + 6 * STEP, 0)],
    )
    save(
        drive / INVENTORY_COUNTS / "2024-01.parquet",
        [stock(START, 1), stock(START + 6 * STEP, 0), stock(END - 6 * STEP, 3)],
    )
    first = build_rental_status(drive, "2024-01")
    out = tmp_path / "datasets"
    build_monthly_dataset(drive, out, "2024-01", ())
    with pytest.raises(ValueError, match="2024-02"):
        build_monthly_dataset(drive, out, "2024-01", (), include_estimated_zeros=True)
    second = build_rental_status(drive, "2024-02")
    build_monthly_dataset(drive, out, "2024-01", (), include_estimated_zeros=True)
    profiles = output_profiles(out)
    key = feature_profile((), include_estimated_zeros=True)
    assert "추정 0건 포함" in profile_label(key)
    original = profiles["features-base"]["2024-01"]
    new = profiles[key]["2024-01"]
    assert pq.read_table(original[0]).equals(pq.read_table(new[0]))
    original_meta = json.loads(
        original[0].with_name("manifest.json").read_text("utf-8")
    )
    meta = json.loads(new[0].with_name("manifest.json").read_text("utf-8"))
    assert original_meta["target_basis"] == RECORDED_TARGET_BASIS
    assert meta["target_basis"] == ESTIMATED_TARGET_BASIS
    assert set(meta["source_files"]) - set(original_meta["source_files"]) == {
        path.relative_to(drive).as_posix() for path in (
            first, second, drive / RENTAL_COUNTS / "2023-12.parquet",
            drive / INVENTORY_COUNTS / "2024-01.parquet",
            drive / INVENTORY_COUNTS / "2024-02.parquet",
        )
    }
    assert meta["feature_groups"] == original_meta["feature_groups"] == []
    rows = {
        r["prediction_at_kst"]: r
        for r in pq.read_table(new[1]).to_pylist()
        if r["station_no"] == "101"
    }
    assert rows[START]["target_rental_0_30"] == 0
    assert rows[START]["target_rental_30_60"] == 1
    assert rows[START + STEP]["target_rental_30_60"] is None
    assert rows[END - STEP]["target_rental_0_30"] == 1
    assert rows[END - STEP]["target_rental_30_60"] == 0
    assert rows[END - STEP]["target_return_30_60"] == 0
    assert (
        validate_target_basis({"2024-01": new}, ("2024-01",)) == ESTIMATED_TARGET_BASIS
    )
    with pytest.raises(ValueError, match="정답 기준이 다른"):
        validate_target_basis(
            {"2024-01": original, "2024-02": new}, ("2024-01", "2024-02")
        )
    save(drive / RENTAL_COUNTS / "2024-02.parquet", [event(END, count=4)])
    with pytest.raises(ValueError, match="입력 버전"):
        build_monthly_dataset(
            drive, out, "2024-01", ("month",), include_estimated_zeros=True
        )


def test_estimated_workflow_resumes_with_same_basis_and_missing_next_month(tmp_path):
    drive = tmp_path / "drive"
    fixture(drive)
    (drive / RENTAL_COUNTS / "2024-02.parquet").unlink()
    build_rental_status(drive, "2024-01")
    request = WorkflowRequest(
        str(drive),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-01",),
        "2024-02",
        "2024-02",
        (),
        False,
        include_estimated_zeros=True,
    )
    job = create_workflow(tmp_path / "flows", request)
    saved_request = WorkflowRequest(**job.read()["request"])
    assert saved_request.profile == feature_profile((), include_estimated_zeros=True)
    prepare_month.fn(job, saved_request, "2024-01")
    generate_month.fn(job, saved_request, "2024-01")
    dataset_id = verify_month.fn(job, saved_request, "2024-01")
    folder = tmp_path / "sets" / request.profile / "2024-01"
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    assert manifest["dataset_id"] == dataset_id
    assert manifest["target_basis"] == ESTIMATED_TARGET_BASIS
    matching_sources(request, "2024-01", manifest)
    with pytest.raises(ValueError, match="포함 여부"):
        matching_sources(
            request, "2024-01", {**manifest, "target_basis": RECORDED_TARGET_BASIS}
        )
    rows = pq.read_table(folder / "targets.parquet").to_pylist()
    assert all(
        r["target_rental_30_60"] is None
        for r in rows
        if r["prediction_at_kst"] >= END - 5 * STEP
    )
    stock_file = drive / INVENTORY_COUNTS / "2024-02.parquet"
    save(stock_file, [stock(END, 6)])
    with pytest.raises(ValueError, match="입력 버전"):
        matching_sources(request, "2024-01", manifest)
    stock_file.unlink()
    build_rental_status(drive, "2024-01", overwrite=True)
    save(stock_file, [stock(END, 6)])
    with pytest.raises(ValueError, match="입력 버전"):
        build_monthly_dataset(drive, tmp_path / "new", "2024-01", (), include_estimated_zeros=True)
    build_monthly_dataset(drive, tmp_path / "new", "2024-01", ())


def test_dashboard_can_create_alternate_basis_for_existing_month(tmp_path):
    drive, out = tmp_path / "drive", tmp_path / "out"
    fixture(drive)
    build_rental_status(drive, "2024-01")
    build_rental_status(drive, "2024-02")
    build_monthly_dataset(drive, out, "2024-01", ())

    def page():
        region = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(drive, out, region, lambda _: None, lambda *_: None)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=30)
            [month] = user.find(kind=ui.select, content="생성할 월").elements
            with user:
                month.set_value("2024-01")
            await user.should_see("같은 피처 조합과 정답 기준", retries=30)
            [choice] = user.find(
                kind=ui.checkbox, content="정답에 추정 0건 포함"
            ).elements
            [button] = user.find(kind=ui.button, content="월별 데이터셋 생성").elements
            assert not choice.value and not button.enabled
            with user:
                choice.set_value(True)
            await user.should_see("판정표 v1의 확인·추정 0건", retries=30)
            assert button.enabled
            user.find(kind=ui.button, content="월별 데이터셋 생성").click()
            await user.should_see("Drive 공유 완료", retries=60)

    asyncio.run(check())
    key = feature_profile((), include_estimated_zeros=True)
    assert (drive / "training_sets" / key / "2024-01" / "targets.parquet").is_file()


def test_month_edges_counts_and_separate_catalog(tmp_path):
    fixture(tmp_path)
    source = tmp_path / RENTAL_COUNTS / "2024-01.parquet"
    before = source.read_bytes()
    output = build_rental_status(tmp_path, "2024-01")
    rows = station_rows(output)
    assert len(rows) == 31 * 144
    for t in [START, END - STEP]:
        assert rows[t]["usage_status"] == "estimated_zero"
        assert (
            rows[t]["experiment_rental_count"]
            == rows[t]["experiment_return_count"]
            == 0
        )
    assert rows[START + 5 * STEP]["usage_status"] == "observed"
    assert rows[START + 5 * STEP]["experiment_rental_count"] == 1
    assert rows[START + 6 * STEP]["usage_status"] == "unknown"
    assert rows[START + 6 * STEP]["experiment_rental_count"] is None
    assert rows[START + 6 * STEP]["experiment_return_count"] is None
    meta = pq.read_metadata(output)
    assert meta.num_rows == (31 + 30) * 144  # 202번은 게시 다음 날부터
    info = json.loads(meta.metadata[b"rental_status"])
    assert info["counts"]["estimated_zero"] == 10
    assert info["counts"]["confirmed_zero"] == 0
    assert info["retrospective_only"] and not info["has_evidence"]
    entries = list_datasets(tmp_path, tmp_path / "training_sets")
    assert len([e for e in entries if e.registered and output in e.files]) == 1
    assert not any("rental_status" in keys for keys in FEATURE_SOURCES.values())
    with pytest.raises(FileExistsError):
        build_rental_status(tmp_path, "2024-01")
    assert source.read_bytes() == before


def test_confirmed_requires_both_full_intervals_and_observed_wins(tmp_path):
    fixture(tmp_path)
    operations, collection = [tmp_path / key for key in TARGET_EVIDENCE_FILES]
    save(
        operations,
        [
            {
                "station_no": "101",
                "start_kst": START + timedelta(seconds=1),
                "end_kst": START + 7 * STEP,
            }
        ],
    )
    path = build_rental_status(tmp_path, "2024-01")
    assert station_rows(path)[START + STEP]["usage_status"] == "estimated_zero"
    save(
        collection,
        [
            {"start_kst": START, "end_kst": START + STEP + timedelta(minutes=1)},
            {
                "start_kst": START + STEP,
                "end_kst": START + 7 * STEP - timedelta(seconds=1),
            },
        ],
    )
    rows = station_rows(build_rental_status(tmp_path, "2024-01", overwrite=True))
    assert rows[START]["usage_status"] == "estimated_zero"
    assert rows[START + STEP]["usage_status"] == "confirmed_zero"
    assert rows[START + STEP]["experiment_rental_count"] == 0
    assert rows[START + 5 * STEP]["usage_status"] == "observed"
    assert rows[START + 6 * STEP]["usage_status"] == "unknown"


@pytest.mark.parametrize("reason", ["inventory", "city", "station", "missing"])
def test_unknown_when_any_check_fails(tmp_path, reason):
    fixture(tmp_path)
    if reason == "inventory":
        save(
            tmp_path / INVENTORY_COUNTS / "2024-01.parquet",
            [stock(START, 1), stock(START + 6 * STEP, 1)],
        )
    elif reason == "city":
        # 한 칸만 평소의 10% 미만이어도 해당 시간 전체가 탈락합니다.
        (tmp_path / RENTAL_COUNTS / "2023-12.parquet").unlink()
        save(
            tmp_path / RENTAL_COUNTS / "2024-01.parquet",
            [event(START + i * STEP, "202") for i in range(6)]
            + [event(START), event(START + 5 * STEP)]
            + [event(START + timedelta(weeks=w), "202", 100) for w in range(1, 5)],
        )
        save(
            tmp_path / INVENTORY_COUNTS / "2024-01.parquet",
            [stock(START, 2), stock(START + 6 * STEP, 0)],
        )
    elif reason == "station":
        save(tmp_path / RENTAL_COUNTS / "2023-12.parquet", [event(START - 38 * STEP)])
    else:
        (tmp_path / INVENTORY_COUNTS / "2024-02.parquet").unlink()
    rows = station_rows(build_rental_status(tmp_path, "2024-01"))
    row = rows[END - STEP if reason == "missing" else START + STEP]
    assert row["usage_status"] == "unknown"
    assert row["experiment_rental_count"] is None
    flag = {
        "inventory": "net_matches",
        "city": "city_hour_ok",
        "station": "station_bracketed",
        "missing": "inventory_pair",
    }[reason]
    assert not row[flag]


def test_upgrade_retains_estimated_zero_basis(tmp_path):
    drive = tmp_path / "drive"
    fixture(drive)
    for month in ("2024-01", "2024-02"):
        build_rental_status(drive, month)
    out = tmp_path / "sets"
    build_monthly_dataset(drive, out, "2024-01", (), include_estimated_zeros=True)
    profile = feature_profile((), include_estimated_zeros=True)
    source = out / profile / "2024-01"
    upgraded = upgrade_targets(drive, source, out)
    assert upgraded.parent.name == profile
    assert (
        json.loads((upgraded / "manifest.json").read_bytes())["target_basis"]
        == ESTIMATED_TARGET_BASIS
    )
    rows = pq.read_table(
        upgraded / "targets.parquet",
        filters=[("station_no", "=", "101"), ("prediction_at_kst", "=", START)],
    ).to_pylist()
    assert rows[0]["target_rental_0_30"] == 0
