import json
from pathlib import Path

import pytest

from ai_backend.features.dataset_catalog import list_datasets
from ai_backend.features.drive_catalog import catalog_path, read_catalog, seed
from ai_backend.features.sharing_policy import restricted, restricted_file

CONFIG = Path(__file__).parents[1] / "src/ai_backend/config/datasets.toml"


@pytest.mark.parametrize(
    "region,config,source",
    [
        ("seoul", CONFIG, "station_srtm"),
        ("daejeon", CONFIG.with_name("daejeon.toml"), "daejeon_station_srtm"),
    ],
)
def test_regional_srtm_catalog_preserves_private_dem_boundary(
    tmp_path, region, config, source
):
    path = seed(tmp_path, region, config)
    data = json.loads(path.read_bytes())
    assert data["groups"]["srtm_elevation"]["columns"] == ["srtm_elevation_m"]
    assert source in data["groups"]["srtm_elevation"]["sources"]
    data["groups"]["srtm_elevation"]["label"] = "NASA SRTM 팀 고도"
    path.write_text(json.dumps(data), encoding="utf-8")
    catalog = read_catalog(tmp_path, region)
    assert catalog.labels()["srtm_elevation"] == "NASA SRTM 팀 고도"
    table = Path(catalog.sources[source].pattern)
    assert not restricted_file(table)
    assert restricted_file(table.parent.parent / "2025.parquet")
    assert not restricted("features-month-srtm_elevation-sd")
    assert restricted("features-month-srtm_elevation-elevation")
    assert restricted("elevation_m")
    assert restricted("other_elevation_m")


def test_two_clients_refresh_same_metadata(tmp_path):
    drive, output = tmp_path / "drive", tmp_path / "out"
    path = seed(drive, "seoul", CONFIG)
    sample = drive / "raw/bike/seoul/station/2024.csv"
    sample.parent.mkdir(parents=True)
    sample.touch()
    old = read_catalog(drive, "seoul")
    data = json.loads(path.read_text(encoding="utf8"))
    data["sources"]["station_source"]["name"] = "서울 기준판"
    data["groups"]["bus"]["label"] = "주변 버스 이용"
    path.write_text(json.dumps(data), encoding="utf8")
    new = read_catalog(drive, "seoul")
    assert old.digest != new.digest
    assert new.labels()["bus"] == "주변 버스 이용"
    entries = list_datasets(drive, output)
    assert next(e for e in entries if e.name == "서울 기준판").files == (sample,)
    dem = next(e for e in entries if e.metadata_only)
    assert not dem.files and not dem.source_url
    assert set(data["dem"]) == {"name", "description"}
    with pytest.raises(FileExistsError):
        seed(drive, "seoul", CONFIG)


def test_metadata_date_patterns_exclude_only_matched_files(tmp_path):
    drive = tmp_path / "drive"
    path = catalog_path(drive, "daejeon")
    path.parent.mkdir(parents=True)
    base = "regions/daejeon/raw/collection"
    folder = drive / base
    folder.mkdir(parents=True)
    for name in (
        "2024.json",
        "2025.json",
        "audit-2024-02.csv",
        "fixed.csv",
        "rides.csv",
    ):
        (folder / name).touch()
    catalog = {
        "version": 1,
        "region": "daejeon",
        "sources": {},
        "groups": {},
        "metadata_patterns": [
            base + "/{year}.json",
            base + "/audit-{month}.csv",
            base + "/fixed.csv",
        ],
    }
    path.write_text(json.dumps(catalog), encoding="utf-8")
    entries = list_datasets(drive, tmp_path / "out", region="daejeon")
    assert [p for entry in entries if not entry.registered for p in entry.files] == [
        folder / "rides.csv"
    ]


def test_region_and_dem_boundaries(tmp_path):
    data = {
        "version": 1,
        "region": "daejeon",
        "groups": {},
        "sources": {
            "station": {
                "name": "타슈 기준판",
                "kind": "원본",
                "description": "대전 기준판",
                "patterns": ["regions/daejeon/raw/bike/*.csv"],
            }
        },
    }
    path = catalog_path(tmp_path, "daejeon")
    path.parent.mkdir(parents=True)
    for pattern in [
        "../data/*.csv",
        "regions/seoul/raw/bike/*.csv",
        "regions/daejeon/raw/terrain/dem/*.zip",
    ]:
        data["sources"]["station"]["patterns"] = [pattern]
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            read_catalog(tmp_path, "daejeon")
    data["sources"]["station"]["patterns"] = ["regions/daejeon/raw/bike/*.csv"]
    data["dem"] = {"name": "고도", "description": "로컬", "files": ["private.zip"]}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="이름과 설명"):
        read_catalog(tmp_path, "daejeon")


def test_seed_projects_restricted_data_to_description_only(tmp_path):
    local = tmp_path / "catalog.toml"
    local.write_text(
        '[sources.terrain]\nname="DEM"\nkind="원본"\ndescription="원본"\npattern="private/dem.zip"\n'
        '[features.other]\nlabel="기타"\ncolumns=["elevation_m"]\nsources=["terrain"]\n',
        encoding="utf8",
    )
    raw = seed(tmp_path / "drive", "daejeon", local).read_text(encoding="utf8")
    assert "private/" not in raw and "elevation_m" not in raw
    assert json.loads(raw)["groups"] == {}
    assert json.loads(raw)["sources"] == {}


def test_dashboard_refresh_shows_updated_labels_and_metadata_only(tmp_path):
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui.data_workspace import dataset_workspace

    drive = tmp_path / "bike-ai"
    path = seed(drive, "seoul", CONFIG)

    def page():
        field = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(
            drive, tmp_path / "output", field, lambda _: None, lambda *_: None
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=40)
            user.find(kind=ui.button, content="대여소 고도 (로컬 전용)").click()
            await user.should_see("국토지리정보원 DEM에서 추출한")
            await user.should_not_see("예시 행을 읽을 파일")
            data = json.loads(path.read_bytes())
            data["dem"]["name"] = "변경한 고도 항목"
            data["dem"]["description"] = "새로 고친 고도 설명"
            data["groups"]["weather"]["label"] = "팀에서 변경한 기상 묶음"
            path.write_text(json.dumps(data))
            user.find(kind=ui.button, content="목록 새로고침").click()
            await user.should_see("팀에서 변경한 기상 묶음", retries=40)
            await user.should_see("새로 고친 고도 설명")
            await user.should_not_see("예시 행을 읽을 파일")
            del data["dem"]
            path.write_text(json.dumps(data))
            user.find(kind=ui.button, content="목록 새로고침").click()
            await user.should_see("목록에서 데이터를 선택하세요.", retries=40)
            await user.should_not_see("새로 고친 고도 설명")

    asyncio.run(check())


def test_training_labels_refresh_without_losing_months(tmp_path, monkeypatch):
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui.dashboard import dashboard

    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    drive, output = tmp_path / "drive", tmp_path / "output"
    path = seed(drive, "seoul", CONFIG)
    data = json.loads(path.read_bytes())
    for month in ("2024-01", "2024-02"):
        folder = output / "horizon-120m-v2" / "features-weather" / month
        folder.mkdir(parents=True)
        for part in ("features", "targets"):
            (folder / f"{part}.parquet").touch()

    def rename(label):
        data["groups"]["weather"]["label"] = label
        path.write_text(json.dumps(data), encoding="utf-8")

    def page():
        dashboard(
            drive, output, tmp_path / "models", tmp_path / "jobs", tmp_path / "studies"
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=60)
            user.find(kind=ui.tab, content="학습").click()
            [picker] = user.find(kind=ui.select, content="피처 조합").elements
            user.find(kind=ui.checkbox, content="2024-01").click()
            with user:
                for label in ("검증 시작 월", "검증 종료 월"):
                    [field] = user.find(kind=ui.select, content=label).elements
                    field.set_value("2024-02")
            user.find(kind=ui.tab, content="데이터 목록·생성").click()
            rename("새 기상 정보")
            user.find(kind=ui.button, content="목록 새로고침").click()
            await user.should_see("새 기상 정보", retries=60)
            assert picker.options["features-weather"] == "새 기상 정보"

            rename("다른 PC가 지정한 기상 정보")
            user.find(kind=ui.tab, content="학습").click()
            await user.should_see("다른 PC가 지정한 기상 정보", retries=60)
            assert picker.options == {"features-weather": "다른 PC가 지정한 기상 정보"}
            assert picker.value == "features-weather"
            [checked] = user.find(kind=ui.checkbox, content="2024-01").elements
            assert checked.value
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                assert field.value == "2024-02"

    asyncio.run(check())


def test_workflow_switches_drive_during_alias_read(tmp_path, monkeypatch):
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.flows.monthly_selection import MonthOptions
    from ai_backend.training.run_history import Operator
    from ai_backend.ui import workflow_workspace as workspace

    first, second = tmp_path / "A", tmp_path / "B"
    for drive in (first, second):
        path = seed(drive, "seoul", CONFIG)
        data = json.loads(path.read_bytes())
        data["groups"]["weather"]["label"] = f"날씨 {drive.name}"
        path.write_text(json.dumps(data), encoding="utf-8")
    current = first
    refresh = None

    def switch_on_read(root, region):
        nonlocal current
        catalog = read_catalog(root, region)
        current = second
        return catalog

    monkeypatch.setattr(workspace, "read_catalog", switch_on_read)
    monkeypatch.setattr(workspace, "custom_labels", lambda root: {"custom_test": root.name})
    monkeypatch.setattr(
        "ai_backend.ui.monthly_selection.inspect_month",
        lambda *_: MonthOptions(frozenset({"weather", "custom_test"}), frozenset(), False),
    )

    def page():
        nonlocal refresh
        refresh = workspace.workflow_workspace(
            tmp_path / "jobs",
            tmp_path / "out",
            tmp_path / "models",
            lambda: current,
            Operator(),
            lambda: None,
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await refresh()
            with user:
                for key in ("train-start", "train-end", "validation-start", "validation-end"):
                    [field] = user.find(marker=f"workflow-{key}").elements
                    field.set_value("2024-01" if key.startswith("train") else "2024-02")
            user.find(marker="workflow-check").click()
            await user.should_see("공통 피처 2개")
            labels = {box.text for box in user.find(kind=ui.checkbox).elements}
            assert "날씨 B" in labels and "날씨 A" not in labels
            assert "B" in labels and "A" not in labels

    asyncio.run(check())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_v1_catalog_writes_portable_holiday_patterns(tmp_path, region):
    config = tmp_path / "holidays.toml"
    config.write_text(
        'metadata_patterns = ["common/calendar/holiday/report-*.csv"]\n'
        '[sources.holidays]\nname = "공휴일"\nkind = "원본"\n'
        'description = "공휴일 원본"\npattern = "common/calendar/holiday/{year}.json"\n',
        encoding="utf8",
    )
    drive = tmp_path / "drive"
    sample = drive / "common/calendar/holiday/2025.json"
    sample.parent.mkdir(parents=True)
    sample.write_text("{}", encoding="utf8")
    path = seed(drive, region, config)
    data = json.loads(path.read_bytes())
    assert data["sources"]["holidays"]["patterns"] == ["raw/calendar/holiday/{year}.json"]
    assert data["metadata_patterns"] == ["raw/calendar/holiday/report-*.csv"]
    entries = list_datasets(drive, tmp_path / "out", region=region)
    assert any(sample in entry.files for entry in entries)
    # 이미 지역 전환 중에 기록한 새 경로도 읽는다.
    data["sources"]["holidays"]["patterns"] = ["common/calendar/holiday/{year}.json"]
    path.write_text(json.dumps(data), encoding="utf8")
    assert read_catalog(drive, region).sources["holidays"].pattern.startswith("common/")


def test_seoul_v1_catalog_preserves_srtm_allowlist(tmp_path):
    config = tmp_path / "regional.toml"
    config.write_text(
        CONFIG.read_text("utf8").replace(
            "processed/bike/seoul/station_elevation/", "regions/seoul/processed/bike/station_elevation/"
        ).replace("raw/terrain/srtm/", "regions/seoul/raw/terrain/srtm/"),
        encoding="utf8",
    )
    path = seed(tmp_path, "seoul", config)
    sources = json.loads(path.read_bytes())["sources"]
    assert sources["station_srtm"]["patterns"] == [
        "processed/bike/seoul/station_elevation/srtm/station_elevation.parquet"
    ]
    assert all(p.startswith("raw/terrain/srtm/") for p in sources["seoul_srtm_raw"]["patterns"])
    assert restricted_file(Path("regions/seoul/processed/bike/station_elevation/private.parquet"))
