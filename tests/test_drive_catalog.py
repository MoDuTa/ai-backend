import json
from pathlib import Path

import pytest

from ai_backend.features.dataset_catalog import list_datasets
from ai_backend.features.drive_catalog import catalog_path, read_catalog, seed

CONFIG = Path(__file__).parents[1] / "src/ai_backend/config/datasets.toml"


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
