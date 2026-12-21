import pytest

from ai_backend.features.dataset_catalog import list_datasets
from ai_backend.features.drive_catalog import read_definitions


def test_definitions_reused_only_for_selected_region(tmp_path, monkeypatch):
    import ai_backend.features.dataset_catalog as datasets

    definitions = read_definitions(tmp_path, "seoul")
    monkeypatch.setattr(datasets, "load_custom_features", lambda *a, **kw: pytest.fail())
    options = {"catalog": definitions.catalog, "recipes": definitions.recipes}
    assert list_datasets(tmp_path, tmp_path / "out", **options)
    with pytest.raises(ValueError, match="지역"):
        list_datasets(tmp_path, tmp_path / "out", region="daejeon", **options)


def test_one_walk_for_registered_discovered_and_common(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from ai_backend.features.catalog_index import FileIndex

    def write(key):
        path = tmp_path / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    station = write("raw/bike/seoul/station/2024.csv")
    extra = write("raw/bike/seoul/station/extras/nested.csv")
    holiday = write("common/calendar/holiday/2024.json")
    write("regions/seoul/archive/old.csv")
    write("regions/seoul/config/secret.json")
    write("regions/seoul/processed/private/dem.csv")
    national = write("raw/bike/nationwide/station/2024-01-01/daejeon/page_1.json.gz")
    calls = []
    scan = os.scandir

    def count(folder):
        calls.append(Path(folder))
        return scan(folder)

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", count)
        entries = list_datasets(tmp_path, tmp_path / "out")
    assert calls.count(station.parent) == 1
    assert {p for entry in entries for p in entry.files} == {station, extra, holiday}
    assert next(e.files for e in entries if e.selection_key == "source:station_source") == (station,)
    assert next(e.files for e in entries if not e.registered) == (extra,)
    assert set(FileIndex.scan(tmp_path, "daejeon").files.values()) == {national, holiday}
    seoul = FileIndex.scan(tmp_path, "seoul")
    assert set(seoul.match(Path("raw/**/*.csv"))) == {station, extra}


def test_period_cache_invalidates_only_replaced_files(tmp_path, monkeypatch):
    from pathlib import Path

    from ai_backend.features import dataset_catalog as ds

    paths = (tmp_path / "one.csv", tmp_path / "two.csv")
    for path in paths:
        path.write_text("date\n2024-01-01\n", encoding="utf-8")
    opened = []
    original = Path.open

    def track(self, *args, **kwargs):
        opened.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ds, "monotonic", lambda: 1)
    monkeypatch.setattr(Path, "open", track)
    def periods():
        snapshots = [ds.CheckedFile.capture(p, p.resolve()) for p in paths]
        return ds._column_periods(snapshots, "csv-dates:date")

    first = periods()
    assert periods() == first
    assert opened == list(paths)
    paths[1].write_text("date\n2025-01-01\n2025-02-01\n", encoding="utf-8")
    opened.clear()
    assert str(periods()[1][1]) == "2025-02-01"
    assert opened == [paths[1]]
    monkeypatch.setattr(ds, "monotonic", lambda: 302)
    periods()
    assert opened[1:] == list(paths)


def test_period_read_failure_is_retried_and_hours_keep_gaps(tmp_path, monkeypatch):
    from pathlib import Path

    from ai_backend.features.dataset_catalog import _inventory_period
    from ai_backend.storage.filesystem import CheckedFile

    path = tmp_path / "hours.csv"
    path.write_text("observed_at_kst\n2025-01-01 00:00\n2025-01-01 02:00\n", encoding="utf-8")
    snapshots = {path: CheckedFile.capture(path, path.resolve())}
    with monkeypatch.context() as m:
        def unavailable(*args, **kwargs):
            raise OSError("offline")

        m.setattr(Path, "open", unavailable)
        with pytest.raises(OSError):
            _inventory_period((path,), "observed-hours", snapshots)
    assert "00:00 / 2025-01-01 02:00" in _inventory_period((path,), "observed-hours", snapshots)


def test_period_rejects_other_handle_before_parsing_and_retries(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from ai_backend.features import dataset_catalog as ds

    root = tmp_path / "drive"
    sample = root / "raw/weather/asos/sea_level_pressure/2025/OBS_ASOS_TIM_1.csv"
    sample.parent.mkdir(parents=True)
    sample.write_text("일시\n2025-01-01\n", encoding="cp949")
    other = tmp_path / "other.csv"
    other.write_text("일시\n2026-01-01\n", encoding="cp949")
    # 경로 조회 결과와 크기·수정 시각이 같아도 다른 파일 핸들이면 거부한다.
    os.utime(other, ns=(sample.stat().st_atime_ns, sample.stat().st_mtime_ns))
    original_open = Path.open
    original_read = ds._read_spans
    parsed = []

    def redirected(path, *args, **kwargs):
        return original_open(other if path == sample else path, *args, **kwargs)

    def track(stream, *args):
        parsed.append(stream.name)
        return original_read(stream, *args)

    def read():
        lookup = ds.CatalogLookup()
        entries = list_datasets(root, tmp_path / "out", lookup=lookup)
        return lookup.reused, next(e.period for e in entries if sample in e.files)

    monkeypatch.setattr(ds, "_read_spans", track)
    with monkeypatch.context() as m:
        m.setattr(Path, "open", redirected)
        assert read() == (False, "기간 확인 불가")
        assert parsed == []
    assert read() == (False, "2025-01-01 ~ 2025-01-01")
    assert read() == (True, "2025-01-01 ~ 2025-01-01")
    assert parsed == [str(sample)]


@pytest.mark.parametrize("coverage", ["observed-hours", "parquet-dates:observed_at_kst"])
def test_parquet_period_uses_one_verified_handle(tmp_path, monkeypatch, coverage):
    from datetime import datetime
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.features import dataset_catalog as ds

    path = tmp_path / "hours.parquet"
    hour = datetime(2025, 1, 1, 7)
    pq.write_table(pa.table({"observed_at_kst": [hour]}), path)
    snapshot = ds.CheckedFile.capture(path, path.resolve())
    original = Path.open
    opened = []

    def track(file, *args, **kwargs):
        stream = original(file, *args, **kwargs)
        opened.append(stream)
        return stream

    monkeypatch.setattr(Path, "open", track)
    expected = hour if coverage == "observed-hours" else hour.date()
    assert ds._file_spans(snapshot, coverage) == ((expected, expected),)
    assert len(opened) == 1 and opened[0].closed


def test_ui_cache_isolated_expiring_and_manual_refresh(tmp_path, monkeypatch):
    from ai_backend.features import dataset_catalog as ds
    from ai_backend.training.prediction_horizons import PredictionHorizon

    now = 0
    monkeypatch.setattr(ds, "monotonic", lambda: now)
    drive = tmp_path / "drive"
    drive.mkdir()
    out = tmp_path / "out"

    def scan(root=drive, region="seoul", minutes=120, refresh=False):
        lookup = ds.CatalogLookup(refresh=refresh)
        entries = list_datasets(
            root, out, region=region, horizon=PredictionHorizon(minutes), lookup=lookup
        )
        return lookup.reused, {p for e in entries for p in e.files}

    assert scan() == (False, set())
    sample = drive / "raw/bike/seoul/station/test.csv"
    sample.parent.mkdir(parents=True)
    sample.touch()
    assert scan() == (True, set())
    assert scan(refresh=True) == (False, {sample})
    assert scan(region="daejeon") == (False, set())
    assert scan(root=tmp_path) == (False, set())
    assert scan(minutes=60) == (False, {sample})
    assert scan() == (False, {sample})
    sample.unlink()
    now += 60
    assert scan() == (False, set())
    config = drive / "regions/seoul/config/catalog.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"version":1,"region":"seoul","sources":{},"groups":{}}')
    assert scan() == (False, set())
    assert scan() == (True, set())
    with monkeypatch.context() as m:
        def offline(*args):
            raise OSError("offline")

        m.setattr(ds, "_source_entries", offline)
        with pytest.raises(OSError):
            scan(refresh=True)
    assert scan() == (False, set())


def test_shared_month_is_never_cached_with_raw_files(tmp_path):
    from ai_backend.features.dataset_catalog import CatalogLookup

    out = tmp_path / "local"
    list_datasets(tmp_path, out, lookup=CatalogLookup())
    folder = tmp_path / "training_sets/features-base/2025-01"
    folder.mkdir(parents=True)
    for file in ("features.parquet", "targets.parquet"):
        (folder / file).touch()
    (folder / "manifest.json").write_text('{"month":"2025-01"}')
    lookup = CatalogLookup()
    entries = list_datasets(tmp_path, out, lookup=lookup)
    assert lookup.reused
    assert len([entry for entry in entries if entry.kind == "학습"]) == 2
    (folder / "targets.parquet").unlink()
    assert all(e.kind != "학습" for e in list_datasets(tmp_path, out, lookup=CatalogLookup()))


def test_concurrent_pages_scan_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ai_backend.features import dataset_catalog as ds

    start = Barrier(4)
    catalog = ds.read_catalog(tmp_path, "seoul")
    scans = []
    original = ds._source_entries

    def counted(*args):
        scans.append(args[0])
        return original(*args)

    def read(_):
        lookup = ds.CatalogLookup()
        start.wait(timeout=10)
        lookup.sources(tmp_path, catalog, ds.DEFAULT_HORIZON)
        return lookup.reused

    monkeypatch.setattr(ds, "_source_entries", counted)
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert sum(executor.map(read, range(4))) == 3
    assert scans == [tmp_path]


def test_dashboard_reopen_and_manual_refresh(tmp_path):
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui.data_workspace import dataset_workspace

    drive = tmp_path / "drive"
    sample = drive / "raw/added/2024.csv"
    sample.parent.mkdir(parents=True)

    def page():
        region = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(drive, tmp_path / "sets", region, lambda _: None, lambda *_: None)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("목록 갱신", retries=50)
            sample.touch()
            await user.open("/")
            await user.should_see("최근 1분 이내 목록 재사용", retries=50)
            await user.should_not_see("raw/added")
            user.find(kind=ui.button, content="목록 새로고침").click()
            await user.should_see("raw/added", retries=50)
            sample.unlink()
            user.find(kind=ui.button, content="목록 새로고침").click()
            await user.should_not_see("raw/added", retries=50)

    asyncio.run(check())


def test_daejeon_long_targets_reuse_single_scan(tmp_path, monkeypatch):
    from ai_backend.features.catalog_index import FileIndex
    from ai_backend.features.dataset_catalog import CatalogLookup
    from ai_backend.training.prediction_horizons import PredictionHorizon

    targets = tmp_path / "regions/daejeon/processed/bike/targets"
    current = targets / "model_c_recorded_v1_120m-v2/2025-12/targets.parquet"
    legacy = targets / "model_c_recorded_v1/2025-12/targets.parquet"
    for path in (current, legacy):
        path.parent.mkdir(parents=True)
        path.touch()
    scans = []
    scan = FileIndex.scan

    def count(root, region):
        scans.append(region)
        return scan(root, region)

    monkeypatch.setattr(FileIndex, "scan", staticmethod(count))
    for minutes, expected in ((60, legacy), (120, current), (120, current)):
        entries = list_datasets(
            tmp_path, tmp_path / "out", region="daejeon",
            horizon=PredictionHorizon(minutes), lookup=CatalogLookup(),
        )
        selected = next(e for e in entries if e.selection_key == "source:targets")
        assert selected.files == (expected,)
    assert scans == ["daejeon", "daejeon"]


@pytest.mark.parametrize("folder", [
    "processed/bike/seoul/rental_10min",
    "raw/bike/nationwide/station",
])
def test_partial_scan_keeps_other_files_and_retries(tmp_path, monkeypatch, folder):
    import os
    from pathlib import Path

    from ai_backend.features.dataset_catalog import CatalogLookup

    blocked = tmp_path / folder
    name = "2024-01-01/seoul/file.json" if folder.endswith("station") else "2024-01.parquet"
    target = blocked / name
    other = tmp_path / "raw/bike/seoul/station/other.csv"
    for file in (target, other):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    scan = os.scandir

    def offline(path):
        if Path(path) == blocked:
            raise PermissionError("offline")
        return scan(path)

    def read(lookup):
        entries = list_datasets(tmp_path, tmp_path / "out", lookup=lookup)
        return {path for entry in entries for path in entry.files}

    lookup = CatalogLookup()
    with monkeypatch.context() as m:
        m.setattr(os, "scandir", offline)
        assert read(lookup) == {other}
        assert lookup.unreadable_dirs == {blocked}
    assert read(lookup) == {target, other}
    assert not lookup.reused and not lookup.unreadable_dirs
    assert read(lookup) == {target, other} and lookup.reused


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_registered_nationwide_station_snapshot_reuses_scan(tmp_path, monkeypatch, region):
    import json
    import os
    from pathlib import Path

    from ai_backend.features.dataset_catalog import CatalogLookup
    from ai_backend.features.drive_catalog import catalog_path

    station = tmp_path / "raw/bike/nationwide/station"
    month = station / "2025-04" / region
    daily = station / "2025-04-01" / region / "stations.csv"
    other = station / "2025-04" / ("daejeon" if region == "seoul" else "seoul")
    sample = month / "stations.csv"
    extra = month / "unlisted.csv"
    for file in (sample, extra, daily, other / sample.name, month / "dem.csv"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()

    def read(lookup):
        return list_datasets(tmp_path, tmp_path / "out", region=region, lookup=lookup)

    scan, visited = os.scandir, []

    def count(path):
        visited.append(Path(path))
        return scan(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", count)
        assert not any(sample in entry.files for entry in read(CatalogLookup()))
        assert month not in visited

    config = catalog_path(tmp_path, region)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({
        "region": region, "version": 1, "groups": {},
        "sources": {"station_history": {
            "name": "전국 대여소 이력", "kind": "원본", "description": "월별 기준판",
            "patterns": [
                f"raw/bike/nationwide/station/{{month}}/{region}/stations.csv",
                f"raw/bike/nationwide/station/2025-04/{region}/*.json",
            ],
        }},
    }), encoding="utf8")

    def check(lookup):
        entries = read(lookup)
        files = next(e.files for e in entries if e.selection_key == "source:station_history")
        assert set(files) == {sample, daily}
        assert not any(extra in e.files or sample in e.files for e in entries if not e.registered)

    visited.clear()
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", count)
        check(CatalogLookup())
        cached = CatalogLookup()
        check(cached)
        assert cached.reused
        assert visited.count(station) == visited.count(month) == visited.count(daily.parent) == 1
        assert other not in visited
        check(CatalogLookup(refresh=True))
        assert visited.count(month) == 2


def test_registered_nationwide_station_rechecks_boundaries(tmp_path, monkeypatch):
    from pathlib import Path

    from ai_backend.features.catalog_index import FileIndex

    base = Path("raw/bike/nationwide/station")
    folder = tmp_path / base / "2025-04/seoul"
    folder.mkdir(parents=True)
    sample = folder / "stations.csv"
    sample.touch()
    (folder / "dem.csv").touch()
    (folder / "directory.csv").mkdir()
    pattern = base / "*/seoul/*.csv"
    resolve = Path.resolve

    def outside(path, *args, **kwargs):
        if path == folder:
            return tmp_path.parent / "outside"
        return resolve(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", outside)
        index = FileIndex.scan(tmp_path, "seoul")
        assert not list(index.registered_files(tmp_path, "seoul", pattern))
        assert folder in index.unreadable_dirs
    index = FileIndex.scan(tmp_path, "seoul")
    assert list(index.registered_files(tmp_path, "seoul", pattern)) == [sample]
    assert sample not in index.discovered


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_archive_is_only_visible_through_explicit_references(tmp_path, region):
    import json

    from ai_backend.features.custom_features import CustomFeature
    from ai_backend.features.drive_catalog import catalog_path

    relative = f"regions/{region}/archive/events.csv"
    config = catalog_path(tmp_path, region)
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({
        "region": region, "version": 1, "groups": {},
        "sources": {"old_events": {
            "name": "이전 행사", "kind": "원본", "description": "행사 수",
            "patterns": [relative],
        }},
    }), encoding="utf8")

    def read():
        return list_datasets(tmp_path, tmp_path / "out", region=region)

    assert not next(e.files for e in read() if e.name == "이전 행사")
    target = tmp_path / relative
    target.parent.mkdir()
    target.touch()
    target.with_name("unregistered.csv").touch()
    entries = read()
    assert next(e.files for e in entries if e.name == "이전 행사") == (target,)
    assert [p for e in entries for p in e.files] == [target]
    recipe = CustomFeature("이전 행사", (relative,), "common", (), "observed_at", ("n",), 60, region)
    assert recipe.source_paths(tmp_path) == (target,)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_form_rechecks_cached_paths_before_schema_read(tmp_path, monkeypatch, region):
    from pathlib import Path

    from ai_backend.features.dataset_catalog import CatalogLookup
    from ai_backend.ui import custom_feature_form as form

    root = tmp_path / "drive"
    sample = root / "regions" / region / "raw/extra/events.csv"
    sample.parent.mkdir(parents=True)
    sample.write_text("time,count\n2024-01-01,2\n", encoding="utf8")
    lookup = CatalogLookup()

    def files():
        entries = list_datasets(root, tmp_path / "out", region=region, lookup=lookup)
        return next(e.files for e in entries if sample in e.files)

    assert form._checked_columns(root, region, files()) == ("time", "count")
    cached = files()
    assert lookup.reused
    monkeypatch.setattr(form, "shared_columns", lambda *_: pytest.fail("unchecked schema"))
    other = "daejeon" if region == "seoul" else "seoul"
    with pytest.raises(ValueError):
        form._checked_columns(root, other, cached)

    resolve = Path.resolve

    def redirected(path, *args, **kwargs):
        if path == sample:
            return tmp_path / "outside.csv"
        return resolve(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "resolve", redirected)
        with pytest.raises(ValueError, match="연결 경로"):
            form._checked_columns(root, region, cached)
    sample.unlink()
    with pytest.raises(ValueError):
        form._checked_columns(root, region, cached)


def test_lookup_obeys_period_window_and_retries_read_error(tmp_path, monkeypatch):
    from ai_backend.features import dataset_catalog as ds

    sample = tmp_path / "raw/weather/asos/sea_level_pressure/2025/OBS_ASOS_TIM_1.csv"
    sample.parent.mkdir(parents=True)
    sample.write_text("일시\n2025-01-01\n", encoding="cp949")
    clock = 1
    attempts = 0
    original = ds._column_periods

    def flaky(files, coverage):
        nonlocal attempts
        if any(snapshot.path == sample for snapshot in files):
            attempts += 1
            if attempts == 1:
                raise OSError("offline")
        return original(files, coverage)

    monkeypatch.setattr(ds, "_column_periods", flaky)
    monkeypatch.setattr(ds, "monotonic", lambda: clock)

    def read(refresh=False):
        lookup = ds.CatalogLookup(refresh=refresh)
        entries = list_datasets(tmp_path, tmp_path / "out", lookup=lookup)
        return lookup.reused, next(entry.period for entry in entries if sample in entry.files)

    assert read() == (False, "기간 확인 불가")
    expected = "2025-01-01 ~ 2025-01-01"
    assert read() == (False, expected)
    assert read() == (True, expected)
    clock = 299
    assert read(refresh=True) == (False, expected)
    assert read() == (True, expected)
    clock = 300
    assert read() == (False, expected)
    assert attempts == 4


@pytest.mark.parametrize("failed", ["release", "rentals"])
def test_daejeon_120m_rechecks_incomplete_manifest_without_manual_refresh(
    tmp_path, monkeypatch, failed
):
    import json
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.features.daejeon_monthly import source_path
    from ai_backend.features.dataset_catalog import CatalogLookup
    from ai_backend.training.prediction_horizons import PredictionHorizon

    month = "2025-04"
    identity = source_path(tmp_path, "station_identity", "")
    target = source_path(tmp_path, "id_targets", month)
    rental = source_path(tmp_path, "rentals", month)
    bike = identity.parent.parent
    prebuilt = bike / "targets/model_c_recorded_v1_120m-v2/2025-03/targets.parquet"
    for path in (identity, target, rental, prebuilt):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    # 기준판의 기간 읽기까지 성공해야 명세 복구 후 목록을 재사용할 수 있다.
    pq.write_table(pa.table({"snapshot_month": [month]}), identity)
    target.with_name("manifest.json").touch()
    release = bike / "station_rekey_v1/manifest.json"
    release.write_text(json.dumps({
        "region": "daejeon",
        "outputs": {target.relative_to(release.parent).as_posix(): {}},
    }), encoding="utf8")
    receipt = rental.with_name("manifest.json")
    receipt.write_text(json.dumps({
        "region": "daejeon", "range": ["2025-01", month],
    }), encoding="utf8")
    unavailable = release if failed == "release" else receipt
    open_file = Path.open

    def offline(path, *args, **kwargs):
        if path == unavailable:
            raise PermissionError("offline")
        return open_file(path, *args, **kwargs)

    def months():
        lookup = CatalogLookup()
        entries = list_datasets(
            tmp_path, tmp_path / "out", region="daejeon",
            horizon=PredictionHorizon(120), lookup=lookup,
        )
        return lookup.reused, {
            file for entry in entries
            if entry.selection_key in {"source:targets", "source:targets_120m"}
            for file in entry.files
        }

    with monkeypatch.context() as m:
        m.setattr(Path, "open", offline)
        assert months() == (False, {prebuilt})
    assert months() == (False, {prebuilt, target})
    assert months() == (True, {prebuilt, target})


@pytest.mark.parametrize("change", ["folder", "file"])
def test_catalog_rechecks_pending_folders_and_registered_files(tmp_path, monkeypatch, change):
    import os
    from pathlib import Path

    from ai_backend.features.dataset_catalog import CatalogLookup

    root = tmp_path / "drive"
    sample = root / "raw/weather/asos/sea_level_pressure/2025/OBS_ASOS_TIM_1.csv"
    sample.parent.mkdir(parents=True)
    sample.write_text("일시\n2025-01-01\n", encoding="cp949")
    other = root / "raw/other.csv"
    other.touch()
    resolve, scan, open_file = Path.resolve, os.scandir, Path.open
    changed = sample.parent if change == "folder" else sample

    def redirected(path, *args, **kwargs):
        if path == changed:
            return tmp_path / "elsewhere"
        return resolve(path, *args, **kwargs)

    def checked_scan(folder):
        assert Path(folder) != changed
        return scan(folder)

    def checked_open(path, *args, **kwargs):
        assert path != sample
        return open_file(path, *args, **kwargs)

    def read():
        lookup = CatalogLookup()
        entries = list_datasets(root, tmp_path / "out", lookup=lookup)
        return lookup.reused, {file for entry in entries for file in entry.files}

    with monkeypatch.context() as m:
        m.setattr(Path, "resolve", redirected)
        m.setattr(os, "scandir", checked_scan)
        m.setattr(Path, "open", checked_open)
        assert read() == (False, {other})
    assert read() == (False, {sample, other})
    assert read() == (True, {sample, other})


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_excluded_subtrees_are_not_scanned_but_public_srtm_is_kept(tmp_path, monkeypatch, region):
    import os
    from pathlib import Path

    from ai_backend.features.catalog_index import FileIndex
    from ai_backend.features.sharing_policy import SRTM_TABLES

    area = tmp_path / "regions" / region
    blocked = {area / "raw" / f"tile.{ext}" for ext in ("img", "dem", "DT0", "dt1", "dt2")}
    for folder in blocked:
        folder.mkdir(parents=True)
        (folder / "points.csv").touch()

    public = {tmp_path / key for key in SRTM_TABLES if region in Path(key).parts}
    assert public
    expected = set(public)
    for table in public:
        table.parent.mkdir(parents=True)
        table.touch()
        receipt = table.with_name("manifest.json")
        receipt.touch()
        expected.add(receipt)
        table.with_name("other.csv").touch()
        table.parent.parent.joinpath("private.csv").touch()

    scan = os.scandir

    def checked_scan(folder):
        assert Path(folder) not in blocked
        return scan(folder)

    monkeypatch.setattr(os, "scandir", checked_scan)
    index = FileIndex.scan(tmp_path, region)
    assert set(index.files.values()) == expected
    assert set(index.discovered) == public
    assert not index.unreadable_dirs


@pytest.mark.parametrize("damaged", ["{", "[]", '{"sources":null}', '{"sources":{"2025-04":{}}}'])
def test_trip_period_recovers_after_invalid_manifest(tmp_path, damaged):
    import json

    from ai_backend.features.dataset_catalog import CatalogLookup
    from ai_backend.training.prediction_horizons import PredictionHorizon

    area = tmp_path / "regions/daejeon"
    archive = area / "raw/bike/rental_history/타슈.zip"
    archive.parent.mkdir(parents=True)
    archive.touch()
    manifest = area / "processed/bike/rental_10min/manifest.json"
    manifest.parent.mkdir(parents=True)

    def read(refresh=False):
        lookup = CatalogLookup(refresh=refresh)
        entries = list_datasets(
            tmp_path, tmp_path / "out", region="daejeon",
            horizon=PredictionHorizon(60), lookup=lookup,
        )
        return lookup.reused, next(entry.period for entry in entries if archive in entry.files)

    manifest.write_text(damaged, encoding="utf8")
    assert read() == (False, "기간 확인 불가")
    manifest.write_text(json.dumps({
        "sources": {"2025-04": {"archive": archive.name}},
    }), encoding="utf8")
    assert read() == (False, "2025-04-01 ~ 2025-04-30")
    assert read() == (True, "2025-04-01 ~ 2025-04-30")

    manifest.write_text("{}", encoding="utf8")
    assert read(refresh=True) == (False, "기간 확인 불가")
    assert read() == (True, "기간 확인 불가")


def test_inaccessible_base_is_not_cached_when_is_dir_suppresses_errors(tmp_path, monkeypatch):
    from pathlib import Path

    from ai_backend.features.dataset_catalog import CatalogLookup

    base = tmp_path / "raw/bike/nationwide/daily_usage/seoul"
    base.mkdir(parents=True)
    sample = base / "2025.csv"
    sample.touch()
    other = tmp_path / "raw/other.csv"
    other.touch()
    original_stat, original_is_dir = Path.stat, Path.is_dir

    def denied(path, *args, **kwargs):
        if path == base:
            raise PermissionError("offline")
        return original_stat(path, *args, **kwargs)

    def silent(path, *args, **kwargs):
        if path == base:
            return False
        return original_is_dir(path, *args, **kwargs)

    def read():
        lookup = CatalogLookup()
        entries = list_datasets(tmp_path, tmp_path / "out", lookup=lookup)
        return lookup.reused, lookup.unreadable_dirs, {p for entry in entries for p in entry.files}

    with monkeypatch.context() as m:
        m.setattr(Path, "is_dir", silent)
        m.setattr(Path, "stat", denied)
        assert read() == (False, {base}, {other})
    assert read() == (False, set(), {sample, other})
    assert read() == (True, set(), {sample, other})


@pytest.mark.parametrize("change", ["location", "identity", "partial", "other_entries"])
def test_discard_unstable_folder_before_indexing(tmp_path, monkeypatch, change):
    import os
    from contextlib import contextmanager
    from pathlib import Path

    from ai_backend.features.dataset_catalog import CatalogLookup

    root = tmp_path / "drive"
    folder = root / "raw/bike/seoul/station"
    registered = folder / "2024.csv"
    nested = folder / "extras/nested.csv"
    other = root / "raw/other.csv"
    alternate = tmp_path / "alternate"
    for path in (registered, nested, other, alternate / "unknown.csv"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    scan, resolve, lstat = os.scandir, Path.resolve, Path.lstat
    finished = False
    visited = []

    @contextmanager
    def changing_scan(path):
        nonlocal finished
        visited.append(Path(path))
        different = path == folder and change == "other_entries"
        with scan(alternate if different else path) as entries:
            yield entries
        if path == folder:
            finished = True
            if change == "partial":
                raise OSError("동기화 중 목록 조회 실패")

    def actual_path(path, *args, **kwargs):
        if finished and path == folder and change == "location":
            return alternate
        return resolve(path, *args, **kwargs)

    def identity(path):
        if finished and path == folder and change == "identity":
            return lstat(alternate)
        return lstat(path)

    lookup = CatalogLookup()

    def read():
        entries = list_datasets(root, tmp_path / "out", lookup=lookup)
        return {p for entry in entries for p in entry.files}

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", changing_scan)
        m.setattr(Path, "resolve", actual_path)
        m.setattr(Path, "lstat", identity)
        assert read() == {other}
        assert nested.parent not in visited
        assert lookup.unreadable_dirs == {folder}
    assert read() == {registered, nested, other} and not lookup.reused
    assert read() == {registered, nested, other} and lookup.reused


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_recheck_unregistered_before_grouping_and_retry(tmp_path, monkeypatch, region):
    from pathlib import Path

    from ai_backend.features import dataset_catalog
    from ai_backend.features.dataset_catalog import CatalogLookup

    root = tmp_path / "drive"
    folder = root / "regions" / region / "raw/extras"
    folder.mkdir(parents=True)
    changed, other = folder / "changed.csv", folder / "other.csv"
    changed.touch()
    other.touch()
    group, resolve = dataset_catalog.discovered_entries, Path.resolve

    def redirected(path, *args, **kwargs):
        if path == changed:
            return tmp_path / "elsewhere.csv"
        return resolve(path, *args, **kwargs)

    def regroup(*args, **kwargs):
        with monkeypatch.context() as m:
            m.setattr(Path, "resolve", redirected)
            return group(*args, **kwargs)

    lookup = CatalogLookup()

    def read():
        entries = list_datasets(root, tmp_path / "out", region=region, lookup=lookup)
        return {p for entry in entries if not entry.registered for p in entry.files}

    with monkeypatch.context() as m:
        m.setattr(dataset_catalog, "discovered_entries", regroup)
        assert read() == {other}
    assert read() == {changed, other} and not lookup.reused
    assert read() == {changed, other} and lookup.reused
