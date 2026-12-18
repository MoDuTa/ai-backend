"""타슈 전용. 과거 이용량을 당시 모델 ID로 묶고 적용 직전 기준판의 번호로 내보낸다."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing import daejeon_dc as dc
from ai_backend.preprocessing import daejeon_dc_mapping as dm
from ai_backend.preprocessing import daejeon_demand_hourly as hourly
from ai_backend.preprocessing import daejeon_od as od
from ai_backend.preprocessing import daejeon_recent_usage as recent
from ai_backend.preprocessing import daejeon_rental_profile as rp
from ai_backend.preprocessing import daejeon_rental_status as status
from ai_backend.preprocessing import daejeon_targets as targets
from ai_backend.preprocessing import tashu_10min as tashu


def read(path):
    return json.loads(path.read_text("utf8"))


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), "utf8"
    )


def _identity_table(path, expected_hash):
    meta = read(path.with_name("manifest.json"))
    # 작은 월별 ID 표는 한 번만 읽어 해시를 계산한 바이트로 매핑을 만든다.
    snapshot = path.read_bytes()
    digest = sha256(snapshot).hexdigest()
    if digest != meta["outputs"][path.name]["sha256"] or (
        expected_hash is not None and digest != expected_hash
    ):
        raise ValueError("내부 ID 표의 판본 불일치")
    table = pd.read_parquet(BytesIO(snapshot))
    return table


def identities(path, *, expected_hash=None):
    table = _identity_table(path, expected_hash)
    for key in ["station_no", "model_station_id"]:
        if table[key].isna().any() or table.duplicated(["snapshot_month", key]).any():
            raise ValueError("월별 대여소 식별자가 누락 또는 중복되었습니다.")
    return {
        pd.Period(m, freq="M"): block.set_index("station_no").model_station_id
        for m, block in table.groupby("snapshot_month")
    }


def remap_history(db, ids, prior, months, trips, work):
    """현재 기준판까지의 이력만 사용한다. 사라진 ID도 도시 총량에서 빠지지 않도록 보존한다."""
    work.mkdir(parents=True, exist_ok=True)
    target = aliases_at(ids, prior)
    paths = []
    for month in months:
        if month > prior:
            raise ValueError("기준판 이후 거래 참조")
        aliases = ids[month].map(target)
        # 현재 기준판에 없는 이전 장소는 현재 장소와 절대 겹치지 않는 임시 키로 격리한다.
        aliases = aliases.fillna("old_" + ids[month])
        names = aliases.rename("alias").reset_index()
        db.register("aliases", names)
        path = work / f"{month}.parquet"
        db.sql(
            """SELECT coalesce(alias,error('unmapped station')) AS station_no,
                  bucket_start_kst,rental_count,return_count
                  FROM read_parquet(?) LEFT JOIN aliases USING(station_no)""",
            params=[str(trips / path.name)],
        ).write_parquet(str(path), compression="zstd")
        paths.append(str(path))
    return paths


def rebuild_hourly(db, ids, trips, work, tm, roots, hm, month):
    """V4의 이전 84일 판정부터 같은 장소의 실적만 보도록 다시 계산한다."""
    begin = status.history_start(month).to_period("M")
    paths = remap_history(
        db, ids, month, pd.period_range(begin, month), trips, work / "history"
    )
    path = work / f"{month}.parquet"
    stat = work / "status.parquet"
    summary, entry = status.build_dc_month(
        db, paths, month, min(ids), tm["citywide_no_rentals_12h_kst_half_open"], stat
    )
    counts = summary.groupby("version").complete_hours.sum()
    expected = {v: int(counts[v]) for v in hourly.VERSIONS}
    meta = hourly.build_month(db, stat, path, month, entry, expected)
    meta["trip_checksums"] = {
        Path(p).stem: tm["outputs"][Path(p).stem]["sha256"] for p in paths
    }
    roots[month] = work
    hm["outputs"][path.name] = meta
    print("시간별 V4", month, expected, flush=True)


def rebuild_dc(identity, trips, hourly_roots, work, out, start, end, *, expected_hash):
    ids = identities(identity, expected_hash=expected_hash)
    periods = pd.period_range(start, end, freq="M")
    required = pd.period_range(dc.history(periods[0])[0], periods[-1] - 1)
    roots, hm, tm = dm.sources(hourly_roots, trips, required)
    work.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(
        config={
            "threads": 3,
            "memory_limit": "1400MB",
            "temp_directory": str(work / "tmp"),
        }
    ) as db:
        for month in required:
            begin = status.history_start(month).to_period("M")
            # 과거와 번호 또는 위치가 달라진 대여소가 있을 때만 판정표를 재생성한다.
            now = ids[month]
            active = set(now.values)
            if any(
                now.get(s) != k and (s in now.index or k in active)
                for m in pd.period_range(begin, month - 1)
                for s, k in ids[m].items()
            ):
                rebuild_hourly(db, ids, trips, work, tm, roots, hm, month)
    cache = {}
    with threadpool_limits(limits=4, user_api="blas"):
        for month in periods:
            history = dc.history(month)
            for m in history:
                if m in cache:
                    continue
                raw = dc.population(trips, tm, m)[0].station_no.to_numpy()
                blocks = dc.hourly_inputs(roots[m], hm, [m], raw)
                cache[m] = pd.Index(ids[m].loc[raw]), blocks
            stations = dc.population(trips, tm, month - 1)[0].station_no.to_numpy()
            # 행 정렬은 모델 ID로 일치시킨 뒤 동률 순위와 출력은 전월 번호를 사용한다.
            keys = ids[month - 1].loc[stations].to_numpy()
            inputs = dc.rolling_inputs(cache, history, keys, roots, hm, trips, tm)
            pairs, _summary = dm.mapping(month, stations, inputs)
            del inputs
            dm.validate(pairs, stations)
            dest = out / "mappings/dc" / str(month)
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / "neighbors.parquet"
            pairs.to_parquet(path, index=False, compression="zstd")
            meta = {
                "region": "daejeon",
                "apply_month": str(month),
                "case": dm.CASE,
                "version": "V4",
                "default_basis": dm.BASIS,
                "default_min_hours": dm.MIN_HOURS,
                "min_correlation": dc.MIN_CORR,
                "top_k": dc.TOP_K,
                "history_end": str(month - 1),
                "history_start": str(history[0]),
                "cutoff_exclusive_kst": month.start_time.isoformat(),
                "links": len(pairs),
                "station_count": len(keys),
                "trip_sha256": tm["outputs"][str(month - 1)]["sha256"],
                "trip_checksums": dc.validate_history(hm, tm, history),
                "hourly_sha256": {
                    str(h): hm["outputs"][f"{h}.parquet"]["sha256"] for h in history
                },
                "outputs": {path.name: checksum(path)},
                "identity_sha256": expected_hash,
            }
            save(dest / "manifest.json", meta)
            print("DC", month, len(pairs), flush=True)


def stage_events(db, raw, tm, months, events):
    events.mkdir(parents=True, exist_ok=True)
    for filename, digest in tm["archive_sha256"].items():
        if checksum(raw / filename) != digest:
            raise ValueError("타슈 원본 ZIP 판본 불일치")
    for m in months:
        r = tm["sources"][str(m)]
        rows, internal, *_ = tashu.load_trips(
            db, raw / r["archive"], r["member"], str(m)
        )
        db.fetchall()
        if (rows, internal) != (r["rows"], r["internal_trips"]):
            raise ValueError("내부 대여소 제외 기준 또는 원본 건수 불일치")
        # 같은 원본 번호라도 월 경계에서 실제 장소가 달라질 수 있어 대조 후 자기 이동을 뺀다.
        db.sql("""select origin,dest,t1,t2 from trips where not internal and isfinite(t2)
                  and t2>=t1 and regexp_full_match(dest,'ST[0-9]+')
                  and regexp_full_match(origin,'ST[0-9]+')""").write_parquet(
            str(events / f"{m}.parquet"), compression="zstd"
        )


def aliases_at(ids, prior):
    """직전 월까지 같은 장소에 부여된 최신 번호를 복원한다. 재사용된 폐기 번호는 제외한다."""
    owners = {}
    numbers = {}
    for m, block in sorted(ids.items()):
        if m > prior:
            break
        for raw, key in block.items():
            owners[raw] = key
            numbers[key] = raw
    return {k: s for k, s in numbers.items() if owners[s] == k}


def rebuild_od(db, identity, trips, events, out, months, *, expected_hash):
    ids = identities(identity, expected_hash=expected_hash)
    tm = read(trips / "manifest.json")
    folder = out / "mappings/od"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "region": "daejeon",
        "method": "od",
        "history_months": od.HISTORY,
        "default_limit": od.DEFAULT_LIMIT,
        "limit": od.LIMIT,
        "identity_sha256": expected_hash,
        "rental_manifest_sha256": checksum(trips / "manifest.json"),
        "archive_sha256": tm["archive_sha256"],
        "trip_checksums": {},
        "inputs": {},
        "outputs": {},
    }
    for m in months:
        history = dc.history(m)
        codes = aliases_at(ids, m - 1)
        lookup = pd.concat(
            [
                pd.DataFrame(
                    {
                        "raw": ids[h].index,
                        "m": h.start_time.date(),
                        "code": ids[h].map(codes).to_numpy(),
                    }
                )
                for h in history
            ]
        )
        db.register("lookup", lookup)
        for h in history:
            meta["inputs"][str(h)] = tm["sources"][str(h)]["rows"]
            meta["trip_checksums"][str(h)] = tm["outputs"][str(h)]["sha256"]
        db.execute(
            """create or replace temp table aligned as
              select a.code as origin_code,b.code as dest_code, date_diff('second',t1,t2) duration_s
              from read_parquet(?) e
              left join lookup a on a.raw=e.origin and a.m=date_trunc('month',t1)
              left join lookup b on b.raw=e.dest and b.m=date_trunc('month',t2)
              where t2<?""",
            [
                [str(events / f"{h}.parquet") for h in history],
                m.start_time.to_pydatetime(),
            ],
        )
        db.execute("""create or replace temp view completed as
              select least(origin_code,dest_code) a,greatest(origin_code,dest_code) b,
              origin_code<dest_code a_to_b,duration_s from aligned where origin_code<>dest_code""")
        db.execute(od.RANK_SQL, [od.LIMIT])
        frame = db.execute(
            od.MAP_SQL, [str(m), str(history[0]), str(m - 1), od.DEFAULT_LIMIT]
        ).df()
        missing, valid = (
            db.sql("""select countif(origin_code is null or dest_code is null),
                         countif(origin_code<>dest_code) from aligned""").fetchall()[0]
        )
        if (
            frame.loc[frame["rank"] == 1, "station_total"].sum() != 2 * valid
            or frame.isna().any().any()
        ):
            raise ValueError(f"{m} OD 양방향 합계 오류")
        file = folder / f"{m}.parquet"
        frame.to_parquet(file, index=False, compression="zstd")
        meta["outputs"][file.name] = {
            "sha256": checksum(file),
            "rows": len(frame),
            "default_rows": int(frame.is_default.sum()),
            "history_start": str(history[0]),
            "history_end": str(m - 1),
            "history_months": len(history),
            "cutoff_exclusive_kst": m.start_time.isoformat(),
            "completed_trips": valid,
            "unresolved_endpoints": missing,
        }
        print("OD", m, len(frame), valid, missing, flush=True)
    save(folder / "manifest.json", meta)


def rebuild_profile(db, identity, trips, work, out, months, *, expected_hash):
    ids = identities(identity, expected_hash=expected_hash)
    tm = read(trips / "manifest.json")
    folder = out / "features/rental_profile"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "region": "daejeon",
        "history_days": rp.HISTORY_DAYS,
        "gap_policy": "known_at_month_start",
        "input_manifest_sha256": checksum(trips / "manifest.json"),
        "identity_sha256": expected_hash,
        "outputs": {},
    }
    for m in months:
        end = m.start_time.date()
        start = end - pd.Timedelta(days=rp.HISTORY_DAYS)
        period = pd.period_range(pd.Period(start, "M"), m - 1)
        history = remap_history(db, ids, m - 1, period, trips, work)
        gaps = rp.known_gaps(tm["citywide_no_rentals_12h_kst_half_open"], start, end)
        table = rp.history(db, [Path(p) for p in history], start, end, gaps)
        # 원래 번호가 다른 장소에 재사용됐고 대체 번호가 없는 과거 장소만 제외한다.
        table = table.filter(pc.starts_with(table["station_no"], "ST"))
        result = rp.profile(table, start, end)
        info = {
            "region": "daejeon",
            "start": str(start),
            "end_exclusive": str(end),
            "basis": "recorded",
            "excluded_gaps_kst": gaps,
            "sources": {
                f"{h}.parquet": tm["outputs"][str(h)]["sha256"] for h in period
            },
        }
        path = folder / f"{m}.parquet"
        if pc.sum(result["sample_count"]).as_py() != len(table):
            raise ValueError("평소 이용량 집계 합계 불일치")
        pq.write_table(
            result.replace_schema_metadata({"rental_profile": json.dumps(info)}),
            path,
            compression="zstd",
        )
        meta["outputs"][str(m)] = {
            **info,
            "rows": len(result),
            "sha256": checksum(path),
            "stations": pc.count_distinct(result["station_no"]).as_py(),
            "samples": {
                k: pc.sum(result[k]).as_py()
                for k in result.column_names
                if k.startswith("sample_count")
            },
        }
        print("profile", m, len(result))
    save(folder / "manifest.json", meta)


def rebuild_boundaries(db, identity, trips, work, out, changes, *, expected_hash):
    """신·구 위치가 다른 번호의 거래를 그 달의 이전 기준판에 결합하지 않는다.

    이후 월의 평소 이용량과 이웃 선정에는 그 달의 관측을 새 장소 이력으로 보존한다.
    """
    tm = read(trips / "manifest.json")
    ids = identities(identity, expected_hash=expected_hash)
    work.mkdir(exist_ok=True, parents=True)
    dest = out / "features/recent_usage"
    dest.mkdir(exist_ok=True, parents=True)
    target_dir = out / "targets/model_c_recorded_v1"
    target_dir.mkdir(exist_ok=True, parents=True)
    meta = {
        "region": "daejeon",
        "input_manifest_sha256": checksum(trips / "manifest.json"),
        "identity_sha256": expected_hash,
        "outputs": {},
    }
    db.execute("CREATE OR REPLACE TEMP TABLE gaps(lo TIMESTAMP,hi TIMESTAMP)")
    if tm["citywide_no_rentals_12h_kst_half_open"]:
        db.executemany(
            "INSERT INTO gaps VALUES (?,?)", tm["citywide_no_rentals_12h_kst_half_open"]
        )
    for m in changes:
        db.fetchall()
        prior = ids[m - 1]
        current = ids[m]
        blocked = [s for s, k in current.items() if s in prior and prior[s] != k]
        # 현재 기준판과 달라진 번호만 제외한다. 전월에 없던 번호는 피처와 결합되지 않는다.
        path = work / f"{m}.parquet"
        db.sql(
            "from read_parquet(?) where station_no not in (select unnest(?::VARCHAR[]))",
            params=[str(trips / path.name), blocked],
        ).write_parquet(str(path), compression="zstd")
        # 전월 말 관측은 새 기준판 적용 직전의 실제 실적이므로 원본을 유지한다.
        paths = [trips / f"{m - 1}.parquet", path]
        info = {
            "month": str(m),
            "region": "daejeon",
            "basis": "recorded",
            "previous_month_available": True,
            "gap_policy": "recorded_only",
            "sources": {p.name: tm["outputs"][p.stem]["sha256"] for p in paths},
        }
        row = recent.build_month(
            db,
            paths,
            m.start_time.to_pydatetime(),
            (m + 1).start_time.to_pydatetime(),
            dest / path.name,
            info,
        )
        meta["outputs"][str(m)] = {**row, "excluded_changed_ids": sorted(blocked)}
        print("recent", m, row["rows"], len(blocked))
    save(dest / "manifest.json", meta)
    # 전월 말의 30·60분 정답이 변경된 다음 달 위치를 참조하는 경우까지 다시 계산한다.
    for m in sorted(set(changes) | {m - 1 for m in changes}):
        # 다음 달의 번호 재사용 여부는 매핑 전 원본과 내부 ID로 판단한다.
        paths = [trips / f"{h}.parquet" for h in (m, m + 1)]
        folder = target_dir / str(m)
        row, _ = targets.build_month(
            db, str(m), *paths, trips / f"{m - 1}.parquet", folder, tm["outputs"],
            identities=ids,
        )
        row["identity_sha256"] = expected_hash
        save(folder / "manifest.json", row)
        print("targets", m, row["rows"])


def seal(identity, trips, out, *, expected_hash):
    """이번 대전 기준판의 변경 구간만 별도 버전으로 묶는다. 나머지는 기존 표를 참조한다."""
    digest = expected_hash
    tm = read(trips / "manifest.json")
    sources = {m: row["sha256"] for m, row in tm["outputs"].items()}
    if any(checksum(trips / f"{m}.parquet") != h for m, h in sources.items()):
        raise ValueError("원본 10분 실적 버전 불일치")
    for p in out.rglob("manifest.json"):
        if p.parent != out and read(p)["identity_sha256"] != digest:
            raise ValueError("재정제 도중 ID 판본 변경")
    outputs = {
        p.relative_to(out).as_posix(): checksum(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p != out / "manifest.json"
    }
    identities(identity, expected_hash=digest)
    save(
        out / "manifest.json",
        {
            "region": "daejeon",
            "version": "station_rekey_v1",
            "identity_sha256": digest,
            "trip_checksums": sources,
            "outputs": outputs,
            "script_sha256": checksum(Path(__file__)),
            "timezone": "Asia/Seoul",
            "point_in_time_verified": False,
            "policy": "전월 기준판의 모델 ID로 과거 이력을 연결한다. 위치가 다른 동일 번호의 전환 월 거래는 이전 위치 학습에서 제외한다.",
            "scope": "2025-03~04 번호 변경 보정. 목록에 없는 월은 기존 정제본 사용. 원본 공개 시각 미확인.",
        },
    )


def run(identity, trips, raw, hourly_roots, work, out):
    """2022-08~2026-10 기준판 재현용. 원본과 이미 공유한 정제본은 덮어쓰지 않는다."""
    if out.exists() or work.exists():
        raise FileExistsError("새 로컬 작업 폴더와 결과 폴더를 지정하세요.")
    expected_hash = read(identity.with_name("manifest.json"))["outputs"][identity.name]["sha256"]
    ids = identities(identity, expected_hash=expected_hash)
    changes = pd.period_range("2025-03", "2025-04", freq="M")
    if (min(ids), max(ids), len(ids)) != (
        pd.Period("2022-08"),
        pd.Period("2026-10"),
        51,
    ):
        raise ValueError("2022-08~2026-10 기준판 전용입니다.")
    table = _identity_table(identity, expected_hash)
    changed = table.raw_id_location_break | table.match_rule.eq("renumbered_estimate")
    if set(table.loc[changed, "snapshot_month"]) != {str(m) for m in changes}:
        raise ValueError("번호 변경 월이 달라졌습니다. 재계산 범위를 확인하세요.")
    work.mkdir(parents=True)
    with duckdb.connect(
        config={
            "threads": 3,
            "memory_limit": "1400MB",
            "temp_directory": str(work / "tmp"),
        }
    ) as db:
        rebuild_boundaries(db, identity, trips, work / "boundary", out, changes, expected_hash=expected_hash)
        db.fetchall()
        rebuild_profile(
            db,
            identity,
            trips,
            work / "profile",
            out,
            pd.period_range("2025-04", "2025-06", freq="M"),
            expected_hash=expected_hash,
        )
        months = pd.period_range("2025-04", "2026-04", freq="M")
        stage_events(
            db,
            raw,
            read(trips / "manifest.json"),
            pd.period_range(months[0] - 12, months[-1] - 1),
            work / "events",
        )
        rebuild_od(db, identity, trips, work / "events", out, months, expected_hash=expected_hash)
    # V4의 84일 활동 이력과 12개월 상관관계 창을 모두 벗어날 때까지 검증한다.
    rebuild_dc(identity, trips, hourly_roots, work / "dc", out, "2025-04", "2026-06", expected_hash=expected_hash)
    seal(identity, trips, out, expected_hash=expected_hash)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("identity", "trips", "raw", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--hourly-roots", type=Path, nargs="+", required=True)
    run(**vars(parser.parse_args()))
