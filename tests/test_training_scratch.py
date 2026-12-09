import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_backend import scratch
from ai_backend.preprocessing import rental_10min
from ai_backend.training.model_c_data import snapshot_validation_sources


def test_scratch_override_and_snapshot_preflight(tmp_path, monkeypatch):
    configured = tmp_path / "임시 디스크"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(configured))
    assert scratch.scratch_root() == configured
    assert str(configured) in scratch.scratch_status()
    source = tmp_path / "input"
    source.write_bytes(b"0123456789")
    monkeypatch.setattr(scratch, "disk_usage", lambda _: SimpleNamespace(free=19))
    with pytest.raises(OSError, match="20 B"):
        snapshot_validation_sources(
            {"2024-01": (source, source)}, ("2024-01",), configured
        )
    assert list(configured.iterdir()) == []


def test_rental_cli_uses_selected_disk_for_duckdb_spill(tmp_path, monkeypatch):
    folder = tmp_path / "작업 SSD"
    monkeypatch.setenv("MODUTA_SCRATCH_DIR", str(folder))
    source = tmp_path / "rental.csv"
    source.write_text(
        "대여일시,대여대여소번호,반납일시,반납대여소번호\n"
        "2024-01-02 09:10:00,100,2024-01-02 09:20:00,200\n",
        encoding="utf-8",
    )
    output = tmp_path / "published"
    monkeypatch.setattr(
        sys, "argv", ["rental_10min", str(source), "--output-dir", str(output)]
    )
    connect = rental_10min.duckdb.connect
    observed = []

    def inspect_connection(*args, **kwargs):
        db = connect(*args, **kwargs)
        observed.append(
            Path(db.sql("SELECT current_setting('temp_directory')").fetchall()[0][0])
        )
        return db

    monkeypatch.setattr(rental_10min.duckdb, "connect", inspect_connection)
    rental_10min.main()
    assert len(observed) == 1 and observed[0].is_relative_to(folder)
    assert list(folder.iterdir()) == []
    with connect() as db:
        assert db.read_parquet(str(output / "2024-01.parquet")).aggregate(
            "sum(rental_count), sum(return_count)"
        ).fetchall() == [(1, 1)]
