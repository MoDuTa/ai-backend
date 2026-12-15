import json
from pathlib import Path

import pandas as pd

from ai_backend.features.data_versions import checksum


def test_analysis_reads_the_same_copy_it_validated(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import daejeon_activity as activity

    month = "2022-08"
    source = tmp_path / f"{month}.parquet"
    frame = pd.DataFrame(
        {
            "station_no": ["ST0007"],
            "bucket_start_kst": [activity.START],
            "rental_count": [1],
            "return_count": [0],
        }
    )
    frame.to_parquet(source, index=False)
    digest = checksum(source)
    info = {
        "region": "daejeon",
        "outputs": {month: {"rows": 1, "sha256": digest}},
        "citywide_no_rentals_12h_kst_half_open": [],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(info), encoding="utf8")
    monkeypatch.setattr(activity, "END", pd.Timestamp("2022-09-01"))
    monkeypatch.setattr(activity, "DAYS", 31)
    validate = activity.validate_month

    def replace_after_validation(*args):
        validate(*args)
        frame.assign(rental_count=2).to_parquet(source, index=False)

    monkeypatch.setattr(activity, "validate_month", replace_after_validation)
    data, _, hashes = activity.read_activity(tmp_path)
    assert hashes == {month: digest}
    assert data.rental_count.item() == 1
    assert checksum(source) != digest
