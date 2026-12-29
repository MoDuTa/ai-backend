import json

import pytest

from ai_backend.rebalancing.budget_plans import main
from ai_backend.rebalancing.engine.budget import load_plan


def test_plan_command(tmp_path, capsys):
    source = tmp_path / "inputs.json"
    args = [str(source), "--drive", str(tmp_path)]
    data = {
        "month": "2025-02",
        "source": "example",
        "as_of": "2025-02-01T00:00:00+09:00",
        "paid_ytd": 7000000,
        "expired_ytd": 0,
        "station_counts": {"seoul": 2700, "daejeon": 300},
        "previous_allocations": ["seoul"],
        "previous_potential": {"seoul": 5400000},
    }
    source.write_text(json.dumps([data]), encoding="utf8")
    main(args)
    assert "daejeon 700,000P" in capsys.readouterr().out
    root = tmp_path / "config" / "rebalancing" / "budgets"
    assert not root.exists()
    main(args + ["--publish"])
    main(args + ["--verify"])
    source.write_text(json.dumps([{**data, "paid_ytd": 0}]), encoding="utf8")
    for action in ("--verify", "--publish"):
        with pytest.raises(SystemExit):
            main(args + [action])
    assert load_plan(root, data["month"]).amount("seoul") == 6300000
    source.write_text(json.dumps([data, data]), encoding="utf8")
    with pytest.raises(SystemExit):
        main(args + ["--publish"])
