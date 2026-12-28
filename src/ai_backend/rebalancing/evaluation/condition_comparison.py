"""규칙과 학습 정책의 조건별 첫 시도 실패 및 표본 집계."""

import json
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path

from ai_backend.storage.filesystem import FileStore

from .day import ratio
from .day_conditions import DAY_TYPES, WEATHER_TYPES, day_conditions
from .holdout import batches, summary
from .recording import read_manifest, read_report, root
from .replay_comparison import check_replay_inputs

DIRECTIONS = ("rental", "return")
SCENARIOS = {"seoul": ("D", "F"), "daejeon": ("C", "E")}


def replay_options(region: str) -> dict[str, str]:
    if not root(region).is_dir():
        return {}
    baseline, candidate = SCENARIOS[region]
    options = {}
    for folder in sorted(root(region).iterdir()):
        if folder.name.startswith("."):
            continue
        try:
            meta = read_manifest(folder.name, region)
            if meta["schema"] == 1:
                continue
            preset = meta["preset"]
            policy = meta["policy"]
            kind = policy["kind"]
            if (preset, kind) not in ((baseline, "rule"), (candidate, candidate)):
                continue
            checkpoint = (
                f" · {policy['run_id']} · {policy['steps']:,}단계"
                if kind == candidate
                else ""
            )
            options[folder.name] = (
                f"{meta['day']} · {preset} · 시드 {meta['seed']} · "
                f"{meta.get('created', '')} · {folder.name[:8]}{checkpoint}"
            )
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return options


def _daily_counts(report):
    counts = {}
    for kind in DIRECTIONS:
        row = report["first_" + kind]
        counts[kind] = row["attempts"]
        counts[kind + "_failed"] = row["failures"]
    mileage = report["mileage"]
    counts["points"] = mileage.get(
        "episode_approved_points", mileage["approved_points"]
    )
    counts["distance_m"] = round(report["reward"]["seoul"]["distance_km"] * 1000)
    return counts


def replay_cases(ids, region: str) -> tuple[list[dict], list[str]]:
    """같은 날짜와 시민 시드에 해당하는 저장 기록 한 쌍을 집계한다."""
    baseline, candidate = SCENARIOS[region]
    groups = defaultdict(dict)
    skipped = []
    for key in dict.fromkeys(ids):
        meta, report = read_report(key, region)
        # 이전 선택값으로 다시 요청해도 재생 전용 기록은 정상 쌍을 가리지 않는다.
        if meta["schema"] == 1:
            skipped.append(f"{meta['day']} · {key[:8]} · 구판 재생 전용 기록입니다.")
            continue
        preset = meta["preset"]
        kind = meta["policy"]["kind"]
        if (preset, kind) not in ((baseline, "rule"), (candidate, candidate)):
            raise ValueError("현재 지역의 규칙·강화학습 정책 기록을 선택하세요.")
        pair = groups[meta["day"], meta["seed"]]
        if preset in pair:
            raise ValueError(
                f"{meta['day']} 시드 {meta['seed']}의 {preset} 기록을 하나만 선택하세요."
            )
        pair[preset] = (meta, report)
    cases = []
    checkpoint = None
    for (day, seed), pair in sorted(groups.items()):
        if pair.keys() != {baseline, candidate}:
            skipped.append(f"{day} · 시드 {seed} · 한쪽 정책 기록이 없습니다.")
            continue
        left, a = pair[baseline]
        right, b = pair[candidate]
        try:
            check_replay_inputs(left, right, region, strict=True)
            if any(r["steps"] != 144 or r["balance_error"] for r in (a, b)):
                raise ValueError("완주 또는 수량 보존을 확인할 수 없습니다.")
        except (KeyError, ValueError) as exc:
            skipped.append(f"{day} · 시드 {seed} · {exc}")
            continue
        policy = right["policy"]
        key = (
            policy["run_id"],
            policy["steps"],
            policy["sha256"],
            right["code_sha256"],
            right["ortools"],
            tuple(
                right[k]
                for k in ("purpose", "minutes", "experiment", "intercept", "budget")
            ),
            right["forecast"].get("model") or right["forecast"].get("version"),
        )
        if checkpoint is not None and key != checkpoint:
            raise ValueError(
                "하루 기록은 체크포인트·예측기·실험 조건과 계산 코드·OR-Tools 판본을 맞춰 선택하세요."
            )
        checkpoint = key
        cases.append(
            {"date": day, "baseline": _daily_counts(a), "candidate": _daily_counts(b)}
        )
    return cases, skipped


def batch_case(day: str, counts, totals) -> dict:
    """서울 D/F 양쪽에서 결과를 알 수 있는 동일 요청만 비교한다."""
    return {
        "date": day,
        **{
            side: {
                **{name: counts.get(name, 0) for name in DIRECTIONS},
                **{
                    name + "_failed": counts.get(f"{name}_{side}", 0)
                    for name in DIRECTIONS
                },
                "points": totals[scenario]["approved_points"],
                "distance_m": totals[scenario]["distance_m"],
            }
            for side, scenario in (("baseline", "D"), ("candidate", "F"))
        },
    }


def batch_cases(key: str, region: str) -> list[dict]:
    if region != "seoul":
        raise ValueError("서울의 A~G 일괄 기록을 선택하세요.")
    entry = summary(key, region)
    if "condition_cases" in entry:
        return entry["condition_cases"]
    # 구판 결과의 대용량 상세는 사용자가 조건별 집계를 요청할 때 한 건씩 읽는다.
    folder = batches(region) / key
    store = FileStore(folder)
    cases = []
    for name, expected in entry["files"].items():
        if Path(name).name != name:
            raise ValueError("일괄 상세 기록의 파일명을 확인하세요.")
        raw = store.child(name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("일괄 상세 기록의 체크섬이 다릅니다.")
        case = json.loads(raw)
        samples = case.get("matched", {}).get("F-D", {}).get("counts")
        if samples is None:
            raise ValueError("이 일괄 기록에는 D/F 공통 요청 표본이 없습니다.")
        totals = {}
        for name in "DF":
            result = case["scenarios"][name]
            totals[name] = {
                "approved_points": result["reward"]["seoul"]["approved_points"],
                "distance_m": result["operations"]["distance_m"],
            }
        cases.append(batch_case(case["date"], samples, totals))
    return cases


def condition_rows(drive: Path | None, region: str, cases: list[dict]) -> list[dict]:
    days = {date.fromisoformat(case["date"]) for case in cases}
    conditions = day_conditions(drive, region, days)
    groups = defaultdict(list)
    for case in cases:
        for condition in conditions[date.fromisoformat(case["date"])]:
            groups[condition].append(case)
    result = []
    for condition in (*DAY_TYPES, *WEATHER_TYPES):
        members = groups[condition]
        row = {
            "condition": condition,
            "days": len({case["date"] for case in members}),
            "pairs": len(members),
        }
        for side in ("baseline", "candidate"):
            counts = Counter()
            for case in members:
                counts.update(case[side])
            row[side] = {
                **counts,
                **{
                    name + "_rate": ratio(counts[name + "_failed"], counts[name])
                    for name in DIRECTIONS
                },
            }
        result.append(row)
    return result
