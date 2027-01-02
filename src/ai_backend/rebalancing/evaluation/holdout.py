"""검증 통과 조합을 고정하고 미사용 날짜를 이 PC에서 한 번만 개봉한다."""

import argparse
import json
import os
import re
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ai_backend.features.publish_directory import publish_directory
from ai_backend.preprocessing.output_lock import output_lock

from ..regions import SEOUL, get_region
from .periods import PeriodConflict, check_model_period, check_policy_dates
from .recording import checksum, read_replay_day, root


def batches(region=SEOUL):
    return get_region(region).directory("experiments")


def _claims(region=SEOUL):
    """작업 폴더가 달라도 같은 계정은 같은 원장을 쓴다. 공용 위치는 절대 경로만 허용한다."""
    override = os.getenv("MODUTA_RL_STATE_DIR")
    root = Path(override) if override else Path.home() / ".moduta"
    if not root.is_absolute():
        raise ValueError("MODUTA_RL_STATE_DIR에는 절대 경로가 필요합니다.")
    root = root.resolve()
    claims = root / "rebalancing_trials" / get_region(region).id
    if claims.resolve() != claims:
        raise ValueError("시험 기록이 외부 폴더에 연결되어 있습니다.")
    return claims


def _ledgers(region):
    # 이전 버전이 작업 폴더에 기록한 날짜와 후보도 보존한다. 새 쓰기·잠금은 공통 위치만 쓴다.
    return _claims(region), get_region(region).directory("trials")


def _opened(region, key):
    return any((root / key).exists() for root in _ledgers(region))


def check_unused(days, region=SEOUL):
    """빠른 사전 검사. 실제 접근 권한은 반드시 같은 지역 잠금 아래에서 확정한다."""
    folders = []
    for claims in _ledgers(region):
        if claims.exists():
            folders.append(claims)
            folders.extend(
                path
                for path in claims.iterdir()
                if re.fullmatch("[a-f0-9]{32}", path.name)
            )
    locked = [
        day
        for day in days
        if any((folder / f"{day.isoformat()}.lock").exists() for folder in folders)
    ]
    if locked:
        raise PeriodConflict(
            f"{', '.join(map(str, locked))}은 이미 최종 시험에 사용한 날짜입니다.",
            days=locked,
        )


def _usage(claims):
    path = claims / "usage.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or any(
        not isinstance(row, list) for row in data.values()
    ):
        raise ValueError("날짜 사용 이력을 확인할 수 없습니다.")
    return data


def record_usage(days, purpose, region=SEOUL):
    """같은 PC의 일반 실행은 첫 입력 접근 직전에 날짜를 기록한다. 실패해도 사용 이력은 남긴다."""
    claims = _claims(region)
    claims.mkdir(parents=True, exist_ok=True)
    days = tuple(days)
    with output_lock(claims / ".access"):
        check_unused(days, region)
        usage = _usage(claims)
        for day in days:
            purposes = usage.setdefault(day.isoformat(), [])
            if purpose not in purposes:
                purposes.append(purpose)
        with TemporaryDirectory(dir=claims, prefix=".pending-") as tmp:
            path = Path(tmp) / "usage.json"
            path.write_text(json.dumps(usage, sort_keys=True), encoding="utf8")
            path.replace(claims / "usage.json")


def summary(key, region=SEOUL):
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("잘못된 일괄 검증 ID입니다.")
    path = batches(region) / key / "summary.json"
    if path.resolve() != path:
        raise ValueError("연결된 실험 파일입니다.")
    raw = path.read_bytes()
    entry = json.loads(raw)
    get_region(region).check(entry)
    if (
        entry["run_id"] != key
        or entry["local_only"] is not True
        or entry["schema"] not in (1, 2)
    ):
        raise ValueError("실험 ID 또는 형식 불일치")
    if entry["schema"] == 2:
        marker = path.with_name("COMPLETE")
        if marker.resolve() != marker or sha256(raw).hexdigest() != marker.read_text(
            encoding="ascii"
        ):
            raise ValueError("일괄 검증 결과가 손상되었습니다.")
    return entry


def history(region=SEOUL, *, separate_independent=False):
    entries = []
    errors = 0
    if batches(region).exists():
        for folder in batches(region).iterdir():
            if separate_independent and folder.name == "independent":
                continue
            if folder.name.startswith("."):
                continue
            try:
                entries.append((folder.stat().st_mtime, summary(folder.name, region)))
            except (OSError, ValueError, TypeError, KeyError):
                errors += 1
    return [
        item for _, item in sorted(entries, key=lambda x: x[0], reverse=True)
    ], errors


def blockers(entry):
    """검증 판정과 미사용 시험의 준비 요건을 구분한다."""
    if entry["phase"] != "validation":
        return ["최종 시험은 재선정에 사용할 수 없습니다."]
    reasons = []
    if entry.get("purpose") != "main" or any(
        pair[kind]["spec"].get("purpose") != "main"
        for pair in entry["policies"].values()
        for kind in "EF"
    ):
        reasons.append("본 실험용 E·F 정책과 본 실험 검증 기록 필요")
    identity = entry.get("date_split")
    if (
        not isinstance(identity, dict)
        or not identity.get("split_id")
        or any(
            pair[kind]["spec"].get("date_split") != identity
            for pair in entry["policies"].values()
            for kind in "EF"
        )
    ):
        reasons.append(
            "최종 시험에는 검증과 E·F 학습에 사용한 동일한 날짜표가 필요합니다."
        )
    decision = entry["decision"]
    if "monthly_budget" not in entry:
        reasons.append("월 원장 적용 전 검증입니다. 새로 검증하세요.")
    required = (
        "fewer_failures",
        "rental_failure_rate",
        "return_failure_rate",
        "distance_m",
        "monthly_budget",
        "forecast_ready",
    )
    if (
        decision["verdict"] != "통과"
        or not all(decision["F_vs_E"].get(k) is True for k in required)
        or decision["worsened_station_cases"]
    ):
        reasons.append(f"F 검증 {decision['verdict']}")
    if not entry.get("input_versions", {}).get("datasets"):
        reasons.append("월별 입력 판본이 없는 이전 검증")
    if entry["schema"] != 2:
        reasons.append("체크섬이 없는 이전 검증")
    if _opened(entry.get("region", SEOUL), entry["run_id"]):
        reasons.append("이미 최종 시험에 사용한 후보")
    if len(set(entry["validation_dates"])) < 3:
        reasons.append("검증일 3일 미만")
    if len(set(entry["reserved_test_dates"])) < 3:
        reasons.append("예약 시험일 3일 미만")
    if not entry["policies"] or any(
        len(set(pair[kind]["spec"]["inputs"]["days"])) < 14
        for pair in entry["policies"].values()
        for kind in "EF"
    ):
        reasons.append("정책 학습일 14일 미만")
    return reasons


def exclusion_reasons(region, excluded, *, include_independent=False):
    """독립 시험을 열지 않고 팀이 전달한 제외일과 이 PC의 사용 목적을 합친다."""
    from collections import defaultdict

    used = defaultdict(set)
    for day in excluded:
        used[day.isoformat()].add("팀 제외일")
    records, errors = history(region, separate_independent=include_independent)
    if include_independent:
        directory = batches(region) / "independent"
        if directory.exists():
            from .independent_comparison import read_batch

            if directory.resolve() != directory:
                raise ValueError("독립 비교 기록의 경로를 확인하세요.")
            for folder in directory.iterdir():
                if not folder.name.startswith("."):
                    batch = read_batch(region, folder.name, verify=False)
                    for row in batch["rows"]:
                        used[row["day"]].add("일괄 검증")
    if errors:
        raise ValueError(
            "읽을 수 없는 일괄 기록이 있어 미사용 여부를 확인할 수 없습니다."
        )
    for ledger in _ledgers(region):
        for day, purposes in _usage(ledger).items():
            used[day].update(purposes or ["사용 이력"])
    for r in records:
        for day in r["validation_dates"]:
            used[day].add("일괄 검증")
        for day in r.get("test_dates", []):
            used[day].add("시험")
        for pair in r["policies"].values():
            for record in pair.values():
                for day in record["spec"]["inputs"]["days"]:
                    used[day].add("정책 학습")
    # 일괄 검증에 올리지 않은 로컬 정책 학습일도 미사용 시험에서 제외한다.
    for path in get_region(region).directory("runs").glob("*/step-*/manifest.json"):
        if path.resolve() != path:
            raise ValueError("정책 기록의 경로를 확인하세요.")
        spec = json.loads(path.read_bytes())["spec"]
        get_region(region).check(spec)
        for day in spec["inputs"]["days"]:
            used[day].add("로컬 학습")
    if root(region).exists():
        for p in root(region).iterdir():
            if not p.name.startswith("."):
                used[read_replay_day(p.name, region)].add("재생")
    return {day: sorted(reasons) for day, reasons in used.items()}


def _check_dates(entry, excluded):
    days = entry["reserved_test_dates"]
    region = entry.get("region", SEOUL)
    parsed = tuple(date.fromisoformat(d) for d in days)
    validation = tuple(date.fromisoformat(d) for d in entry["validation_dates"])
    training = {
        day
        for pair in entry["policies"].values()
        for record in pair.values()
        for day in record["spec"]["inputs"]["days"]
    }
    check_policy_dates(training, validation, parsed)
    used = exclusion_reasons(region, excluded)
    check_model_period(entry["model_c"], min(parsed), "최종 시험", independent=True)
    check_model_period(
        entry["model_c"],
        min(validation),
        "정책 검증",
    )
    conflicts = [f"{day} ({', '.join(used[day])})" for day in days if day in used]
    if conflicts:
        raise PeriodConflict("이미 사용한 날짜 · " + " / ".join(conflicts))
    check_unused(parsed, region)
    return parsed


class Trial:
    """모델 사본 확인 후 첫 시험 데이터 접근 직전에만 실행 권한을 소진한다."""

    def __init__(self, key, excluded=(), *, region=SEOUL):
        self.region = region
        self.key = key
        self.output = uuid4().hex
        self.entry = summary(key, region)
        reasons = blockers(self.entry)
        if reasons:
            raise ValueError(" · ".join(reasons))
        self.excluded = tuple(excluded)
        self.days = _check_dates(self.entry, self.excluded)
        self.seeds = tuple(map(int, self.entry["by_citizen_seed"]))
        self.steps = {
            p["run_id"]: p["steps"]
            for pair in self.entry["policies"].values()
            for p in pair.values()
        }
        expected_files = {
            f"{day}_{training_seed}_{seed}.json"
            for day in self.entry["validation_dates"]
            for training_seed in self.entry["policies"]
            for seed in self.seeds
        }
        if not expected_files or set(self.entry["files"]) != expected_files:
            raise ValueError("검증일과 시드별 상세 파일 구성이 다릅니다.")
        for name, expected in self.entry["files"].items():
            path = batches(region) / key / name
            if (
                Path(name).name != name
                or path.resolve() != path
                or checksum(path) != expected
            ):
                raise ValueError("검증 상세 파일이 변경됐습니다.")

    def claim(self, days, seeds, budget, records, model, code):

        entry = self.entry
        if (
            entry != summary(self.key, self.region)
            or tuple(days) != self.days
            or tuple(seeds) != self.seeds
            or budget != entry["monthly_budget"]
            or code != entry["code_sha256"]
            or get_region(self.region).inputs().average_version
            != entry["average_version"]
            or json.loads(json.dumps(records)) != entry["policies"]
            or json.loads(json.dumps(model)) != entry["model_c"]
        ):
            raise ValueError("검증 시점의 정책·모델·설정·코드와 다릅니다.")
        claims = _claims(self.region)
        claims.mkdir(parents=True, exist_ok=True)
        folder = claims / self.key
        frozen = {
            "validation": entry,
            "output": self.output,
            "excluded": [d.isoformat() for d in self.excluded],
        }
        # 예약 중단으로 남은 .pending-*는 개봉 기록이 아니다. 새 실행에서 무시한다.
        with TemporaryDirectory(dir=claims, prefix=".pending-") as tmp:
            stage = Path(tmp) / self.key
            stage.mkdir()
            (stage / "candidate.json").write_text(
                json.dumps(frozen, ensure_ascii=False), encoding="utf8"
            )
            for day in sorted(self.days):
                (stage / f"{day.isoformat()}.lock").write_text(
                    self.key, encoding="ascii"
                )
            with output_lock(claims / ".access"):
                if _opened(self.region, self.key):
                    raise ValueError("이미 개봉한 최종 시험입니다.")
                _check_dates(entry, self.excluded)
                # 입력을 읽기 직전 이 한 번의 이름 변경으로 후보와 모든 날짜를 함께 소진한다.
                publish_directory(stage, folder)
                self._claimed = True

    def run(self, drive, model_c, *, datasets=None, p68_checks: Path | None = None):
        from ..experiments import run_batch

        frozen = self.entry["input_versions"]
        expected = Path(frozen["datasets"])
        if str(drive.resolve()) != frozen["drive"] or (
            datasets is not None and datasets.resolve() != expected
        ):
            raise ValueError("검증 당시의 Drive 및 학습셋 경로를 사용하세요.")
        pairs = list(self.entry["policies"].values())
        if getattr(self, "_claimed", False):
            raise ValueError("이미 실행한 시험입니다.")
        try:
            return run_batch(
                drive,
                model_c,
                self.days,
                self.seeds,
                [p["E"]["run_id"] for p in pairs],
                [p["F"]["run_id"] for p in pairs],
                self.entry["monthly_budget"],
                datasets=expected,
                _trial=self,
                p68_checks=p68_checks,
                region=self.region,
            )
        except BaseException as exc:
            if getattr(self, "_claimed", False):
                (_claims(self.region) / self.key / "FAILED").write_text(
                    type(exc).__name__, encoding="utf-8"
                )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default=SEOUL)
    parser.add_argument("--validation", required=True)
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT")
    )
    parser.add_argument("--model-c", type=Path, required=True)
    parser.add_argument(
        "--datasets", type=Path, help="생략 시 검증에 사용한 학습셋 경로 재사용"
    )
    parser.add_argument(
        "--exclude-dates", nargs="*", type=date.fromisoformat, default=[]
    )
    parser.add_argument(
        "--p68-checks", type=Path, help="최종 시험용 후보별 P68 무결성 확인 JSON"
    )
    args = parser.parse_args()
    if not args.drive_root:
        parser.error("공유 Drive의 bike-ai 경로가 필요합니다.")
    try:
        candidate = Trial(args.validation, args.exclude_dates, region=args.region)
        import torch

        torch.set_num_threads(2)
        path, result = candidate.run(
            args.drive_root,
            args.model_c,
            datasets=args.datasets,
            p68_checks=args.p68_checks,
        )
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(result["decision"]["verdict"], path / "summary.json")


if __name__ == "__main__":
    main()
