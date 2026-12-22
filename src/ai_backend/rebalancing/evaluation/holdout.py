"""검증 통과 조합을 고정하고 미사용 날짜를 이 PC에서 한 번만 개봉한다."""

import argparse
import json
import os
import re
from datetime import date
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from ..regions import SEOUL, get_region
from .periods import check_model_period
from .recording import checksum, read_manifest, root


def batches(region=SEOUL):
    return get_region(region).directory("experiments")


def _claims(region=SEOUL):
    return get_region(region).directory("trials")


def check_unused(days, region=SEOUL):
    for day in days:
        if (_claims(region) / f"{day.isoformat()}.lock").exists():
            raise ValueError(f"{day}은 이미 최종 시험에 사용한 날짜입니다.")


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


def history(region=SEOUL):
    entries = []
    errors = 0
    if batches(region).exists():
        for folder in batches(region).iterdir():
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
    decision = entry["decision"]
    required = (
        "fewer_failures",
        "rental_failure_rate",
        "return_failure_rate",
        "distance_m",
        "daily_budget",
        "forecast_ready",
    )
    if (
        decision["verdict"] != "통과"
        or not all(decision["F_vs_E"].get(k) is True for k in required)
        or decision["worsened_station_cases"]
    ):
        reasons.append(f"F 검증 {decision['verdict']}")
    if entry["schema"] != 2:
        reasons.append("체크섬이 없는 이전 검증")
    if (_claims(entry.get("region", SEOUL)) / entry["run_id"]).exists():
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


def _check_dates(entry, excluded):
    days = entry["reserved_test_dates"]
    region = entry.get("region", SEOUL)
    records, errors = history(region)
    if errors:
        raise ValueError(
            "읽을 수 없는 일괄 기록이 있어 미사용 여부를 확인할 수 없습니다."
        )
    used = {d.isoformat() for d in excluded}
    for r in records:
        used.update(r["validation_dates"])
        used.update(r.get("test_dates", []))
        for pair in r["policies"].values():
            for record in pair.values():
                used.update(record["spec"]["inputs"]["days"])
    # 일괄 검증에 올리지 않은 로컬 정책 학습일도 미사용 시험에서 제외한다.
    for path in get_region(region).directory("runs").glob("*/step-*/manifest.json"):
        if path.resolve() != path:
            raise ValueError("정책 기록의 경로를 확인하세요.")
        spec = json.loads(path.read_bytes())["spec"]
        get_region(region).check(spec)
        used.update(spec["inputs"]["days"])
    if root(region).exists():
        for p in root(region).iterdir():
            if not p.name.startswith("."):
                used.add(read_manifest(p.name, region)["day"])
    parsed = tuple(date.fromisoformat(d) for d in days)
    check_model_period(entry["model_c"], min(parsed), "최종 시험", independent=True)
    check_model_period(
        entry["model_c"],
        date.fromisoformat(min(entry["validation_dates"])),
        "정책 검증",
    )
    if (
        len(days) != len(set(days))
        or min(days) <= max(entry["validation_dates"])
        or used.intersection(days)
    ):
        raise ValueError("이미 사용한 날짜 또는 모델 선택 월이 포함됐습니다.")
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
            or budget != entry["daily_budget"]
            or code != entry["code_sha256"]
            or get_region(self.region).inputs().average_version
            != entry["average_version"]
            or json.loads(json.dumps(records)) != entry["policies"]
            or json.loads(json.dumps(model)) != entry["model_c"]
        ):
            raise ValueError("검증 시점의 정책·모델·설정·코드와 다릅니다.")
        _check_dates(entry, self.excluded)
        claims = _claims(self.region)
        claims.mkdir(parents=True, exist_ok=True)
        folder = claims / self.key
        try:
            folder.mkdir()
        except FileExistsError as exc:
            raise ValueError("이미 개봉한 최종 시험입니다.") from exc
        self._claimed = True
        frozen = {
            "validation": entry,
            "output": self.output,
            "excluded": [d.isoformat() for d in self.excluded],
        }
        (folder / "candidate.json").write_text(
            json.dumps(frozen, ensure_ascii=False), encoding="utf8"
        )
        for day in sorted(self.days):
            with (claims / f"{day.isoformat()}.lock").open(
                "x", encoding="ascii"
            ) as stream:
                stream.write(self.key)

    def run(self, drive, model_c):
        from ..experiments import run_batch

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
                self.entry["daily_budget"],
                _trial=self,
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
        "--exclude-dates", nargs="*", type=date.fromisoformat, default=[]
    )
    args = parser.parse_args()
    if not args.drive_root:
        parser.error("공유 Drive의 bike-ai 경로가 필요합니다.")
    try:
        candidate = Trial(args.validation, args.exclude_dates, region=args.region)
        import torch

        torch.set_num_threads(2)
        path, result = candidate.run(args.drive_root, args.model_c)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(result["decision"]["verdict"], path / "summary.json")


if __name__ == "__main__":
    main()
