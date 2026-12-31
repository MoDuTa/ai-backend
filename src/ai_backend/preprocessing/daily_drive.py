"""GitHub Actions용 Drive 전송. 정제 실행과 모델 채점을 분리한다."""

import argparse
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.core.paths import RegionPaths
from ai_backend.features.realtime_holdout import _inputs
from ai_backend.preprocessing.realtime_daily import (
    DAY,
    MODELS,
    completed_day,
    model_folder,
    prepare_day,
)


@dataclass(frozen=True)
class Drive:
    config: Path
    folder_id: str

    def run(self, *args, capture=False):
        return subprocess.run(
            [
                "rclone",
                *map(str, args),
                "--config",
                str(self.config),
                "--drive-root-folder-id",
                self.folder_id,
                "--retries",
                "3",
                "--low-level-retries",
                "6",
                "--transfers",
                "8",
            ],
            check=True,
            stdout=subprocess.PIPE if capture else None,
            encoding="utf8" if capture else None,
        )

    def mirror_directories(self, layout: Path, candidates: tuple[str, ...]):
        """허용한 경로와 상위 폴더만 조회해 로컬 경로 선택에 필요한 구조를 재현한다."""
        parts = [name.split("/") for name in candidates]
        folders = {
            "/".join(path[:i]) for path in parts for i in range(1, len(path) + 1)
        }
        filters = [
            arg for name in sorted(folders) for arg in ("--filter", f"+ /{name}/")
        ]
        listing = self.run(
            "lsf",
            "gdrive:",
            "--dirs-only",
            "--recursive",
            "--max-depth",
            str(max(map(len, parts))),
            *filters,
            "--filter",
            "- **",
            capture=True,
        ).stdout.splitlines()
        for name in candidates:
            if f"{name}/" in listing:
                (layout / name).mkdir(parents=True, exist_ok=True)

    def seoul_evaluation(self) -> Path:
        with TemporaryDirectory() as temp:
            layout = Path(temp)
            self.mirror_directories(
                layout,
                (
                    "evaluation/seoul",
                    "regions/seoul/evaluation",
                    "regions/seoul/processed",
                ),
            )
            return RegionPaths(layout).evaluation.relative_to(layout)

    def fetch(self, folder, patterns):
        # 경로를 직접 지정하고 다른 원본·모델·로컬 전용 고도는 가져오지 않는다.
        filters = [x for pattern in patterns for x in ("--include", "/" + pattern)]
        self.run("copy", "gdrive:", folder, *filters)

    def publish(self, folder, paths):
        # 원본이나 이전 판본은 건드리지 않는다. 업로드 후 내려받아 내용도 대조한다.
        if not paths:
            raise ValueError("게시할 파일이 없습니다.")
        listing = folder.parent / "publish-files.txt"
        listing.write_text(
            "".join(
                path.relative_to(folder).as_posix() + "\n" for path in sorted(paths)
            ),
            encoding="utf8",
        )
        args = (folder, "gdrive:", "--files-from-raw", listing)
        self.run("copy", *args, "--no-traverse", "--immutable", "--checksum")
        self.run("check", *args, "--one-way", "--download")


def source_patterns(day):
    previous = day - DAY
    return [
        *(f"{city}/inventory/{day}/*.json.gz" for city in MODELS),
        *(f"{city}/inventory/{previous}/2350.json.gz" for city in MODELS),
        f"weather/observation/{previous}/2300/*.json.gz",
        f"weather/observation/{day}/*/*.json.gz",
        # 자정 반납과 익일 보정. 대여일을 기준으로 전날과 당일의 응답만 받는다.
        *(
            f"seoul/rental_history/{received}/*/{rented:%Y%m%d}_??.json.gz"
            for rented in (previous, day)
            for received in (rented, rented + DAY)
        ),
    ]


def reference_patterns(reference, day, models):
    # 다운로드 전에는 어느 달력 경로가 원격에 있는지 알 수 없다.
    patterns = {
        f"{base}/calendar/holiday/{day.year}.json" for base in ("raw", "common")
    }
    for city in MODELS:
        root = model_folder(city, models[city])
        files = _inputs(reference, city, day.year)
        patterns.update(p.relative_to(reference).as_posix() for p in files.values())
        tiles = files["raw_info"].parent.relative_to(reference).as_posix()
        patterns.add(f"{tiles}/*.hgt.zip")
        for sub in ("", "artifacts/"):
            patterns.add(f"{root}/{sub}manifest.json")
            for ext in ("txt", "json", "cbm", "ubj", "skops"):
                patterns.add(f"{root}/{sub}*.{ext}")
    return sorted(patterns)


def publish_day(raw_drive, team_drive, output):
    """피처의 게시가 확인된 뒤에만 대시보드 목록에 실측 평가셋을 노출한다."""
    # 빈 작업 폴더에 생성된 서울 묶음만 옮긴다. 원격 기존 파일은 이동하지 않는다.
    staged = RegionPaths(output).evaluation
    destination = output / team_drive.seoul_evaluation()
    if staged != destination and staged.is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(destination)
    daily = sorted((output / "processed/daily").glob("*/*/*.parquet"))
    raw_drive.publish(output, daily)
    team_drive.publish(
        output,
        list(output.rglob("inventory.parquet"))
        + list(output.rglob("features.parquet")),
    )
    team_drive.publish(
        output, list(output.rglob("realtime-features-v1/rf-*/*/manifest.json"))
    )
    team_drive.publish(
        output, list(output.rglob("realtime-inventory-v1/rt-*/manifest.json"))
    )
    raw_drive.publish(
        output, list((output / "processed/daily").glob("*/*/quality.json"))
    )


def run_daily(raw_drive, team_drive, day, models, *, dry_run=False):
    with TemporaryDirectory() as temp:
        workspace = Path(temp)
        raw = workspace / "raw"
        reference = workspace / "reference"
        output = workspace / "out"
        reference.mkdir()
        raw.mkdir()
        print(f"{day} · 기준판과 선택 모델 다운로드", flush=True)
        # 서울 자료는 종류별로 이전할 수 있다. 같은 폴더에서 다운로드와 피처 경로를 결정한다.
        team_drive.mirror_directories(
            reference,
            (
                "raw/terrain",
                "regions/seoul/raw/terrain",
                "processed/bike/seoul",
                "regions/seoul/processed/bike",
                "processed/weather",
                "regions/seoul/processed/weather",
            ),
        )
        team_drive.fetch(reference, reference_patterns(reference, day, models))
        for city in MODELS:
            folder = reference / models[city]
            if not any(
                (folder / p).is_file()
                for p in ("manifest.json", "artifacts/manifest.json")
            ):
                raise FileNotFoundError(
                    f"{city} 모델 경로와 bike-ai 읽기 권한을 확인하세요."
                )
        print(f"{day} · 재고·실황·대여 이력 다운로드", flush=True)
        raw_drive.fetch(raw, source_patterns(day))
        quality = prepare_day(raw, reference, output, day, models)
        for region, report in quality["regions"].items():
            print(
                f"{region} · 재고 {report['slots']}/144회 · 피처 {report['rows']:,}행 · 미확보 {len(report['unavailable_columns'])}열"
            )
            if report["missing_slots"]:
                print(f"::warning::{region} 재고 {report['missing_slots']}회 미확인")
        if (
            quality["weather"]["missing_hours"]
            or quality["seoul_history"]["missing_rental_hours"]
        ):
            print(
                "::warning::기상 또는 서울 대여 이력에 누락 시간이 있습니다. 일별 품질표를 확인하세요."
            )
        if not dry_run:
            publish_day(raw_drive, team_drive, output)
            print(f"{day} · Drive 게시 및 재확인 완료")
        else:
            print("시험 실행 완료 · 업로드 생략")
        return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    team_id = os.environ.get("BIKE_AI_FOLDER_ID", "").strip()
    raw_id = os.environ["DRIVE_FOLDER_ID"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{10,}", team_id) or team_id == raw_id:
        raise ValueError("실시간 원본과 별개인 BIKE_AI_FOLDER_ID를 지정하세요.")
    models = {
        city: model_folder(city, os.environ.get(city.upper() + "_DAILY_MODEL"))
        for city in MODELS
    }
    run_daily(
        Drive(Path(os.environ["RCLONE_CONFIG"]), raw_id),
        Drive(Path(os.environ["BIKE_AI_RCLONE_CONFIG"]), team_id),
        completed_day(args.date),
        models,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
