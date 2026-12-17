"""웹용 메타데이터 조회. 파일 본문은 명시된 설정과 결과 JSON만 읽는다."""

import json
import re
from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from ai_backend.features.drive_catalog import Catalog, safe_pattern
from ai_backend.features.registry import FEATURE_LABELS, SOURCES
from ai_backend.features.sharing_policy import restricted, restricted_file

from .auth import DriveError
from .client import FOLDER
from .training_requests import open_store


def entries(store, parent, pattern=None):
    found = {}
    for item in store._children(parent):
        name = item["name"]
        if (
            name.startswith(".")
            or any(c in name for c in "/\\:")
            or (pattern and not re.fullmatch(pattern, name))
        ):
            continue
        if name in found:
            raise DriveError(f"Drive에서 이름이 중복됩니다 · {name}")
        if item["mimeType"] == FOLDER or not item["mimeType"].startswith(
            "application/vnd.google-apps."
        ):
            found[name] = item
    return found


def lookup(store, parts, *, file=False):
    parent = store.root
    for i, name in enumerate(parts):
        item = entries(store, parent, re.escape(name)).get(name)
        if not item:
            return None
        if (item["mimeType"] == FOLDER) == (file and i == len(parts) - 1):
            raise DriveError("Drive 폴더와 파일 형식을 확인하세요.")
        parent = item["id"]
    return parent


def document(store, file_id):
    if not file_id:
        raise DriveError("공유 파일이 없습니다. 동기화 상태를 확인하세요.")
    try:
        data = json.loads(store._get(file_id, alt="media"))
    except (ValueError, TypeError) as exc:
        raise DriveError("공유 JSON 형식을 확인하세요.") from exc
    if not isinstance(data, dict) or data.get("local_only"):
        raise DriveError("공유 가능한 결과가 아닙니다.")
    return data


def sources(region):
    if region not in {"seoul", "daejeon"}:
        raise DriveError("지원하지 않는 지역입니다.")
    with open_store() as store:
        parts = ("regions", region, "config")
        parent = lookup(store, parts)
        defaults = dict(SOURCES) if region == "seoul" else {}
        catalog = Catalog(defaults, {}, {}, None)
        if parent and "catalog.json" in entries(store, parent):
            catalog = store.catalog(region)
        labels = {**FEATURE_LABELS, **catalog.labels()} if region == "seoul" else {}
        custom = lookup(store, (*parts, "custom_features")) if parent else None
        if custom:
            for name, item in entries(
                store, custom, r"custom_[a-f0-9]{16}\.json"
            ).items():
                recipe = document(store, item["id"])
                if (
                    recipe.get("region", "seoul") == region
                    and isinstance(recipe.get("label"), str)
                    and not restricted(recipe["label"])
                ):
                    labels[name[:-5]] = recipe["label"]
        return catalog.sources, labels


def files(region, source):
    """등록된 표의 경로만 순회한다. 회차별 대량 원본의 탐색량을 제한한다."""
    result = set()
    with open_store() as store:
        cache = {}
        for raw in (source.pattern, *source.additional_patterns):
            pattern = (
                safe_pattern(raw, region).replace("{month}", "*").replace("{year}", "*")
            )
            stack = [(store.root, PurePosixPath(), PurePosixPath(pattern).parts)]
            while stack:
                parent, base, parts = stack.pop()
                if parent not in cache:
                    if len(cache) >= 160:
                        raise DriveError(
                            "조회할 하위 폴더가 너무 많습니다. 더 좁은 경로를 선택하세요."
                        )
                    cache[parent] = entries(store, parent)
                part = parts[0]
                if part == "**" and len(parts) > 1:
                    stack.append((parent, base, parts[1:]))
                for name, item in cache[parent].items():
                    if not fnmatchcase(name, part):
                        continue
                    path = base / name
                    if item["mimeType"] == FOLDER:
                        if len(parts) > 1 or part == "**":
                            stack.append(
                                (item["id"], path, parts if part == "**" else parts[1:])
                            )
                    elif len(parts) == 1 and not restricted_file(path):
                        result.add(path.as_posix())
                        if len(result) > 5000:
                            raise DriveError(
                                "조회 결과가 5,000개를 초과했습니다. 기간별로 분리해 주세요."
                            )
    return sorted(result)


def model_list():
    from ai_backend.training.training_settings import ALGORITHM_LABELS

    from .job_schema import MODEL_PATTERN

    items = {}
    with open_store() as store:
        folder = lookup(store, ("models",))
        if not folder:
            return {}
        for algorithm, group in entries(store, folder).items():
            if algorithm not in ALGORITHM_LABELS or group["mimeType"] != FOLDER:
                continue
            for name, item in entries(store, group["id"], MODEL_PATTERN).items():
                if item["mimeType"] == FOLDER:
                    items[algorithm + "/" + name] = (
                        f"{ALGORITHM_LABELS[algorithm]} · {name}"
                    )
    return dict(sorted(items.items(), key=lambda x: x[0].split("/")[1], reverse=True))


def model_report(keys):
    from ai_backend.features.sharing_policy import run_local_only
    from ai_backend.training.training_settings import MODEL_ALGORITHMS

    from .job_schema import MODEL_PATTERN

    if not 1 <= len(keys) <= 5:
        raise ValueError("조회 범위를 확인하세요.")
    results = []
    with open_store() as store:
        for key in keys:
            algorithm, run_id = key.split("/")
            if algorithm not in MODEL_ALGORITHMS or not re.fullmatch(
                MODEL_PATTERN, run_id
            ):
                raise ValueError("잘못된 모델 선택")
            parent = lookup(store, ("models", algorithm, run_id, "artifacts"))
            if not parent:
                raise DriveError("모델 동기화가 완료되지 않았습니다.")
            files = entries(store, parent)
            info = document(store, files.get("manifest.json", {}).get("id"))
            scores = document(store, files.get("metrics.json", {}).get("id"))
            if (
                info.get("algorithm") != algorithm
                or info.get("run_id") != run_id
                or scores.get("run_id") != run_id
                or scores.get("profile") != info.get("profile")
                or run_local_only(info)
            ):
                raise DriveError("모델과 평가 기록의 버전 또는 공유 범위를 확인하세요.")
            results.append((info, scores))
    return results


def browse(region, relative):
    """전체 Drive를 순회하지 않고 선택한 하위 폴더 한 곳만 조회한다."""
    roots = ["raw", "processed"] if region == "seoul" else []
    if region not in ("seoul", "daejeon"):
        raise ValueError("지원하지 않는 지역")
    roots.extend(f"regions/{region}/{kind}" for kind in ("raw", "processed"))
    if not relative:
        return roots, []
    if not any(relative == x or relative.startswith(x + "/") for x in roots):
        raise ValueError("원본·정제 폴더를 선택하세요.")
    safe_pattern(relative + "/table.csv", region)
    with open_store() as store:
        folder = lookup(store, PurePosixPath(relative).parts)
        if not folder:
            raise DriveError("공유 폴더가 없습니다.")
        folders = []
        names = []
        for name, item in entries(store, folder).items():
            path = relative + "/" + name
            try:
                if item["mimeType"] == FOLDER:
                    safe_pattern(path + "/table.csv", region)
                    folders.append(path)
                elif path.lower().endswith(
                    (
                        ".csv",
                        ".parquet",
                        ".csv.gz",
                        ".json",
                        ".json.gz",
                        ".zip",
                        ".xlsx",
                    )
                ):
                    safe_pattern(path, region)
                    names.append(path)
            except ValueError:
                continue
    return sorted(folders), sorted(names)


def dataset_detail(profile, month):
    from .job_schema import MONTH_PATTERN, PROFILE_PATTERN

    if not re.fullmatch(PROFILE_PATTERN, profile) or not re.fullmatch(
        MONTH_PATTERN, month
    ):
        raise ValueError("피처 조합과 월을 선택하세요.")
    with open_store() as store:
        folder = lookup(store, ("training_sets", profile, month))
        if not folder:
            raise DriveError("월별 학습셋이 없습니다.")
        items = entries(store, folder)
        info = document(store, items.get("manifest.json", {}).get("id"))
        if info.get("month") != month or restricted(profile):
            raise DriveError("공유 식별자 또는 학습셋 기준 월을 확인하세요.")
        result = {
            k: info[k]
            for k in (
                "month",
                "dataset_id",
                "feature_groups",
                "feature_columns",
                "target_basis",
                "feature_rows",
                "target_rows",
            )
            if k in info
        }
        if "quality.json" in items:
            quality = document(store, items["quality.json"]["id"])
            if info.get("dataset_id") and info["dataset_id"] != quality.get(
                "dataset_id"
            ):
                raise DriveError("학습셋과 품질 보고서의 버전이 다릅니다.")
            result["quality"] = quality
        return result
