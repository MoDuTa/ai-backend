"""대시보드 서버에서만 복구 워크플로우를 시작하고 해당 실행의 결과를 읽는다."""

import io
import json
import os
import re
import zipfile
from datetime import datetime

import requests

from ai_backend.collection.recovery import LABELS, check_dates
from ai_backend.collection.sources import KST
from ai_backend.drive.auth import DriveError
from ai_backend.ui.recovery_queue import (
    DispatchRejected,
    RecoveryQueue,
    RunNotFound,
    run_created_at,
)

REMOTE_QUEUE = RecoveryQueue()
API = "https://api.github.com/repos/MoDuTa/ai-backend/actions"
WORKFLOW = "recover-collection.yml"
TOKEN = "MODUTA_RECOVERY_TOKEN"
LIMIT = 8 * 1024 * 1024


class _MissingArtifact(ValueError):
    """목록 조회 이후 삭제되거나 만료된 보고서."""


def _request(path, payload=None):
    token = os.getenv(TOKEN, "").strip()
    if not token:
        raise ValueError(
            f"복구하려면 로컬 .env에 {TOKEN}을 설정하고 대시보드를 다시 시작하세요."
        )
    try:
        response = requests.request(
            "POST" if payload else "GET",
            API + path,
            json=payload,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2026-03-10",
            },
            timeout=15,
            allow_redirects=False,
        )
    except requests.RequestException:
        raise ValueError(
            "GitHub 연결 오류입니다. 재요청 전에 Actions 실행 이력을 확인하세요."
        ) from None
    if payload and response.status_code in (400, 401, 403, 404, 422, 429):
        raise DispatchRejected(
            f"GitHub가 복구 요청을 거절했습니다 (HTTP {response.status_code}). 토큰과 워크플로우 설정을 확인하세요."
        )
    if response.status_code in (401, 403):
        raise ValueError(
            "토큰 만료 여부와 ai-backend의 Actions 읽기·쓰기 권한을 확인하세요."
        )
    if path.endswith("/zip") and response.status_code in (404, 410):
        raise _MissingArtifact("복구 보고서가 삭제되었거나 만료됐습니다.")
    if response.status_code == 404:
        if payload is None and re.fullmatch(r"/runs/[0-9]+", path):
            raise RunNotFound(
                "복구 실행을 찾을 수 없습니다. Actions 이력과 접근 권한을 확인하세요."
            )
        raise ValueError(
            "develop에 복구 워크플로우가 배포됐는지, 저장소 접근 권한이 있는지 확인하세요."
        )
    if response.status_code == 302 and path.endswith("/zip"):
        return response.headers["Location"]
    if response.status_code != 200:
        raise ValueError(
            f"GitHub 응답 오류 (HTTP {response.status_code}). Actions 실행 이력을 확인하세요."
        )
    return response.json()


def dispatch(start, end, operator=None, operators=frozenset()):
    check_dates(start, end, datetime.now(KST).date())
    if operator is not None:
        return REMOTE_QUEUE.submit(
            _request,
            WORKFLOW,
            os.getenv(TOKEN, "").strip(),
            start,
            end,
            operator,
            operators,
        )
    data = _request(
        f"/workflows/{WORKFLOW}/dispatches",
        {"ref": "develop", "inputs": {"start": str(start), "end": str(end)}},
    )
    return int(data["workflow_run_id"])


def _download(url):
    # 서명된 임시 다운로드 주소에는 GitHub 토큰을 전달하지 않는다.
    if not url.startswith("https://"):
        raise ValueError("잘못된 보고서 주소입니다.")
    try:
        with requests.get(url, timeout=20, stream=True) as response:
            if response.status_code in (404, 410):
                raise _MissingArtifact("복구 보고서가 삭제되었거나 만료됐습니다.")
            response.raise_for_status()
            data = io.BytesIO()
            for chunk in response.iter_content(65536):
                data.write(chunk)
                if data.tell() > LIMIT:
                    raise ValueError("보고서 크기 제한을 초과했습니다.")
        with zipfile.ZipFile(data) as archive, archive.open("recovery.json") as report:
            return json.loads(report.read(LIMIT + 1))
    except _MissingArtifact:
        raise
    except (
        requests.RequestException,
        zipfile.BadZipFile,
        KeyError,
        OSError,
        ValueError,
    ):
        raise ValueError(
            "복구 보고서를 읽지 못했습니다. Actions 실행 요약을 확인하세요."
        ) from None


def _merge_weather(report, recent):
    if recent.get("status") == "lookup_failed":
        raise ValueError(recent["message"])
    if recent.get("part") != "recent" or any(
        not report.get(k) or report[k] != recent.get(k)
        for k in ("start", "end", "planned_at_kst")
    ):
        raise ValueError(
            "기간과 최근 기상 복구 보고서의 기준 시각 또는 날짜가 다릅니다."
        )
    if report["remaining"].keys() & recent["remaining"].keys():
        raise ValueError("두 보고서의 누락 파일이 중복됩니다.")
    for name, counts in recent["groups"].items():
        if name not in {
            label for key, label in LABELS.items() if key.startswith("weather/")
        }:
            raise ValueError("기상 보고서의 수집 항목을 확인하세요.")
        current = report["groups"].setdefault(name, {})
        for key, value in counts.items():
            current[key] = current.get(key, 0) + value
    report["remaining"].update(recent["remaining"])
    report["recent_weather_checked"] = True


def _artifacts(path):
    result = _request(path + "/artifacts")
    files = list(result["artifacts"])
    page = 1
    while len(files) < result.get("total_count", len(files)):
        page += 1
        extra = _request(f"{path}/artifacts?page={page}")["artifacts"]
        if not extra:
            raise ValueError("복구 보고서 목록이 불완전합니다.")
        files.extend(extra)
    return {file["name"]: file for file in files}


def _report(file):
    if file["expired"]:
        raise ValueError("복구 보고서 보관 기간이 만료됐습니다.")
    report = _download(_request(f"/artifacts/{int(file['id'])}/zip"))
    if report.get("status") == "lookup_failed":
        raise ValueError(report["message"])
    return report


def _previous_part(files, run_id, attempt, part, current):
    # 이번 차수에 없는 부분만 이전 차수에서 찾는다. 다른 실행·계획의 결과는 합치지 않는다.
    suffix = "-recent" if part == "recent" else ""
    pattern = re.compile(rf"recovery-{int(run_id)}-([1-9][0-9]*){suffix}")
    candidates = {
        int(match[1]): file
        for name, file in files.items()
        if (match := pattern.fullmatch(name))
        and int(match[1]) < attempt
        and not file["expired"]
    }
    for number in sorted(candidates, reverse=True):
        file = candidates[number]
        try:
            report = _download(_request(f"/artifacts/{int(file['id'])}/zip"))
        except _MissingArtifact:
            continue
        if report.get("part") != part or report.get("status") == "lookup_failed":
            continue
        if any(
            not current.get(k) or current[k] != report.get(k)
            for k in ("start", "end", "planned_at_kst")
        ):
            continue
        if any(g.get("failed") or g.get("deferred") for g in report["groups"].values()):
            continue
        return report
    label = "최근 기상" if part == "recent" else "기간"
    raise ValueError(f"같은 계획의 성공한 {label} 복구 보고서가 없습니다.")


def status(run_id, queue: RecoveryQueue | None = None):
    run_id = int(run_id)
    path = f"/runs/{run_id}"
    run = _request(path)
    if run["status"] != "completed":
        return (
            "Drive 대조·수집·업로드 확인 중"
            if run["status"] == "in_progress"
            else "GitHub 실행 대기 중"
        ), None
    warning = ""
    if queue is not None:
        # 보고서 만료나 다운로드 오류와 관계없이 실행 자체는 종료됐다.
        if int(run["id"]) != run_id:
            raise ValueError("복구 실행 ID를 확인하세요.")
        created = run_created_at(run)
        try:
            queue.record_completion(run_id, created)
        except (DriveError, OSError, ValueError):
            # GitHub 보고서가 있어도 Drive 접수 보호는 그대로 유지한다.
            warning = (
                " · 경고 · Drive 완료 기록 저장 미확인. Actions 실행 이력을 유지하세요."
            )
    try:
        report = _completed_report(path, run_id, int(run["run_attempt"]))
    except ValueError as exc:
        if warning:
            raise ValueError(f"{exc}{warning}") from exc
        raise
    message = (
        "복구 검사 완료"
        if run["conclusion"] == "success"
        else "일부 실패 · 상세 내역 확인 필요"
    )
    return message + warning, report


def _completed_report(path, run_id, attempt):
    name = f"recovery-{run_id}-{attempt}"
    files = _artifacts(path)
    period_file = files.get(name)
    recent_file = files.get(name + "-recent")
    if period_file:
        report = _report(period_file)
        if report.get("part") == "period":
            recent = (
                _report(recent_file)
                if recent_file
                else _previous_part(files, run_id, attempt, "recent", report)
            )
            _merge_weather(report, recent)
    elif recent_file:
        recent = _report(recent_file)
        report = _previous_part(files, run_id, attempt, "period", recent)
        _merge_weather(report, recent)
    else:
        raise ValueError(
            "복구 결과가 없습니다. Actions에서 실행 오류나 취소 여부를 확인하세요."
        )
    if not set(report["groups"]).issubset(LABELS.values()):
        raise ValueError("보고서의 수집 항목이 올바르지 않습니다.")
    return report
