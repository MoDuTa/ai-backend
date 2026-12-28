"""이미 생성한 공통 학습셋에서 동일 설정으로 연속 검증 구간을 평가한다."""

import re
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ai_backend.features.regions import DAEJEON, artifact_path, regional_output
from ai_backend.flows.feature_experiments import enqueue_group
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_state import (
    WorkflowPlan,
    WorkflowRequest,
    prepare_workflow_request,
)
from ai_backend.training.training_settings import RUN_TITLE_LIMIT, validate_run_title


def fold_count(group_id):
    match = re.fullmatch(r"cv(0[2-9]|1[0-2])-[0-9a-f]{32}", group_id or "")
    return int(match[1]) if match else None


def _shift(month, offset):
    year, number = map(int, month.split("-"))
    year, index = divmod(year * 12 + number - 1 + offset, 12)
    if not 1 <= year < 9999:
        raise ValueError("검증 기간 범위를 확인하세요.")
    return f"{year:04d}-{index + 1:02d}"


def _windows(first, count):
    if type(count) is not int or not 2 <= count <= 12:
        raise ValueError("검증 횟수는 2~12 사이의 정수로 선택하세요.")
    if first.unified_revision is None or first.tuning_trials is not None:
        raise ValueError(
            "시계열 검증은 생성된 공통 학습셋과 고정 설정이 필요합니다. 튜닝을 꺼 주세요."
        )
    training, validation = first.months()
    for i in range(count):
        offset = i * len(validation)
        # 대전은 2025-07 이후를 학습에 쓸 수 없어 검증 구간만 이동한다.
        months = (
            training
            if first.region == DAEJEON
            else tuple(_shift(m, offset) for m in training)
        )
        yield replace(
            first,
            training=months,
            start=_shift(first.start, offset),
            end=_shift(first.end, offset),
            pinned_datasets=None if i else first.pinned_datasets,
        )


def _check_window(request, seen):
    report = request.coverage()
    for month, version in report.datasets.items():
        if seen.setdefault(month, version) != version:
            raise ValueError(f"{month} 판본이 변경되었습니다. 다시 미리보기 하세요.")
    selected = request.training_features
    if selected is None:
        selected = report.automatic
    if missing := set(selected) - set(report.automatic):
        raise ValueError("학습·검증 공통 피처 부족 · " + ", ".join(sorted(missing)))
    return replace(request, training_features=selected, pinned_datasets=report.datasets)


def plan_rolling(
    root: Path, request: WorkflowRequest, count: int, title="", description=""
):
    plans, seen = [], {}
    title = validate_run_title(title) or "시계열 검증"
    for index, window in enumerate(_windows(request, count), 1):
        try:
            if plans:
                # 첫 회차의 확정 설정을 유지하고 바뀐 기간의 입력만 다시 확인한다.
                window = replace(
                    plans[0].spec.request,
                    training=window.training,
                    start=window.start,
                    end=window.end,
                    pinned_datasets=None,
                )
                prepared = _check_window(window, seen)
            else:
                group_id = f"cv{count:02d}-{uuid4().hex}"
                prepared = prepare_workflow_request(_check_window(window, seen))
        except (ValueError, OSError) as exc:
            raise ValueError(
                f"{index}회차 검증 {window.start}~{window.end} · {exc}"
            ) from exc
        label = (
            f"CV {index:02d} · {prepared.training[0]}~{prepared.training[-1]}"
            f" → {prepared.start}~{prepared.end} · {title}"
        )
        plans.append(
            WorkflowPlan.from_prepared(
                root,
                prepared,
                title=label[:RUN_TITLE_LIMIT].rstrip(),
                description=description,
                group_id=group_id,
            )
        )
    return tuple(plans)


def enqueue_rolling(queue: WorkflowQueue, plans: tuple[WorkflowPlan, ...]):
    if not plans or fold_count(plans[0].spec.group_id) != len(plans):
        raise ValueError("시계열 검증 전체 회차를 함께 등록하세요.")
    first = plans[0].spec
    root = regional_output(queue.root, first.request.region)
    seen = {}
    for plan, expected in zip(plans, _windows(first.request, len(plans)), strict=True):
        spec = plan.spec
        if (
            plan.job.root != root
            or spec.group_id != first.group_id
            or spec.experiment_id != plan.job.experiment_id
            or spec.request.pinned_datasets is None
            or spec.request
            != replace(expected, pinned_datasets=spec.request.pinned_datasets)
        ):
            raise ValueError("시계열 검증 순서 또는 설정이 다릅니다.")
        _check_window(spec.request, seen)
        if artifact_path(root, plan.job.id).exists():
            raise FileExistsError(f"이미 저장한 실험입니다. {plan.job.id}")
    return enqueue_group(queue, plans, root)
