"""같은 월별 학습셋 위에서 입력 피처만 바꾸는 실험 묶음."""

from contextlib import ExitStack
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.regions import DAEJEON, artifact_path, regional_output
from ai_backend.features.registry import DAEJEON_LABELS, FEATURE_LABELS
from ai_backend.flows.workflow_queue import QueueEntry, WorkflowQueue
from ai_backend.flows.workflow_state import (
    WorkflowPlan,
    WorkflowRequest,
    prepare_workflow_request,
)
from ai_backend.training.feature_selection import training_groups
from ai_backend.training.training_settings import RUN_TITLE_LIMIT, validate_run_title

FEATURE_MODES = ("drop-one", "add-one", "all")
MAX_EXPERIMENTS = 64


def plan_summary(request: WorkflowRequest, count: int) -> str:
    final = request.horizon.model_count * count
    if request.tuning_trials is None:
        return f"실험 {count}개 · 모델 {final}개"
    trials = request.tuning_trials * count
    return (
        f"실험 {count}개 · 조합별 {request.tuning_trials} Trial · "
        f"탐색 최대 {trials * request.horizon.model_count}회 + 최종 모델 {final}개 · "
        f"최대 {final * (request.tuning_trials + 1)}회 학습"
    )


def _variants(request: WorkflowRequest, mode: str, vary: tuple[str, ...] | None):
    """기준 조합을 먼저 내보낸다. 후보가 아닌 피처는 모든 실험에 고정한다."""
    if mode not in FEATURE_MODES:
        raise ValueError("피처 조합 방식을 확인하세요.")
    available = training_groups(request.features, request.region)
    pool = available if request.training_features is None else request.training_features
    candidates = pool if vary is None else training_groups(vary, request.region, pool)
    if not candidates:
        raise ValueError("비교할 피처를 한 개 이상 선택하세요.")
    # 모든 부분집합을 만들기 전 개수를 검사한다. 큰 요청을 잘라서 등록하지 않는다.
    n = len(candidates)
    count = 2**n if mode == "all" else n + 1
    if count > MAX_EXPERIMENTS:
        raise ValueError(
            f"실험은 한 번에 최대 {MAX_EXPERIMENTS}개입니다. 비교할 피처를 줄이세요."
        )
    fixed = set(pool).difference(candidates)
    labels = DAEJEON_LABELS if request.region == DAEJEON else FEATURE_LABELS
    if mode == "drop-one":
        yield "기준", pool
        for key in candidates:
            yield f"{labels.get(key, key)} 제외", tuple(k for k in pool if k != key)
        return

    yield "기준", tuple(sorted(fixed))
    maximum = 1 if mode == "add-one" else n
    for size in range(1, maximum + 1):
        for added in combinations(candidates, size):
            names = " + ".join(labels.get(k, k) for k in added)
            yield f"{names} 추가", tuple(sorted(fixed.union(added)))


def plan_feature_experiments(
    root: Path,
    request: WorkflowRequest,
    *,
    mode: str,
    vary: tuple[str, ...] | None = None,
    title: str = "",
    description: str = "",
    group_id: str | None = None,
) -> tuple[WorkflowPlan, ...]:
    """화면과 CLI가 같은 미리보기를 사용한다. 대기열과 워크플로우는 아직 쓰지 않는다."""
    variants = list(_variants(request, mode, vary))
    title = validate_run_title(title) or "피처 비교"
    prepared = prepare_workflow_request(request)
    plans = []
    for index, (label, groups) in enumerate(variants, 1):
        # 긴 사용자 제목이나 피처명도 묶음 안에서 번호가 사라지지 않게 한다.
        name = f"{index:02d} · {title} · {label}"
        if len(name) > RUN_TITLE_LIMIT:
            name = name[: RUN_TITLE_LIMIT - 1] + "…"
        plan = WorkflowPlan.from_prepared(
            root,
            replace(prepared, training_features=groups),
            title=name,
            description=description,
            group_id=group_id,
        )
        group_id = plan.spec.group_id
        plans.append(plan)
    return tuple(plans)


def enqueue_feature_experiments(
    queue: WorkflowQueue, plans: tuple[WorkflowPlan, ...]
) -> list[QueueEntry]:
    """미리 본 명세를 그대로 저장하고 기존 FIFO 대기열에 한 트랜잭션으로 등록한다."""
    if not 1 <= len(plans) <= MAX_EXPERIMENTS:
        raise ValueError(f"실험은 1~{MAX_EXPERIMENTS}개를 등록하세요.")
    first = plans[0].spec
    root = regional_output(queue.root, first.request.region)
    seen = set()
    for plan in plans:
        spec = plan.spec
        groups = spec.request.training_features
        if (
            plan.job.root != root
            or spec.experiment_id != plan.job.experiment_id
            or spec.group_id != first.group_id
            or groups is None
            or groups in seen
            or spec.request != replace(first.request, training_features=groups)
        ):
            raise ValueError("같은 실험 그룹의 서로 다른 피처 조합만 등록하세요.")
        seen.add(groups)
        if artifact_path(root, plan.job.id).exists():
            raise FileExistsError(f"이미 저장한 실험입니다. {plan.job.id}")

    # 중간에 파일 쓰기가 실패해도 미완성 그룹이 재개 목록에 나타나지 않게 한다.
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".group-") as folder:
        staging = Path(folder)
        for plan in plans:
            draft = replace(plan.job, root=staging)
            replace(plan, job=draft).save()
        # 이 호출에서 이동을 마친 폴더만 역순으로 복원한다. SQLite 등록까지
        # 성공하면 롤백을 해제하고, 실패하면 임시 폴더와 함께 정리한다.
        with ExitStack() as rollback:
            for plan in plans:
                source = staging / plan.job.id
                target = plan.job.path.parent
                source.rename(target)
                rollback.callback(target.replace, source)
            entries = queue.enqueue_many(plan.job for plan in plans)
            rollback.pop_all()
            return entries
