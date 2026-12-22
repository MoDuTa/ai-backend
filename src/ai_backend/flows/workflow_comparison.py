"""같은 지역의 대기열 실험과 로컬 모델의 학습 시 검증 기록을 연결한다."""

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ai_backend.features.regions import DAEJEON, artifact_path, regional_output
from ai_backend.flows.workflow_queue import QueueEntry, WorkflowQueue
from ai_backend.flows.workflow_state import WorkflowRecord
from ai_backend.training import daejeon_policy
from ai_backend.training.model_catalog import read_model_run, read_report


@dataclass(frozen=True)
class ExperimentResult:
    entry: QueueEntry
    status: str
    groups: tuple[str, ...] | None = None
    columns: int | None = None
    metric: str = "mae"
    seconds: float | None = None
    report: dict | None = None
    versions: tuple[tuple[str, str, str], ...] = ()
    issue: str = ""


def _result(root: Path, models: Path, entry: QueueEntry) -> ExperimentResult:
    row = ExperimentResult(entry, entry.status)
    try:
        job = WorkflowRecord(root, entry.workflow_id)
        artifact_path(root, job.id, "workflow.json")
        data = job.read()
        spec = job.experiment(data)
        req = spec.request
        if (
            spec.group_id != entry.group_id
            or spec.experiment_id != entry.experiment_id
            or req.region != entry.region
            or req.algorithm != entry.algorithm
        ):
            raise ValueError
        groups = (
            req.features if req.training_features is None else req.training_features
        )
        row = replace(row, groups=tuple(groups), metric=req.selection_metric)
        # 취소·실패한 기록도 이후 '이어 실행'으로 완료될 수 있다.
        if data["status"] != "completed":
            if entry.status == "completed":
                raise ValueError
            return row
        row = replace(row, status="completed")
        if req.model_root.resolve() != models.resolve():
            return replace(row, issue="모델 저장 위치가 다름")
        # 게시 때 검증된 모델의 메타데이터만 읽는다. 원본·학습 행렬·모델 본문은 읽지 않는다.
        model = read_model_run(artifact_path(models, job.model_id), "워크플로우")
        meta = model.manifest
        # 구버전 모델에는 이 항목이 없다. 새 모델은 지표와 대기열 모두에 일치해야 한다.
        if "workflow_experiment" in meta and meta["workflow_experiment"] != {
            "experiment_id": entry.experiment_id,
            "group_id": entry.group_id,
        }:
            raise ValueError
        if (
            meta.get("run_id") != job.model_id
            or model.region != entry.region
            or model.algorithm != req.algorithm
            or model.horizon != req.horizon
            or model.profile != req.profile
            or model.training_features != req.training_features
            or (model.training_months, model.validation_months) != req.months()
            or meta.get("evaluation_kind") != "training_validation"
        ):
            raise ValueError
        report = read_report(
            model.artifact_dir / "metrics.json",
            model.profile,
            region=entry.region,
            expected_run_id=job.model_id,
        )
        if (
            not report
            or report["max_minutes"] != req.max_minutes
            or report.get("evaluation_kind") != "training_validation"
            or (
                req.region == DAEJEON
                and report["target_basis"] != daejeon_policy.BASES[req.target_policy]
            )
        ):
            raise ValueError
        train = data["steps"]["train"]
        seconds = train.get("seconds")
        if (
            train["status"] != "completed"
            or type(seconds) not in (float, int)
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            seconds = None
        # 학습 월까지 같은 판본인지 확인한다. 검증 표본은 기존 순위 검사에서 다시 확인한다.
        versions = []
        for purpose, months in (
            ("training", model.training_months),
            ("validation", model.validation_months),
        ):
            for month in months:
                digest = data["steps"][f"quality:{month}"]["message"]
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError
                versions.append((f"{model.profile}/{month}", purpose, digest))
        saved = [(d["name"], d["context"], d["sha256"]) for d in meta["datasets"]]
        if sorted(versions) != sorted(saved):
            raise ValueError
        # 비교 화면에는 모델별 진단과 시간대별 재고 분석 전체를 상주시킬 필요가 없다.
        fields = (
            "max_minutes",
            "evaluation_kind",
            "evaluation_months",
            "period_issue",
            "profile",
            "target_basis",
            "overall",
            "monthly",
            "comparison_context",
            "selection_unavailable_reason",
        )
        return replace(
            row,
            columns=len(model.columns),
            seconds=seconds,
            report={k: report[k] for k in fields if k in report},
            versions=tuple(versions),
        )
    except (OSError, KeyError, TypeError, AttributeError, ValueError, OverflowError):
        return replace(row, issue="실행·모델·검증 기록 확인 필요")


def group_results(queue: WorkflowQueue, models: Path, region: str, group_id: str):
    # 첫 등록 순서(기본 기준 실험)는 유지하면서 같은 실행의 최신 차수만 사용한다.
    latest = {
        item.workflow_id: item
        for item in queue.entries(region=region, group_id=group_id)
    }
    root = regional_output(queue.root, region)
    model_root = regional_output(models, region)
    return tuple(_result(root, model_root, entry) for entry in latest.values())
