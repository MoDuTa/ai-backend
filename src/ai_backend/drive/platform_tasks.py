"""Worker 전용. 허용한 작업만 실행하고 로컬 경로는 요청으로 받지 않는다."""

from pathlib import PurePosixPath

from ai_backend.features.drive_catalog import safe_pattern
from ai_backend.training.worker_model import inside

from .job_schema import Build, Preview, Register


def source_path(root, relative, region):
    safe_pattern(relative, region)
    if (
        any(c in relative for c in "*?[]{}")
        or PurePosixPath(relative).as_posix() != relative
    ):
        raise ValueError("잘못된 파일 선택")
    path = inside(root, root / relative)
    if not path.is_file():
        raise ValueError("동기화된 파일이 없습니다.")
    from ai_backend.features.sharing_policy import (
        SRTM_REPORTS,
        SRTM_TABLES,
        restricted_file,
        srtm_local_only,
    )

    if restricted_file(path.relative_to(root)) or path != root / relative:
        raise ValueError("공유할 수 없는 파일입니다.")
    if relative in SRTM_TABLES | SRTM_REPORTS:
        from ai_backend.preprocessing.seoul_srtm import RAW

        area = root if region == "seoul" else root / "regions" / region
        reports = (path.with_name("manifest.json"), area / RAW / "manifest.json")
        # 등록된 공개 제품 경로라도 원본 또는 정제본에 명시된 제한은 우선한다.
        reports = tuple(inside(root, p) for p in reports)
        if not all(p.is_file() for p in reports):
            raise ValueError(
                "SRTM 원본·정제본의 manifest.json 동기화 후 다시 요청하세요."
            )
        if srtm_local_only(reports):
            raise ValueError("로컬 전용 자료")
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        from ai_backend.features.sharing_policy import restricted

        schema = pq.read_schema(path)
        if (schema.metadata or {}).get(b"local_only", b"").lower() in (
            b"true",
            b"1",
        ) or any(restricted(name) for name in schema.names):
            raise ValueError("로컬 전용 자료")
    return path


def build(worker, task, notify):
    from ai_backend.features.build_monthly_dataset import build_monthly_dataset
    from ai_backend.features.dataset_sharing import publish_monthly_dataset

    root = (
        worker.models.parent / "remote_jobs" / worker.active.request.job_id / "datasets"
    )
    result = {}
    for i, month in enumerate(task.months):

        def report(stage, i=i, month=month):
            name = ("입력 검사", "피처 생성", "정답 생성", "품질 검사", "저장")[
                stage.value - 1
            ]
            notify(
                2 + int(96 * (i + (stage.value - 1) / 5) / len(task.months)),
                f"{month} · {name}",
            )

        rows, targets = build_monthly_dataset(
            worker.drive, root, month, task.features, progress=report
        )
        (folder,) = root.glob(f"features-*/{month}")
        shared = publish_monthly_dataset(folder, root, worker.drive)
        result[month] = {
            "profile": shared.parent.name,
            "rows": rows,
            "targets": targets,
        }
    return {"months": result}


def tune(worker, task, notify):
    from ai_backend.flows.tuning_pipeline import run_tuning_flow
    from ai_backend.training.run_history import Operator
    from ai_backend.training.study_sharing import publish_study
    from ai_backend.training.train_model_c import Selection
    from ai_backend.training.tuning_space import tuning_space_from_config
    from ai_backend.training.worker_model import checked_inputs

    spec = task.training
    spec.check_submission()
    notify(5, "튜닝 입력 버전 확인")
    datasets, expected = checked_inputs(
        spec, worker.drive, worker.store.input_versions(spec)
    )
    space = tuning_space_from_config(spec.algorithm, task.space)
    notify(12, f"Optuna · {task.trials}회 탐색 진행 중")
    report = run_tuning_flow(
        datasets,
        Selection(
            spec.profile,
            spec.training_months,
            spec.validation_months[0],
            spec.validation_months[-1],
        ),
        space,
        storage_dir=worker.models.parent / "optuna",
        n_trials=task.trials,
        selection_metric=spec.metric,
        tracking_dir=worker.tracking,
        operator=Operator(worker.active.request.operator_id),
        expected_datasets=expected,
    )
    notify(95, "공유 Study 저장")
    digest = publish_study(worker.drive, report)
    ranking = report["ranking"]
    best = next(t for t in report["trials"] if t["number"] == ranking[0]["trial"])
    return {
        "study_id": report["study_id"],
        "study_uuid": report["study_uuid"],
        "share_digest": digest,
        "ranking": ranking[:20],
        "counts": report["trial_counts"],
        "settings": best["training_settings"],
    }


def evaluate(worker, task, notify):
    from ai_backend.features.dataset_catalog import shared_training_dir
    from ai_backend.features.registry import INVENTORY_COUNTS, RENTAL_COUNTS
    from ai_backend.features.sharing_policy import run_local_only
    from ai_backend.training.evaluate_model_c import evaluate_saved_model
    from ai_backend.training.model_catalog import read_model_run
    from ai_backend.training.run_history import Operator

    notify(10, "공유 모델과 대상 기간 확인")
    drive = worker.drive
    folder = inside(drive, drive / "models" / task.algorithm / task.run_id)
    run = read_model_run(folder, "Drive")
    if (
        run.algorithm != task.algorithm
        or run.version != task.run_id
        or run_local_only(run.manifest)
    ):
        raise ValueError("공유 가능한 모델 버전을 선택하세요.")
    notify(25, "저장된 모델 4개 평가")
    scores = evaluate_saved_model(
        run,
        inside(drive, shared_training_dir(drive)),
        task.months[0],
        task.months[-1],
        evaluation_kind=task.kind,
        inventory_dir=inside(drive, drive / INVENTORY_COUNTS),
        rental_dir=inside(drive, drive / RENTAL_COUNTS),
        tracking_dir=worker.tracking,
        record_to=worker.models,
        operator=Operator(worker.active.request.operator_id),
        share_drive=drive,
    )
    if scores.get("record_warning") or not scores.get("evaluation_id"):
        raise ValueError(
            "평가 결과가 공유되지 않았습니다.", scores.get("record_warning")
        )
    return {
        key: scores[key]
        for key in (
            "evaluation_id",
            "run_id",
            "evaluation_kind",
            "overall",
            "selection_score",
        )
    }


def execute(worker, notify):
    from .job_schema import Evaluate, Tune

    request = worker.active.request
    task = request.operation
    if task.action in ("replay", "policy"):
        from .simulation_tasks import simulate

        return simulate(worker, task, notify)
    if task.action in ("workflow", "resume"):
        from .remote_workflow import run

        return run(worker, task, notify)
    if isinstance(task, Evaluate):
        return evaluate(worker, task, notify)
    if isinstance(task, Tune):
        return tune(worker, task, notify)
    if isinstance(task, Build):
        return build(worker, task, notify)
    if isinstance(task, Register):
        from ai_backend.features.custom_features import (
            CustomFeature,
            register_custom_feature,
        )

        recipe = CustomFeature(**task.model_dump(exclude={"action"}))
        notify(15, "선택 파일 및 공개 범위 확인")
        for name in recipe.files:
            source_path(worker.drive, name, task.region)
        notify(55, "열·키·시각 및 유효 데이터 확인")
        return {
            "feature_id": register_custom_feature(worker.drive, recipe),
            "label": task.label,
        }
    if isinstance(task, Preview):
        from ai_backend.features.dataset_catalog import preview_row

        path = source_path(worker.drive, task.file, task.region)
        notify(30, "표 구조 확인 중")
        from ai_backend.features.sharing_policy import restricted

        _, row = preview_row(path)
        if any(restricted(str(k)) for k in row):
            raise ValueError("로컬 전용 열")
        return {"row": {str(k)[:100]: str(v)[:120] for k, v in list(row.items())[:50]}}
    raise ValueError("Worker에서 지원하지 않는 작업입니다.")
