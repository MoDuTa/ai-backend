"""학습을 실행하지 않고 Drive에 PC별 요청을 등록하고 진행 상태를 조회·기록한다."""

import argparse
import os

from pydantic import ValidationError

from ai_backend.training.training_settings import MODEL_ALGORITHMS

from .auth import Client, DriveError
from .job_schema import Request, Training
from .job_store import JobStore


def execute(store, args):
    worker = args.worker
    if args.action == "init":
        store.initialize(worker)
        print(f"{worker} · 작업 폴더 준비 완료")
        return
    if args.action in ("submit", "probe"):
        training = None
        if args.action == "submit":
            training = Training(
                algorithm=args.algorithm,
                profile=args.profile,
                training_months=tuple(args.train),
                validation_months=tuple(args.validate),
                title=args.title,
            )
        request = Request(
            job_id=args.job or store.reserve(),
            worker_id=worker,
            operator_id=args.operator,
            training=training,
            kind="train" if training else "probe",
        )
        print(f"작업 ID {request.job_id}", flush=True)
        store.submit(request)
        if training:
            print("학습 요청 저장 완료 · queued · 차수 0")
            return
        store.update(
            worker,
            request.job_id,
            revision=0,
            state="running",
            progress=50,
            message="연결 확인",
        )
        store.update(
            worker,
            request.job_id,
            revision=1,
            state="succeeded",
            progress=100,
            message="저장 확인",
        )
        _, status = store.get(worker, request.job_id)
        if status.state != "succeeded":
            raise DriveError("최종 상태를 확인하지 못했습니다.")
        print(status.model_dump_json(indent=2))
    elif args.action == "list":
        for request, status in store.list_jobs(worker):
            print(
                request.job_id,
                request.kind,
                request.operator_id,
                status.state,
                f"{status.progress}%",
                f"차수 {status.revision}",
            )
    elif args.action == "show":
        request, status = store.get(worker, args.job)
        print(request.model_dump_json(indent=2))
        print(status.model_dump_json(indent=2))
    else:
        status = store.update(
            worker,
            args.job,
            revision=args.revision,
            state=args.state,
            progress=args.progress,
            message=args.message,
            run_id=args.run_id,
        )
        print(status.model_dump_json(indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("init", "submit", "show", "list", "update", "probe"):
        command = actions.add_parser(action)
        command.add_argument("--worker", required=True, help="작업을 실행할 PC ID")
        if action not in ("list", "init"):
            command.add_argument(
                "--job", required=action in ("show", "update"), help="Drive 작업 ID"
            )
        if action in ("submit", "probe"):
            operator = os.getenv("MODUTA_OPERATOR_ID", "").strip()
            command.add_argument("--operator", default=operator, required=not operator)
        if action == "submit":
            command.add_argument("--algorithm", choices=MODEL_ALGORITHMS, required=True)
            command.add_argument(
                "--profile", required=True, help="features-로 시작하는 학습셋 폴더명"
            )
            command.add_argument("--train", nargs="+", required=True)
            command.add_argument("--validate", nargs="+", required=True)
            command.add_argument("--title", default="")
        if action == "update":
            command.add_argument(
                "--revision", type=int, required=True, help="조회한 현재 차수"
            )
            command.add_argument(
                "--state",
                choices=["running", "succeeded", "failed", "cancelled"],
                required=True,
            )
            command.add_argument("--progress", type=int, required=True)
            command.add_argument("--message", default="")
            command.add_argument("--run-id")
    args = parser.parse_args()
    try:
        with Client.load(jobs=True).session() as session:
            execute(JobStore(session), args)
    except DriveError as exc:
        parser.exit(1, f"오류: {exc}\n")
    except ValidationError as exc:
        problem = exc.errors(include_input=False, include_url=False)[0]
        parser.exit(1, f"입력 오류 {problem['loc']} {problem['msg']}\n")


if __name__ == "__main__":
    main()
