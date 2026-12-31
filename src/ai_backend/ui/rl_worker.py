"""대시보드와 별도 인터프리터에서 정책 학습을 실행한다."""

import logging
import multiprocessing

logger = logging.getLogger(__name__)


class TrainingPaused(Exception):
    """학습이 중단 요청을 안전한 지점에서 처리했다."""


def _worker(send, train, drive, request, stop, options):
    # 화면이나 슬롯을 직렬화하지 않는다. 상태 변경과 마지막 결과만 부모에 전달한다.
    with send:

        def report(**patch):
            send.send(("progress", patch))

        def check_precompute():
            # 캐시 적중 시 부모가 직전 진행 메시지를 처리하기 전에 게시할 수 있다.
            # 캐시 경계에서만 부모의 중단 판정을 기다리고 PPO 단계는 그대로 둔다.
            send.send(("check_stop", None))
            if send.recv():
                raise TrainingPaused

        if request.precompute_only:
            options["check_precompute"] = check_precompute

        try:
            train(drive, request, report, stop, **options)
        except TrainingPaused:
            send.send(("paused", None))
        except Exception as exc:
            logger.exception("강화학습 프로세스 실패 · %s", request.run_id)
            send.send(("failed", str(exc) or type(exc).__name__))
        else:
            send.send(("completed", None))


def run_in_process(train, drive, request, report, stop, **options):
    """UI의 백그라운드 스레드에서 호출한다. CUDA를 초기화한 부모도 fork하지 않는다."""
    ctx = multiprocessing.get_context("spawn")
    cancel = ctx.Event()
    if stop.is_set():
        cancel.set()
    receive, send = ctx.Pipe(duplex=request.precompute_only)
    process = ctx.Process(
        target=_worker,
        args=(send, train, drive, request, cancel, options),
        name=f"rl-{request.run_id}",
        daemon=True,
    )
    terminal = None
    with receive:
        try:
            with send:
                process.start()
            # 부모는 사전 계산의 중단 확인 요청에만 응답한다.
            while True:
                if stop.is_set() and not cancel.is_set():
                    cancel.set()
                if not receive.poll(0.1):
                    continue
                try:
                    kind, payload = receive.recv()
                except EOFError:
                    break
                if kind == "progress":
                    report(**payload)
                elif kind == "check_stop":
                    receive.send(stop.is_set())
                else:
                    terminal = kind, payload
                    break
            process.join(timeout=30)
            if process.is_alive():
                raise RuntimeError("결과 전송 후 학습 프로세스가 종료되지 않았습니다.")
            if process.exitcode != 0 or terminal is None:
                raise RuntimeError(f"학습 프로세스 비정상 종료 (코드 {process.exitcode})")
            kind, payload = terminal
            if kind == "paused":
                raise TrainingPaused
            if kind == "failed":
                raise RuntimeError(payload)
            if kind != "completed":
                raise RuntimeError("학습 프로세스의 종료 상태를 확인할 수 없습니다.")
        finally:
            # 부모의 진행 표시가 실패한 경우에도 실행 슬롯에 자식을 남기지 않는다.
            if process.pid is not None and process.is_alive():
                process.terminate()
                process.join()
            process.close()
