from concurrent.futures import ThreadPoolExecutor

import pytest

from ai_backend.flows import training_pipeline as flow
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow


def test_stop_during_unit_and_resume(tmp_path, monkeypatch):
    job = create_workflow(
        tmp_path / "jobs",
        WorkflowRequest(
            str(tmp_path),
            "sets",
            "models",
            "tracking",
            ("2024-05",),
            "2024-06",
            "2024-06",
            (),
            True,
            rounds=1,
        ),
    )
    monkeypatch.setattr(flow, "use_configured_api", lambda: True)

    def run(root, job_id):
        assert job.active()
        with pytest.raises(FileExistsError):
            flow.execute_workflow(job)

        def process():
            with ThreadPoolExecutor() as pool:
                stop = pool.submit(job.request_stop)
                job.update_step("train", message="모델 저장 중")
                assert stop.result()
            assert job.stopping()
            return False, "모델 저장 완료"

        flow.run_stage(job, "train", process)
        flow.run_stage(job, "validate", lambda: pytest.fail("unexpected validation"))

    monkeypatch.setattr(flow, "training_workflow", run)
    assert flow.execute_workflow(job) is None
    assert not job.active() and not job.request_stop()
    assert job.read()["status"] == "stopped"
    assert job.read()["steps"]["train"]["message"] == "모델 저장 완료"
    job.update(status="running")
    assert not job.active()
    monkeypatch.setattr(flow, "training_workflow", lambda root, job_id: job_id)
    assert flow.execute_workflow(job) == job.id
    assert job.read()["attempt"] == 2
