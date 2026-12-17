import asyncio
import os
import sys

import httpx2
from nicegui import app, ui
from nicegui.testing.user import User

from ai_backend.drive.job_schema import Request, Status
from ai_backend.ui.remote_dashboard import dashboard


class Offline:
    workers = ("desktop",)

    def datasets(self):
        return {"features-base": ("2024-01", "2024-02")}

    request = None

    def prepare_task(self, worker, email, task):
        return Request(
            job_id="job-0123456789",
            operator_id=email,
            worker_id=worker,
            kind="task",
            operation=task,
        )

    def publish(self, request):
        self.request = Request.read_saved(request.model_dump_json().encode())
        assert self.request == request

    def history(self, worker):
        if not self.request:
            return []
        return [
            (
                self.request,
                Status(
                    job_id=self.request.job_id,
                    worker_id=worker,
                    revision=0,
                    state="queued",
                    progress=0,
                ),
            )
        ]


async def main():
    service = Offline()

    def page():
        dashboard(service, lambda: "user@example.com")

    os.environ["NICEGUI_USER_SIMULATION"] = "true"
    ui.run(page, show=False, reload=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app), base_url="http://test"
        ) as client,
    ):
        user = User(client)
        await user.open("/")
        await user.should_see("이 PC에 등록된 요청이 없습니다.", retries=50)
        tabs = {tab.props["name"] for tab in user.find(kind=ui.tab).elements}
        assert {
            "catalog",
            "training",
            "validation",
            "workflow",
            "collection",
            "simulation",
        } <= tabs, tabs
        user.find(kind=ui.button, content="Optuna 자동 튜닝").click()
        await user.should_see("튜닝 요청 등록")
        with user:
            [train] = user.find(marker="request-train").elements
            [valid] = user.find(marker="request-validate").elements
            train.set_value(["2024-01"])
            valid.set_value(["2024-02"])
        user.find(kind=ui.button, content="튜닝 요청 등록").click()
        await user.should_see("대기 · 0%", retries=50)
        assert service.request.operation.trials == 20
        assert service.request.operation.training.validation_months == ("2024-02",)
    heavy = {
        "pandas",
        "duckdb",
        "sklearn",
        "optuna",
        "mlflow",
        "pyarrow",
        "prefect",
        "catboost",
        "xgboost",
        "lightgbm",
    }
    assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)


if __name__ == "__main__":
    asyncio.run(main())
    print("web-only / 6 tabs / Optuna form OK")
