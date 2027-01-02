"""S3 게시와 운영 전환이 별개 동작인지 화면에서 확인한다."""

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.inference.s3_deployment import ActivePointer
from ai_backend.ui import deployment_publication


def test_upload_needs_separate_activation_confirmation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("MODUTA_DEPLOY_BUCKET", "sandbox-models")
    package = tmp_path / "v-new"
    pointer = ActivePointer("seoul", '"a"', "v-old", b"old")

    class Service:
        def read_pointer(self, region):
            assert region == "seoul"
            return pointer

        def archived_versions(self, region):
            return ["v-first"]

        def upload(self, folder, *, progress):
            calls.append(("upload", folder))
            progress(1, 1)
            return SimpleNamespace(
                manifest=SimpleNamespace(version="v-new"), created=1, reused=0
            )

        def activate(self, folder, expected, slot):
            assert expected == pointer
            calls.append(("activate", folder))
            return "v-new"

    @contextmanager
    def connect(bucket):
        assert bucket == "sandbox-models"
        yield Service()

    monkeypatch.setattr(deployment_publication, "connect_deployment", connect)

    async def interact():
        async with user_simulation(
            lambda: deployment_publication.publication_panel("seoul", lambda: package)
        ) as user:
            await user.open("/")
            user.find(kind=ui.button, content="S3 상태 조회").click()
            await user.should_see("현재 활성 판본 v-old")
            user.find(kind=ui.button, content="선택 패키지 게시").click()
            await user.should_see("v-new 게시 완료")
            assert calls == [("upload", package)]
            user.find(kind=ui.button, content="운영 판본 전환").click()
            await user.should_see("v-old → v-new")
            assert calls == [("upload", package)]
            user.find(marker="deployment-confirm").click()
            await user.should_see("활성 포인터 변경 완료 · v-new")
            assert calls == [("upload", package), ("activate", package)]

    asyncio.run(interact())
