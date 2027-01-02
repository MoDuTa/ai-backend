"""S3 게시와 운영 전환이 별개 동작인지 화면에서 확인한다."""

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.inference.s3_deployment import ActivePointer
from ai_backend.ui import deployment_publication


@pytest.mark.parametrize("recovery", [False, True])
def test_upload_needs_separate_activation_confirmation(tmp_path, monkeypatch, recovery):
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

        def activate(self, folder, expected, slot, *, recovery=False):
            assert expected == pointer
            calls.append(("recover" if recovery else "activate", folder))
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
            action = "손상 판본 복구" if recovery else "운영 판본 전환"
            user.find(kind=ui.button, content=action).click()
            await user.should_see("v-old → v-new")
            if recovery:
                await user.should_see("현재 판본을 읽을 수 없을 때만 사용합니다.")
            assert calls == [("upload", package)]
            user.find(marker="deployment-confirm").click()
            await user.should_see("활성 포인터 변경 완료 · v-new")
            assert calls == [
                ("upload", package),
                ("recover" if recovery else "activate", package),
            ]

    asyncio.run(interact())


def test_failed_switch_requires_refresh_of_active_version(tmp_path, monkeypatch):
    monkeypatch.setenv("MODUTA_DEPLOY_BUCKET", "sandbox-models")
    package = tmp_path / "v-new"

    class Service:
        pointer = ActivePointer("seoul", '"a"', "v-old", b"old")

        def read_pointer(self, region):
            return self.pointer

        def archived_versions(self, region):
            return []

        def activate(self, folder, expected, slot):
            assert expected == self.pointer
            self.pointer = ActivePointer("seoul", '"b"', "v-new", b"new")
            raise OSError("전환 후 S3 조회 응답 유실")

    service = Service()

    @contextmanager
    def connect(bucket):
        yield service

    monkeypatch.setattr(deployment_publication, "connect_deployment", connect)

    async def interact():
        async with user_simulation(
            lambda: deployment_publication.publication_panel("seoul", lambda: package)
        ) as user:
            await user.open("/")
            user.find(kind=ui.button, content="S3 상태 조회").click()
            await user.should_see("현재 활성 판본 v-old")
            user.find(kind=ui.button, content="운영 판본 전환").click()
            user.find(marker="deployment-confirm").click()
            await user.should_see("현재 활성 판본 확인 필요")
            await user.should_not_see("현재 활성 판본 v-old")
            user.find(kind=ui.button, content="운영 판본 전환").click()
            await user.should_see("S3 상태를 조회해 현재 활성 판본을 확인하세요.")
            user.find(kind=ui.button, content="S3 상태 조회").click()
            await user.should_see("현재 활성 판본 v-new")

    asyncio.run(interact())
