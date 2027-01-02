"""대시보드의 지역 전환과 배포 폼 진입을 확인한다."""

import asyncio
from functools import partial

from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.ui.dashboard import dashboard


def test_deployment_tab_uses_dashboard_region(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    (drive / "regions/daejeon").mkdir(parents=True)
    page = partial(dashboard, drive, tmp_path / "datasets", tmp_path / "models")

    async def browse():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            [tab] = user.find(kind=ui.tab, content="모델 배포").elements
            with user:
                tab.tabs.set_value("deployment")
            await user.should_see("서울 배포 모델", retries=100)
            await user.should_see("패키지 생성 및 검증")
            await user.should_see("배포 후보 0개", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            with user:
                region.set_value("daejeon")
            await user.should_see("대전 배포 모델", retries=100)
            await user.should_not_see("서울 배포 모델")
            await user.should_see("저장된 배포 패키지")

    asyncio.run(browse())
