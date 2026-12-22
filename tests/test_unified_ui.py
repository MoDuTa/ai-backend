import asyncio
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from test_monthly_feature_selection import write_fixture, write_rentals


def test_range_build_and_publish(tmp_path):
    from ai_backend.ui.data_workspace import dataset_workspace

    drive = tmp_path / "drive"
    write_fixture(drive)
    write_rentals(drive, "2024-06")
    output = tmp_path / "sets"
    finished = []

    def page():
        region = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(drive, output, region, finished.append, lambda *_: None)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)

            def set_field(marker, value):
                [field] = user.find(marker=f"dataset-{marker}").elements
                with user:
                    field.set_value(value)

            set_field("mode", "range")
            await user.should_see(marker="dataset-check")
            set_field("unified", True)
            for key in ("start", "end"):
                set_field(f"train-{key}", "2024-05")
                set_field(f"validation-{key}", "2024-06")
            user.find(marker="dataset-check").click()
            await user.should_see("월별 입력 준비 상태", retries=150)
            user.find(kind=ui.button, content="선택 기간 데이터셋 생성").click()
            await user.should_see("기간 생성 완료", retries=300)
            for _ in range(200):
                if finished:
                    break
                await asyncio.sleep(0.1)
            [profile] = finished
            assert profile.startswith("features-unified1-")
            for month in ("2024-05", "2024-06"):
                for root in (output, drive / "training_sets"):
                    assert (root / profile / month / "quality.json").is_file()

    asyncio.run(exercise())
