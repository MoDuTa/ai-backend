"""로컬과 원격 화면이 공유하는 메뉴. 연산 모듈은 가져오지 않는다."""

from nicegui import ui


def platform_tabs():
    return (
        ui.tab("catalog", label="데이터 목록·생성", icon="folder_open"),
        ui.tab("training", label="학습", icon="model_training"),
        ui.tab("validation", label="성능 검증", icon="analytics"),
        ui.tab("workflow", label="워크플로우", icon="account_tree"),
        ui.tab("collection", label="자동 수집 현황", icon="sensors"),
        ui.tab("simulation", label="시뮬레이션", icon="map"),
    )
