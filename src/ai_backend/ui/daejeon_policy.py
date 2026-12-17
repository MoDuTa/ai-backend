"""월별 생성과 통합 실행에서 같은 설명과 정책 코드를 사용한다."""

from nicegui import ui

from ai_backend.training.daejeon_policy import TITLES, WEIGHT


def policy_picker(marker: str) -> ui.radio:
    descriptions = {
        "A": "구간 안의 10분 실적이 모두 기록됐을 때만 합산해요. 이용이 잦은 시간에 표본이 몰릴 수 있어요.",
        "B": "활동과 수집 근거가 충분한 빈 칸을 0건으로 추정해요. 기록만 있는 구간과 같은 비중으로 학습해요.",
        "C": f"B와 같은 정답을 사용해요. 추정이 한 칸이라도 있는 구간은 가중치 {WEIGHT}, 기록만 있으면 1을 줘요.",
    }
    ui.label("대전 정답 정책").classes("font-bold")
    ui.label(
        "0~30분과 30~60분은 각각 3칸, 60~120분은 6칸을 합산해 대여·반납 정답을 만들어요."
    ).classes("subtle")
    field = (
        ui.radio(
            {key: f"{title} — {descriptions[key]}" for key, title in TITLES.items()},
            value="A",
        )
        .props('dense aria-label="대전 정답 정책"')
        .classes("w-full text-sm")
        .mark(marker)
    )
    ui.label(
        "근거가 부족한 구간만 결측으로 남겨요. 120분 누적 평가에는 세 구간이 모두 필요해요. "
        "최대 예측 시간 30·60·120분에 따라 모델 2·4·6개를 학습해요. 검증에는 가중치를 쓰지 않아요."
    ).classes("subtle")
    with ui.expansion("빈 칸은 언제 0건이 되나요?", icon="help_outline").classes(
        "w-full"
    ):
        ui.label(
            "07:10에 예측하면 60~120분 정답은 08:10부터 09:10 직전까지의 합계예요. "
            "여섯 칸 중 한 칸이라도 미확인이면 이 구간의 정답과 가중치가 비어요."
        ).classes("text-sm")
        ui.label(
            "B·C는 V4 규칙으로 대여소의 평소 이용량과 활동일 수, 전후 거래 간격, "
            "도시 전체 수집 상태를 확인해요. 추정 0건은 실제 관측과 다를 수 있어요."
        ).classes("text-sm")
        ui.label(
            "예를 들어 10분씩 ‘빈 칸 → 대여 1건 → 빈 칸’이고 두 빈 칸이 모두 추정 조건을 충족하면 "
            f"A는 제외하고 B·C는 1건으로 학습해요. 학습 가중치는 B가 1, C가 {WEIGHT}예요."
        ).classes("text-sm")
        ui.label(
            "V4는 대상일을 뺀 56일의 하루 평균 대여·반납 합계를 봐요. "
            "10건 미만이면 28일 이상 활동하고 빈 칸 전후 각각 12시간 안에 거래가 있어야 해요. "
            "10~49건은 42일·6시간, 50건 이상은 49일·3시간으로 더 엄격하게 봐요."
        ).classes("text-sm")
        ui.label(
            "도시 전체의 대여와 반납도 각각 같은 요일·시간대 8회 중앙값의 10% 이상이고 "
            "최소 1건이어야 해요. 수집 공백은 제외해요."
        ).classes("text-sm")
    return field
