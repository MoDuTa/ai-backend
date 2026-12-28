"""검증한 월별 품질 집계를 작은 표로 표시한다. 원본 파일을 다시 읽지 않는다."""
from html import escape

from nicegui import ui


def matrix_html(items, labels, targets=False):
    field = "targets" if targets else "groups"
    keys = list(dict.fromkeys(k for m in items for k in getattr(m, field)))
    title = "정답 확보율" if targets else "피처 결측률"
    parts = [f'<table class="text-sm whitespace-nowrap"><thead><tr><th>{title}</th>']
    for m in items:
        parts.append(f"<th class='px-2'>{escape(m.month)}<br>{m.role}</th>")
    parts.append("</tr></thead><tbody>")
    for key in keys:
        name = labels.get(key.removeprefix("target_") if targets else key, key)
        parts.append(f"<tr><th class='text-left sticky left-0 bg-white pr-3'>{escape(name)}</th>")
        for m in items:
            valid = getattr(m, field).get(key)
            if valid is None or not m.rows:
                parts.append("<td>미확인</td>")
                continue
            color = "emerald" if valid == m.rows else ("amber" if valid else "red")
            fraction = (valid if targets else m.rows - valid) / m.rows
            parts.append(
                f'<td class="bg-{color}-100 px-3 py-1 text-right" '
                f'title="유효 {valid:,} / {m.rows:,}행">{fraction:.2%}</td>'
            )
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def quality_matrix(items, labels):
    from ai_backend.training.prediction_horizons import PredictionHorizon

    with ui.expansion("월별 품질 비교", icon="grid_view").classes("w-full").mark("quality-matrix"):
        ui.label(
            f"{items[0].month} ~ {items[-1].month} · {items[0].policy} · "
            "피처 행 기준 · 정답은 기간 경계 제외 전"
        )
        ui.label("초록은 전체 유효, 노랑은 일부 유효, 빨강은 유효값 없음입니다. "
                 "묶음은 모든 열이 비어야 결측으로 셉니다. 칸에 마우스를 올리면 건수를 볼 수 있습니다.").classes("subtle")
        with ui.column().classes("w-full overflow-auto max-h-96"):
            ui.html(matrix_html(items, labels)).classes("min-w-full")
            ui.html(matrix_html(items, PredictionHorizon(120).model_labels, True)).classes("min-w-full")
        for m in items:
            if m.missing_days:
                ui.label(f"{m.month} 피처 행 누락 · {', '.join(m.missing_days)}").classes("text-warning")
