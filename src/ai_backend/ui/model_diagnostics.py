"""모델 상세 진단과 동일 화면에서 고른 실행의 설정 비교."""

from math import isfinite

from nicegui import ui

from ai_backend.training.training_settings import ALGORITHM_LABELS, training_schema
from ai_backend.ui.data_workspace import COLUMN_MEANINGS


def number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def advice(curve: list[dict], train_n: int, validation_n: int) -> str:
    """성능을 판정하거나 설정을 자동으로 바꾸지 않고 다음 실험을 제안한다."""
    pairs = [p for p in curve if number(p.get("train")) and number(p.get("validation"))]
    if len(pairs) < 2 or min(train_n, validation_n) < 30:
        return "표본이나 반복 지점이 적습니다. 월별 정답 확보율을 확인하고 기간을 늘려 보세요."
    last = pairs[-1]
    best = min(pairs, key=lambda p: p["validation"])
    if last["validation"] > best["validation"] and last["train"] < best["train"]:
        return (
            f"검증 MAE 최저점은 {best['round']}회입니다. 이후 학습 오차만 더 줄어 "
            "과적합 가능성이 있습니다. 먼저 이 반복 횟수로 다시 검증하세요."
        )
    if all(last[k] < pairs[0][k] for k in ("train", "validation")):
        return "처음보다 두 오차가 모두 줄었습니다. 다른 조건은 고정하고 반복 횟수만 늘려 비교해 보세요."
    return "추세가 뚜렷하지 않습니다. 입력 결측과 월별 변화부터 확인하고 손실함수 한 가지만 바꿔 비교하세요."


def _settings(item):
    values = item.manifest.get("training_settings")
    return values if isinstance(values, dict) else {}


def _round_parameters(item) -> dict:
    rounds = _settings(item).get("rounds", item.manifest.get("rounds"))
    best = item.manifest.get("best_rounds_by_target")
    if not isinstance(best, dict) or not best:
        return {"반복": rounds}
    return {
        "탐색 상한": rounds,
        **{
            f"최종 학습 · {label}": best.get(target)
            for target, label in item.horizon.model_labels.items()
        },
    }


def parameter_panel(selected: dict, labels: dict, models: dict) -> None:
    """한 모델의 재검증도 해당 모델에 기록된 실제 설정으로 연결한다."""
    if len(selected) < 2 or not models:
        return
    with ui.expansion("모델별 파라미터 비교", icon="compare_arrows").classes("w-full"):
        parameters = {}
        columns = [{"name": "name", "field": "name", "label": "설정", "align": "left"}]
        for i, key in enumerate(selected, 1):
            name = f"run{i}"
            ui.label(f"{i}. {labels[key]}").classes("text-sm break-all")
            columns.append({"name": name, "field": name, "label": f"실행 {i}"})
            model = models.get(key)
            if model is None:
                parameters[name] = {}
                continue
            params = dict(_settings(model))
            params.pop("rounds", None)
            loss = params.pop("objective", None) or params.pop("loss_function", None)
            parameters[name] = {
                "알고리즘": model.algorithm,
                "손실함수": loss,
                **_round_parameters(model),
                **params,
            }
        rows = []
        for k in dict.fromkeys(k for values in parameters.values() for k in values):
            row = {
                name: str(p[k]) if p.get(k) is not None else "—"
                for name, p in parameters.items()
            }
            rows.append(
                {"name": ("● " if len(set(row.values())) > 1 else "") + k, **row}
            )
        ui.label("● 값 또는 기록 여부가 다름    — 미기록 또는 해당 없음").classes(
            "subtle"
        )
        ui.table(columns=columns, rows=rows, row_key="name", pagination=0).props(
            "dense flat bordered"
        ).classes("w-full")


def settings_panel(item, load_settings) -> None:
    values = _settings(item)
    counts = _round_parameters(item)
    for name, count in counts.items():
        label = "학습 반복" if name == "반복" else name
        if count is not None:
            ui.label(f"{label} · {count}회").classes("subtle")
    with ui.expansion("저장된 학습 설정", icon="tune").classes("w-full"):
        if not values:
            ui.label("이 실행에는 전체 학습 설정이 기록되지 않았습니다.").classes(
                "subtle"
            )
            return
        schema = training_schema(item.algorithm)
        ui.label(ALGORITHM_LABELS[item.algorithm]).classes("font-semibold")
        for key, val in values.items():
            label = (
                schema.numeric[key].label
                if key in schema.numeric
                else "손실함수"
                if key in ("objective", "loss_function")
                else ""
            )
            if key == "rounds" and "탐색 상한" in counts:
                label = "탐색 상한"
            ui.label(f"{label}  {key} = {val}").classes("text-sm break-all")
        if load_settings:
            ui.label(
                "알고리즘과 학습 설정, 피처 선택을 복사합니다. 학습셋·기간과 예측 시간을 확인한 뒤 직접 시작하세요."
            ).classes("subtle")
            ui.button(
                "이 모델 설정으로 새 학습",
                icon="edit",
                on_click=lambda: load_settings(item),
            ).mark("reuse-model-settings")


def _chart(labels, values, unit, kind="bar"):
    ui.echart(
        {
            "tooltip": {"trigger": "axis", "renderMode": "richText"},
            "legend": {"top": 0},
            "grid": {
                "left": 14,
                "right": 20,
                "bottom": 8,
                "top": 55,
                "containLabel": True,
            },
            "xAxis": {"type": "category", "data": labels},
            "yAxis": {"type": "value", "name": unit, "min": 0},
            "series": [
                {"type": kind, "name": name, "data": data}
                for name, data in values.items()
            ],
        }
    ).classes("w-full h-[265px]")


def telemetry_rows(item):
    """기록이 없거나 읽을 수 없는 모델도 나머지 진단은 계속 보여 준다."""
    from ai_backend.training.resource_estimate import size

    record = item.manifest.get("training_telemetry")
    if not isinstance(record, dict) or record.get("version") != 1:
        return []
    names = {
        "prepare": "데이터 준비",
        **item.horizon.model_labels,
        "score": "검증·지표 계산",
        "verify": "저장 전 확인",
    }
    stages = record.get("stages")
    if not isinstance(stages, list) or len(stages) != len(names):
        return []
    restored = item.manifest.get("resumed_targets")
    rows = []
    for (key, label), stage in zip(names.items(), stages, strict=True):
        if not isinstance(stage, dict) or stage.get("stage") != key:
            return []
        seconds = stage.get("seconds")
        if not number(seconds) or not 0 <= seconds < 1e10:
            return []
        if isinstance(restored, list) and key in restored:
            label += " (복원)"
        row = {"단계": label, "시간(초)": f"{seconds:,.3f}"}
        for field, name in (
            ("peak_rss_bytes", "관측 최대 RSS"),
            ("min_free_bytes", "임시 디스크 최소 여유"),
        ):
            value = stage.get(field)
            row[name] = size(value) if type(value) is int and 0 <= value < 2**64 else "미측정"
        rows.append(row)
    return rows


def telemetry_panel(item):
    rows = telemetry_rows(item)
    if not rows:
        return
    with ui.expansion("학습 시간과 자원 사용량", icon="speed").classes("w-full"):
        ui.label(
            "이번 실행에서 준비부터 저장 전 확인까지 약 1초마다, 단계 시작과 종료 때 측정합니다. "
            "학습 프로세스와 하위 프로세스의 RSS 합계는 공유 메모리를 중복 계산하거나 "
            "짧은 사용량 급증을 놓칠 수 있습니다. 디스크 여유에는 다른 작업도 영향을 줍니다. "
            "복원 시간은 이전 학습 시간을 포함하지 않습니다."
        ).classes("subtle")
        ui.table(
            columns=[{"name": k, "field": k, "label": k, "align": "left"} for k in rows[0]],
            rows=rows, row_key="단계",
        ).classes("w-full").props("flat dense")


def training_panel(item, report: dict) -> None:
    telemetry_panel(item)
    records = report.get("training_diagnostics")
    choices = {
        k: v
        for k, v in item.horizon.model_labels.items()
        if isinstance(records, dict) and isinstance(records.get(k), dict)
    }
    if not choices:
        ui.label(
            "이전 실행은 학습·검증 곡선과 피처 중요도가 없을 수 있습니다. 새 학습부터 기록합니다."
        ).classes("subtle")
        return
    with ui.expansion("학습·검증 오차와 피처 중요도", icon="insights").classes(
        "w-full"
    ) as box:
        picker = (
            ui.select(choices, value=next(iter(choices)), label="진단할 예측 구간")
            .props("outlined dense")
            .classes("w-full")
        )
        panel = ui.column().classes("w-full")

        def render():
            panel.clear()
            row = records[picker.value]
            curve = row.get("curve")
            weights = row.get("importance")
            with panel:
                if (
                    isinstance(curve, list)
                    and 0 < len(curve) <= 10
                    and all(
                        isinstance(p, dict) and number(p.get("round")) for p in curve
                    )
                ):
                    train, valid = row.get("train_n"), row.get("validation_n")
                    if number(train) and number(valid):
                        ui.label(
                            f"진단 표본 · 학습 {train:,}건 / 검증 {valid:,}건"
                        ).classes("font-semibold")
                        ui.label(
                            "각 기간에서 월별로 추출한 고정 표본입니다. 가로축은 누적 트리 수, 세로축은 이용량 MAE입니다. 최종 순위에는 전체 검증 점수를 사용하세요."
                        ).classes("subtle")
                        _chart(
                            [str(p["round"]) for p in curve],
                            {
                                label: [
                                    p[k] if number(p.get(k)) else None for p in curve
                                ]
                                for k, label in (
                                    ("train", "학습"),
                                    ("validation", "검증"),
                                )
                            },
                            "MAE(건)",
                            "line",
                        )
                        ui.label("다음 실험 제안").classes("font-semibold")
                        ui.label(advice(curve, train, valid)).classes("text-sm")
                        ui.label(
                            "큰 오차를 줄이고 싶다면 제곱오차 계열을, 드문 급증에 덜 흔들리려면 "
                            "절대오차 계열을 시험하세요. 선택 지표는 고정하고 한 번에 한 설정만 변경하세요."
                        ).classes("subtle")
                if isinstance(weights, dict) and weights:
                    entries = [
                        (k, v)
                        for k, v in weights.items()
                        if number(v) and k in item.columns
                    ][:20]
                    entries.sort(key=lambda pair: pair[1])
                    ui.label(f"피처 중요도 TOP 20 · {row.get('method', '')}").classes(
                        "font-semibold"
                    )
                    ui.label(
                        "전체 중요도 중 이 피처가 차지하는 비율입니다. 계산법은 알고리즘마다 다르며 인과관계를 뜻하지 않습니다."
                    ).classes("subtle")
                    ui.echart(
                        {
                            "tooltip": {"trigger": "axis", "renderMode": "richText"},
                            "grid": {
                                "left": 4,
                                "right": 54,
                                "top": 10,
                                "bottom": 16,
                                "containLabel": True,
                            },
                            "xAxis": {
                                "type": "value",
                                "axisLabel": {"formatter": "{value}%"},
                            },
                            "yAxis": {
                                "type": "category",
                                "data": [COLUMN_MEANINGS.get(k, k) for k, _ in entries],
                                "axisLabel": {
                                    "width": 152,
                                    "overflow": "truncate",
                                    "interval": 0,
                                },
                            },
                            "series": [
                                {
                                    "type": "bar",
                                    "data": [round(v, 3) for _, v in entries],
                                    "label": {
                                        "show": True,
                                        "position": "right",
                                        "formatter": "{c}%",
                                    },
                                }
                            ],
                        }
                    ).classes("w-full").style(
                        f"height:{max(150, 32 * len(entries) + 50)}px"
                    )
                    with ui.expansion("원본 피처명과 비중").classes("w-full"):
                        for k, v in reversed(entries):
                            ui.label(
                                f"{k} · {COLUMN_MEANINGS.get(k, '')} · {v:.3f}%"
                            ).classes("text-sm")
                else:
                    ui.label(
                        "이 모델의 유효한 중요도가 없습니다. 분할이 없는 트리인지 확인하세요."
                    ).classes("subtle")

        picker.on_value_change(render)
        box.on_value_change(lambda e: render() if e.value else panel.clear())


def segment_panel(report: dict) -> None:
    splits = report.get("inventory_breakdown")
    if not isinstance(splits, dict):
        return
    options = {k: f"{k}분" for k in ("60", "120") if isinstance(splits.get(k), dict)}
    if not options:
        return
    with ui.expansion("시간대·대여소 규모별 재고 오차", icon="schedule").classes(
        "w-full"
    ) as box:
        horizon = ui.toggle(options, value=next(iter(options)))
        panel = ui.column().classes("w-full")

        def render():
            panel.clear()
            with panel:
                ui.label(
                    "전체 실측 표본 · 예측 시작 정각(KST)과 해당 시점의 거치대 수 기준"
                ).classes("subtle")
                for key, title, names in (
                    ("hour", "시간대별 MAE", {str(h): f"{h:02d}시" for h in range(24)}),
                    (
                        "capacity",
                        "거치대 수별 MAE",
                        {
                            "1-10": "1~10대",
                            "11-20": "11~20대",
                            "21-30": "21~30대",
                            "31+": "31대 이상",
                            "unknown": "미확인",
                        },
                    ),
                ):
                    rows = splits[horizon.value].get(key)
                    if not isinstance(rows, dict):
                        continue
                    scores = [
                        {
                            "name": name,
                            **{
                                k: rows[i].get(k) if number(rows[i].get(k)) else None
                                for k in ("samples", "mae", "rmse", "bias")
                            },
                        }
                        for i, name in names.items()
                        if isinstance(rows.get(i), dict) and number(rows[i].get("mae"))
                    ]
                    ui.label(title).classes("font-semibold")
                    if not scores:
                        ui.label("실측 표본 없음")
                        continue
                    if key == "capacity" and all(r["name"] == "미확인" for r in scores):
                        ui.label(
                            "거치대 수를 확인할 수 없습니다. 다음 학습셋에서 거치대 수 피처를 선택하세요."
                        )
                    _chart(
                        [r["name"] for r in scores],
                        {"재고 MAE": [round(r["mae"], 3) for r in scores]},
                        "대",
                    )
                    ui.table(
                        columns=[
                            {"name": k, "field": k, "label": label}
                            for k, label in (
                                ("name", "구간"),
                                ("samples", "표본 수"),
                                ("mae", "MAE"),
                                ("rmse", "RMSE"),
                                ("bias", "편향"),
                            )
                        ],
                        rows=[
                            {k: round(v, 3) if number(v) else v for k, v in r.items()}
                            for r in scores
                        ],
                        row_key="name",
                        pagination=0,
                    ).props("dense flat bordered").classes("w-full")
                    if len(scores) > 1:
                        peak = max(scores, key=lambda r: r["mae"])
                        ui.label(
                            f"평균 오차가 가장 큰 구간은 {peak['name']}입니다. 표본 수와 편향을 확인하고 같은 구간에서 다른 피처 조합과 비교하세요."
                        ).classes("subtle")

        horizon.on_value_change(render)
        box.on_value_change(lambda e: render() if e.value else panel.clear())
